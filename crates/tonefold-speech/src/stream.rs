
use crate::{
    answer,
    convo::{self, Convo, Ctx, OverlapClass, Seg},
    cues,
    frames::{self, Front, Frame, BINS, HOP, HOP_S, RATE},
    line::LineAcc,
    coherence::Bank,
    ownership::Ownership,
    prosody,
    repeat,
    tones::{ToneDetector, ToneSeg},
    turnout::{self, Baseline},
    types::*,
    vad::Vad,
};
use tonefold_core::{compliance::Role, reading::Confidence, schema::SPEECH_SCHEMA, signals::ExternalSignals};
use tonefold_fft::C32;

pub const HOLD_HOPS: u64 = 150;
const ADVANCE_EVERY: u64 = 25;
const INTERRUPTION_WINDOW_S: f64 = 60.0;
const PARALLEL_MIN_HOPS: usize = 32;
const WITHIN_CHANNEL_MIN_HOPS: usize = 64;
const PITCH_GATE_DB: f32 = 5.0;
const COPY_SOURCE_OVER_FLOOR_DB: f32 = 8.0;

struct Chan {
    spec: ChannelSpec,
    front: Front,
    vad: Vad,
    tones: ToneDetector,
    line: LineAcc,
    frames: Vec<Frame>,
    nf: Vec<f32>,
    segs: Vec<Seg>,
    pushed: u64,
}

struct Snaps {
    frames: Vec<Frame>,
    power: Vec<f32>,
    cspec: Vec<C32>,
    hop: Vec<f32>,
}

impl Snaps {
    fn power(&self, i: usize) -> &[f32] {
        &self.power[i * BINS..(i + 1) * BINS]
    }
    fn cspec(&self, i: usize) -> &[C32] {
        &self.cspec[i * BINS..(i + 1) * BINS]
    }
    fn hop(&self, i: usize) -> &[f32] {
        &self.hop[i * HOP..(i + 1) * HOP]
    }
}

fn snap_hops(front: &mut Front, count: usize) -> Snaps {
    let mut s = Snaps { frames: vec![Frame::default(); count], power: vec![0.0; count * BINS], cspec: vec![[0.0; 2]; count * BINS], hop: vec![0.0; count * HOP] };
    let window = front.batch_window(count);
    if count >= WITHIN_CHANNEL_MIN_HOPS {
        let mid = count / 2;
        let (f1, f2) = s.frames.split_at_mut(mid);
        let (p1, p2) = s.power.split_at_mut(mid * BINS);
        let (c1, c2) = s.cspec.split_at_mut(mid * BINS);
        let (h1, h2) = s.hop.split_at_mut(mid * HOP);
        let front = &*front;
        std::thread::scope(|sc| {
            sc.spawn(|| {
                let mut scratch = frames::Scratch::new();
                for i in 0..mid {
                    f1[i] = frames::measure(front, &mut scratch, frames::hop_window(&window, i), f32::NEG_INFINITY, &mut p1[i * BINS..(i + 1) * BINS], &mut c1[i * BINS..(i + 1) * BINS], &mut h1[i * HOP..(i + 1) * HOP]);
                }
            });
            sc.spawn(|| {
                let mut scratch = frames::Scratch::new();
                for i in 0..count - mid {
                    let j = mid + i;
                    f2[i] = frames::measure(front, &mut scratch, frames::hop_window(&window, j), f32::NEG_INFINITY, &mut p2[i * BINS..(i + 1) * BINS], &mut c2[i * BINS..(i + 1) * BINS], &mut h2[i * HOP..(i + 1) * HOP]);
                }
            });
        });
    } else {
        let mut scratch = frames::Scratch::new();
        for i in 0..count {
            s.frames[i] = frames::measure(front, &mut scratch, frames::hop_window(&window, i), f32::NEG_INFINITY, &mut s.power[i * BINS..(i + 1) * BINS], &mut s.cspec[i * BINS..(i + 1) * BINS], &mut s.hop[i * HOP..(i + 1) * HOP]);
        }
    }
    front.finish_lk_flux(&mut s.frames, &s.hop, &s.power);
    front.commit_batch(count);
    s
}

pub struct Stream {
    cfg: Config,
    chans: Vec<Chan>,
    own: Ownership,
    bank: Bank,
    copy_hops: Vec<Vec<u64>>,
    copy_runs: Vec<Vec<u32>>,
    copy_open: Vec<Vec<u32>>,
    hop: u64,
    tones: Vec<ToneOut>,
    base: Vec<Baseline>,
    turns: Vec<TurnOut>,
    overlaps: Vec<OverlapOut>,
    dead_air: Vec<DeadAir>,
    recent_int: Vec<f64>,
    seg_cache: convo::SegMeans,
    memo: convo::Memo,
    dirty: bool,
    finished: bool,
}

impl Stream {
    pub fn new(cfg: Config) -> Self {
        assert!(!cfg.channels.is_empty(), "a call needs at least one channel");
        let chans: Vec<Chan> = cfg
            .channels
            .iter()
            .map(|&spec| Chan {
                spec,
                front: Front::new(spec.rate),
                vad: Vad::new(),
                tones: ToneDetector::new(),
                line: LineAcc::new(spec.rate),
                frames: Vec::new(),
                nf: Vec::new(),
                segs: Vec::new(),
                pushed: 0,
            })
            .collect();
        let base = vec![Baseline::default(); cfg.channels.len()];
        let own = Ownership::new(chans.len(), cfg.tuning);
        let n = chans.len();
        Self { cfg, chans, own, bank: Bank::new(n), copy_hops: vec![vec![0; n]; n], copy_runs: vec![vec![0; n]; n], copy_open: vec![vec![0; n]; n], hop: 0, tones: vec![], base, turns: vec![], overlaps: vec![], dead_air: vec![], recent_int: vec![], seg_cache: Default::default(), memo: Default::default(), dirty: false, finished: false }
    }

    pub fn set_baseline(&mut self, ch: usize, b: Baseline) {
        self.base[ch] = b;
    }

    pub fn baseline(&self, ch: usize) -> &Baseline {
        &self.base[ch]
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn add_signals(&mut self, s: ExternalSignals) {
        self.memo.borrow_mut().clear();
        let c = &mut self.cfg.signals;
        c.words.extend(s.words);
        c.interrupt_prob.extend(s.interrupt_prob);
        c.end_of_turn_prob.extend(s.end_of_turn_prob);
        c.language.extend(s.language);
        c.trace.extend(s.trace);
        c.call_end = s.call_end.or(c.call_end);
        c.transfer_at = s.transfer_at.or(c.transfer_at);
        c.replies.extend(s.replies);
    }

    pub fn add_turn_reply(&mut self, ch: usize, kind: &str) {
        let convo = self.convo_now();
        let Some(t) = convo.turns.iter().rev().find(|t| t.ch == ch) else { return };
        let (t0, t1) = (t.t0(), t.t1().max(t.t0() + 0.01));
        self.add_signals(ExternalSignals { replies: vec![tonefold_core::signals::ReplySpan { t0, t1, channel: ch, kind: kind.to_ascii_lowercase() }], ..Default::default() });
    }

    pub fn add_turn_text(&mut self, ch: usize, text: &str) {
        let convo = self.convo_now();
        let Some(t) = convo.turns.iter().rev().find(|t| t.ch == ch) else { return };
        let toks: Vec<&str> = text.split_whitespace().collect();
        let (t0, t1) = (t.t0(), t.t1().max(t.t0() + 0.01));
        let step = (t1 - t0) / toks.len().max(1) as f64;
        let words = toks
            .iter()
            .enumerate()
            .map(|(i, w)| tonefold_core::signals::Word { text: (*w).to_string(), t0: t0 + i as f64 * step, t1: t0 + (i + 1) as f64 * step, confidence: 0.5, channel: ch })
            .collect();
        self.add_signals(ExternalSignals { words, ..Default::default() });
    }

    pub fn time_s(&self) -> f64 {
        self.hop as f64 * HOP_S
    }

    pub fn push(&mut self, ch: usize, samples: &[f32]) -> Vec<Event> {
        assert!(!self.finished, "stream already finished");
        self.chans[ch].front.push(samples);
        self.chans[ch].pushed += samples.len() as u64;
        let mut ev = Vec::new();
        self.pump(&mut ev);
        ev
    }

    pub fn push_batch(&mut self, chunks: &[&[f32]]) -> Vec<Event> {
        assert!(!self.finished, "stream already finished");
        assert_eq!(chunks.len(), self.chans.len(), "one chunk per channel");
        if self.chans.len() > 1 && self.chans.iter().any(|c| c.front.native_rate() != RATE) {
            std::thread::scope(|s| {
                for (c, &samples) in self.chans.iter_mut().zip(chunks) {
                    s.spawn(move || c.front.push(samples));
                }
            });
        } else {
            for (c, &samples) in self.chans.iter_mut().zip(chunks) {
                c.front.push(samples);
            }
        }
        for (c, &samples) in self.chans.iter_mut().zip(chunks) {
            c.pushed += samples.len() as u64;
        }
        let mut ev = Vec::new();
        self.pump(&mut ev);
        ev
    }

    pub fn finish(&mut self) -> Vec<Event> {
        if self.finished {
            return vec![];
        }
        let secs = self.chans.iter().map(|c| c.pushed as f64 / c.spec.rate as f64).fold(0.0, f64::max);
        for c in self.chans.iter_mut() {
            let want = (secs * c.spec.rate as f64).round() as u64;
            if c.pushed < want {
                c.front.push(&vec![0.0; (want - c.pushed) as usize]);
                c.pushed = want;
            }
            c.front.finish_input();
        }
        let mut ev = Vec::new();
        self.pump(&mut ev);
        for ch in 0..self.chans.len() {
            if let Some((a, b)) = self.chans[ch].vad.flush() {
                self.chans[ch].segs.push(Seg { ch, h0: a, h1: b });
            }
            if let Some(seg) = self.chans[ch].tones.flush() {
                self.tone(ch, seg, &mut ev);
            }
        }
        self.finished = true;
        self.advance(true, &mut ev);
        ev
    }

    fn tone(&mut self, ch: usize, seg: ToneSeg, ev: &mut Vec<Event>) {
        let t = ToneOut { ch, role: self.chans[ch].spec.role, seg };
        self.tones.push(t);
        ev.push(Event::Tone(t));
    }

    fn pump(&mut self, ev: &mut Vec<Event>) {
        loop {
            let batch = self.chans.iter().map(|c| c.front.ready_hops()).min().unwrap_or(0);
            if batch == 0 {
                break;
            }
            if batch >= PARALLEL_MIN_HOPS && self.chans.len() > 1 {
                let snaps: Vec<Snaps> = std::thread::scope(|s| {
                    let handles: Vec<_> = self.chans.iter_mut().map(|c| s.spawn(move || snap_hops(&mut c.front, batch))).collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for i in 0..batch {
                    let frames = self.gate_frames(snaps.iter().map(|s| s.frames[i]));
                    let cspec: Vec<&[C32]> = snaps.iter().map(|s| s.cspec(i)).collect();
                    let power_hop: Vec<(&[f32], &[f32])> = snaps.iter().map(|s| (s.power(i), s.hop(i))).collect();
                    self.pump_hop(frames, &cspec, &power_hop, ev);
                }
            } else {
                for _ in 0..batch {
                    self.pump_hop_inline(ev);
                }
            }
        }
    }

    fn pump_hop_inline(&mut self, ev: &mut Vec<Event>) {
        let h = self.hop;
        let mut closed = false;
        let frames: Vec<Frame> = (0..self.chans.len())
            .map(|ch| {
                let gate = self.chans[ch].vad.noise_floor_db() + PITCH_GATE_DB;
                self.chans[ch].front.next(gate).expect("ready")
            })
            .collect();
        let mut leaks = self.own.leaks(&frames);
        let active: Vec<bool> = frames.iter().zip(&self.chans).map(|(f, c)| !f.zero && f.db > c.vad.noise_floor_db() + COPY_SOURCE_OVER_FLOOR_DB).collect();
        for (c, ch) in self.chans.iter().enumerate() {
            self.bank.push(c, &ch.front.cspec);
        }
        self.bank.step(&active);
        let copies = if self.cfg.tuning.copy_explained <= 1.0 { self.bank.leaks(&active, self.cfg.tuning.copy_explained, self.cfg.tuning.copy_loss_db, &(0..leaks.len()).map(|c| self.own.normal_db(c)).collect::<Vec<_>>()) } else { vec![None; leaks.len()] };
        for t in 0..leaks.len() {
            for s in 0..leaks.len() {
                if copies[t] == Some(s) {
                    if self.copy_open[t][s] == 0 {
                        self.copy_runs[t][s] += 1;
                    }
                    self.copy_hops[t][s] += 1;
                    self.copy_open[t][s] = 4;
                } else if self.copy_open[t][s] > 0 {
                    self.copy_open[t][s] -= 1;
                }
            }
            if copies[t].is_some() && !leaks[t] {
                leaks[t] = true;
            }
        }
        let speaking: Vec<bool> = self.chans.iter().map(|c| c.vad.is_speech()).collect();
        for ch in 0..self.chans.len() {
            let others_speaking = speaking.iter().enumerate().any(|(j, &s)| j != ch && s);
            let (tone, seg_closed) = {
                let c = &mut self.chans[ch];
                let f = frames[ch];
                let seg = c.vad.step(h, &f, leaks[ch]);
                let nf = c.vad.noise_floor_db();
                self.own.learn(ch, &f, nf, c.vad.is_speech(), leaks[ch], others_speaking);
                let tone = c.tones.step(h, &f);
                c.line.step(&f, &c.front.power, &c.front.hop, c.vad.is_speech(), nf);
                c.frames.push(f);
                c.nf.push(nf);
                if let Some((a, b)) = seg {
                    c.segs.push(Seg { ch, h0: a, h1: b });
                }
                (tone, seg.is_some())
            };
            closed |= seg_closed;
            if let Some(t) = tone {
                self.tone(ch, t, ev);
            }
        }
        self.hop += 1;
        self.dirty |= closed;
        if self.dirty || self.hop.is_multiple_of(ADVANCE_EVERY) {
            self.dirty = false;
            self.advance(false, ev);
        }
    }

    fn gate_frames(&self, frames: impl Iterator<Item = Frame>) -> Vec<Frame> {
        frames
            .enumerate()
            .map(|(ch, mut f)| {
                let gate = self.chans[ch].vad.noise_floor_db() + PITCH_GATE_DB;
                if f.zero || f.db < gate {
                    f.f0 = 0.0;
                    f.voicing = 0.0;
                }
                f
            })
            .collect()
    }

    fn pump_hop(&mut self, frames: Vec<Frame>, cspec: &[&[C32]], power_hop: &[(&[f32], &[f32])], ev: &mut Vec<Event>) {
        let h = self.hop;
        let mut closed = false;
        let mut leaks = self.own.leaks(&frames);
        let active: Vec<bool> = frames.iter().zip(&self.chans).map(|(f, c)| !f.zero && f.db > c.vad.noise_floor_db() + COPY_SOURCE_OVER_FLOOR_DB).collect();
        for (c, &cs) in cspec.iter().enumerate() {
            self.bank.push(c, cs);
        }
        self.bank.step(&active);
        let copies = if self.cfg.tuning.copy_explained <= 1.0 { self.bank.leaks(&active, self.cfg.tuning.copy_explained, self.cfg.tuning.copy_loss_db, &(0..leaks.len()).map(|c| self.own.normal_db(c)).collect::<Vec<_>>()) } else { vec![None; leaks.len()] };
        for t in 0..leaks.len() {
            for s in 0..leaks.len() {
                if copies[t] == Some(s) {
                    if self.copy_open[t][s] == 0 {
                        self.copy_runs[t][s] += 1;
                    }
                    self.copy_hops[t][s] += 1;
                    self.copy_open[t][s] = 4;
                } else if self.copy_open[t][s] > 0 {
                    self.copy_open[t][s] -= 1;
                }
            }
            if copies[t].is_some() && !leaks[t] {
                leaks[t] = true;
            }
        }
        let speaking: Vec<bool> = self.chans.iter().map(|c| c.vad.is_speech()).collect();
        for ch in 0..self.chans.len() {
            let others_speaking = speaking.iter().enumerate().any(|(j, &s)| j != ch && s);
            let (power, hop_samples) = power_hop[ch];
            let (tone, seg_closed) = {
                let c = &mut self.chans[ch];
                let f = frames[ch];
                let seg = c.vad.step(h, &f, leaks[ch]);
                let nf = c.vad.noise_floor_db();
                self.own.learn(ch, &f, nf, c.vad.is_speech(), leaks[ch], others_speaking);
                let tone = c.tones.step(h, &f);
                c.line.step(&f, power, hop_samples, c.vad.is_speech(), nf);
                c.frames.push(f);
                c.nf.push(nf);
                if let Some((a, b)) = seg {
                    c.segs.push(Seg { ch, h0: a, h1: b });
                }
                (tone, seg.is_some())
            };
            closed |= seg_closed;
            if let Some(t) = tone {
                self.tone(ch, t, ev);
            }
        }
        self.hop += 1;
        self.dirty |= closed;
        if self.dirty || self.hop.is_multiple_of(ADVANCE_EVERY) {
            self.dirty = false;
            self.advance(false, ev);
        }
    }

    fn all_segs(&self) -> Vec<Seg> {
        let mut segs: Vec<Seg> = self.chans.iter().flat_map(|c| c.segs.iter().copied()).collect();
        for (ch, c) in self.chans.iter().enumerate() {
            if let Some(s0) = c.vad.open_start() {
                if self.hop > s0 {
                    segs.push(Seg { ch, h0: s0, h1: self.hop });
                }
            }
        }
        segs
    }

    fn convo_now(&self) -> Convo {
        let frames: Vec<&[Frame]> = self.chans.iter().map(|c| c.frames.as_slice()).collect();
        convo::build(&self.all_segs(), &Ctx { frames: &frames, signals: &self.cfg.signals, now: self.hop, spurt_gap: self.cfg.tuning.spurt_gap_hops, overlap_gap: self.cfg.tuning.overlap_gap_hops, cache: &self.seg_cache, memo: &self.memo })
    }

    fn make_turn(&self, convo: &Convo, i: usize, base: &Baseline) -> TurnOut {
        let t = &convo.turns[i];
        let c = &self.chans[t.ch];
        let role = c.spec.role;
        let raw = prosody::raw(&c.frames, &c.nf, &t.segs, t.h1);
        let line = c.line.snapshot();
        let prev_end = t.after.map(|j| convo.turns[j].t1());
        let metrics = turnout::metrics(role, &self.cfg.compliance, &raw, t.gap_s, prev_end, t.t0(), &line, base);
        let confidence = turnout::overall(&metrics);
        let (lang, code_switch) = language_of(&self.cfg.signals, t.t0(), t.t1());
        let mut stt_trust = line.stt_ceiling();
        if raw.snr_db < 12.0 {
            stt_trust = stt_trust.min(Confidence::Low);
        }
        if code_switch {
            stt_trust = stt_trust.min(Confidence::Medium);
        }
        let latency = match (t.gap_s, prev_end) {
            (Some(g), Some(pe)) if role != Role::Caller && g > 0.0 => {
                let (parts, unexplained_s) = convo::attribute(&self.cfg.signals.trace, pe, t.t0()).unwrap_or((vec![], g));
                Some(Latency { gap_s: g, parts, unexplained_s })
            }
            _ => None,
        };
        let mut out = TurnOut {
            index: i,
            ch: t.ch,
            role,
            t0: t.t0(),
            t1: t.t1(),
            speech_s: raw.speech_s,
            gap_s: t.gap_s,
            after: t.after,
            metrics,
            overlaps: t.overlaps.len(),
            overlapped: convo.overlaps.iter().filter(|o| o.class != OverlapClass::Backchannel && o.holder.ch == t.ch && o.t0 >= t.t0() && o.t0 <= t.t1()).count(),
            backchannels: t.backchannels.len(),
            confidence,
            lang,
            code_switch,
            stt_trust,
            baseline_ready: base.ready(),
            latency,
            surprise: None,
            repeat_of: None,
        };
        if role == Role::Caller {
            let words = self.cfg.signals.words_in(t.ch, t.t0(), t.t1());
            let bids: Vec<f64> = convo
                .overlaps
                .iter()
                .filter(|o| o.class == OverlapClass::Interruption && o.overlapper.ch == t.ch && o.t0 <= t.t1() && t.t1() - o.t0 <= cues::FLOOR_WINDOW_S)
                .map(|o| o.t0)
                .collect();
            let text = cues::Text {
                raw: words.iter().map(|w| w.text.clone()).collect(),
                norm: words.iter().map(|w| w.norm()).collect(),
                floor_bids: (bids.len(), bids.last().zip(bids.first()).map_or(0.0, |(l, f)| l - f)),
                host_kind: self.cfg.signals.reply_in(t.ch, t.t0(), t.t1()).map(String::from),
            };
            out.surprise = cues::surprise(&out, base, &text);

            let same_speaker_prior: Vec<(usize, &[Frame])> = convo.turns[..i].iter().enumerate().filter(|(_, pt)| pt.ch == t.ch).map(|(j, pt)| (j, &c.frames[pt.h0 as usize..pt.h1 as usize])).collect();
            out.repeat_of = repeat::repeat_of(&c.frames[t.h0 as usize..t.h1 as usize], &same_speaker_prior, 3).filter(|r| r.similarity >= repeat::MIN_SIMILARITY);
        }
        out
    }

    fn advance(&mut self, final_: bool, ev: &mut Vec<Event>) {
        let convo = self.convo_now();
        let horizon = if final_ { u64::MAX } else { self.hop.saturating_sub(HOLD_HOPS) };

        while self.overlaps.len() < convo.overlaps.len() {
            let o = &convo.overlaps[self.overlaps.len()];
            if o.holder.h1.max(o.overlapper.h1) > horizon {
                break;
            }
            let at = (o.t0 / HOP_S).round() as u64;
            let turn = convo
                .turns
                .iter()
                .rposition(|t| t.ch == o.holder.ch && t.h0 <= at && at <= t.h1)
                .or_else(|| convo.turns.iter().rposition(|t| t.ch == o.holder.ch && t.h0 <= at))
                .unwrap_or(0);
            let recent = if o.class == OverlapClass::Interruption {
                self.recent_int.retain(|&t| o.t0 - t <= INTERRUPTION_WINDOW_S);
                self.recent_int.push(o.t0);
                (self.recent_int.len() >= 2).then(|| (self.recent_int.len(), o.t0 - self.recent_int[0]))
            } else {
                None
            };
            let by_turn = (o.class != OverlapClass::Backchannel).then(|| convo.turns.iter().rposition(|t| t.ch == o.overlapper.ch && t.h0 <= at && at <= t.h1)).flatten();
            let out = OverlapOut {
                turn,
                by_turn,
                holder_ch: o.holder.ch,
                overlapper_ch: o.overlapper.ch,
                holder_role: self.chans[o.holder.ch].spec.role,
                overlapper_role: self.chans[o.overlapper.ch].spec.role,
                class: o.class,
                confidence: o.confidence,
                t0: o.t0,
                t1: o.t1,
                spurt_s: o.overlapper.dur(),
                evidence: (*o.evidence).clone(),
                words: (*o.words).clone(),
                recent,
            };
            self.overlaps.push(out.clone());
            ev.push(Event::Overlap(out));
        }

        while self.turns.len() < convo.turns.len() {
            let i = self.turns.len();
            if convo.turns[i].h1 > horizon {
                break;
            }
            let ch = convo.turns[i].ch;
            let out = self.make_turn(&convo, i, &self.base[ch]);
            self.base[ch].record(&out.metrics);
            self.turns.push(out.clone());
            ev.push(Event::Turn(out));
        }

        while self.dead_air.len() < convo.dead_air.len() {
            let d = convo.dead_air[self.dead_air.len()];
            if (d.1 / HOP_S) as u64 > horizon {
                break;
            }
            let out = DeadAir { t0: d.0, t1: d.1 };
            self.dead_air.push(out);
            ev.push(Event::DeadAir(out));
        }
    }

    pub fn peek_turn(&self, ch: usize) -> Option<TurnOut> {
        let convo = self.convo_now();
        let i = convo.turns.iter().rposition(|t| t.ch == ch)?;
        Some(self.make_turn(&convo, i, &self.base[ch]))
    }

    fn couplings(&self) -> Vec<CouplingOut> {
        self.bank
            .couplings(2.0)
            .into_iter()
            .filter(|c| c.explained >= 0.3 && c.return_loss_db >= 3.0)
            .map(|c| CouplingOut {
                target_ch: c.target,
                source_ch: c.source,
                target_role: self.chans[c.target].spec.role,
                source_role: self.chans[c.source].spec.role,
                delay_s: c.delay_s,
                explained: c.explained,
                return_loss_db: c.return_loss_db,
                discarded_s: self.copy_hops[c.target][c.source] as f64 * HOP_S,
                discarded_runs: self.copy_runs[c.target][c.source] as usize,
            })
            .collect()
    }

    pub fn analysis(&self) -> CallAnalysis {
        let total_speech: f64 = self.chans.iter().map(|c| c.segs.iter().map(|s| s.dur()).sum::<f64>()).sum();
        let channels = self
            .chans
            .iter()
            .enumerate()
            .map(|(ch, c)| {
                let speech_s: f64 = c.segs.iter().map(|s| s.dur()).sum();
                ChannelSummary {
                    ch,
                    role: c.spec.role,
                    rate: c.spec.rate,
                    speech_s,
                    talk_share: if total_speech > 0.0 { speech_s / total_speech } else { 0.0 },
                    longest_turn_s: self.turns.iter().filter(|t| t.ch == ch).map(|t| t.t1 - t.t0).fold(0.0, f64::max),
                    line: c.line.snapshot(),
                }
            })
            .collect();
        let tones: Vec<(usize, ToneSeg)> = self.tones.iter().map(|t| (t.ch, t.seg)).collect();
        let mut a = CallAnalysis {
            schema: SPEECH_SCHEMA,
            duration_s: self.time_s(),
            channels,
            segments: self.chans.iter().flat_map(|c| c.segs.iter().map(|s| SegOut { ch: s.ch, t0: s.t0(), t1: s.t1() })).collect(),
            turns: self.turns.clone(),
            overlaps: self.overlaps.clone(),
            dead_air: self.dead_air.clone(),
            tones: self.tones.clone(),
            answer: answer::from_tones(&tones, self.cfg.compliance.reveal_dtmf),
            couplings: self.couplings(),
            outcomes: vec![],
            warnings: vec![],
            unsupported: None,
            reversed: false,
            compliance: self.cfg.compliance.clone(),
        };
        a.outcomes = crate::outcome::evidence(&a, &self.cfg.signals);
        a.warnings = self.warnings(&a);
        a.unsupported = if a.channels.iter().all(|c| c.role == Role::Caller) || a.channels.len() < 2 {
            Some("one channel: the caller and the agent need a channel each")
        } else {
            a.warnings.iter().any(|w| w.contains("carry the same audio")).then_some("both channels carry the same audio")
        };
        a.reversed = a.unsupported.is_none() && looks_reversed(&a.turns);
        if a.reversed {
            a.warnings.push("the channels look reversed: the side labelled caller spoke first at length and the conversation then went back and forth. If channel 0 is the agent, use roles agent,caller".to_string());
        }
        a
    }

    pub(crate) fn live_turns(&self) -> Vec<crate::moments::Turn> {
        self.convo_now().turns.iter().map(|t| crate::moments::Turn { ch: t.ch, role: self.chans[t.ch].spec.role, t0: t.t0(), t1: t.t1(), gap_s: t.gap_s, after: t.after }).collect()
    }

    fn warnings(&self, a: &CallAnalysis) -> Vec<String> {
        let mut w = Vec::new();
        for c in self.bank.couplings(2.0) {
            if c.target < c.source && c.explained >= 0.95 && c.return_loss_db.abs() <= 1.5 && self.bank.couplings(2.0).iter().any(|r| r.target == c.source && r.source == c.target && r.explained >= 0.95) {
                w.push(format!("channels {} and {} carry the same audio (a mono recording saved as stereo?): who spoke when, overlaps and latency cannot be measured", c.target, c.source));
            }
        }
        for c in &a.couplings {
            let (t, s) = (c.target_role.name(), c.source_role.name());
            if c.is_echo() {
                w.push(format!("echo of the {s} on the {t} channel, {:.0} ms late and {:.0} dB down ({:.0}% of that channel while the {s} spoke); {:.1} s of it was set aside rather than counted as the {t}'s speech", c.delay_s * 1000.0, c.return_loss_db, c.explained * 100.0, c.discarded_s));
            } else {
                w.push(format!("the {t} channel also hears the {s}, {:.0} dB down ({:.0}% of it); {:.1} s was set aside rather than counted as the {t}'s speech", c.return_loss_db, c.explained * 100.0, c.discarded_s));
            }
        }
        w
    }
}

fn looks_reversed(turns: &[TurnOut]) -> bool {
    turns.len() >= 3
        && turns[0].role == Role::Caller
        && turns[0].speech_s >= crate::summary::GREETING_MACHINE_S
        && turns[..3].windows(2).all(|w| w[0].ch != w[1].ch)
}

fn language_of(sig: &ExternalSignals, t0: f64, t1: f64) -> (Option<String>, bool) {
    let mut overlaps: Vec<(&str, f64)> = Vec::new();
    for l in &sig.language {
        let d = l.t1.min(t1) - l.t0.max(t0);
        if d > 0.0 {
            match overlaps.iter_mut().find(|o| o.0 == l.lang) {
                Some(o) => o.1 += d,
                None => overlaps.push((&l.lang, d)),
            }
        }
    }
    let best = overlaps.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|o| o.0.to_string());
    (best, overlaps.len() > 1)
}

pub fn analyze_planes(planes: &[Vec<f32>], cfg: Config) -> CallAnalysis {
    analyze_planes_with(planes, cfg, vec![]).0
}

pub fn analyze_planes_with(planes: &[Vec<f32>], cfg: Config, priors: Vec<Option<Baseline>>) -> (CallAnalysis, Vec<Baseline>) {
    assert_eq!(planes.len(), cfg.channels.len(), "one plane per channel");
    let mut s = Stream::new(cfg);
    for (ch, p) in priors.into_iter().enumerate() {
        if let Some(b) = p {
            s.set_baseline(ch, b);
        }
    }
    let longest = planes.iter().map(Vec::len).max().unwrap_or(0);
    let mut at = 0;
    while at < longest {
        let chunks: Vec<&[f32]> = planes.iter().map(|p| if at < p.len() { &p[at..(at + 32768).min(p.len())] } else { &[][..] }).collect();
        s.push_batch(&chunks);
        at += 32768;
    }
    s.finish();
    let baselines = (0..planes.len()).map(|c| s.baseline(c).clone()).collect();
    (s.analysis(), baselines)
}

pub fn confidence_of(t: &TurnOut) -> Confidence {
    t.confidence
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::*;

    fn say(ch: usize, t0: f32, dur: f32) -> Say {
        Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) }
    }

    fn scenario() -> Call {
        let says = [
            say(1, 1.0, 2.5),
            say(0, 4.2, 2.0),
            say(1, 7.0, 6.0),
            Say { ch: 0, t0: 9.0, voice: Voice::low(), utt: Utt::backchannel(0.4) },
            say(0, 11.5, 3.0),
            say(1, 15.4, 2.0),
            say(0, 22.0, 1.5),
        ];
        build_call(16000, 26.0, 2, &says, Some(-62.0), 33)
    }

    #[test]
    fn a_whole_call_end_to_end() {
        let c = scenario();
        let a = analyze_planes(&c.planes, Config::call(16000));
        let roles: Vec<_> = a.turns.iter().map(|t| (t.role.name(), (t.t0 * 10.0).round() / 10.0)).collect();
        assert_eq!(a.turns.len(), 6, "{roles:?}");
        assert_eq!(a.turns.iter().map(|t| t.ch).collect::<Vec<_>>(), [1, 0, 1, 0, 1, 0]);
        let p = a.turns[1].metric("pause").unwrap().reading.value.unwrap();
        assert!((p - 0.7).abs() < 0.12, "pause {p}");
        let bcs: Vec<_> = a.overlaps.iter().filter(|o| o.class == OverlapClass::Backchannel).collect();
        let ints: Vec<_> = a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption).collect();
        assert_eq!(bcs.len(), 1, "{:?}", a.overlaps.iter().map(|o| (o.class, o.t0)).collect::<Vec<_>>());
        assert!((bcs[0].t0 - 9.0).abs() < 0.15);
        assert_eq!(ints.len(), 1);
        assert!((ints[0].t0 - 11.5).abs() < 0.15);
        assert_eq!(a.dead_air.len(), 1, "{:?}", a.dead_air);
        assert!(a.dead_air[0].t0 > 17.0 && a.dead_air[0].t1 > 21.5);
        assert!(a.channels[0].talk_share > 0.2 && (a.channels.iter().map(|c| c.talk_share).sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(a.channels.iter().all(|c| c.line.verdict == crate::line::Verdict::Good), "{:?}", a.channels.iter().map(|c| &c.line.reasons).collect::<Vec<_>>());
        assert!(a.turns[1].metric("pace").is_some_and(|m| !m.reading.is_na()), "{:?}", a.turns[1].metrics);
    }

    #[test]
    fn chunking_never_changes_the_result() {
        let c = scenario();
        let whole = analyze_planes(&c.planes, Config::call(16000));
        let sig = |a: &CallAnalysis| {
            let mut s = String::new();
            for t in &a.turns {
                s += &format!("T{} {} {:.4} {:.4} {:?}", t.index, t.ch, t.t0, t.t1, t.gap_s);
                for m in &t.metrics {
                    s += &format!(" {}={:?}/{:?}", m.reading.id, m.reading.value.map(f64::to_bits), m.vs_base.map(f64::to_bits));
                }
                s += &format!(" o{} b{} {:?}\n", t.overlaps, t.backchannels, t.confidence);
            }
            for o in &a.overlaps {
                s += &format!("O {:?} {:.4} {:?} {:?}\n", o.class, o.t0, o.confidence, o.evidence);
            }
            for d in &a.dead_air {
                s += &format!("D {:.4} {:.4}\n", d.t0, d.t1);
            }
            s
        };
        let want = sig(&whole);
        for chunk in [1usize, 97, 160, 333, 1600, 16000, 1_000_000] {
            let mut st = Stream::new(Config::call(16000));
            let n = c.planes[0].len();
            let mut at = 0;
            while at < n {
                let end = (at + chunk).min(n);
                if (at / chunk) % 2 == 0 {
                    st.push(0, &c.planes[0][at..end]);
                    st.push(1, &c.planes[1][at..end]);
                } else {
                    st.push(1, &c.planes[1][at..end]);
                    st.push(0, &c.planes[0][at..end]);
                }
                at = end;
            }
            st.finish();
            assert_eq!(sig(&st.analysis()), want, "chunk size {chunk}");
        }
    }

    #[test]
    fn events_are_emitted_once_in_order_and_before_the_end_of_the_call() {
        let c = scenario();
        let mut st = Stream::new(Config::call(16000));
        let mut first_turn_at = None;
        let mut events = Vec::new();
        for (k, at) in (0..c.planes[0].len()).step_by(1600).enumerate() {
            let end = (at + 1600).min(c.planes[0].len());
            let mut e = st.push(0, &c.planes[0][at..end]);
            e.extend(st.push(1, &c.planes[1][at..end]));
            if first_turn_at.is_none() && e.iter().any(|x| matches!(x, Event::Turn(_))) {
                first_turn_at = Some(k as f64 * 0.1);
            }
            events.extend(e);
        }
        events.extend(st.finish());
        let turns: Vec<usize> = events.iter().filter_map(|e| if let Event::Turn(t) = e { Some(t.index) } else { None }).collect();
        assert_eq!(turns, [0, 1, 2, 3, 4, 5], "each turn exactly once, in order");
        assert!(first_turn_at.unwrap() < 6.0, "first turn emitted at {first_turn_at:?} s");
    }

    #[test]
    fn a_quieter_background_voice_is_not_the_caller() {
        let mut says = vec![];
        for k in 0..6 {
            says.push(Say { ch: 0, t0: 1.0 + k as f32 * 4.0, voice: Voice::low(), utt: Utt::speech(2.5) });
        }
        says.push(Say { ch: 1, t0: 30.0, voice: Voice::high(), utt: Utt::speech(8.0) });
        says.push(Say { ch: 0, t0: 32.0, voice: Voice::high(), utt: Utt { level_db: -30.0, ..Utt::speech(4.0) } });
        let c = build_call(16000, 42.0, 2, &says, Some(-70.0), 5);
        let a = analyze_planes(&c.planes, Config::call(16000));
        let background: Vec<_> = a.segments.iter().filter(|s| s.ch == 0 && s.t0 > 31.5 && s.t0 < 37.0).collect();
        assert!(background.is_empty(), "the quiet voice became speech: {background:?}");
        assert!(a.overlaps.is_empty(), "{:?}", a.overlaps.iter().map(|o| (o.class, o.t0)).collect::<Vec<_>>());
        assert_eq!(a.segments.iter().filter(|s| s.ch == 0).count(), 6);
    }

    #[test]
    fn peek_gives_the_latest_turn_before_it_is_final() {
        let c = scenario();
        let mut st = Stream::new(Config::call(16000));
        let upto = (6.4 * 16000.0) as usize;
        st.push(0, &c.planes[0][..upto]);
        st.push(1, &c.planes[1][..upto]);
        let t = st.peek_turn(0).expect("a caller turn is visible");
        assert_eq!(t.role, Role::Caller);
        assert!((t.gap_s.unwrap() - 0.7).abs() < 0.12, "{:?}", t.gap_s);
        assert!(t.metric("pace").is_some());
        assert!(st.analysis().turns.is_empty() || st.analysis().turns.len() < 2, "not yet settled");
    }

    fn test_pack() -> tonefold_pack::Pack {
        tonefold_pack::Pack::from_sources(
            "test",
            "reply_pause:\n  agreement: 0.3\n  commitment: 0.3\n  refusal: 0.45\n  other: 0.4\ntalk_share_range: [0.3, 0.7]\n",
            r#"{}"#,
            "weak_agreement:\n  when: \"reply_type in [agreement, commitment] and hedged < 1.0 and (pause_z >= 2.0 or level_vs_base <= -1.5 or pace_vs_base <= -1.5)\"\n  confidence_floor: 0.6\ndelayed_reply:\n  when: \"reply_type in [other, unknown, question] and hedged < 1.0 and pause_s >= 1.5 and pause_z >= 3.0\"\n  confidence_floor: 0.6\n",
            "latency_p95_s:\n  max: 1.5\n",
            "corpus_hash: \"test\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"test\"\n",
        )
        .unwrap()
    }

    fn situation_names(t: &TurnOut, pack: &tonefold_pack::Pack) -> Vec<String> {
        t.surprise.as_ref().map(|s| crate::interpret::situations(s, pack).into_iter().map(|s| s.name).collect()).unwrap_or_default()
    }

    #[test]
    fn a_caller_turn_resembling_their_own_earlier_turn_is_flagged() {
        let says = [
            say(1, 0.5, 1.5),
            say(0, 3.0, 2.5),
            say(1, 6.5, 1.5),
            say(0, 9.0, 2.5),
            say(1, 12.5, 1.5),
            say(0, 15.0, 2.0),
        ];
        let c = build_call(16000, 18.0, 2, &says, Some(-62.0), 11);
        let a = analyze_planes(&c.planes, Config::call(16000));
        let caller: Vec<&TurnOut> = a.turns.iter().filter(|t| t.role == Role::Caller).collect();
        assert_eq!(caller.len(), 3, "{caller:?}");
        let repeat = caller[1].repeat_of.as_ref().expect("the second caller turn should compare against the first");
        assert_eq!(repeat.turn, caller[0].index);
        assert_eq!(repeat.method, "mfcc-dtw");
        assert!((0.0..=1.0).contains(&repeat.similarity), "{repeat:?}");
    }

    #[test]
    fn the_hosts_reply_kind_replaces_word_matching() {
        let says = vec![say(1, 0.5, 2.0), say(0, 2.7, 2.5), say(1, 5.8, 2.5), say(0, 11.0, 1.0)];
        let c = build_call(16000, 13.0, 2, &says, Some(-62.0), 9);
        let pack = test_pack();
        let feed = |kind: Option<&str>| {
            let mut st = Stream::new(Config::call(16000));
            let upto = (12.3 * 16000.0) as usize;
            st.push(0, &c.planes[0][..upto]);
            st.push(1, &c.planes[1][..upto]);
            if let Some(k) = kind {
                st.add_turn_reply(0, k);
            }
            situation_names(&st.peek_turn(0).unwrap(), &pack)
        };
        assert!(feed(Some("agreement")).contains(&"weak_agreement".to_string()), "agreement said late");
        assert!(!feed(Some("hedge")).contains(&"weak_agreement".to_string()), "a hedge is never a weak agreement");
        assert!(!feed(Some("refusal")).contains(&"weak_agreement".to_string()), "a late refusal is expected");
    }

    #[test]
    fn a_late_yes_early_in_a_call_gets_a_situation_from_norms_alone() {
        let says = vec![say(1, 0.5, 2.0), say(0, 2.7, 2.5), say(1, 5.8, 2.5), say(0, 11.0, 1.0)];
        let c = build_call(16000, 13.0, 2, &says, Some(-62.0), 9);
        let mut st = Stream::new(Config::call(16000));
        let upto = (12.3 * 16000.0) as usize;
        st.push(0, &c.planes[0][..upto]);
        st.push(1, &c.planes[1][..upto]);
        st.add_turn_text(0, "Yes, that works.");
        let t = st.peek_turn(0).unwrap();
        assert!(t.gap_s.unwrap() > 2.0, "{:?}", t.gap_s);
        assert!(!situation_names(&t, &test_pack()).is_empty(), "no situation: pause {:?}, metrics {:?}", t.gap_s, t.metrics.iter().map(|m| m.reading.id).collect::<Vec<_>>());
    }

    #[test]
    fn a_late_yes_fires_once_its_words_arrive_and_a_prompt_yes_does_not() {
        let mut says = vec![];
        let mut t = 0.5f32;
        for (k, wait) in [0.5f32, 0.5, 0.5, 2.2].iter().enumerate() {
            says.push(say(1, t, 2.0));
            t += 2.0 + wait;
            says.push(say(0, t, 1.2));
            t += 1.2 + if k < 3 { 0.6 } else { 0.0 };
        }
        let c = build_call(16000, t + 2.0, 2, &says, Some(-62.0), 9);
        let pack = test_pack();
        let mut st = Stream::new(Config::call(16000));
        let upto = ((t + 0.3) * 16000.0) as usize;
        st.push(0, &c.planes[0][..upto]);
        st.push(1, &c.planes[1][..upto]);
        let before = situation_names(&st.peek_turn(0).unwrap(), &pack);
        assert!(before.contains(&"delayed_reply".to_string()), "audio alone: a 2.2 s silence from someone who answers in 0.5 s");
        st.add_turn_text(0, "Yes, that's fine.");
        let after = situation_names(&st.peek_turn(0).unwrap(), &pack);
        assert!(after.contains(&"weak_agreement".to_string()), "a plain yes after 2.2 s, from someone who answers in 0.5 s");
        let mut quick = Stream::new(Config::call(16000));
        let early = ((3.0 * (2.0 + 0.5 + 1.2 + 0.6) + 0.5 - 0.3) * 16000.0) as usize;
        quick.push(0, &c.planes[0][..early]);
        quick.push(1, &c.planes[1][..early]);
        quick.add_turn_text(0, "Yes, that's fine.");
        assert!(situation_names(&quick.peek_turn(0).unwrap(), &pack).is_empty());
    }
}

#[cfg(test)]
mod lang_tests {
    use super::*;
    use tonefold_core::signals::LangSpan;
    #[test]
    fn language_tags_and_code_switching() {
        let s = ExternalSignals { language: vec![LangSpan { t0: 0.0, t1: 3.0, lang: "hi".into() }, LangSpan { t0: 3.0, t1: 10.0, lang: "en".into() }], ..Default::default() };
        assert_eq!(language_of(&s, 4.0, 6.0), (Some("en".into()), false));
        assert_eq!(language_of(&s, 2.0, 6.0), (Some("en".into()), true), "en covers 3 of 4 s, hi 1 s: mixed");
        assert_eq!(language_of(&s, 20.0, 22.0), (None, false));
    }
}
