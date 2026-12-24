
use crate::frames::{Frame, HOP_S};
use crate::lexicon::all_backchannel;
use tonefold_core::{
    reading::Confidence,
    signals::{ExternalSignals, Stage, TraceSpan},
};

pub const MIN_OVERLAP_HOPS: u64 = 6;
pub const SIMULTANEOUS_HOPS: u64 = 15;
pub const INTRA_GAP_HOPS: u64 = 100;
pub const SPURT_GAP_HOPS: u64 = 100;
pub const OVERLAP_GAP_HOPS: u64 = 80;
pub const DEAD_AIR_HOPS: u64 = 200;
pub const LONG_SPURT_S: f64 = 1.0;
pub const BC_MAX_WORDS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Seg {
    pub ch: usize,
    pub h0: u64,
    pub h1: u64,
}
impl Seg {
    pub fn t0(&self) -> f64 {
        self.h0 as f64 * HOP_S
    }
    pub fn t1(&self) -> f64 {
        self.h1 as f64 * HOP_S
    }
    pub fn dur(&self) -> f64 {
        (self.h1 - self.h0) as f64 * HOP_S
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapClass {
    Backchannel,
    Interruption,
    SimultaneousStart,
}
impl OverlapClass {
    pub fn name(self) -> &'static str {
        match self {
            OverlapClass::Backchannel => "backchannel",
            OverlapClass::Interruption => "interruption",
            OverlapClass::SimultaneousStart => "simultaneous_start",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Overlap {
    pub holder: Seg,
    pub overlapper: Seg,
    pub t0: f64,
    pub t1: f64,
    pub class: OverlapClass,
    pub confidence: Confidence,
    pub evidence: std::sync::Arc<Vec<String>>,
    pub words: std::sync::Arc<Vec<String>>,
}

pub type Judged = std::sync::Arc<(OverlapClass, Confidence, std::sync::Arc<Vec<String>>, std::sync::Arc<Vec<String>>)>;
pub type SegMeans = std::cell::RefCell<std::collections::HashMap<(usize, u64, u64), Option<f64>>>;
pub type Memo = std::cell::RefCell<std::collections::HashMap<(Seg, Seg), Judged>>;

#[derive(Clone, Debug)]
pub struct TurnSkel {
    pub ch: usize,
    pub h0: u64,
    pub h1: u64,
    pub segs: Vec<(u64, u64)>,
    pub gap_s: Option<f64>,
    pub after: Option<usize>,
    pub overlaps: Vec<usize>,
    pub backchannels: Vec<usize>,
}
impl TurnSkel {
    pub fn t0(&self) -> f64 {
        self.h0 as f64 * HOP_S
    }
    pub fn t1(&self) -> f64 {
        self.h1 as f64 * HOP_S
    }
    pub fn speech_hops(&self) -> u64 {
        self.segs.iter().map(|s| s.1 - s.0).sum()
    }
}

#[derive(Clone, Debug)]
pub struct Convo {
    pub overlaps: Vec<Overlap>,
    pub turns: Vec<TurnSkel>,
    pub dead_air: Vec<(f64, f64)>,
}

pub struct Ctx<'a> {
    pub frames: &'a [&'a [Frame]],
    pub signals: &'a ExternalSignals,
    pub now: u64,
    pub spurt_gap: u64,
    pub overlap_gap: u64,
    pub cache: &'a SegMeans,
    pub memo: &'a Memo,
}

fn mean_db(frames: &[Frame], a: u64, b: u64) -> Option<f64> {
    let (a, b) = (a as usize, (b as usize).min(frames.len()));
    if a >= b {
        return None;
    }
    Some(10.0 * libm::log10(frames[a..b].iter().map(|f| libm::pow(10.0, f.db as f64 / 10.0)).sum::<f64>() / (b - a) as f64))
}

fn seg_mean_db(ctx: &Ctx, s: &Seg) -> Option<f64> {
    if s.h1 >= ctx.now {
        return mean_db(ctx.frames[s.ch], s.h0, s.h1);
    }
    *ctx.cache.borrow_mut().entry((s.ch, s.h0, s.h1)).or_insert_with(|| mean_db(ctx.frames[s.ch], s.h0, s.h1))
}

struct Usual {
    pending: Vec<std::collections::VecDeque<(u64, f64)>>,
    sorted: Vec<Vec<f64>>,
}

impl Usual {
    fn new(ctx: &Ctx, segs: &[Seg], channels: usize) -> Self {
        let mut per: Vec<Vec<(u64, f64)>> = vec![vec![]; channels];
        for s in segs.iter().filter(|s| s.h1 - s.h0 >= 20) {
            if let Some(m) = seg_mean_db(ctx, s) {
                per[s.ch].push((s.h1, m));
            }
        }
        per.iter_mut().for_each(|v| v.sort_by_key(|x| x.0));
        Self { pending: per.into_iter().map(Into::into).collect(), sorted: vec![vec![]; channels] }
    }
    fn at(&mut self, ch: usize, hop: u64) -> Option<f64> {
        while let Some(&(end, m)) = self.pending[ch].front() {
            if end > hop {
                break;
            }
            let pos = self.sorted[ch].partition_point(|x| *x < m);
            self.sorted[ch].insert(pos, m);
            self.pending[ch].pop_front();
        }
        let v = &self.sorted[ch];
        (v.len() >= 2).then(|| v[v.len() / 2])
    }
}

fn classify(ctx: &Ctx, usual: Option<f64>, h: Seg, o: Seg, ov0: u64, ov1: u64) -> (OverlapClass, Confidence, Vec<String>, Vec<String>) {
    let mut ev = Vec::new();
    if o.h0.abs_diff(h.h0) <= SIMULTANEOUS_HOPS {
        ev.push("both started within 150 ms".to_string());
        return (OverlapClass::SimultaneousStart, Confidence::Medium, ev, vec![]);
    }
    let (mut bc, mut int) = (0.0f64, 0.0f64);
    let dur = o.dur();
    if dur >= LONG_SPURT_S {
        int += 3.0;
        ev.push(format!("{dur:.1} s long"));
    } else if dur >= 0.7 {
        bc += 1.0;
        ev.push(format!("{dur:.1} s"));
    } else {
        bc += 2.0;
        ev.push(format!("{dur:.1} s, short"));
    }
    if o.h1 > h.h1 + 60 {
        int += 2.0;
        ev.push("continued 0.6 s past the holder".to_string());
    } else if o.h1 <= h.h1 + 5 {
        bc += 1.0;
        ev.push("ended inside the holder's speech".to_string());
    }
    if let (Some(m), Some(u)) = (mean_db(ctx.frames[o.ch], ov0, ov1), usual) {
        let rel = m - u;
        if rel <= -3.0 {
            bc += 1.0;
            ev.push(format!("{:.0} dB quieter than their usual", -rel));
        } else if rel >= 3.0 {
            int += 1.0;
            ev.push(format!("{rel:.0} dB louder than their usual"));
        }
    }
    let words: Vec<String> = ctx.signals.words_in(o.ch, o.t0(), o.t1()).iter().map(|w| w.norm()).filter(|w| !w.is_empty()).collect();
    if !words.is_empty() {
        if all_backchannel(&words, BC_MAX_WORDS) {
            bc += 3.0;
            ev.push(format!("said \"{}\"", words.join(" ")));
        } else {
            int += 5.0;
            ev.push(format!("said \"{}\"", words.join(" ")));
        }
    }
    if let Some(p) = ExternalSignals::max_prob(&ctx.signals.interrupt_prob, o.t0() - 0.2, o.t0() + 0.8) {
        let w = 6.0 * (2.0 * p as f64 - 1.0).abs();
        if p > 0.5 {
            int += w;
        } else {
            bc += w;
        }
        ev.push(format!("vendor interruption probability {p:.2}"));
    }
    let class = if int > bc {
        OverlapClass::Interruption
    } else if bc > int || dur < 0.7 {
        OverlapClass::Backchannel
    } else {
        OverlapClass::Interruption
    };
    let margin = (bc - int).abs();
    let conf = if margin >= 5.0 {
        Confidence::High
    } else if margin >= 3.0 {
        Confidence::Medium
    } else {
        Confidence::Low
    };
    (class, conf, ev, words)
}

fn spurts_of(sorted: &[Seg], gap: u64) -> Vec<Seg> {
    let mut out: Vec<Seg> = Vec::new();
    for &s in sorted {
        match out.iter_mut().rev().find(|t| t.ch == s.ch) {
            Some(t) if s.h0 <= t.h1 + gap => t.h1 = t.h1.max(s.h1),
            _ => out.push(s),
        }
    }
    out.sort_by_key(|s| (s.h0, s.ch));
    out
}

pub fn build(segs_in: &[Seg], ctx: &Ctx) -> Convo {
    let mut segs: Vec<Seg> = segs_in.to_vec();
    segs.sort_by_key(|s| (s.h0, s.ch));

    let spurts = spurts_of(&segs, ctx.overlap_gap.min(ctx.spurt_gap));
    let coarse = spurts_of(&segs, ctx.spurt_gap);
    let channels = segs.iter().map(|s| s.ch).max().map_or(0, |m| m + 1);
    let mut by_ch: Vec<Vec<Seg>> = vec![vec![]; channels];
    for c in &coarse {
        by_ch[c.ch].push(*c);
    }
    let coarse_end = |u: Seg| -> u64 {
        let v = &by_ch[u.ch];
        let i = v.partition_point(|c| c.h0 <= u.h0);
        i.checked_sub(1).map_or(u.h1, |i| v[i].h1.max(u.h1))
    };
    let mut usual = Usual::new(ctx, &segs, channels);
    let mut overlaps = Vec::new();
    let mut active: Vec<Seg> = Vec::new();
    for &o in &spurts {
        active.retain(|h| h.h1 > o.h0);
        let u = usual.at(o.ch, o.h0);
        for &h in &active {
            if h.ch == o.ch {
                continue;
            }
            let (ov0, ov1) = (o.h0.max(h.h0), o.h1.min(h.h1));
            if ov1 <= ov0 || ov1 - ov0 < MIN_OVERLAP_HOPS {
                continue;
            }
            let (hu, ou) = (Seg { h1: coarse_end(h), ..h }, Seg { h1: coarse_end(o), ..o });
            let settled = hu.h1 + ctx.spurt_gap + 1 < ctx.now && ou.h1 + ctx.spurt_gap + 1 < ctx.now;
            let judged = match settled.then(|| ctx.memo.borrow().get(&(hu, ou)).cloned()).flatten() {
                Some(j) => j,
                None => {
                    let (class, confidence, evidence, words) = classify(ctx, u, hu, ou, ov0, ov1);
                    let j: Judged = std::sync::Arc::new((class, confidence, std::sync::Arc::new(evidence), std::sync::Arc::new(words)));
                    if settled {
                        ctx.memo.borrow_mut().insert((hu, ou), j.clone());
                    }
                    j
                }
            };
            overlaps.push(Overlap { holder: hu, overlapper: ou, t0: ov0 as f64 * HOP_S, t1: ov1 as f64 * HOP_S, class: judged.0, confidence: judged.1, evidence: judged.2.clone(), words: judged.3.clone() });
        }
        active.push(o);
    }
    overlaps.sort_by(|a, b| a.t0.total_cmp(&b.t0).then(a.overlapper.ch.cmp(&b.overlapper.ch)));

    let is_bc = |s: &Seg| overlaps.iter().any(|o| o.class == OverlapClass::Backchannel && o.overlapper.ch == s.ch && o.overlapper.h0 <= s.h0 && s.h1 <= o.overlapper.h1);
    let mut turns: Vec<TurnSkel> = Vec::new();
    for s in segs.iter().filter(|s| !is_bc(s)) {
        match turns.last_mut() {
            Some(t) if t.ch == s.ch && s.h0 <= t.h1 + INTRA_GAP_HOPS => {
                t.h1 = t.h1.max(s.h1);
                t.segs.push((s.h0, s.h1));
            }
            _ => turns.push(TurnSkel { ch: s.ch, h0: s.h0, h1: s.h1, segs: vec![(s.h0, s.h1)], gap_s: None, after: None, overlaps: vec![], backchannels: vec![] }),
        }
    }
    let mut last: Vec<Option<(usize, u64)>> = vec![None; channels.max(turns.iter().map(|t| t.ch + 1).max().unwrap_or(0))];
    for i in 0..turns.len() {
        let (ch, h0) = (turns[i].ch, turns[i].h0);
        let mut best: Option<(usize, u64)> = None;
        for (c, l) in last.iter().enumerate() {
            if let (true, Some((j, end))) = (c != ch, l) {
                if best.is_none_or(|b| *end >= b.1) {
                    best = Some((*j, *end));
                }
            }
        }
        if let Some((j, end)) = best {
            turns[i].after = Some(j);
            turns[i].gap_s = last[ch].is_none_or(|own| own.1 <= end).then(|| (h0 as f64 - end as f64) * HOP_S);
        }
        if last[ch].is_none_or(|l| turns[i].h1 >= l.1) {
            last[ch] = Some((i, turns[i].h1));
        }
    }
    let holds = |turns: &[TurnSkel], ch: usize, hop: u64| -> Option<usize> {
        let upto = turns.partition_point(|t| t.h0 <= hop);
        (0..upto).rev().take(64).find(|&i| turns[i].ch == ch).filter(|&i| hop <= turns[i].h1)
    };
    for (k, o) in overlaps.iter().enumerate() {
        let hop = (o.t0 / HOP_S).round() as u64;
        if o.class == OverlapClass::Backchannel {
            if let Some(i) = holds(&turns, o.holder.ch, hop) {
                turns[i].backchannels.push(k);
            }
        } else if let Some(i) = holds(&turns, o.overlapper.ch, o.overlapper.h0) {
            turns[i].overlaps.push(k);
        }
    }

    let mut spans: Vec<(u64, u64)> = segs.iter().map(|s| (s.h0, s.h1)).collect();
    spans.sort();
    let mut dead = Vec::new();
    let mut end = spans.first().map_or(0, |s| s.1);
    for &(a, b) in spans.iter().skip(1) {
        if a > end && a - end >= DEAD_AIR_HOPS {
            dead.push((end as f64 * HOP_S, a as f64 * HOP_S));
        }
        end = end.max(b);
    }
    Convo { overlaps, turns, dead_air: dead }
}

pub fn attribute(trace: &[TraceSpan], gap0: f64, gap1: f64) -> Option<(Vec<(Stage, f64)>, f64)> {
    if trace.is_empty() || gap1 <= gap0 {
        return None;
    }
    let mut parts: Vec<(Stage, f64)> = Vec::new();
    for sp in trace {
        let d = (sp.t1.min(gap1) - sp.t0.max(gap0)).max(0.0);
        if d > 0.0 {
            match parts.iter_mut().find(|p| p.0 == sp.stage) {
                Some(p) => p.1 += d,
                None => parts.push((sp.stage, d)),
            }
        }
    }
    if parts.is_empty() {
        return None;
    }
    let order = |s: Stage| match s {
        Stage::Network => 0,
        Stage::Stt => 1,
        Stage::Llm => 2,
        Stage::Tts => 3,
        Stage::Other => 4,
    };
    parts.sort_by_key(|p| order(p.0));
    let explained: f64 = parts.iter().map(|p| p.1).sum();
    Some((parts, (gap1 - gap0 - explained).max(0.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Front;
    use crate::synth::*;
    use crate::vad::Vad;
    use tonefold_core::signals::{Prob, Word};

    pub(crate) fn pipeline(planes: &[Vec<f32>], rate: u32) -> (Vec<Vec<Frame>>, Vec<Seg>) {
        let mut all_frames = Vec::new();
        let mut segs = Vec::new();
        for (ch, p) in planes.iter().enumerate() {
            let mut fr = Front::new(rate);
            fr.push(p);
            fr.finish_input();
            let mut vad = Vad::new();
            let mut frames = Vec::new();
            let mut h = 0u64;
            while let Some(f) = fr.next(f32::NEG_INFINITY) {
                if let Some((a, b)) = vad.step(h, &f, false) {
                    segs.push(Seg { ch, h0: a, h1: b });
                }
                frames.push(f);
                h += 1;
            }
            if let Some((a, b)) = vad.flush() {
                segs.push(Seg { ch, h0: a, h1: b });
            }
            all_frames.push(frames);
        }
        (all_frames, segs)
    }

    fn convo(says: &[Say], secs: f32, sig: &ExternalSignals) -> Convo {
        let c = build_call(16000, secs, 2, says, Some(-65.0), 7);
        let (frames, segs) = pipeline(&c.planes, 16000);
        let fr: Vec<&[Frame]> = frames.iter().map(|v| v.as_slice()).collect();
        let (cache, memo) = Default::default();
        build(&segs, &Ctx { frames: &fr, signals: sig, now: u64::MAX, spurt_gap: SPURT_GAP_HOPS, overlap_gap: OVERLAP_GAP_HOPS, cache: &cache, memo: &memo })
    }

    fn say(ch: usize, t0: f32, dur: f32) -> Say {
        Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) }
    }
    fn bc(ch: usize, t0: f32) -> Say {
        Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::backchannel(0.4) }
    }

    #[test]
    fn turns_gaps_and_dead_air() {
        let says = [say(1, 1.0, 2.0), say(0, 4.7, 2.0), say(1, 7.3, 2.5), say(0, 13.0, 1.0)];
        let c = convo(&says, 15.0, &ExternalSignals::default());
        assert_eq!(c.turns.len(), 4, "{:?}", c.turns.iter().map(|t| (t.ch, t.t0(), t.t1())).collect::<Vec<_>>());
        assert_eq!(c.turns.iter().map(|t| t.ch).collect::<Vec<_>>(), [1, 0, 1, 0]);
        assert!(c.turns[0].gap_s.is_none());
        let want = [1.7, 0.6, 3.2];
        for (t, w) in c.turns[1..].iter().zip(want) {
            assert!((t.gap_s.unwrap() - w).abs() < 0.12, "gap {:?} want {w}", t.gap_s);
        }
        assert_eq!(c.dead_air.len(), 1, "{:?}", c.dead_air);
        assert!((c.dead_air[0].0 - 9.8).abs() < 0.1 && (c.dead_air[0].1 - 13.0).abs() < 0.1);
    }

    #[test]
    fn short_quiet_overlap_is_a_backchannel_and_a_long_one_is_an_interruption() {
        let says = [say(1, 1.0, 8.0), say(0, 0.5, 0.4), say(0, 2.0, 1.4), bc(0, 3.0), say(0, 6.0, 2.5)];
        let c = convo(&says, 12.0, &ExternalSignals::default());
        let kinds: Vec<_> = c.overlaps.iter().map(|o| (o.class, (o.t0 * 10.0).round() / 10.0)).collect();
        assert!(kinds.iter().any(|k| k.0 == OverlapClass::Interruption && (k.1 - 6.0).abs() < 0.2), "{kinds:?}");
        assert!(c.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption).all(|o| o.overlapper.dur() >= 1.0));
    }

    #[test]
    fn backchannel_during_agent_speech_does_not_break_the_turn() {
        let says = [say(1, 1.0, 7.0), bc(0, 4.0)];
        let c = convo(&says, 10.0, &ExternalSignals::default());
        assert_eq!(c.overlaps.len(), 1, "{:?}", c.overlaps.iter().map(|o| (o.class, o.t0)).collect::<Vec<_>>());
        let o = &c.overlaps[0];
        assert_eq!(o.class, OverlapClass::Backchannel, "{:?}", o.evidence);
        assert_eq!(c.turns.len(), 1, "a backchannel is not a turn");
        assert_eq!(c.turns[0].backchannels.len(), 1);
        assert!(c.turns[0].overlaps.is_empty());
    }

    #[test]
    fn words_and_vendor_probabilities_move_the_call() {
        let says = [say(1, 1.0, 7.0), bc(0, 4.0)];
        let words = ExternalSignals { words: vec![Word { text: "Haan.".into(), t0: 4.05, t1: 4.35, confidence: 0.9, channel: 0 }], ..Default::default() };
        let o = &convo(&says, 10.0, &words).overlaps[0].clone();
        assert!(o.class == OverlapClass::Backchannel && o.confidence == Confidence::High && *o.words == ["haan"], "{:?} {:?} {:?}", o.class, o.confidence, o.evidence);
        let wait = ExternalSignals { words: vec![Word { text: "Wait".into(), t0: 4.05, t1: 4.4, confidence: 0.9, channel: 0 }], ..Default::default() };
        let o = &convo(&says, 10.0, &wait).overlaps[0].clone();
        assert_eq!(o.class, OverlapClass::Interruption, "{:?}", o.evidence);
        let vend = ExternalSignals { interrupt_prob: vec![Prob { t: 4.1, p: 0.92 }], ..Default::default() };
        let o = &convo(&says, 10.0, &vend).overlaps[0].clone();
        assert_eq!(o.class, OverlapClass::Interruption, "{:?}", o.evidence);
        let calm = ExternalSignals { interrupt_prob: vec![Prob { t: 4.1, p: 0.05 }], ..Default::default() };
        assert_eq!(convo(&says, 10.0, &calm).overlaps[0].confidence, Confidence::High);
    }

    #[test]
    fn simultaneous_start_is_neither() {
        let says = [say(0, 2.0, 2.0), say(1, 2.05, 2.0)];
        let c = convo(&says, 6.0, &ExternalSignals::default());
        assert_eq!(c.overlaps.len(), 1);
        assert_eq!(c.overlaps[0].class, OverlapClass::SimultaneousStart);
    }

    #[test]
    fn latency_attribution_clips_to_the_gap() {
        let tr = [
            TraceSpan { stage: Stage::Stt, t0: 4.9, t1: 5.2, turn: None },
            TraceSpan { stage: Stage::Llm, t0: 5.2, t1: 6.1, turn: None },
            TraceSpan { stage: Stage::Tts, t0: 6.1, t1: 6.4, turn: None },
            TraceSpan { stage: Stage::Llm, t0: 20.0, t1: 21.0, turn: None },
        ];
        let (parts, un) = attribute(&tr, 5.0, 6.5).unwrap();
        let get = |s: Stage| parts.iter().find(|p| p.0 == s).map(|p| p.1).unwrap();
        assert!((get(Stage::Stt) - 0.2).abs() < 1e-9 && (get(Stage::Llm) - 0.9).abs() < 1e-9 && (get(Stage::Tts) - 0.3).abs() < 1e-9);
        assert!((un - 0.1).abs() < 1e-9);
        assert!(attribute(&[], 0.0, 1.0).is_none() && attribute(&tr, 30.0, 31.0).is_none());
    }
}
