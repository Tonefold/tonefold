#![allow(clippy::needless_range_loop)]

use std::time::Instant;
use tonefold_core::json::Json;
use tonefold_speech::{
    convo::OverlapClass,
    stream::analyze_planes,
    synth::*,
    types::Config,
};

const HOP: f64 = 0.01;

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}
fn pct(num: usize, den: usize) -> f64 {
    if den == 0 { f64::NAN } else { 100.0 * num as f64 / den as f64 }
}

struct Gate {
    name: String,
    value: f64,
    ok: bool,
    want: String,
}
struct Report(Vec<Gate>);
impl Report {
    fn gate(&mut self, name: &str, value: f64, want: &str, ok: bool) {
        println!("  {} {:<46} {:>9.3}   (want {})", if ok { "ok  " } else { "FAIL" }, name, value, want);
        self.0.push(Gate { name: name.into(), value, ok, want: want.into() });
    }
    fn at_least(&mut self, name: &str, value: f64, min: f64) {
        self.gate(name, value, &format!(">= {min}"), value >= min);
    }
    fn at_most(&mut self, name: &str, value: f64, max: f64) {
        self.gate(name, value, &format!("<= {max}"), value <= max);
    }
}

fn frame_f1(truth: &[(f64, f64)], pred: &[(f64, f64)], secs: f64) -> (f64, f64, f64) {
    let n = (secs / HOP) as usize;
    let mark = |segs: &[(f64, f64)]| {
        let mut v = vec![false; n];
        for &(a, b) in segs {
            for k in (a / HOP) as usize..((b / HOP) as usize).min(n) {
                v[k] = true;
            }
        }
        v
    };
    let (t, p) = (mark(truth), mark(pred));
    let (tp, fp, fn_) = (0..n).fold((0, 0, 0), |(a, b, c), k| match (t[k], p[k]) {
        (true, true) => (a + 1, b, c),
        (false, true) => (a, b + 1, c),
        (true, false) => (a, b, c + 1),
        _ => (a, b, c),
    });
    let (pr, re) = (tp as f64 / (tp + fp).max(1) as f64, tp as f64 / (tp + fn_).max(1) as f64);
    (2.0 * pr * re / (pr + re).max(1e-9), pr, re)
}

fn boundary_errors(truth: &[(f64, f64)], pred: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>, usize) {
    let (mut on, mut off, mut missed) = (vec![], vec![], 0);
    for &(a, b) in truth {
        match pred.iter().filter(|p| p.1 > a && p.0 < b).max_by(|x, y| (x.1.min(b) - x.0.max(a)).total_cmp(&(y.1.min(b) - y.0.max(a)))) {
            Some(p) => {
                on.push((p.0 - a).abs());
                off.push((p.1 - b).abs());
            }
            None => missed += 1,
        }
    }
    (on, off, missed)
}

fn vad_suite(r: &mut Report) {
    println!("\nVAD, synthetic voices (20 calls per condition, 3-6 utterances each)");
    for (cond, floor, phone) in [("clean", None, false), ("line noise ~24 dB SNR", Some(-50.0f32), false), ("phone line (8 kHz, mu-law)", Some(-60.0), true)] {
        let (mut f1s, mut on, mut off, mut missed, mut total) = (vec![], vec![], vec![], 0, 0);
        for seed in 0..20u64 {
            let mut rng = Rng::new(1000 + seed);
            let mut t = 0.8f32;
            let mut says = vec![];
            for _ in 0..(3 + (rng.unit() * 4.0) as usize) {
                let d = 0.8 + rng.unit() as f32 * 3.0;
                says.push(Say { ch: 0, t0: t, voice: if rng.unit() < 0.5 { Voice::low() } else { Voice::high() }, utt: Utt { syl_rate: 3.5 + rng.unit() as f32 * 2.0, ..Utt::speech(d) } });
                t += d + 0.8 + rng.unit() as f32 * 2.0;
            }
            let secs = t + 1.0;
            let call = build_call(16000, secs, 1, &says, floor, seed);
            let (plane, rate) = if phone { (telephony(&call.planes[0], 16000), 8000) } else { (call.planes[0].clone(), 16000) };
            let truth: Vec<(f64, f64)> = call.truth.iter().map(|t| (t.t0 as f64, t.t1 as f64)).collect();
            let a = analyze_planes(&[plane], Config { channels: vec![tonefold_speech::ChannelSpec { role: tonefold_core::compliance::Role::Caller, rate }], ..Config::call(rate) });
            let pred: Vec<(f64, f64)> = a.segments.iter().map(|s| (s.t0, s.t1)).collect();
            f1s.push(frame_f1(&truth, &pred, secs as f64).0);
            let (o, f, m) = boundary_errors(&truth, &pred);
            on.extend(o);
            off.extend(f);
            missed += m;
            total += truth.len();
        }
        let f1 = f1s.iter().sum::<f64>() / f1s.len() as f64;
        r.at_least(&format!("frame F1, {cond}"), f1, if phone { 0.93 } else { 0.95 });
        r.at_most(&format!("median onset error s, {cond}"), median(&mut on), 0.04);
        r.at_most(&format!("median offset error s, {cond}"), median(&mut off), 0.10);
        r.at_most(&format!("missed utterances %, {cond}"), pct(missed, total), 0.1);
    }
}

struct Trial {
    t: f32,
    is_bc: bool,
    word: Option<&'static str>,
}

fn overlap_trials(seed: u64, hard: bool) -> (Call, Vec<Trial>) {
    let mut rng = Rng::new(seed);
    let mut says = vec![Say { ch: 1, t0: 0.5, voice: Voice::high(), utt: Utt { syl_rate: 4.0, ..Utt::speech(40.0) } }];
    let mut trials = vec![];
    let mut t = 41.0f32;
    for _ in 0..3 {
        says.push(Say { ch: 0, t0: t, voice: Voice::low(), utt: Utt::speech(1.5) });
        t += 3.0;
    }
    let mut at = 3.0f32;
    for k in 0..6 {
        let is_bc = k % 2 == 0;
        let (dur, lvl, word) = if is_bc {
            if hard && rng.unit() < 0.4 { (0.8 + rng.unit() as f32 * 0.3, -2.0, Some("haan")) } else { (0.25 + rng.unit() as f32 * 0.35, -4.0 - rng.unit() as f32 * 5.0, Some(["haan", "ji", "accha", "mhm"][(rng.unit() * 4.0) as usize])) }
        } else if hard && rng.unit() < 0.4 {
            (0.5 + rng.unit() as f32 * 0.3, 1.0, Some(["wait", "nahi", "but"][(rng.unit() * 3.0) as usize]))
        } else {
            (1.2 + rng.unit() as f32 * 2.0, rng.unit() as f32 * 3.0, Some("actually"))
        };
        let utt = if is_bc && dur < 0.7 { Utt { level_db: lvl, ..Utt::backchannel(dur) } } else { Utt { level_db: lvl, ..Utt::speech(dur) } };
        says.push(Say { ch: 0, t0: at, voice: Voice::low(), utt });
        trials.push(Trial { t: at, is_bc, word });
        at += 5.0 + rng.unit() as f32 * 2.0;
    }
    (build_call(16000, 50.0, 2, &says, Some(-62.0), seed), trials)
}

fn words_for(trials: &[Trial]) -> tonefold_core::signals::ExternalSignals {
    tonefold_core::signals::ExternalSignals {
        words: trials.iter().filter_map(|t| t.word.map(|w| tonefold_core::signals::Word { text: w.into(), t0: t.t as f64 + 0.02, t1: t.t as f64 + 0.3, confidence: 0.9, channel: 0 })).collect(),
        ..Default::default()
    }
}

fn overlap_suite(r: &mut Report) {
    println!("\nbackchannel vs interruption, synthetic caller over a long agent turn (30 calls x 6 overlaps per set)");
    for (label, hard, lexical) in [("standard, acoustics only", false, false), ("hard cases, acoustics only", true, false), ("hard cases, with transcript words", true, true)] {
        let (mut tp_b, mut fn_b, mut fp_b) = (0, 0, 0);
        let (mut tp_i, mut fn_i, mut fp_i) = (0, 0, 0);
        let (mut found, mut total, mut naive_int, mut true_int) = (0, 0, 0, 0);
        for seed in 0..30u64 {
            let (call, trials) = overlap_trials(2000 + seed, hard);
            let mut cfg = Config::call(16000);
            if lexical {
                cfg.signals = words_for(&trials);
            }
            let a = analyze_planes(&call.planes, cfg);
            for tr in &trials {
                total += 1;
                if !tr.is_bc {
                    true_int += 1;
                }
                naive_int += 1;
                let Some(o) = a.overlaps.iter().find(|o| (o.t0 - tr.t as f64).abs() < 0.35) else { continue };
                found += 1;
                let pred_bc = o.class == OverlapClass::Backchannel;
                match (tr.is_bc, pred_bc) {
                    (true, true) => tp_b += 1,
                    (true, false) => {
                        fn_b += 1;
                        fp_i += 1;
                    }
                    (false, false) => tp_i += 1,
                    (false, true) => {
                        fn_i += 1;
                        fp_b += 1;
                    }
                }
            }
        }
        let f1 = |tp: usize, fp: usize, fn_: usize| {
            let (p, rc) = (tp as f64 / (tp + fp).max(1) as f64, tp as f64 / (tp + fn_).max(1) as f64);
            2.0 * p * rc / (p + rc).max(1e-9)
        };
        println!("  [{label}] {found}/{total} overlaps detected; naive counter says {naive_int} interruptions, truth {true_int}");
        let (fb, fi) = (f1(tp_b, fp_b, fn_b), f1(tp_i, fp_i, fn_i));
        let (min_b, min_i) = match (hard, lexical) {
            (false, _) => (0.95, 0.95),
            (true, false) => (0.60, 0.60),
            (true, true) => (0.95, 0.95),
        };
        r.at_least(&format!("backchannel F1, {label}"), fb, min_b);
        r.at_least(&format!("interruption F1, {label}"), fi, min_i);
        r.at_least(&format!("overlaps detected %, {label}"), pct(found, total), 98.0);
        if !hard {
            r.at_most(&format!("interruption count error vs truth %, {label}"), 100.0 * ((tp_i + fp_i) as f64 - true_int as f64).abs() / true_int as f64, 5.0);
            r.at_least("naive-counter overcount, x truth", naive_int as f64 / true_int as f64, 1.9);
        }
    }
}

fn prosody_suite(r: &mut Report) {
    println!("\nprosody against known synthetic values (turns of 3 s; 6 per condition)");
    let (mut pace_err, mut range_err, mut slope_ok, mut slope_n) = (vec![], vec![], 0, 0);
    for (i, (voice, rate, pp)) in [(Voice::low(), 3.2f32, 3.0f32), (Voice::low(), 4.5, 9.0), (Voice::high(), 5.5, 6.0), (Voice::high(), 4.0, 12.0), (Voice::low(), 5.0, 2.0), (Voice::high(), 3.5, 8.0)].into_iter().enumerate() {
        let u = Utt { dur: 3.0, syl_rate: rate, contour: Contour::Wave(pp, 0.7), level_db: 0.0 };
        let call = build_call(16000, 6.0, 1, &[Say { ch: 0, t0: 1.0, voice, utt: u }], Some(-65.0), 50 + i as u64);
        let mut cfg = Config::call(16000);
        cfg.channels.truncate(1);
        let a = analyze_planes(&call.planes, cfg);
        let t = &a.turns[0];
        let pace = t.metric("pace").and_then(|m| m.reading.value).unwrap_or(f64::NAN);
        pace_err.push(100.0 * (pace - rate as f64).abs() / rate as f64);
        let range = t.metric("pitch_range").and_then(|m| m.reading.value).unwrap_or(f64::NAN);
        range_err.push((range - 0.81 * pp as f64).abs());
        slope_n += 1;
        slope_ok += t.metric("end_slope").and_then(|m| m.reading.value).is_some_and(f64::is_finite) as usize;
    }
    r.at_most("pace, median abs error %", median(&mut pace_err), 12.0);
    r.at_most("pitch range, median abs error semitones", median(&mut range_err), 1.5);
    r.at_least("end slope reported", slope_ok as f64, slope_n as f64);

    let mut slow_read = 0;
    for seed in 0..10u64 {
        let mut says = vec![];
        for k in 0..4 {
            says.push(Say { ch: 0, t0: 1.0 + k as f32 * 4.5, voice: Voice::low(), utt: Utt { dur: 3.0, syl_rate: 4.8, ..Utt::speech(3.0) } });
        }
        says.push(Say { ch: 0, t0: 1.0 + 4.0 * 4.5, voice: Voice::low(), utt: Utt { dur: 3.0, syl_rate: 3.1, ..Utt::speech(3.0) } });
        let call = build_call(16000, 28.0, 1, &says, Some(-65.0), 70 + seed);
        let mut cfg = Config::call(16000);
        cfg.channels.truncate(1);
        let a = analyze_planes(&call.planes, cfg);
        if let Some(d) = a.turns.get(4).and_then(|t| t.metric("pace")).and_then(|m| m.vs_base) {
            slow_read += ((d + 35.0).abs() < 12.0) as usize;
        }
    }
    r.at_least("a 35% slowdown reads as -35% +-12 (of 10)", slow_read as f64, 9.0);
}

fn tone_suite(r: &mut Report) {
    println!("\ntelephony tones");
    use std::f64::consts::PI;
    let (mut digits_ok, mut digits_n) = (0, 0);
    let table = [('1', 697.0, 1209.0), ('2', 697.0, 1336.0), ('3', 697.0, 1477.0), ('4', 770.0, 1209.0), ('5', 770.0, 1336.0), ('6', 770.0, 1477.0), ('7', 852.0, 1209.0), ('8', 852.0, 1336.0), ('9', 852.0, 1477.0), ('*', 941.0, 1209.0), ('0', 941.0, 1336.0), ('#', 941.0, 1477.0)];
    for (snr, rate) in [(None, 8000u32), (Some(-45.0f32), 8000), (Some(-40.0), 16000)] {
        let mut x = vec![0f32; rate as usize * 10];
        for (i, &(_, lo, hi)) in table.iter().enumerate() {
            let t0 = 0.3 + i as f64 * 0.75;
            for k in (t0 * rate as f64) as usize..((t0 + 0.1) * rate as f64) as usize {
                let t = k as f64 / rate as f64;
                x[k] += 0.25 * ((2.0 * PI * lo * t).sin() + (2.0 * PI * hi * t).sin()) as f32;
            }
        }
        if let Some(db) = snr {
            for (a, b) in x.iter_mut().zip(white(rate as usize * 10, db, 4)) {
                *a += b;
            }
        }
        let mut cfg = Config::call(rate);
        cfg.channels.truncate(1);
        cfg.compliance.reveal_dtmf = true;
        let a = analyze_planes(&[x], cfg);
        let got: String = a.tones.iter().filter_map(|t| if let tonefold_speech::tones::ToneKind::Dtmf(c) = t.seg.kind { Some(c) } else { None }).collect();
        let want: String = table.iter().map(|t| t.0).collect();
        digits_n += 12;
        digits_ok += got.chars().zip(want.chars()).filter(|(a, b)| a == b).count().min(if got.len() == 12 { 12 } else { 0 });
    }
    r.at_least("DTMF digits decoded %, clean / noisy / 16k", pct(digits_ok, digits_n), 95.0);
    let mut x = vec![0f32; 8000 * 2];
    for k in 4000..4800 {
        let t = k as f64 / 8000.0;
        x[k] = 0.25 * ((2.0 * PI * 770.0 * t).sin() + (2.0 * PI * 1336.0 * t).sin()) as f32;
    }
    let mut cfg = Config::call(8000);
    cfg.channels.truncate(1);
    let a = analyze_planes(&[x], cfg);
    r.gate("DTMF digits hidden by default", a.answer.iter().any(|e| e.kind == "dtmf" && !e.detail.contains('5')) as u8 as f64, "1", a.answer.iter().any(|e| e.kind == "dtmf" && !e.detail.contains('5')));
}

pub fn bench() {
    println!("speed: two channels of synthetic speech, one core, release build");
    for (rate, label) in [(16000u32, "16 kHz"), (8000, "8 kHz"), (48000, "48 kHz")] {
        let secs = 120.0f32;
        let mut says = vec![];
        let mut t = 0.5;
        while t < secs - 6.0 {
            says.push(Say { ch: (says.len() % 2), t0: t, voice: Voice::low(), utt: Utt::speech(3.0) });
            t += 3.4;
        }
        let call = build_call(16000, secs, 2, &says, Some(-60.0), 1);
        let planes: Vec<Vec<f32>> = call.planes.iter().map(|p| tonefold_dsp::resample::resample(p, 16000, rate)).collect();
        let cfg = || {
            let mut c = Config::call(rate);
            c.compliance.human_agent_prosody = true;
            c
        };
        let t0 = Instant::now();
        let a = analyze_planes(&planes, cfg());
        let whole = t0.elapsed().as_secs_f64();
        let mut st = tonefold_speech::Stream::new(cfg());
        let step = (rate as f64 * 0.02) as usize;
        let mut lat: Vec<f64> = Vec::new();
        let n = planes[0].len();
        let mut at = 0;
        while at < n {
            let end = (at + step).min(n);
            let t = Instant::now();
            st.push(0, &planes[0][at..end]);
            st.push(1, &planes[1][at..end]);
            lat.push(t.elapsed().as_secs_f64() * 1e3);
            at = end;
        }
        st.finish();
        lat.sort_by(|a, b| a.total_cmp(b));
        let p = |q: f64| lat[((lat.len() - 1) as f64 * q) as usize];
        let pack = tonefold_speech::default_pack::load();
        let t1 = Instant::now();
        let situations: usize = a.turns.iter().filter_map(|t| t.surprise.as_ref()).map(|s| tonefold_speech::interpret::situations(s, &pack).len()).sum();
        let interpret_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "  {label}: {} turns; whole {secs:.0} s call in {:.0} ms = {:.0}x real time | live 20 ms push (both channels): p50 {:.3} ms, p99 {:.3} ms, max {:.3} ms | interpret (all turns, default pack): {:.3} ms, {situations} situations",
            a.turns.len(),
            whole * 1e3,
            secs as f64 / whole,
            p(0.5),
            p(0.99),
            lat[lat.len() - 1],
            interpret_ms,
        );
    }
}

fn second_caller_similarity(call: &tonefold_speech::synth::Call) -> Option<f64> {
    let a = analyze_planes(&call.planes, Config::call(call.rate));
    let caller_turns: Vec<_> = a.turns.iter().filter(|t| t.role == tonefold_core::compliance::Role::Caller).collect();
    caller_turns.get(1)?.repeat_of.as_ref().map(|r| r.similarity)
}

pub fn repeat_report() {
    const N: u64 = 200;
    let genuine: Vec<f64> = (1..=N).filter_map(|seed| second_caller_similarity(&scenario_genuine_repeat(seed))).collect();
    let different: Vec<f64> = (1..=N).filter_map(|seed| second_caller_similarity(&scenario_different_similar_length(seed))).collect();
    println!("acoustic repeat detection: {} genuine-repeat runs, {} different-content runs scored (of {N} each)", genuine.len(), different.len());
    println!("{:>10} {:>12} {:>12} {:>9}", "threshold", "recall", "false pos", "precision");
    for threshold in [0.03, 0.05, 0.06, 0.08, 0.10] {
        let tp = genuine.iter().filter(|&&s| s >= threshold).count();
        let fp = different.iter().filter(|&&s| s >= threshold).count();
        let recall = tp as f64 / genuine.len().max(1) as f64;
        let fpr = fp as f64 / different.len().max(1) as f64;
        let precision = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { f64::NAN };
        println!("{threshold:>10.2} {:>11.1}% {:>11.1}% {:>8.1}%", recall * 100.0, fpr * 100.0, precision * 100.0);
    }
}

pub fn synth() -> bool {
    let mut r = Report(vec![]);
    vad_suite(&mut r);
    overlap_suite(&mut r);
    prosody_suite(&mut r);
    tone_suite(&mut r);
    let failed: Vec<&Gate> = r.0.iter().filter(|g| !g.ok).collect();
    println!("\n{} gates, {} failed", r.0.len(), failed.len());
    for g in &failed {
        println!("  FAILED: {} = {:.3} (want {})", g.name, g.value, g.want);
    }
    failed.is_empty()
}

pub fn eval_manifest(path: &str, use_words: bool, split: Option<&str>, tune: Option<&str>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let m = Json::parse(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    let dir = std::path::Path::new(path).parent().unwrap_or(std::path::Path::new("."));
    let (mut tp_b, mut fp_b, mut fn_b, mut tp_i, mut fp_i, mut fn_i) = (0usize, 0, 0, 0, 0, 0);
    let (mut f1s, mut prs, mut res, mut on, mut off, mut missed, mut total_seg) = (vec![], vec![], vec![], vec![], vec![], 0usize, 0usize);
    let mut calls = 0;
    let (mut ep_lab, mut ep_found, mut ep_eng, mut ep_ok) = (0usize, 0usize, 0usize, 0usize);
    for c in m.get("calls").and_then(Json::as_arr).unwrap_or(&[]) {
        if split.is_some() && c.get("split").and_then(Json::as_str) != split {
            continue;
        }
        let d = match c.get("audio") {
            Some(Json::Arr(files)) => {
                let mut planes = Vec::new();
                let mut rate = 0;
                for f in files {
                    let p = dir.join(f.as_str().expect("audio file name"));
                    let one = tonefold_decode::decode_file(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"));
                    rate = one.rate;
                    planes.push(one.planes[0].clone());
                }
                let n = planes.iter().map(Vec::len).min().unwrap_or(0);
                planes.iter_mut().for_each(|p| p.truncate(n));
                tonefold_decode::Decoded { rate, planes, skipped_packets: 0 }
            }
            Some(Json::Str(f)) => {
                let p = dir.join(f);
                tonefold_decode::decode_file(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"))
            }
            _ => panic!("call without audio"),
        };
        let roles: Vec<tonefold_core::compliance::Role> = c
            .get("roles")
            .and_then(Json::as_arr)
            .map(|a| a.iter().filter_map(|r| r.as_str().and_then(tonefold_core::compliance::Role::parse)).collect())
            .unwrap_or_else(|| vec![tonefold_core::compliance::Role::Caller, tonefold_core::compliance::Role::AiAgent]);
        let mut cfg = Config::call(d.rate);
        cfg.channels = roles.iter().map(|&role| tonefold_speech::ChannelSpec { role, rate: d.rate }).collect();
        apply_tuning(&mut cfg, tune);
        if use_words {
            cfg.signals = tonefold_core::adapters::from_json(c);
        }
        let planes: Vec<Vec<f32>> = d.planes.iter().take(cfg.channels.len()).cloned().collect();
        let a = analyze_planes(&planes, cfg);
        calls += 1;
        let secs = d.seconds();
        for ch in 0..planes.len() {
            let truth: Vec<(f64, f64)> = c.get("segments").and_then(Json::as_arr).unwrap_or(&[]).iter().filter(|s| s.get("ch").and_then(Json::as_f64) == Some(ch as f64)).filter_map(|s| Some((s.get("t0")?.as_f64()?, s.get("t1")?.as_f64()?))).collect();
            if truth.is_empty() {
                continue;
            }
            let pred: Vec<(f64, f64)> = a.segments.iter().filter(|s| s.ch == ch).map(|s| (s.t0, s.t1)).collect();
            let (f1, pr, re) = frame_f1(&truth, &pred, secs);
            f1s.push(f1);
            prs.push(pr);
            res.push(re);
            let (o, f, mi) = boundary_errors(&truth, &pred);
            on.extend(o);
            off.extend(f);
            missed += mi;
            total_seg += truth.len();
        }
        if planes.len() == 2 {
            let seg = |ch: usize| -> Vec<(f64, f64)> { c.get("segments").and_then(Json::as_arr).unwrap_or(&[]).iter().filter(|s| s.get("ch").and_then(Json::as_f64) == Some(ch as f64)).filter_map(|s| Some((s.get("t0")?.as_f64()?, s.get("t1")?.as_f64()?))).collect() };
            let (la, lb) = (seg(0), seg(1));
            let eps: Vec<f64> = la.iter().flat_map(|a| lb.iter().filter(move |b| a.1.min(b.1) - a.0.max(b.0) >= 0.1).map(move |b| a.0.max(b.0))).collect();
            ep_lab += eps.len();
            ep_found += eps.iter().filter(|t| a.overlaps.iter().any(|o| (o.t0 - **t).abs() < 0.5)).count();
            ep_eng += a.overlaps.len();
            ep_ok += a.overlaps.iter().filter(|o| eps.iter().any(|t| (o.t0 - *t).abs() < 0.5)).count();
        }
        for o in c.get("overlaps").and_then(Json::as_arr).unwrap_or(&[]) {
            let (t, bc) = (o.get("t").and_then(Json::as_f64).unwrap(), o.get("class").and_then(Json::as_str) == Some("backchannel"));
            let by = o.get("by").and_then(Json::as_f64).map(|b| b as usize);
            let pred = a
                .overlaps
                .iter()
                .filter(|p| (p.t0 - t).abs() < 0.5 && by.is_none_or(|b| p.overlapper_ch == b))
                .min_by(|x, y| (x.t0 - t).abs().total_cmp(&(y.t0 - t).abs()))
                .map(|p| p.class == OverlapClass::Backchannel);
            match (bc, pred) {
                (true, Some(true)) => tp_b += 1,
                (true, _) => {
                    fn_b += 1;
                    if pred == Some(false) {
                        fp_i += 1;
                    }
                }
                (false, Some(false)) => tp_i += 1,
                (false, _) => {
                    fn_i += 1;
                    if pred == Some(true) {
                        fp_b += 1;
                    }
                }
            }
        }
    }
    println!("{calls} calls");
    if ep_lab > 0 {
        println!("overlap episodes: engine finds {:.1}% of {ep_lab} labelled; {:.1}% of its {ep_eng} overlaps match a labelled episode", pct(ep_found, ep_lab), pct(ep_ok, ep_eng));
    }
    if !f1s.is_empty() {
        println!("speech activity: precision {:.3} recall {:.3}, frame F1 {:.3}, median onset error {:.0} ms, offset {:.0} ms, {missed}/{total_seg} utterances missed", prs.iter().sum::<f64>() / prs.len() as f64, res.iter().sum::<f64>() / res.len() as f64, f1s.iter().sum::<f64>() / f1s.len() as f64, median(&mut on) * 1e3, median(&mut off) * 1e3);
    }
    let f1 = |tp: usize, fp: usize, fn_: usize| {
        let (p, r) = (tp as f64 / (tp + fp).max(1) as f64, tp as f64 / (tp + fn_).max(1) as f64);
        (p, r, 2.0 * p * r / (p + r).max(1e-9))
    };
    if tp_b + fn_b + tp_i + fn_i > 0 {
        let (b, i) = (f1(tp_b, fp_b, fn_b), f1(tp_i, fp_i, fn_i));
        println!("backchannel   P {:.3} R {:.3} F1 {:.3}  (n={})", b.0, b.1, b.2, tp_b + fn_b);
        println!("interruption  P {:.3} R {:.3} F1 {:.3}  (n={})", i.0, i.1, i.2, tp_i + fn_i);
        println!("a counter that treats every overlap as an interruption would report {} where the labels have {}", tp_b + fn_b + tp_i + fn_i, tp_i + fn_i);
    }
}

pub fn apply_tuning(cfg: &mut Config, tune: Option<&str>) {
    for kv in tune.unwrap_or("").split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').expect("k=v");
        let v: f64 = v.parse().expect("number");
        match k {
            "dominated" => cfg.tuning.dominated_db = v,
            "source" => cfg.tuning.source_min_db = v,
            "background" => cfg.tuning.background_db = v,
            "copy" => cfg.tuning.copy_explained = v as f32,
            "copyloss" => cfg.tuning.copy_loss_db = v as f32,
            "spurt" => cfg.tuning.spurt_gap_hops = v as u64,
            "findgap" => cfg.tuning.overlap_gap_hops = v as u64,
            other => panic!("unknown tuning '{other}'"),
        }
    }
}

pub fn debug_manifest(path: &str, only: Option<usize>) {
    let text = std::fs::read_to_string(path).unwrap();
    let m = Json::parse(&text).unwrap();
    let dir = std::path::Path::new(path).parent().unwrap();
    for (i, c) in m.get("calls").and_then(Json::as_arr).unwrap_or(&[]).iter().enumerate() {
        if only.is_some_and(|o| o != i) {
            continue;
        }
        let d = tonefold_decode::decode_file(&dir.join(c.get("audio").and_then(Json::as_str).unwrap())).unwrap();
        let mut cfg = Config::call(d.rate);
        cfg.signals = tonefold_core::adapters::from_json(c);
        let a = analyze_planes(&d.planes[..2], cfg);
        println!("call {i}: {} turns, {} overlaps found", a.turns.len(), a.overlaps.len());
        for t in c.get("segments").and_then(Json::as_arr).unwrap_or(&[]) {
            let (ch, t0, t1) = (t.get("ch").and_then(Json::as_f64).unwrap(), t.get("t0").and_then(Json::as_f64).unwrap(), t.get("t1").and_then(Json::as_f64).unwrap());
            println!("   label seg ch{ch} {t0:.2}-{t1:.2}");
        }
        for t in &a.turns {
            println!("   turn ch{} {:.2}-{:.2}", t.ch, t.t0, t.t1);
        }
        for o in c.get("overlaps").and_then(Json::as_arr).unwrap_or(&[]) {
            let t = o.get("t").and_then(Json::as_f64).unwrap();
            let p = a.overlaps.iter().find(|p| (p.t0 - t).abs() < 0.5);
            println!("   label {} @ {t:.2} -> {:?}", o.get("class").and_then(Json::as_str).unwrap(), p.map(|p| (p.class.name(), p.confidence.word(), p.spurt_s, p.evidence.clone())));
        }
    }
}

pub fn false_positives(path: &str, split: Option<&str>, tune: Option<&str>) {
    let text = std::fs::read_to_string(path).unwrap();
    let m = Json::parse(&text).unwrap();
    let dir = std::path::Path::new(path).parent().unwrap();
    let (mut fp_leak, mut fp_none, mut tp, mut fn_alone, mut fn_over) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut fp_none_by_level: [usize; 4] = [0; 4];
    for c in m.get("calls").and_then(Json::as_arr).unwrap_or(&[]) {
        if split.is_some() && c.get("split").and_then(Json::as_str) != split {
            continue;
        }
        let files: Vec<String> = c.get("audio").and_then(Json::as_arr).unwrap().iter().map(|f| f.as_str().unwrap().to_string()).collect();
        let mut planes = Vec::new();
        let mut rate = 0;
        for f in &files {
            let d = tonefold_decode::decode_file(&dir.join(f)).unwrap();
            rate = d.rate;
            planes.push(d.planes[0].clone());
        }
        let n = planes.iter().map(Vec::len).min().unwrap();
        planes.iter_mut().for_each(|p| p.truncate(n));
        let mut cfg = Config::call(rate);
        cfg.channels = (0..planes.len()).map(|_| tonefold_speech::ChannelSpec { role: tonefold_core::compliance::Role::Caller, rate }).collect();
        apply_tuning(&mut cfg, tune);
        let a = analyze_planes(&planes, cfg);
        let frames = (n as f64 / rate as f64 / HOP) as usize;
        let mark = |segs: &mut dyn Iterator<Item = (usize, f64, f64)>, chn: usize| {
            let mut v = vec![vec![false; frames]; chn];
            for (ch, a, b) in segs {
                for k in (a / HOP) as usize..((b / HOP) as usize).min(frames) {
                    v[ch][k] = true;
                }
            }
            v
        };
        let truth = mark(&mut c.get("segments").and_then(Json::as_arr).unwrap().iter().map(|s| (s.get("ch").and_then(Json::as_f64).unwrap() as usize, s.get("t0").and_then(Json::as_f64).unwrap(), s.get("t1").and_then(Json::as_f64).unwrap())), planes.len());
        let pred = mark(&mut a.segments.iter().map(|s| (s.ch, s.t0, s.t1)), planes.len());
        for ch in 0..planes.len() {
            for k in 0..frames {
                let other = (0..planes.len()).any(|o| o != ch && truth[o][k]);
                match (truth[ch][k], pred[ch][k]) {
                    (true, true) => tp += 1,
                    (false, true) if other => fp_leak += 1,
                    (false, true) => {
                        fp_none += 1;
                        let w = &planes[ch][(k * 160).min(n - 160)..(k * 160 + 160).min(n)];
                        let db = 10.0 * (w.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / w.len() as f64 + 1e-12).log10();
                        fp_none_by_level[if db > -40.0 { 0 } else if db > -50.0 { 1 } else if db > -60.0 { 2 } else { 3 }] += 1;
                    }
                    (true, false) if other => fn_over += 1,
                    (true, false) => fn_alone += 1,
                    _ => {}
                }
            }
        }
    }
    let s = |f: usize| f as f64 * HOP;
    println!("speech correctly found      {:>8.0} s", s(tp));
    println!("false speech, while another labelled speaker talks (leakage)  {:>8.0} s", s(fp_leak));
    println!("false speech, nobody labelled talking (noise, laughter, breath, unlabelled words)  {:>8.0} s  [levels > -40: {:.0}s, -40..-50: {:.0}s, -50..-60: {:.0}s, quieter: {:.0}s]", s(fp_none), s(fp_none_by_level[0]), s(fp_none_by_level[1]), s(fp_none_by_level[2]), s(fp_none_by_level[3]));
    println!("labelled speech missed, alone     {:>8.0} s", s(fn_alone));
    println!("labelled speech missed, while another speaker talks  {:>8.0} s", s(fn_over));
}

pub fn overlap_misses(path: &str, split: Option<&str>, tune: Option<&str>) {
    let text = std::fs::read_to_string(path).unwrap();
    let m = Json::parse(&text).unwrap();
    let dir = std::path::Path::new(path).parent().unwrap();
    let mut tab = [[0usize; 4]; 2];
    let mut flipped = [0usize; 2];
    for c in m.get("calls").and_then(Json::as_arr).unwrap_or(&[]) {
        if split.is_some() && c.get("split").and_then(Json::as_str) != split {
            continue;
        }
        let files: Vec<String> = c.get("audio").and_then(Json::as_arr).unwrap().iter().map(|f| f.as_str().unwrap().to_string()).collect();
        let (mut planes, mut rate) = (Vec::new(), 0);
        for f in &files {
            let d = tonefold_decode::decode_file(&dir.join(f)).unwrap();
            rate = d.rate;
            planes.push(d.planes[0].clone());
        }
        let n = planes.iter().map(Vec::len).min().unwrap();
        planes.iter_mut().for_each(|p| p.truncate(n));
        let mut cfg = Config::call(rate);
        cfg.channels = (0..planes.len()).map(|_| tonefold_speech::ChannelSpec { role: tonefold_core::compliance::Role::Caller, rate }).collect();
        apply_tuning(&mut cfg, tune);
        let a = analyze_planes(&planes, cfg);
        for o in c.get("overlaps").and_then(Json::as_arr).unwrap_or(&[]) {
            let (t, by) = (o.get("t").and_then(Json::as_f64).unwrap(), o.get("by").and_then(Json::as_f64).unwrap() as usize);
            let bc = o.get("class").and_then(Json::as_str) == Some("backchannel");
            let row = if bc { 0 } else { 1 };
            let has_speech = a.segments.iter().any(|s| s.ch == by && s.t1 > t - 0.1 && s.t0 < t + 0.6);
            let found = a.overlaps.iter().filter(|p| (p.t0 - t).abs() < 0.5 && p.overlapper_ch == by).min_by(|x, y| (x.t0 - t).abs().total_cmp(&(y.t0 - t).abs()));
            let cat = match (has_speech, found) {
                (false, _) => 1,
                (true, None) => {
                    if a.overlaps.iter().any(|p| (p.t0 - t).abs() < 1.0 && p.holder_ch == by) {
                        flipped[row] += 1;
                        if std::env::var_os("MISS_VERBOSE").is_some() && flipped[row] <= 6 {
                            let segs: Vec<String> = a.segments.iter().filter(|s| s.t1 > t - 2.0 && s.t0 < t + 2.0).map(|s| format!("ch{} {:.2}-{:.2}", s.ch, s.t0, s.t1)).collect();
                            let ovs: Vec<String> = a.overlaps.iter().filter(|p| (p.t0 - t).abs() < 1.0).map(|p| format!("holder ch{} over ch{} at {:.2}-{:.2} {} ({:.1}s)", p.holder_ch, p.overlapper_ch, p.t0, p.t1, p.class.name(), p.spurt_s)).collect();
                            println!("  [{}] label {} by ch{} at {:.2}: segments {:?}; engine overlaps {:?}", if bc { "BC" } else { "INT" }, if bc { "backchannel" } else { "interruption" }, by, t, segs, ovs);
                        }
                    }
                    2
                }
                (true, Some(p)) => if (p.class == OverlapClass::Backchannel) == bc { 0 } else { 3 },
            };
            tab[row][cat] += 1;
        }
    }
    println!("(of 'speech, no overlap': speaker was the holder of an overlap within 1 s: backchannel {}, interruption {})", flipped[0], flipped[1]);
    println!("                  right   no speech found   speech, no overlap   wrong class");
    for (i, name) in ["backchannel", "interruption"].iter().enumerate() {
        println!("{name:<14} {:>7} {:>17} {:>20} {:>13}", tab[i][0], tab[i][1], tab[i][2], tab[i][3]);
    }
}

pub fn mono_mixed(path: &str, split: Option<&str>) {
    let text = std::fs::read_to_string(path).unwrap();
    let m = Json::parse(&text).unwrap();
    let dir = std::path::Path::new(path).parent().unwrap();
    println!("{:<14} {:>7} {:>9} {:>10} {:>9} {:>12}  gaps (st, dB, Hz)", "call", "dur s", "scored s", "attributed", "accuracy", "reliable?");
    let (mut acc_sum, mut acc_n, mut rel_acc_sum, mut rel_acc_n) = (0.0, 0, 0.0, 0);
    for c in m.get("calls").and_then(Json::as_arr).unwrap_or(&[]) {
        if split.is_some() && c.get("split").and_then(Json::as_str) != split {
            continue;
        }
        let name = match c.get("audio") { Some(Json::Str(f)) => f.clone(), Some(Json::Arr(a)) => a[0].as_str().unwrap().to_string(), _ => continue };
        let d = match c.get("audio") {
            Some(Json::Str(f)) => tonefold_decode::decode_file(&dir.join(f)).unwrap(),
            Some(Json::Arr(files)) => {
                let mut planes = Vec::new();
                let mut rate = 0;
                for f in files.iter().take(2) {
                    let one = tonefold_decode::decode_file(&dir.join(f.as_str().unwrap())).unwrap();
                    rate = one.rate;
                    planes.push(one.planes[0].clone());
                }
                let n = planes.iter().map(Vec::len).min().unwrap();
                planes.iter_mut().for_each(|p| p.truncate(n));
                tonefold_decode::Decoded { rate, planes, skipped_packets: 0 }
            }
            _ => continue,
        };
        if d.planes.len() < 2 {
            continue;
        }
        let n = d.planes[0].len();
        let mono: Vec<f32> = (0..n).map(|i| 0.5 * (d.planes[0][i] + d.planes[1][i])).collect();
        let frames = (n as f64 / d.rate as f64 / HOP) as usize;
        let mut truth = vec![[false; 2]; frames];
        let labelled: Vec<(usize, f64, f64)> = c.get("segments").and_then(Json::as_arr).unwrap_or(&[]).iter().filter_map(|s| Some((s.get("ch")?.as_f64()? as usize, s.get("t0")?.as_f64()?, s.get("t1")?.as_f64()?))).filter(|s| s.0 < 2).collect();
        let reference: Vec<(usize, f64, f64)> = if labelled.is_empty() {
            let mut cfg = Config::call(d.rate);
            cfg.channels = vec![tonefold_speech::ChannelSpec { role: tonefold_core::compliance::Role::Caller, rate: d.rate }; 2];
            analyze_planes(&d.planes[..2], cfg).segments.iter().map(|s| (s.ch, s.t0, s.t1)).collect()
        } else {
            labelled
        };
        for (ch, a, b) in reference {
            for k in (a / HOP) as usize..((b / HOP) as usize).min(frames) {
                truth[k][ch] = true;
            }
        }
        let Some(sp) = tonefold_speech::mono::split(&mono, d.rate) else {
            println!("{name:<14} too little speech to split");
            continue;
        };
        let mut pred = vec![[false; 2]; frames];
        for a in &sp.segments {
            for k in (a.t0 / HOP) as usize..((a.t1 / HOP) as usize).min(frames) {
                pred[k][a.speaker] = true;
            }
        }
        let (mut same, mut flip, mut scored, mut attributed) = (0usize, 0usize, 0usize, 0usize);
        for k in 0..frames {
            let t = truth[k];
            if t[0] == t[1] {
                continue;
            }
            scored += 1;
            let tsp = if t[0] { 0 } else { 1 };
            let p = pred[k];
            if p[0] != p[1] {
                attributed += 1;
                let psp = if p[0] { 0 } else { 1 };
                if psp == tsp { same += 1 } else { flip += 1 }
            }
        }
        let acc = same.max(flip) as f64 / attributed.max(1) as f64;
        println!("{:<14} {:>7.0} {:>9.0} {:>9.0}% {:>8.0}% {:>12}  {:.1}, {:.1}, {:.0} (separation {:.2})", name.chars().take(14).collect::<String>(), n as f64 / d.rate as f64, scored as f64 * HOP, 100.0 * attributed as f64 / scored.max(1) as f64, acc * 100.0, if sp.reliable { "yes" } else { "no" }, sp.gaps[0], sp.gaps[1], sp.gaps[2], sp.separation);
        acc_sum += acc;
        acc_n += 1;
        if sp.reliable {
            rel_acc_sum += acc;
            rel_acc_n += 1;
        }
    }
    println!("mean attribution accuracy: all {:.0}% ({} calls); calls the splitter called reliable {:.0}% ({} calls)", 100.0 * acc_sum / acc_n.max(1) as f64, acc_n, 100.0 * rel_acc_sum / rel_acc_n.max(1) as f64, rel_acc_n);
}
