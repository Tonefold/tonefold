
use crate::frames::{Frame, HOP_S};

const LOW: [f32; 4] = [697.0, 770.0, 852.0, 941.0];
const HIGH: [f32; 4] = [1209.0, 1336.0, 1477.0, 1633.0];
const KEYS: [[char; 4]; 4] = [['1', '2', '3', 'A'], ['4', '5', '6', 'B'], ['7', '8', '9', 'C'], ['*', '0', '#', 'D']];
const DTMF_TOL: f32 = 0.025;
const MIN_DTMF_S: f64 = 0.04;
const MIN_TONE_S: f64 = 0.12;
const MIN_TONE_HZ: f32 = 300.0;
const SINGLE_SHARE: f32 = 0.90;
const PAIR_SHARE: f32 = 0.85;
const CLOSE_SHARE: f32 = 0.92;
const ONSET_LAG_S: f64 = 0.045;
const OFFSET_LAG_S: f64 = 0.019;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToneKind {
    Dtmf(char),
    Single(f32),
    Pair(f32, f32),
    Close(f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneSeg {
    pub t0: f64,
    pub t1: f64,
    pub kind: ToneKind,
    pub level_db: f32,
}

fn near(f: f32, nominal: f32) -> bool {
    (f - nominal).abs() <= nominal * DTMF_TOL
}

fn dtmf_digit(a: (f32, f32), b: (f32, f32)) -> Option<char> {
    let (lo, hi) = if a.0 < b.0 { (a, b) } else { (b, a) };
    let r = LOW.iter().position(|&n| near(lo.0, n))?;
    let c = HIGH.iter().position(|&n| near(hi.0, n))?;
    let twist = 10.0 * libm::log10f((lo.1 / hi.1).max(1e-6));
    (twist.abs() <= 8.0).then_some(KEYS[r][c])
}

fn classify(f: &Frame) -> Option<ToneKind> {
    if f.zero || f.db < -60.0 || f.peaks[0].0 < MIN_TONE_HZ {
        return None;
    }
    let (p1, p2) = (f.peaks[0], f.peaks[1]);
    if p1.1 + p2.1 >= PAIR_SHARE && p2.1 >= 0.2 {
        if let Some(d) = dtmf_digit(p1, p2) {
            return Some(ToneKind::Dtmf(d));
        }
        let (a, b) = if p1.0 < p2.0 { (p1.0, p2.0) } else { (p2.0, p1.0) };
        return Some(ToneKind::Pair(a, b));
    }
    if p1.1 >= SINGLE_SHARE && p2.1 < 0.15 {
        return Some(ToneKind::Single(p1.0));
    }
    (f.band_share >= CLOSE_SHARE).then_some(ToneKind::Close(p1.0))
}

fn same(a: ToneKind, b: ToneKind) -> bool {
    match (a, b) {
        (ToneKind::Dtmf(x), ToneKind::Dtmf(y)) => x == y,
        (ToneKind::Single(x), ToneKind::Single(y)) => (x - y).abs() <= 0.03 * x.max(y),
        (ToneKind::Close(x), ToneKind::Close(y)) => (x - y).abs() <= 0.06 * x.max(y),
        (ToneKind::Pair(a1, a2), ToneKind::Pair(b1, b2)) => (a1 - b1).abs() <= 0.03 * a1.max(b1) && (a2 - b2).abs() <= 0.03 * a2.max(b2),
        _ => false,
    }
}

pub struct ToneDetector {
    cur: Option<(ToneKind, u64, u64, f32)>,
    misses: u32,
}

impl ToneDetector {
    pub fn new() -> Self {
        Self { cur: None, misses: 0 }
    }

    fn make(kind: ToneKind, h0: u64, h1: u64, level: f32) -> Option<ToneSeg> {
        let t0 = ((h0 + 1) as f64 * HOP_S - ONSET_LAG_S).max(0.0);
        let t1 = (h1 + 1) as f64 * HOP_S - OFFSET_LAG_S;
        let min = if matches!(kind, ToneKind::Dtmf(_)) { MIN_DTMF_S } else { MIN_TONE_S };
        (t1 - t0 >= min).then_some(ToneSeg { t0, t1, kind, level_db: level })
    }

    pub fn step(&mut self, hop: u64, f: &Frame) -> Option<ToneSeg> {
        let now = classify(f);
        match (self.cur, now) {
            (Some((k, h0, _, lv)), Some(n)) if same(k, n) => {
                self.cur = Some((k, h0, hop, lv.max(f.db)));
                self.misses = 0;
                None
            }
            (Some((k, h0, h1, lv)), other) => {
                if other.is_none() && self.misses < 1 {
                    self.misses += 1;
                    return None;
                }
                self.misses = 0;
                self.cur = other.map(|n| (n, hop, hop, f.db));
                Self::make(k, h0, h1, lv)
            }
            (None, Some(n)) => {
                self.cur = Some((n, hop, hop, f.db));
                self.misses = 0;
                None
            }
            (None, None) => None,
        }
    }

    pub fn flush(&mut self) -> Option<ToneSeg> {
        self.cur.take().and_then(|(k, h0, h1, lv)| Self::make(k, h0, h1, lv))
    }
}

impl Default for ToneDetector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Front;
    use std::f64::consts::PI;

    fn detect(x: &[f32], rate: u32) -> Vec<ToneSeg> {
        let mut fr = Front::new(rate);
        fr.push(x);
        fr.finish_input();
        let mut d = ToneDetector::new();
        let mut out = Vec::new();
        let mut h = 0;
        while let Some(f) = fr.next(f32::NEG_INFINITY) {
            out.extend(d.step(h, &f));
            h += 1;
        }
        out.extend(d.flush());
        out
    }

    fn tone(x: &mut [f32], rate: u32, t0: f64, t1: f64, freqs: &[f64], amp: f32) {
        for i in (t0 * rate as f64) as usize..((t1 * rate as f64) as usize).min(x.len()) {
            let t = i as f64 / rate as f64;
            x[i] += amp * freqs.iter().map(|&f| libm::sin(2.0 * PI * f * t)).sum::<f64>() as f32 / freqs.len() as f32;
        }
    }

    #[test]
    fn dtmf_digits_are_decoded_with_times() {
        let rate = 8000;
        let mut x = vec![0f32; rate as usize * 4];
        let digits = [('5', 770.0, 1336.0), ('#', 941.0, 1477.0), ('1', 697.0, 1209.0), ('D', 941.0, 1633.0)];
        for (i, &(_, lo, hi)) in digits.iter().enumerate() {
            let t0 = 0.5 + i as f64 * 0.7;
            tone(&mut x, rate, t0, t0 + 0.12, &[lo, hi], 0.4);
        }
        let got = detect(&x, rate);
        let ds: String = got.iter().filter_map(|t| if let ToneKind::Dtmf(c) = t.kind { Some(c) } else { None }).collect();
        assert_eq!(ds, "5#1D", "{got:?}");
        for (i, t) in got.iter().enumerate() {
            let t0 = 0.5 + i as f64 * 0.7;
            assert!((t.t0 - t0).abs() < 0.04 && (t.t1 - (t0 + 0.12)).abs() < 0.04, "digit {i}: {t:?}");
        }
    }

    #[test]
    fn beep_and_ringback_pair_and_speech_is_no_tone() {
        let rate = 16000;
        let mut x = vec![0f32; rate as usize * 6];
        tone(&mut x, rate, 1.0, 1.4, &[1000.0], 0.3);
        tone(&mut x, rate, 3.0, 4.5, &[440.0, 480.0], 0.3);
        let got = detect(&x, rate);
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(matches!(got[0].kind, ToneKind::Single(f) if (f - 1000.0).abs() < 10.0) && (got[0].t0 - 1.0).abs() < 0.05 && (got[0].t1 - 1.4).abs() < 0.05);
        assert!(matches!(got[1].kind, ToneKind::Close(c) if (c - 460.0).abs() < 30.0), "{:?}", got[1]);
        assert!((got[1].t0 - 3.0).abs() < 0.06 && (got[1].t1 - 4.5).abs() < 0.06, "{:?}", got[1]);
        let mut y = vec![0f32; rate as usize * 2];
        tone(&mut y, rate, 0.3, 1.2, &[350.0, 440.0], 0.3);
        assert!(matches!(detect(&y, rate)[0].kind, ToneKind::Pair(a, b) if (a - 350.0).abs() < 12.0 && (b - 440.0).abs() < 12.0), "{:?}", detect(&y, rate));
        let c = crate::synth::build_call(16000, 6.0, 1, &[crate::synth::Say { ch: 0, t0: 0.5, voice: crate::synth::Voice::high(), utt: crate::synth::Utt::speech(5.0) }], None, 9);
        assert!(detect(&c.planes[0], 16000).is_empty(), "{:?}", detect(&c.planes[0], 16000));
    }
}
