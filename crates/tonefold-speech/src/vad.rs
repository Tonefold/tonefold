
use crate::frames::Frame;
use std::collections::VecDeque;

pub const ON_DB: f32 = 10.0;
pub const LOUD_DB: f32 = 16.0;
pub const HOLD_DB: f32 = 6.0;
pub const MIN_ON: u32 = 3;
pub const HANG: u32 = 20;
pub const MIN_SEG: u64 = 6;
pub const VOICED: f32 = 0.55;
const WINDOW: usize = 600;
const PERCENTILE: f32 = 0.10;
const PRIOR_HOPS: u64 = 50;
const PRIOR_DB: f32 = -55.0;
const TONE_VETO: f32 = 0.85;
const TONE_MIN_HZ: f32 = 300.0;

pub struct Vad {
    ring: VecDeque<u8>,
    counts: [u32; 101],
    nf: f32,
    in_speech: bool,
    run_on: u32,
    run_off: u32,
    start: u64,
    last_speech: u64,
    hops: u64,
}

#[inline]
fn bin(db: f32) -> usize {
    (libm::floorf(db) as i32 + 100).clamp(0, 100) as usize
}

impl Vad {
    pub fn new() -> Self {
        Self { ring: VecDeque::with_capacity(WINDOW + 1), counts: [0; 101], nf: -90.0, in_speech: false, run_on: 0, run_off: 0, start: 0, last_speech: 0, hops: 0 }
    }

    pub fn noise_floor_db(&self) -> f32 {
        self.nf
    }

    pub fn open_start(&self) -> Option<u64> {
        self.in_speech.then_some(self.start)
    }

    pub fn is_speech(&self) -> bool {
        self.in_speech
    }

    fn update_floor(&mut self, db: f32) {
        let b = bin(db) as u8;
        self.ring.push_back(b);
        self.counts[b as usize] += 1;
        if self.ring.len() > WINDOW {
            let old = self.ring.pop_front().unwrap();
            self.counts[old as usize] -= 1;
        }
        let target = (self.ring.len() as f32 * PERCENTILE).ceil().max(1.0) as u32;
        let (mut acc, mut nf) = (0u32, -100.0f32);
        for (i, c) in self.counts.iter().enumerate() {
            acc += c;
            if acc >= target {
                nf = i as f32 - 100.0 + 0.5;
                break;
            }
        }
        self.nf = if self.hops < PRIOR_HOPS { nf.min(PRIOR_DB) } else { nf };
    }

    pub fn step(&mut self, hop: u64, f: &Frame, suppress: bool) -> Option<(u64, u64)> {
        self.hops = hop + 1;
        self.update_floor(f.db);
        let nf = self.nf;
        let voiced = f.voicing >= VOICED && f.f0 > 0.0;
        let tonal = f.tonality2 > TONE_VETO && f.peaks[0].0 >= TONE_MIN_HZ;
        let speechy = !f.zero
            && !suppress
            && !tonal
            && if self.in_speech {
                f.db > nf + HOLD_DB && (voiced || f.db > nf + ON_DB || f.flatness < 0.3)
            } else {
                f.db > nf + ON_DB && (voiced || f.db > nf + LOUD_DB)
            };
        if speechy {
            self.run_off = 0;
            self.last_speech = hop;
            if !self.in_speech {
                if self.run_on == 0 {
                    self.start = hop;
                }
                self.run_on += 1;
                if self.run_on >= MIN_ON {
                    self.in_speech = true;
                }
            }
            None
        } else {
            self.run_on = 0;
            if self.in_speech {
                self.run_off += 1;
                if self.run_off >= HANG {
                    return self.close();
                }
            }
            None
        }
    }

    fn close(&mut self) -> Option<(u64, u64)> {
        self.in_speech = false;
        self.run_off = 0;
        let (h0, h1) = (self.start, self.last_speech + 1);
        (h1 - h0 >= MIN_SEG).then_some((h0, h1))
    }

    pub fn flush(&mut self) -> Option<(u64, u64)> {
        if self.in_speech {
            self.close()
        } else {
            None
        }
    }
}

impl Default for Vad {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::{Front, HOP_S};
    use crate::synth::*;

    pub(crate) fn segments(x: &[f32], rate: u32) -> Vec<(f64, f64)> {
        let mut fr = Front::new(rate);
        fr.push(x);
        fr.finish_input();
        let mut vad = Vad::new();
        let mut out = Vec::new();
        let mut h = 0u64;
        while let Some(f) = fr.next(f32::NEG_INFINITY) {
            if let Some((a, b)) = vad.step(h, &f, false) {
                out.push((a as f64 * HOP_S, b as f64 * HOP_S));
            }
            h += 1;
        }
        if let Some((a, b)) = vad.flush() {
            out.push((a as f64 * HOP_S, b as f64 * HOP_S));
        }
        out
    }

    fn say(ch: usize, t0: f32, dur: f32) -> Say {
        Say { ch, t0, voice: Voice::low(), utt: Utt::speech(dur) }
    }

    fn check(segs: &[(f64, f64)], truth: &[(f32, f32)], tol: f64, what: &str) {
        assert_eq!(segs.len(), truth.len(), "{what}: {segs:?} vs {truth:?}");
        for (s, t) in segs.iter().zip(truth) {
            assert!((s.0 - t.0 as f64).abs() <= tol && (s.1 - t.1 as f64).abs() <= tol + 0.05, "{what}: got {s:?}, want {t:?}");
        }
    }

    #[test]
    fn finds_segments_clean_noisy_and_on_a_phone_line() {
        let truth = [(1.0f32, 3.0f32), (5.0, 6.2), (8.0, 11.0)];
        let says: Vec<Say> = truth.iter().map(|&(a, b)| say(0, a, b - a)).collect();
        let clean = build_call(16000, 12.0, 1, &says, None, 1);
        check(&segments(&clean.planes[0], 16000), &truth, 0.05, "clean");
        let noisy = build_call(16000, 12.0, 1, &says, Some(-50.0), 2);
        check(&segments(&noisy.planes[0], 16000), &truth, 0.08, "noisy");
        let phone = telephony(&clean.planes[0], 16000);
        check(&segments(&phone, 8000), &truth, 0.08, "phone");
    }

    #[test]
    fn short_quiet_backchannel_is_found_and_a_tone_is_not_speech() {
        let says = [say(0, 1.0, 2.0), Say { ch: 0, t0: 5.0, voice: Voice::high(), utt: Utt::backchannel(0.4) }];
        let c = build_call(16000, 8.0, 1, &says, Some(-62.0), 4);
        check(&segments(&c.planes[0], 16000), &[(1.0, 3.0), (5.0, 5.4)], 0.08, "backchannel");
        let mut x = vec![0f32; 16000 * 6];
        for i in 16000..16000 * 3 {
            x[i] = 0.1 * libm::sin(2.0 * std::f64::consts::PI * 425.0 * i as f64 / 16000.0) as f32;
        }
        for i in 16000 * 4..16000 * 4 + 1600 {
            let t = i as f64 / 16000.0;
            x[i] = 0.1 * (libm::sin(2.0 * std::f64::consts::PI * 770.0 * t) + libm::sin(2.0 * std::f64::consts::PI * 1336.0 * t)) as f32;
        }
        assert!(segments(&x, 16000).is_empty(), "{:?}", segments(&x, 16000));
    }

    #[test]
    fn digital_silence_and_chunking() {
        assert!(segments(&vec![0.0; 32000], 16000).is_empty());
        let c = build_call(16000, 4.0, 1, &[say(0, 0.0, 1.5)], Some(-60.0), 5);
        let s = segments(&c.planes[0], 16000);
        assert_eq!(s.len(), 1, "{s:?}");
        assert!(s[0].0 < 0.06 && (s[0].1 - 1.5).abs() < 0.08, "{s:?}");
    }
}
