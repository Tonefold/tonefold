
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
