
use crate::frames::Frame;

pub const MIN_HOPS: u64 = 150;
const WINDOW: u64 = 2000;
const OVER_FLOOR_DB: f32 = 20.0;

#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    pub dominated_db: f64,
    pub source_min_db: f64,
    pub background_db: f64,
    pub copy_explained: f32,
    pub copy_loss_db: f32,
    pub spurt_gap_hops: u64,
    pub overlap_gap_hops: u64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self { dominated_db: 12.0, source_min_db: -9.0, background_db: 20.0, copy_explained: 0.35, copy_loss_db: 4.0, spurt_gap_hops: 100, overlap_gap_hops: 80 }
    }
}

#[derive(Clone, Debug, Default)]
struct Level {
    mean_db: f64,
    n: u64,
}

pub struct Ownership {
    level: Vec<Level>,
    pub tuning: Tuning,
}

impl Ownership {
    pub fn new(channels: usize, tuning: Tuning) -> Self {
        Self { level: vec![Level::default(); channels], tuning }
    }

    fn ready(&self, ch: usize) -> bool {
        self.level[ch].n >= MIN_HOPS
    }

    pub fn relative(&self, ch: usize, f: &Frame) -> Option<f64> {
        self.ready(ch).then(|| f.db as f64 - self.level[ch].mean_db)
    }

    pub fn leaks(&self, frames: &[Frame]) -> Vec<bool> {
        let rel: Vec<Option<f64>> = frames.iter().enumerate().map(|(c, f)| self.relative(c, f)).collect();
        (0..frames.len())
            .map(|c| {
                let Some(own) = rel[c] else { return false };
                let t = self.tuning;
                let dominated = rel.iter().enumerate().any(|(r, o)| r != c && o.is_some_and(|o| o >= t.source_min_db && o - own >= t.dominated_db));
                let background = t.background_db > 0.0 && own < -t.background_db;
                dominated || background
            })
            .collect()
    }

    pub fn learn(&mut self, ch: usize, f: &Frame, floor_db: f32, is_speech: bool, leaked: bool, others_speaking: bool) {
        if is_speech && !leaked && !others_speaking && f.voicing >= crate::vad::VOICED && f.db > floor_db + OVER_FLOOR_DB {
            let l = &mut self.level[ch];
            l.n += 1;
            l.mean_db += (f.db as f64 - l.mean_db) / l.n.min(WINDOW) as f64;
        }
    }

    pub fn normal_db(&self, ch: usize) -> Option<f64> {
        self.ready(ch).then(|| self.level[ch].mean_db)
    }
}
