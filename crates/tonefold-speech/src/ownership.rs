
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

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(db: f32) -> Frame {
        Frame { db, voicing: 0.9, f0: 120.0, ..Frame::default() }
    }

    fn trained(levels: &[f64]) -> Ownership {
        let mut o = Ownership::new(levels.len(), Tuning::default());
        for (c, &l) in levels.iter().enumerate() {
            for _ in 0..MIN_HOPS {
                o.learn(c, &frame(l as f32), -80.0, true, false, false);
            }
        }
        o
    }

    #[test]
    fn a_leak_is_attributed_to_the_louder_owner_but_a_real_overlap_is_kept() {
        let o = trained(&[-40.0, -30.0]);
        assert_eq!(o.leaks(&[frame(-62.0), frame(-30.0)]), [true, false]);
        assert_eq!(o.leaks(&[frame(-40.0), frame(-30.0)]), [false, false]);
        assert_eq!(o.leaks(&[frame(-48.0), frame(-30.0)]), [false, false]);
        assert!(o.leaks(&[frame(-63.0), frame(-85.0)])[0], "faint (23 dB under normal) and unexplained: someone else");
        assert!(!o.leaks(&[frame(-57.0), frame(-85.0)])[0], "17 dB under normal is still plausibly this speaker (a quiet backchannel)");
    }

    #[test]
    fn nothing_is_judged_before_a_normal_level_is_known() {
        let o = Ownership::new(2, Tuning::default());
        assert_eq!(o.leaks(&[frame(-70.0), frame(-30.0)]), [false, false]);
        let mut o = Ownership::new(1, Tuning::default());
        o.learn(0, &frame(-30.0), -80.0, true, false, true);
        o.learn(0, &frame(-30.0), -80.0, true, true, false);
        o.learn(0, &Frame { db: -30.0, voicing: 0.2, ..Frame::default() }, -80.0, true, false, false);
        assert!(o.normal_db(0).is_none());
    }
}
