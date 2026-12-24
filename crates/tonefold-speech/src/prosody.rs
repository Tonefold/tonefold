
use crate::frames::{Frame, HOP_S};

pub const PITCH_VOICING: f32 = 0.70;
const NUCLEUS_DROP_DB: f32 = 25.0;
const NUCLEUS_PROMINENCE_DB: f32 = 3.0;
const NUCLEUS_MIN_GAP: usize = 12;
const JUMP_ST: f64 = 7.0;
const SLOPE_WINDOW_HOPS: usize = 50;
const SLOPE_MIN_POINTS: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct RawTurn {
    pub speech_s: f64,
    pub nuclei: usize,
    pub syl_rate: Option<f64>,
    pub voiced_frames: usize,
    pub f0_median_hz: Option<f64>,
    pub range_st: Option<f64>,
    pub end_slope_st_s: Option<f64>,
    pub level_lufs: f64,
    pub hnr_db: Option<f64>,
    pub snr_db: f64,
}

pub fn semitones(hz: f64) -> f64 {
    12.0 * libm::log2(hz / 100.0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let i = p * (sorted.len() - 1) as f64;
    let (lo, hi) = (libm::floor(i) as usize, libm::ceil(i) as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo as f64)
}

pub fn raw(frames: &[Frame], nf: &[f32], segs: &[(u64, u64)], turn_end_hop: u64) -> RawTurn {
    let mut r = RawTurn::default();
    let active: Vec<usize> = segs.iter().flat_map(|&(a, b)| a as usize..(b as usize).min(frames.len())).collect();
    if active.is_empty() {
        return r;
    }
    r.speech_s = active.len() as f64 * HOP_S;

    let mean_lk = active.iter().map(|&k| frames[k].lk as f64).sum::<f64>() / active.len() as f64;
    r.level_lufs = 10.0 * libm::log10(mean_lk.max(1e-12)) - 0.691;
    let mean_pow = active.iter().map(|&k| libm::pow(10.0, frames[k].db as f64 / 10.0)).sum::<f64>() / active.len() as f64;
    let mean_nf = active.iter().map(|&k| nf.get(k).copied().unwrap_or(-90.0) as f64).sum::<f64>() / active.len() as f64;
    r.snr_db = 10.0 * libm::log10(mean_pow.max(1e-12)) - mean_nf;

    let mut pts: Vec<(usize, f64)> = active.iter().filter(|&&k| frames[k].f0 > 0.0 && frames[k].voicing >= PITCH_VOICING).map(|&k| (k, semitones(frames[k].f0 as f64))).collect();
    if pts.len() >= 5 {
        let keep: Vec<bool> = (0..pts.len())
            .map(|i| {
                let (a, b) = (i.saturating_sub(5), (i + 6).min(pts.len()));
                let mut nb: Vec<f64> = (a..b).filter(|&j| j != i).map(|j| pts[j].1).collect();
                nb.sort_by(|x, y| x.total_cmp(y));
                (pts[i].1 - nb[nb.len() / 2]).abs() <= JUMP_ST
            })
            .collect();
        let mut it = keep.iter();
        pts.retain(|_| *it.next().unwrap());
    }
    r.voiced_frames = pts.len();
    if pts.len() >= 3 {
        let mut st: Vec<f64> = pts.iter().map(|p| p.1).collect();
        st.sort_by(|a, b| a.total_cmp(b));
        r.range_st = Some(percentile(&st, 0.9) - percentile(&st, 0.1));
        r.f0_median_hz = Some(100.0 * libm::pow(2.0, percentile(&st, 0.5) / 12.0));
    }
    let from = (turn_end_hop as usize).saturating_sub(SLOPE_WINDOW_HOPS);
    let tail: Vec<(f64, f64)> = pts.iter().filter(|p| p.0 >= from).map(|p| (p.0 as f64 * HOP_S, p.1)).collect();
    if tail.len() >= SLOPE_MIN_POINTS {
        let n = tail.len() as f64;
        let (mt, ms) = (tail.iter().map(|p| p.0).sum::<f64>() / n, tail.iter().map(|p| p.1).sum::<f64>() / n);
        let (num, den) = tail.iter().fold((0.0, 0.0), |(a, b), p| (a + (p.0 - mt) * (p.1 - ms), b + (p.0 - mt).powi(2)));
        if den > 1e-9 {
            r.end_slope_st_s = Some(num / den);
        }
    }

    let mut hnr: Vec<f64> = pts.iter().map(|p| frames[p.0].voicing as f64).map(|v| (10.0 * libm::log10(v / (1.0 - v + 1e-3))).clamp(-5.0, 40.0)).collect();
    if hnr.len() >= 10 {
        hnr.sort_by(|a, b| a.total_cmp(b));
        r.hnr_db = Some(hnr[hnr.len() / 2]);
    }

    let lvl: Vec<f32> = active.iter().map(|&k| frames[k].db).collect();
    let sm: Vec<f32> = (0..lvl.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(2), (i + 3).min(lvl.len()));
            lvl[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect();
    let max = sm.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut last_peak: Option<usize> = None;
    let mut dip = f32::INFINITY;
    let mut n = 0usize;
    for i in 1..sm.len().saturating_sub(1) {
        dip = dip.min(sm[i]);
        let is_peak = sm[i] >= sm[i - 1] && sm[i] > sm[i + 1];
        if !is_peak || sm[i] < max - NUCLEUS_DROP_DB {
            continue;
        }
        let k = active[i];
        let voiced = (k.saturating_sub(2)..=(k + 2).min(frames.len() - 1)).any(|j| frames[j].f0 > 0.0 && frames[j].voicing >= 0.5);
        let spaced = last_peak.is_none_or(|p| i - p >= NUCLEUS_MIN_GAP);
        if voiced && spaced && sm[i] - dip >= NUCLEUS_PROMINENCE_DB {
            n += 1;
            last_peak = Some(i);
            dip = sm[i];
        }
    }
    r.nuclei = n;
    if r.speech_s >= 0.5 && n >= 3 {
        r.syl_rate = Some(n as f64 / r.speech_s);
    }
    r
}

pub fn median_of(v: &[f64], n: usize, min: usize) -> Option<f64> {
    let tail = &v[v.len().saturating_sub(n)..];
    if tail.len() < min {
        return None;
    }
    let mut s = tail.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    Some(if s.len() % 2 == 1 { s[s.len() / 2] } else { 0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2]) })
}
