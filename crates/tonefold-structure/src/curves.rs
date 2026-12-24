
use crate::grid::{median, percentile, unit_mean, Grid, Unit};
use tonefold_dsp::{par::map_chunks, pyramid::LogMel};

pub const LOW_HZ: f64 = 250.0;
pub const HIGH_HZ: f64 = 2000.0;
pub const ONSET_Z: f32 = 1.0;
pub const ACTIVITY_LOUD_W: f32 = 0.6;

fn mel_hz(m: f64) -> f64 {
    if m < 15.0 { m * (200.0 / 3.0) } else { 1000.0 * libm::exp((m - 15.0) * (libm::log(6.4) / 27.0)) }
}
fn hz_mel(f: f64) -> f64 {
    if f < 1000.0 { f / (200.0 / 3.0) } else { 15.0 + libm::log(f / 1000.0) / (libm::log(6.4) / 27.0) }
}

pub fn mel_centres(n_mels: usize) -> Vec<f64> {
    let (lo, hi) = (hz_mel(30.0), hz_mel(11_000.0));
    (0..n_mels).map(|i| mel_hz(lo + (hi - lo) * (i + 1) as f64 / (n_mels + 1) as f64)).collect()
}

pub struct FrameSeries {
    pub fps: f64,
    pub band: [Vec<f32>; 3],
    pub centroid: Vec<f32>,
}

impl FrameSeries {
    pub fn new(mel: &LogMel) -> Self {
        let fc = mel_centres(mel.n_mels);
        let cut = |hz: f64| fc.iter().position(|&f| f >= hz).unwrap_or(mel.n_mels);
        let (a, b) = (cut(LOW_HZ), cut(HIGH_HZ));
        let t = mel.frames();
        const CH: usize = 256;
        let rows: Vec<[f32; 4]> = map_chunks(t.div_ceil(CH), |c| {
            (c * CH..((c + 1) * CH).min(t))
                .map(|i| {
                    let (mut p, mut num, mut den) = ([0f32; 3], 0f32, 0f32);
                    for (m, v) in mel.row(i).iter().enumerate() {
                        let x = (libm::expf(*v) - 1.0) * 1e-3;
                        p[(m >= a) as usize + (m >= b) as usize] += x * x;
                        num += x * fc[m] as f32;
                        den += x;
                    }
                    let db = |p: f32| 10.0 * libm::log10f(p + 1e-12);
                    [db(p[0]), db(p[1]), db(p[2]), if den > 1e-9 { num / den } else { 0.0 }]
                })
                .collect::<Vec<_>>()
        })
        .concat();
        FrameSeries { fps: mel.fps, band: [0, 1, 2].map(|k| rows.iter().map(|r| r[k]).collect()), centroid: rows.iter().map(|r| r[3]).collect() }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Curves {
    pub unit: Unit,
    pub t: Vec<f64>,
    pub loud: Vec<f32>,
    pub activity: Vec<f32>,
    pub low: Vec<f32>,
    pub mid: Vec<f32>,
    pub high: Vec<f32>,
    pub bright: Vec<f32>,
    pub density: Vec<f32>,
    pub novelty: Vec<f32>,
}

fn norm01(v: &[f32]) -> Vec<f32> {
    let (lo, hi) = (percentile(v, 0.05), percentile(v, 0.95));
    v.iter().map(|x| ((x - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)).collect()
}

pub fn onset_times(onset: &[f32], fps: f64) -> Vec<f64> {
    (2..onset.len().saturating_sub(2))
        .filter(|&i| onset[i] > ONSET_Z && onset[i] > onset[i - 1] && onset[i] >= onset[i + 1] && onset[i] > onset[i - 2] && onset[i] >= onset[i + 2])
        .map(|i| i as f64 / fps)
        .collect()
}

pub fn build(g: &Grid, fs: &FrameSeries, loud: &crate::grid::Loud, onset: &[f32], beat_novelty: &[f32]) -> Curves {
    let n = g.len();
    if n == 0 {
        return Curves::default();
    }
    let rel = |v: Vec<f32>| {
        let m = median(&v);
        v.into_iter().map(|x| x - m).collect::<Vec<_>>()
    };
    let lo = loud_per_unit(g, loud);
    let [b0, b1, b2] = &fs.band;
    let onsets = onset_times(onset, fs.fps);
    let density: Vec<f32> = (0..n).map(|k| (onsets.partition_point(|&t| t < g.end(k)) - onsets.partition_point(|&t| t < g.start(k))) as f32).collect();
    let (ln, dn) = (norm01(&lo), norm01(&density));
    let novelty = (0..n)
        .map(|k| {
            let (a, b) = (g.beat_of[k], g.beat_of.get(k + 1).copied().unwrap_or(beat_novelty.len()).min(beat_novelty.len()));
            beat_novelty.get(a..b.max(a)).map_or(0.0, |s| s.iter().copied().fold(0.0, f32::max))
        })
        .collect();
    Curves {
        unit: g.unit,
        t: g.t[..n].to_vec(),
        activity: ln.iter().zip(&dn).map(|(l, d)| ACTIVITY_LOUD_W * l + (1.0 - ACTIVITY_LOUD_W) * d).collect(),
        loud: lo,
        low: rel(unit_mean(b0, fs.fps, g)),
        mid: rel(unit_mean(b1, fs.fps, g)),
        high: rel(unit_mean(b2, fs.fps, g)),
        bright: unit_mean(&fs.centroid, fs.fps, g),
        density,
        novelty,
    }
}

pub fn loud_per_unit(g: &Grid, loud: &crate::grid::Loud) -> Vec<f32> {
    (0..g.len()).map(|k| loud.median(g.start(k), g.end(k))).collect()
}
