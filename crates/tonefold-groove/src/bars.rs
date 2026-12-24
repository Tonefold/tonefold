
use crate::{band, band_flux, mel_centres};
use tonefold_dsp::{pyramid::LogMel, rhythm::Rhythm};

pub const BAR_GATE: f64 = 0.2;
const W: [f64; 4] = [1.0, 0.5, 0.25, 1.0];
const SHUFFLES: usize = 64;

#[derive(Debug, Clone)]
pub struct Grid {
    pub beats_s: Vec<f64>,
    pub downbeat_beats: Vec<usize>,
    pub beats_per_bar: usize,
    pub bar_conf: f64,
    pub source: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct Evidence {
    pub z: [f64; 5],
    pub phase: usize,
    pub profile: Vec<f64>,
}

fn contrast(g: &[f64], mm: usize, p: usize) -> (f64, Vec<f64>) {
    let (mut s, mut c) = (vec![0f64; mm], vec![0f64; mm]);
    for (i, v) in g.iter().enumerate() {
        let j = (i + mm - p % mm) % mm;
        s[j] += v;
        c[j] += 1.0;
    }
    let mu: Vec<f64> = s.iter().zip(&c).map(|(a, b)| a / b.max(1.0)).collect();
    (mu[0] - mu[1..].iter().sum::<f64>() / (mm - 1) as f64, mu)
}

fn beat_accents(m: &LogMel, beats: &[usize]) -> Vec<f64> {
    let c = mel_centres(m.n_mels);
    let fl = [band_flux(m, band(&c, 0.0, 150.0)), band_flux(m, band(&c, 150.0, 2000.0)), band_flux(m, band(&c, 2000.0, 1e9))];
    let n = beats.len();
    let mut f = vec![vec![0f64; n]; 4];
    for (i, &b) in beats.iter().enumerate() {
        for (k, s) in fl.iter().enumerate() {
            f[k][i] = (b.saturating_sub(1)..(b + 2).min(s.len())).map(|t| s[t] as f64).fold(0.0, f64::max);
        }
    }
    let avg: Vec<Vec<f64>> = beats.windows(2).map(|w| (0..m.n_mels).map(|k| (w[0]..w[1]).map(|t| m.row(t)[k] as f64).sum::<f64>() / (w[1] - w[0]).max(1) as f64).collect()).collect();
    for i in 1..avg.len() {
        f[3][i] = avg[i].iter().zip(&avg[i - 1]).map(|(a, b)| (a - b).abs()).sum::<f64>() / m.n_mels as f64;
    }
    let mean3 = f[3][1..n - 1].iter().sum::<f64>() / (n - 2) as f64;
    (f[3][0], f[3][n - 1]) = (mean3, mean3);
    let mut g = vec![0f64; n];
    for (k, fk) in f.iter().enumerate() {
        let mean = fk.iter().sum::<f64>() / n as f64;
        let sd = libm::sqrt(fk.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).max(1e-9);
        for i in 0..n {
            g[i] += W[k] * (fk[i] - mean) / sd;
        }
    }
    g
}

pub fn decide(g: &[f64]) -> (usize, usize, f64, Evidence) {
    let mut rng = 0x2545_F491u32;
    let mut null: [Vec<f64>; 5] = Default::default();
    let mut sh = g.to_vec();
    for _ in 0..SHUFFLES {
        for i in (1..sh.len()).rev() {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            sh.swap(i, (rng >> 8) as usize % (i + 1));
        }
        for mm in 2..=4 {
            null[mm].push((0..mm).map(|p| contrast(&sh, mm, p).0).fold(f64::NEG_INFINITY, f64::max));
        }
    }
    let (mut z, mut sd) = ([0f64; 5], [1f64; 5]);
    let mut scores: [Vec<f64>; 5] = Default::default();
    for mm in 2..=4 {
        let n = &null[mm];
        let mean = n.iter().sum::<f64>() / n.len() as f64;
        sd[mm] = libm::sqrt(n.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n.len() as f64).max(1e-9);
        scores[mm] = (0..mm).map(|p| contrast(g, mm, p).0).collect();
        z[mm] = (scores[mm].iter().cloned().fold(f64::NEG_INFINITY, f64::max) - mean) / sd[mm];
    }
    let duple = if z[4] >= 0.5 * z[2] { 4 } else { 2 };
    let mm = if z[3] > z[duple] { 3 } else { duple };
    let alt = if mm == 3 { z[2].max(z[4]) } else { z[3] };
    let mut order: Vec<usize> = (0..mm).collect();
    order.sort_by(|a, b| scores[mm][*b].total_cmp(&scores[mm][*a]));
    let (p, margin) = (order[0], (scores[mm][order[0]] - scores[mm][order[1]]) / sd[mm]);
    let conf = (margin / 4.0).clamp(0.0, 1.0) * ((z[mm] - 2.0) / 3.0).clamp(0.0, 1.0) * (0.5 + (z[mm] - alt) / 6.0).clamp(0.0, 1.0);
    let profile = contrast(g, mm, p).1;
    (mm, p, conf, Evidence { z, phase: p, profile })
}

pub fn bars(m: &LogMel, r: &Rhythm) -> Grid {
    bars_with_evidence(m, r).0
}

pub fn bars_with_evidence(m: &LogMel, r: &Rhythm) -> (Grid, Evidence) {
    let beats_s: Vec<f64> = r.beats.iter().map(|&b| b as f64 / m.fps).collect();
    if r.beats.len() < 16 {
        return (Grid { beats_s, downbeat_beats: vec![], beats_per_bar: 0, bar_conf: 0.0, source: "dsp" }, Evidence::default());
    }
    let (mm, p, conf, ev) = decide(&beat_accents(m, &r.beats));
    let downbeat_beats = if conf >= BAR_GATE { (p..beats_s.len()).step_by(mm).collect() } else { vec![] };
    (Grid { beats_s, downbeat_beats, beats_per_bar: mm, bar_conf: conf, source: "dsp" }, ev)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u32) -> f64 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (*s >> 8) as f64 / (1u32 << 24) as f64 - 0.5
    }

    #[test]
    fn accent_series_meter_and_phase() {
        let mut s = 1;
        for (mm, ph) in [(4usize, 1usize), (3, 2), (4, 3), (3, 0)] {
            let g: Vec<f64> = (0..160).map(|i| if i % mm == ph { 1.5 } else { 0.0 } + lcg(&mut s)).collect();
            let (m, p, conf, ev) = decide(&g);
            assert_eq!((m, p), (mm, ph), "{ev:?}");
            assert!(conf > 0.5, "conf {conf}");
        }
    }

    #[test]
    fn noise_is_gated() {
        let mut s = 99;
        let mut above = 0;
        for _ in 0..100 {
            let g: Vec<f64> = (0..160).map(|_| lcg(&mut s)).collect();
            if decide(&g).2 >= BAR_GATE { above += 1; }
        }
        assert!(above <= 5, "{above}/100 noise tracks passed the gate");
    }

    #[test]
    fn click_accent_audio() {
        use crate::synth::*;
        for (mm, lead) in [(4usize, 1usize), (3, 2), (4, 3), (3, 1)] {
            let (spb, nb) = (0.5, 120usize);
            let mut x = vec![0f32; (FS * (spb * nb as f64 + 1.0)) as usize];
            let mut rng = Lcg(3);
            for v in x.iter_mut() { *v = rng.next() * 0.002; }
            for k in 0..nb {
                let t = 0.5 + k as f64 * spb;
                let down = (k + lead) % mm == 0;
                add(&mut x, t, 'C', if down { 1.0 } else { 0.45 }, &mut rng);
                if down { add(&mut x, t, 'K', 0.8, &mut rng); }
            }
            let (m, r) = pipeline(&x);
            let (g, ev) = bars_with_evidence(&m, &r);
            let true_down = |t: f64| (0..nb).filter(|k| (k + lead) % mm == 0).any(|k| (0.5 + k as f64 * spb - t).abs() < 0.07 + 0.04);
            let hit = g.downbeat_beats.iter().filter(|&&i| true_down(g.beats_s[i])).count();
            println!("M={mm} lead={lead}: got M={} conf {:.2} z {:?} downbeats {} on-true {hit}", g.beats_per_bar, g.bar_conf, ev.z, g.downbeat_beats.len());
            assert_eq!(g.beats_per_bar, mm);
            assert!(g.bar_conf >= BAR_GATE && !g.downbeat_beats.is_empty());
            assert!(hit as f64 >= 0.9 * g.downbeat_beats.len() as f64, "phase wrong: {hit}/{}", g.downbeat_beats.len());
        }
    }
}
