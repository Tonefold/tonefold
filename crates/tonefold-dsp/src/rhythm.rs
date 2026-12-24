
use crate::pyramid::LogMel;

#[derive(Debug, Clone)]
pub struct Tempo {
    pub bpm: f64,
    pub alternates: Vec<(f64, f64)>,
    pub pulse_clarity: f64,
}

#[derive(Debug, Clone)]
pub struct Rhythm {
    pub fps: f64,
    pub onset: Vec<f32>,
    pub tempo: Tempo,
    pub beats: Vec<usize>,
    pub beat_bpm: f64,
}

pub fn onset_envelope(m: &LogMel) -> Vec<f32> {
    let t = m.frames();
    let mut env = vec![0f32; t];
    for i in 1..t {
        let (a, b) = (m.row(i - 1), m.row(i));
        env[i] = a.iter().zip(b).map(|(p, q)| (q - p).max(0.0)).sum::<f32>() / m.n_mels as f32;
    }
    let mean = env.iter().sum::<f32>() / t.max(1) as f32;
    let var = env.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / t.max(1) as f32;
    let sd = libm::sqrtf(var).max(1e-9);
    env.iter().map(|v| (v - mean) / sd).collect()
}

fn autocorr(x: &[f32], max_lag: usize) -> Vec<f64> {
    let n = x.len();
    let mut ac: Vec<f64> = (0..=max_lag.min(n.saturating_sub(1)))
        .map(|lag| x[lag..].iter().zip(x).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() / (n - lag) as f64)
        .collect();
    let a0 = ac[0].max(1e-12);
    ac.iter_mut().for_each(|v| *v /= a0);
    ac
}

fn refine(ac: &[f64], i: usize) -> f64 {
    if i == 0 || i + 1 >= ac.len() {
        return i as f64;
    }
    let (a, b, c) = (ac[i - 1], ac[i], ac[i + 1]);
    let d = a - 2.0 * b + c;
    if d.abs() < 1e-12 { i as f64 } else { i as f64 + 0.5 * (a - c) / d }
}

#[derive(Clone, Copy, Debug)]
pub struct TempoParams {
    pub mu: f64,
    pub sigma_oct: f64,
    pub w_half: f64,
    pub w_third: f64,
    pub octave_fix: bool,
}

pub const TEMPO_DEFAULT: TempoParams = TempoParams { mu: 120.0, sigma_oct: 1.0, w_half: 0.0, w_third: 0.0, octave_fix: false };

fn interp(ac: &[f64], x: f64) -> f64 {
    if x < 0.0 || x + 1.0 >= ac.len() as f64 {
        return 0.0;
    }
    let (i, f) = (x as usize, x - (x as usize) as f64);
    (ac[i] * (1.0 - f) + ac[i + 1] * f).max(0.0)
}

pub fn tempo(env: &[f32], fps: f64) -> Tempo {
    tempo_with(env, fps, &TEMPO_DEFAULT)
}

pub fn tempo_with(env: &[f32], fps: f64, p: &TempoParams) -> Tempo {
    let (min_lag, max_lag) = ((fps * 60.0 / 240.0).floor() as usize, (fps * 60.0 / 30.0).ceil() as usize);
    let ac = autocorr(env, max_lag * 3);
    if ac.len() < min_lag + 4 {
        return Tempo { bpm: f64::NAN, alternates: vec![], pulse_clarity: 0.0 };
    }
    let prior = |lag: f64| {
        let bpm = 60.0 * fps / lag;
        libm::exp(-0.5 * libm::pow(libm::log2(bpm / p.mu) / p.sigma_oct, 2.0))
    };
    let best = (min_lag.max(2)..=max_lag.min(ac.len() - 2)).filter(|&l| ac[l] >= ac[l - 1] && ac[l] >= ac[l + 1]).max_by(|&a, &b| (ac[a] * prior(a as f64)).total_cmp(&(ac[b] * prior(b as f64))));
    let Some(best) = best else { return Tempo { bpm: f64::NAN, alternates: vec![], pulse_clarity: 0.0 } };
    let lag = refine(&ac, best);
    let clarity = ac[best].clamp(0.0, 1.0);
    let lag_ok = |l: f64| l >= min_lag.max(2) as f64 && l <= max_lag as f64;
    if !p.octave_fix {
        let bpm = 60.0 * fps / lag;
        let mut alternates = Vec::new();
        for (factor, l) in [(2.0, lag / 2.0), (0.5, lag * 2.0)] {
            let li = l.round() as usize;
            if lag_ok(l) && li + 1 < ac.len() && ac[li] >= ac[li - 1] && ac[li] >= ac[li + 1] {
                let rel = ac[li] / ac[best].max(1e-9);
                if rel > 0.5 {
                    alternates.push((bpm * factor, rel));
                }
            }
        }
        return Tempo { bpm, alternates, pulse_clarity: clarity };
    }
    let salience = |l: f64| interp(&ac, l) + p.w_half * (interp(&ac, l / 2.0) + interp(&ac, l * 2.0)) + p.w_third * (interp(&ac, l / 3.0) + interp(&ac, l * 3.0));
    let mut cands: Vec<(f64, f64)> = [1.0, 0.5, 2.0, 2.0 / 3.0, 1.5]
        .iter()
        .map(|f| lag * f)
        .filter(|&l| lag_ok(l))
        .map(|l| {
            let (lo, hi) = (((l * 0.94).floor() as usize).max(2), ((l * 1.06).ceil() as usize).min(ac.len() - 2));
            let k = (lo..=hi).max_by(|&a, &b| ac[a].total_cmp(&ac[b])).unwrap_or(l.round() as usize);
            let lr = refine(&ac, k);
            (lr, salience(lr) * prior(lr))
        })
        .collect();
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (lag, top) = cands[0];
    let bpm = 60.0 * fps / lag;
    let alternates = cands.iter().skip(1).filter(|c| c.1 > 0.6 * top && (c.0 / lag - 1.0).abs() > 0.2).map(|c| (60.0 * fps / c.0, c.1 / top.max(1e-12))).take(2).collect();
    Tempo { bpm, alternates, pulse_clarity: interp(&ac, lag).clamp(0.0, 1.0) }
}

pub fn track_beats(env: &[f32], fps: f64, bpm: f64) -> Vec<usize> {
    if !bpm.is_finite() || env.len() < 4 {
        return Vec::new();
    }
    let period = 60.0 * fps / bpm;
    let sigma = (period / 32.0).max(0.5);
    let w = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = (-w..=w).map(|i| libm::exp(-0.5 * (i as f64 / sigma).powi(2))).collect();
    let n = env.len();
    let local: Vec<f64> = (0..n as isize)
        .map(|t| kernel.iter().enumerate().map(|(k, g)| { let i = t + k as isize - w; if i >= 0 && (i as usize) < n { g * env[i as usize] as f64 } else { 0.0 } }).sum())
        .collect();
    let tightness = 100.0;
    let (lo, hi) = ((period / 2.0).round().max(1.0) as usize, (period * 2.0).round() as usize);
    let mut score = local.clone();
    let mut back = vec![usize::MAX; n];
    for t in 0..n {
        let mut best = (f64::NEG_INFINITY, usize::MAX);
        for d in lo..=hi.min(t) {
            let s = score[t - d] - tightness * libm::pow(libm::log(d as f64 / period), 2.0);
            if s > best.0 {
                best = (s, t - d);
            }
        }
        if best.1 != usize::MAX && best.0 > 0.0 {
            score[t] = local[t] + best.0;
            back[t] = best.1;
        }
    }
    let tail_from = n.saturating_sub(period.round() as usize + 1);
    let mut end = (tail_from..n).max_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap();
    let mut beats = vec![end];
    while back[end] != usize::MAX {
        end = back[end];
        beats.push(end);
    }
    beats.reverse();
    beats
}

pub fn analyze(m: &LogMel) -> Rhythm {
    let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
    let mut lap = crate::sys::Instant::now();
    let mut mark = |n: &str| { if prof { eprintln!("  rhythm.{n} {:.1} ms", lap.elapsed().as_secs_f64() * 1e3); } lap = crate::sys::Instant::now(); };
    let onset = onset_envelope(m);
    mark("onset_envelope");
    let t = tempo(&onset, m.fps);
    mark("tempo");
    let beats = track_beats(&onset, m.fps, t.bpm);
    mark("track_beats");
    let ibis: Vec<f64> = beats.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let mut sorted = ibis.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let beat_bpm = sorted.get(sorted.len() / 2).map_or(f64::NAN, |&med| {
        let ok: Vec<f64> = ibis.iter().copied().filter(|v| (v - med).abs() <= 0.15 * med).collect();
        60.0 * m.fps / (ok.iter().sum::<f64>() / ok.len() as f64)
    });
    Rhythm { fps: m.fps, onset, tempo: t, beats, beat_bpm }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::{decimate2, log_mel};

    #[test]
    fn click_track() {
        for bpm in [90.0, 120.0, 140.0] {
            let fs = 44100.0;
            let spb = 60.0 / bpm * fs;
            let mut x = vec![0f32; (fs * 40.0) as usize];
            let mut t = 0.0;
            while (t as usize) + 400 < x.len() {
                for k in 0..400 {
                    x[t as usize + k] = ((1.0 - k as f32 / 400.0) * libm::sinf(0.3 * k as f32)) * 0.8;
                }
                t += spb;
            }
            let m = log_mel(&decimate2(&x), fs / 2.0);
            let r = analyze(&m);
            let near = |x: f64| (x - bpm).abs() < 1.5;
            assert!(near(r.tempo.bpm) || r.tempo.alternates.iter().any(|a| near(a.0)), "{bpm}: tempo {} alt {:?}", r.tempo.bpm, r.tempo.alternates);
            let octave = |x: f64| near(x) || near(x * 2.0) || near(x / 2.0);
            assert!(octave(r.beat_bpm), "{bpm}: beat bpm {}", r.beat_bpm);
            assert!(r.beats.len() as f64 > 40.0 / (60.0 / bpm) * 0.4, "{bpm}: only {} beats", r.beats.len());
        }
    }
}
