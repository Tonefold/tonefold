
use crate::curves::mel_centres;
use crate::grid::{absorb_short_runs, mean, Grid};
use tonefold_dsp::{par::map_chunks, pyramid::LogMel};

pub const EXPERIMENTAL: &str = "experimental: tree model fitted on Jamendo (74% held-out), biased to acoustic/indie music";
pub const THRESHOLD: f32 = 0.5;
pub const MIN_RUN_BARS: usize = 2;
pub const WIN_MIN_S: f64 = 2.0;
const LAG: isize = 3;
const VV_FRAMES: usize = 11;

#[derive(Clone, Debug, Default)]
pub struct Vocal {
    pub experimental: &'static str,
    pub likelihood: Vec<f32>,
    pub vocal_share: f32,
    pub first_entry: Option<usize>,
    pub features: Vec<[f32; 5]>,
    pub cepstral: Vec<[f32; 2 * NC]>,
}

#[derive(Clone, Copy, Default)]
struct Frame {
    lag: f32,
    flat: [f32; 2],
    contr: f32,
    mf: [f32; 5],
    mc: [f32; NC],
}

pub const NC: usize = 20;

fn bins(fc: &[f64], lo: f64, hi: f64) -> std::ops::Range<usize> {
    fc.iter().position(|&f| f >= lo).unwrap_or(fc.len())..fc.iter().position(|&f| f >= hi).unwrap_or(fc.len())
}

fn frames(mel: &LogMel) -> Vec<Frame> {
    let f = (mel.fps / 10.0).round().max(1.0) as usize;
    let nf = mel.frames() / f;
    let m = mel.n_mels;
    let fc = mel_centres(m);
    let (rf, r1, r2, rc) = (bins(&fc, 500.0, 5000.0), bins(&fc, 200.0, 1000.0), bins(&fc, 1000.0, 4000.0), bins(&fc, 200.0, 4000.0));
    let dct_c: Vec<f32> = (1..=NC).flat_map(|k| (0..m).map(move |j| libm::cos(core::f64::consts::PI * k as f64 / m as f64 * (j as f64 + 0.5)) as f32)).collect();
    let dct: Vec<f32> = (1..=5).flat_map(|k| (0..m).map(move |j| libm::cos(core::f64::consts::PI * k as f64 * (j as f64 + 0.5) / m as f64) as f32)).collect();
    let spec = |t: usize| -> Vec<f32> {
        let mut s = vec![0f32; m];
        for i in t * f..(t + 1) * f {
            s.iter_mut().zip(mel.row(i)).for_each(|(a, b)| *a += b / f as f32);
        }
        s
    };
    const CH: usize = 128;
    map_chunks(nf.div_ceil(CH), |c| {
        let (a, b) = (c * CH, ((c + 1) * CH).min(nf));
        let mut out = Vec::with_capacity(b - a);
        let mut cur = spec(a);
        for t in a..b {
            let nxt = if t + 1 < nf { spec(t + 1) } else { cur.clone() };
            let mut fr = Frame::default();
            let centred = |s: &[f32]| {
                let mu = mean(&s[rf.clone()]);
                s[rf.clone()].iter().map(|x| x - mu).collect::<Vec<f32>>()
            };
            let (x, y) = (centred(&cur), centred(&nxt));
            let (nx, ny) = (libm::sqrtf(x.iter().map(|v| v * v).sum()), libm::sqrtf(y.iter().map(|v| v * v).sum()));
            if nx * ny > 1e-6 && t + 1 < nf {
                let n = x.len() as isize;
                let cc: Vec<f32> = (-LAG..=LAG).map(|l| (0..n).filter(|&i| i + l >= 0 && i + l < n).map(|i| x[(i + l) as usize] * y[i as usize]).sum::<f32>()).collect();
                let k = (0..cc.len()).max_by(|&p, &q| cc[p].total_cmp(&cc[q]).then(q.cmp(&p))).unwrap();
                let mut lag = k as f32 - LAG as f32;
                if k > 0 && k + 1 < cc.len() {
                    let d = cc[k - 1] - 2.0 * cc[k] + cc[k + 1];
                    if d < -1e-9 {
                        lag += 0.5 * (cc[k - 1] - cc[k + 1]) / d;
                    }
                }
                fr.lag = lag;
            }
            for (i, r) in [&r1, &r2].into_iter().enumerate() {
                let u: Vec<f32> = cur[r.clone()].iter().map(|v| libm::expf(*v) - 1.0 + 1e-3).collect();
                let lg = u.iter().map(|v| libm::logf(*v)).sum::<f32>() / u.len().max(1) as f32;
                fr.flat[i] = libm::expf(lg) / mean(&u).max(1e-9);
            }
            let band = &cur[rc.clone()];
            fr.contr = band.iter().copied().fold(0.0, f32::max) - mean(band);
            for k in 0..5 {
                fr.mf[k] = dct[k * m..(k + 1) * m].iter().zip(&cur).map(|(p, q)| p * q).sum::<f32>() / 8.0;
            }
            for k in 0..NC {
                fr.mc[k] = dct_c[k * m..(k + 1) * m].iter().zip(&cur).map(|(p, q)| p * q).sum::<f32>() / m as f32;
            }
            out.push(fr);
            cur = nxt;
        }
        out
    })
    .concat()
}

fn vocal_variance(fr: &[Frame]) -> Vec<f32> {
    let n = fr.len();
    (0..n)
        .map(|t| {
            let (a, b) = (t.saturating_sub(VV_FRAMES / 2), (t + VV_FRAMES / 2 + 1).min(n));
            let c = (b - a) as f32;
            (0..5)
                .map(|k| {
                    let m = fr[a..b].iter().map(|f| f.mf[k]).sum::<f32>() / c;
                    fr[a..b].iter().map(|f| (f.mf[k] - m) * (f.mf[k] - m)).sum::<f32>() / c
                })
                .sum::<f32>()
                / 5.0
        })
        .collect()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

pub fn score(f: &[f32; 5], c: &[f32; 2 * NC]) -> f32 {
    let mut x = [0f32; 45];
    x[..5].copy_from_slice(f);
    x[5..].copy_from_slice(c);
    crate::vocal_model::probability(&x)
}

fn cepstral(fr: &[Frame], a: usize, b: usize) -> [f32; 2 * NC] {
    let n = (b - a) as f32;
    let mut out = [0f32; 2 * NC];
    for k in 0..NC {
        let m = fr[a..b].iter().map(|f| f.mc[k]).sum::<f32>() / n;
        out[k] = m;
        out[NC + k] = libm::sqrtf(fr[a..b].iter().map(|f| (f.mc[k] - m) * (f.mc[k] - m)).sum::<f32>() / n);
    }
    out
}

fn window(fr: &[Frame], vv: &[f32], a: usize, b: usize) -> [f32; 5] {
    let n = (b - a) as f32;
    let lm = fr[a..b].iter().map(|f| f.lag).sum::<f32>() / n;
    [
        fr[a..b].iter().map(|f| (f.lag - lm) * (f.lag - lm)).sum::<f32>() / n,
        fr[a..b].iter().map(|f| f.flat[0]).sum::<f32>() / n,
        fr[a..b].iter().map(|f| f.flat[1]).sum::<f32>() / n,
        fr[a..b].iter().map(|f| f.contr).sum::<f32>() / n,
        mean(&vv[a..b]),
    ]
}

pub fn analyze(mel: &LogMel, g: &Grid) -> Vocal {
    let fr = frames(mel);
    if fr.len() < 4 || g.is_empty() {
        return Vocal { experimental: EXPERIMENTAL, ..Vocal::default() };
    }
    let vv = vocal_variance(&fr);
    let n = fr.len();
    let (features, cep): (Vec<[f32; 5]>, Vec<[f32; 2 * NC]>) = (0..g.len())
        .map(|k| {
            let (c, half) = (0.5 * (g.start(k) + g.end(k)), 0.5 * (g.end(k) - g.start(k)).max(WIN_MIN_S));
            let a = (((c - half) * 10.0).round().max(0.0) as usize).min(n - 1);
            let b = (((c + half) * 10.0).round() as usize).clamp(a + 1, n);
            (window(&fr, &vv, a, b), cepstral(&fr, a, b))
        })
        .unzip();
    let likelihood: Vec<f32> = features.iter().zip(&cep).map(|(f, c)| score(f, c)).collect();
    let share = likelihood.iter().filter(|&&p| p > THRESHOLD).count() as f32 / likelihood.len() as f32;
    let st = states(&likelihood, g);
    let first = (0..st.len()).find(|&k| st[k] && (k == 0 || !st[k - 1]));
    Vocal { experimental: EXPERIMENTAL, likelihood, vocal_share: share, first_entry: first, features, cepstral: cep }
}

pub(crate) fn states(p: &[f32], g: &Grid) -> Vec<bool> {
    let mut st: Vec<bool> = p.iter().map(|&x| x > THRESHOLD).collect();
    absorb_short_runs(&mut st, MIN_RUN_BARS * g.ubar);
    st
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::events::{self, Kind};
    use tonefold_dsp::pyramid::log_mel;

    pub const FS: f64 = 22050.0;
    const TAU: f64 = core::f64::consts::TAU;

    fn lcg(s: &mut u32) -> f64 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (*s >> 8) as f64 / (1u32 << 24) as f64 - 0.5
    }

    pub fn voice(secs: f64) -> Vec<f32> {
        let n = (FS * secs) as usize;
        let (mut ph, mut out) = ([0f64; 24], vec![0f32; n]);
        for i in 0..n {
            let t = i as f64 / FS;
            let note = [220.0, 247.0, 262.0, 294.0, 262.0, 247.0][((t / 0.5) as usize) % 6];
            let f0 = note * libm::pow(2.0, 0.6 * libm::sin(TAU * 5.5 * t) / 12.0 + 0.3 * libm::sin(TAU * 0.9 * t) / 12.0);
            let vowel = (t / 1.0) as usize % 2;
            let (f1, f2) = if vowel == 0 { (700.0, 1200.0) } else { (330.0, 2300.0) };
            let mut s = 0.0;
            for h in 1..24 {
                let f = f0 * h as f64;
                ph[h] += TAU * f / FS;
                let env = libm::exp(-0.5 * libm::pow((f - f1) / 120.0, 2.0)) + 0.6 * libm::exp(-0.5 * libm::pow((f - f2) / 200.0, 2.0)) + 0.05 / h as f64;
                s += env * libm::sin(ph[h]);
            }
            out[i] = (0.1 * s) as f32;
        }
        out
    }

    pub fn organ(secs: f64) -> Vec<f32> {
        (0..(FS * secs) as usize).map(|i| {
            let t = i as f64 / FS;
            (0..8).map(|h| (1.0 / (1.0 + h as f64)) * (libm::sin(TAU * 220.0 * (h + 1) as f64 * t) + libm::sin(TAU * 277.2 * (h + 1) as f64 * t))).sum::<f64>() as f32 * 0.06
        }).collect()
    }

    pub fn noise(secs: f64) -> Vec<f32> {
        let mut s = 9u32;
        let (mut a, mut b) = (0.0, 0.0);
        (0..(FS * secs) as usize).map(|_| { let w = lcg(&mut s); b += 0.2 * (w - b); a += 0.2 * (b - a); (a * 0.8) as f32 }).collect()
    }

    pub fn drums(secs: f64) -> Vec<f32> {
        let mut s = 5u32;
        let n = (FS * secs) as usize;
        let mut out = vec![0f32; n];
        let beat = (FS * 0.25) as usize;
        for i in 0..n {
            let p = i % beat;
            let env = libm::exp(-(p as f64) / (FS * 0.03));
            let kick = if (i / beat) % 2 == 0 { libm::sin(TAU * 60.0 * p as f64 / FS) } else { 0.0 };
            out[i] = (env * (0.6 * kick + 0.5 * lcg(&mut s))) as f32;
        }
        out
    }

    fn lik(x: &[f32]) -> (f32, [f32; 5]) {
        let m = log_mel(x, FS);
        let beats: Vec<f64> = (0..(x.len() as f64 / FS / 0.5) as usize).map(|i| i as f64 * 0.5).collect();
        let g = Grid::new(&beats, &(0..beats.len()).step_by(4).collect::<Vec<_>>());
        let v = analyze(&m, &g);
        let k = v.likelihood.len();
        let f = v.features[k / 2];
        (mean(&v.likelihood[1..k - 1]), f)
    }

    #[test]
    fn fitted_model_matches_sklearn() {
        for (x, want) in crate::vocal_model::FIXTURES.iter() {
            let got = crate::vocal_model::probability(x);
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn voice_beats_steady_and_noisy_sources() {
        let (pv, fv) = lik(&voice(24.0));
        let (po, fo) = lik(&organ(24.0));
        let (pn, fnn) = lik(&noise(24.0));
        let (pd, fd) = lik(&drums(24.0));
        eprintln!("voice {pv:.2} {fv:?}\norgan {po:.2} {fo:?}\nnoise {pn:.2} {fnn:?}\ndrums {pd:.2} {fd:?}");
        assert!(pv > 0.5, "voice {pv}");
        assert!(po < 0.5 && pn < 0.5 && pd < 0.5, "organ {po} noise {pn} drums {pd}");
        assert!(pv > po + 0.2 && pv > pn + 0.2 && pv > pd + 0.2);
    }

    #[test]
    fn vocal_in_event_when_voice_enters() {
        let mut x = organ(24.0);
        let v = voice(24.0);
        for i in x.len() / 2..x.len() {
            x[i] = v[i];
        }
        let m = log_mel(&x, FS);
        let beats: Vec<f64> = (0..48).map(|i| i as f64 * 0.5).collect();
        let g = Grid::new(&beats, &(0..48).step_by(4).collect::<Vec<_>>());
        let vo = analyze(&m, &g);
        let ev = events::vocal_events(&vo, &g);
        let e = ev.iter().find(|e| e.kind == Kind::VocalIn).unwrap_or_else(|| panic!("no vocal_in: {:?}", vo.likelihood));
        assert!((e.t - 12.0).abs() <= 4.0, "vocal_in at {} ({:?})", e.t, vo.likelihood);
        assert!(vo.first_entry.is_some() && vo.vocal_share > 0.2 && vo.vocal_share < 0.8);
        assert_eq!(vo.experimental, EXPERIMENTAL);
    }
}
