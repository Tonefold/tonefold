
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
