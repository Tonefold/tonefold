
use tonefold_dsp::{par::map_chunks, pyramid::LogMel};

pub const BETA: f32 = 2.0;
pub const T_KERNEL: usize = 11;
pub const F_KERNEL: usize = 17;
const CH: usize = 64;

#[derive(Debug, Clone, Default)]
pub struct Hpss {
    pub perc: Vec<f32>,
    pub harm: Vec<f32>,
    pub resid: Vec<f32>,
    pub perc_share: f64,
    pub harm_share: f64,
    pub perc_spec: Vec<f32>,
    pub n_mels: usize,
}

pub(crate) fn running_median<const W: usize>(src: &[f32], mut put: impl FnMut(usize, f32)) {
    let count = src.len() + 1 - W;
    let mut w = [0f32; W];
    w.copy_from_slice(&src[..W]);
    w.sort_by(|a, b| a.total_cmp(b));
    for i in 0..count {
        put(i, w[W / 2]);
        if i + 1 < count {
            let (out, inn) = (src[i], src[i + W]);
            if inn > out {
                let po = w.iter().filter(|&&v| v < out).count();
                let pi = w.iter().filter(|&&v| v < inn).count() - 1;
                w.copy_within(po + 1..=pi, po);
                w[pi] = inn;
            } else if inn < out {
                let po = w.iter().filter(|&&v| v < out).count();
                let pi = w.iter().filter(|&&v| v < inn).count();
                w.copy_within(pi..po, pi + 1);
                w[pi] = inn;
            }
        }
    }
}

fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    (if i < 0 { -i - 1 } else if i >= n { 2 * n - 1 - i } else { i }).clamp(0, n - 1) as usize
}

pub fn hpss(m: &LogMel) -> Hpss {
    let (t, nm) = (m.frames(), m.n_mels);
    let (ht, hf) = (T_KERNEL / 2, F_KERNEL / 2);
    let parts = map_chunks(t.div_ceil(CH), |c| {
        let (a, b) = (c * CH, ((c + 1) * CH).min(t));
        let n = b - a;
        let stride = n + T_KERNEL - 1;
        let mut lin = vec![0f32; stride * nm];
        for j in 0..stride {
            let row = m.row(reflect((a + j) as isize - ht as isize, t));
            for k in 0..nm {
                lin[j * nm + k] = libm::expm1f(row[k]) * 1e-3;
            }
        }
        let mut col = vec![0f32; nm * stride];
        for j in 0..stride {
            for k in 0..nm {
                col[k * stride + j] = lin[j * nm + k];
            }
        }
        let mut hm = vec![0f32; nm * n];
        for k in 0..nm {
            running_median::<T_KERNEL>(&col[k * stride..(k + 1) * stride], |j, v| hm[k * n + j] = v);
        }
        let (mut spec, mut e) = (vec![0f32; n * nm], Vec::with_capacity(n));
        let (mut pm, mut pad) = (vec![0f32; nm], vec![0f32; nm + F_KERNEL - 1]);
        for j in 0..n {
            let row = &lin[(j + ht) * nm..(j + ht + 1) * nm];
            for (i, p) in pad.iter_mut().enumerate() {
                *p = row[reflect(i as isize - hf as isize, nm)];
            }
            running_median::<F_KERNEL>(&pad, |i, v| pm[i] = v);
            let (mut tot, mut ep, mut eh) = (0f32, 0f32, 0f32);
            for k in 0..nm {
                let (x, p, h) = (row[k], pm[k], hm[k * n + j]);
                let (p2, h2, x2) = (p * p, h * h, x * x);
                let mp = p2 / (p2 + BETA * BETA * h2 + 1e-30);
                let mh = h2 / (h2 + BETA * BETA * p2 + 1e-30);
                spec[j * nm + k] = mp * x;
                tot += x2;
                ep += mp * mp * x2;
                eh += mh * mh * x2;
            }
            e.push([ep, eh, (tot - ep - eh).max(0.0)]);
        }
        (e, spec)
    });
    let (mut perc, mut harm, mut resid, mut spec) = (Vec::with_capacity(t), Vec::with_capacity(t), Vec::with_capacity(t), Vec::with_capacity(t * nm));
    let (mut sp, mut sh, mut st) = (0f64, 0f64, 0f64);
    for (e, s) in parts {
        for [p, h, r] in e {
            (perc.push(p), harm.push(h), resid.push(r));
            (sp, sh, st) = (sp + p as f64, sh + h as f64, st + (p + h + r) as f64);
        }
        spec.extend(s);
    }
    let share = |x: f64| if st > 0.0 { x / st } else { 0.0 };
    Hpss { perc, harm, resid, perc_share: share(sp), harm_share: share(sh), perc_spec: spec, n_mels: nm }
}
