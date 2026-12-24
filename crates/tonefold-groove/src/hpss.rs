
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_median_matches_naive() {
        fn check<const W: usize>(x: &[f32]) {
            let mut got = vec![0f32; x.len() + 1 - W];
            running_median::<W>(x, |i, v| got[i] = v);
            for (i, g) in got.iter().enumerate() {
                let mut w = x[i..i + W].to_vec();
                w.sort_by(|a, b| a.total_cmp(b));
                assert_eq!(*g, w[W / 2], "W={W} i={i}");
            }
        }
        let mut s = 7u32;
        let x: Vec<f32> = (0..400).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 8) % 50) as f32 }).collect();
        check::<3>(&x);
        check::<11>(&x);
        check::<17>(&x);
        check::<11>(&vec![1.0; 50]);
        check::<11>(&(0..60).map(|i| i as f32).collect::<Vec<_>>());
        check::<11>(&(0..60).map(|i| -(i as f32)).collect::<Vec<_>>());
    }

    #[test]
    fn matches_naive_definition() {
        let (t, nm) = (90, 128);
        let mut s = 11u32;
        let data: Vec<f32> = (0..t * nm).map(|i| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 8) as f32 / 16777216.0) * 3.0 + if i % nm < 6 { 2.0 } else { 0.0 } }).collect();
        let m = LogMel { fps: 50.0, n_mels: nm, data };
        let lin: Vec<f64> = m.data.iter().map(|v| (*v as f64).exp_m1() * 1e-3).collect();
        let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] };
        let (mut ep, mut tot) = (0f64, 0f64);
        for j in 0..t {
            for k in 0..nm {
                let mut hv: Vec<f64> = (0..T_KERNEL as isize).map(|d| lin[reflect(j as isize + d - 5, t) * nm + k]).collect();
                let mut pv: Vec<f64> = (0..F_KERNEL as isize).map(|d| lin[j * nm + reflect(k as isize + d - 8, nm)]).collect();
                let (h, p, x) = (med(&mut hv), med(&mut pv), lin[j * nm + k]);
                let mp = p * p / (p * p + 4.0 * h * h);
                ep += (mp * x).powi(2);
                tot += x * x;
            }
        }
        let got = hpss(&m).perc_share;
        assert!((got - ep / tot).abs() < 1e-4, "{got} vs {}", ep / tot);
    }

    #[test]
    fn separates_tone_from_clicks() {
        let (t, nm) = (400, 128);
        let mut data = vec![0f32; t * nm];
        for f in 0..t {
            for k in 0..nm {
                data[f * nm + k] = if k == 40 { 3.0 } else { 0.05 };
                if f % 25 == 0 && k != 40 { data[f * nm + k] += 2.0; }
            }
        }
        let h = hpss(&LogMel { fps: 50.0, n_mels: nm, data });
        let click_rows: f32 = (0..t).filter(|f| f % 25 == 0 && *f > 10 && *f < t - 10).map(|f| h.perc[f] / (h.perc[f] + h.harm[f] + h.resid[f])).sum::<f32>() / 14.0;
        let tone_rows: f32 = (10..390).filter(|f| f % 25 > 3 && f % 25 < 22).map(|f| h.harm[f] / (h.perc[f] + h.harm[f] + h.resid[f])).sum::<f32>() / 300.0;
        assert!(click_rows > 0.6, "click perc fraction {click_rows}");
        assert!(tone_rows > 0.6, "tone harm fraction {tone_rows}");
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    #[ignore]
    fn full() {
        let (t, nm) = (7500usize, 128usize);
        let mut s = 1u32;
        let data: Vec<f32> = (0..t * nm).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / 16777216.0 * 4.0 }).collect();
        let m = LogMel { fps: 50.0, n_mels: nm, data };
        for _ in 0..4 {
            let t0 = std::time::Instant::now();
            let h = hpss(&m);
            println!("full {:.2} ms share {}", t0.elapsed().as_secs_f64() * 1e3, h.perc_share);
        }
    }
}
