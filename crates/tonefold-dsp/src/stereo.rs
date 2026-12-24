
use crate::kweight::{chain, Biquad};

#[derive(Debug, Clone, Copy)]
pub struct Stereo {
    pub correlation: f64,
    pub correlation_min: f64,
    pub side_mid_db: f64,
    pub balance_db: f64,
    pub low_correlation: f64,
    pub low_side_mid_db: f64,
}

fn lr4_lowpass(fs: f64, f0: f64) -> [Biquad; 2] {
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let k = libm::tan(core::f64::consts::PI * f0 / fs);
    let norm = 1.0 / (1.0 + k / q + k * k);
    let s = Biquad::new([k * k * norm, 2.0 * k * k * norm, k * k * norm], [2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm]);
    [s.clone(), s]
}

fn db(num: f64, den: f64) -> f64 {
    if num > 0.0 && den > 0.0 { 10.0 * libm::log10(num / den) } else { f64::NAN }
}

fn corr(ll: f64, rr: f64, lr: f64) -> f64 {
    if ll > 0.0 && rr > 0.0 { lr / libm::sqrt(ll * rr) } else { f64::NAN }
}

#[derive(Default, Clone, Copy)]
struct Sums {
    s: [f64; 10],
    cmin: f64,
}

pub fn analyze(l: &[f32], r: &[f32], fs: u32) -> Stereo {
    let win = (fs as usize * 4) / 10;
    let chunk = win * 25;
    let warm = fs as usize;
    let parts = crate::par::map_chunks(l.len().div_ceil(chunk), |c| {
        let (first, last) = (c * chunk, ((c + 1) * chunk).min(l.len()));
        let mut lp_l = lr4_lowpass(fs as f64, 120.0);
        let mut lp_r = lr4_lowpass(fs as f64, 120.0);
        for i in first.saturating_sub(warm)..first {
            chain(&mut lp_l, l[i] as f64);
            chain(&mut lp_r, r[i] as f64);
        }
        let mut t = Sums { s: [0.0; 10], cmin: f64::INFINITY };
        let (mut wl, mut wr, mut wlr) = (0.0, 0.0, 0.0);
        for i in first..last {
            let (x, y) = (l[i] as f64, r[i] as f64);
            let (m, sd) = ((x + y) * 0.5, (x - y) * 0.5);
            let (lx, ly) = (chain(&mut lp_l, x), chain(&mut lp_r, y));
            let (bm, bs) = ((lx + ly) * 0.5, (lx - ly) * 0.5);
            for (a, v) in t.s.iter_mut().zip([x * x, y * y, x * y, m * m, sd * sd, lx * lx, ly * ly, lx * ly, bm * bm, bs * bs]) {
                *a += v;
            }
            wl += x * x;
            wr += y * y;
            wlr += x * y;
            if (i + 1) % win == 0 {
                let cc = corr(wl, wr, wlr);
                if cc.is_finite() && wl + wr > 1e-8 * win as f64 {
                    t.cmin = t.cmin.min(cc);
                }
                (wl, wr, wlr) = (0.0, 0.0, 0.0);
            }
        }
        t
    });
    let mut t = Sums { s: [0.0; 10], cmin: f64::INFINITY };
    for p in &parts {
        for (a, v) in t.s.iter_mut().zip(p.s) {
            *a += v;
        }
        t.cmin = t.cmin.min(p.cmin);
    }
    let s = t.s;
    Stereo {
        correlation: corr(s[0], s[1], s[2]),
        correlation_min: if t.cmin.is_finite() { t.cmin } else { f64::NAN },
        side_mid_db: db(s[4], s[3]),
        balance_db: db(s[0], s[1]),
        low_correlation: corr(s[5], s[6], s[7]),
        low_side_mid_db: db(s[9], s[8]),
    }
}
