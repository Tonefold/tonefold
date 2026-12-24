
use crate::drums::Streams;

const R: usize = 48;
pub const SCOPE: &str = "validated on jazz ride / GTZAN-rhythm style material only";

#[derive(Debug, Clone)]
pub struct Swing {
    pub ratio: f64,
    pub conf: f64,
    pub level: &'static str,
    pub ratio_8th: f64,
    pub conf_8th: f64,
    pub ratio_16th: f64,
    pub conf_16th: f64,
    pub scope: &'static str,
}

fn resample(s: &[f32], bt: &[f64]) -> Vec<f64> {
    let at = |p: f64| {
        let p = p.clamp(0.0, (s.len() - 1) as f64);
        let (i, f) = (p as usize, p - p.floor());
        let j = (i + 1).min(s.len() - 1);
        s[i] as f64 * (1.0 - f) + s[j] as f64 * f
    };
    bt.windows(2).flat_map(|w| (0..R).map(move |r| w[0] + (w[1] - w[0]) * r as f64 / R as f64)).map(at).collect()
}

fn acf(x: &[f64], max_lag: usize) -> Vec<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let c: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let a: Vec<f64> = (0..=max_lag).map(|l| c[l..].iter().zip(&c).map(|(p, q)| p * q).sum::<f64>() / (c.len() - l) as f64).collect();
    let a0 = a[0].max(1e-12);
    a.iter().map(|v| v / a0).collect()
}

fn level(a: &[f64], u: usize) -> (f64, f64) {
    let (lo, hi) = (u / 2, (u as f64 * 0.8) as usize);
    let f: Vec<f64> = (lo..=hi).map(|l| a[l] + a[u - l]).collect();
    let (k, pk) = f.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    let kk = if k > 0 && k + 1 < f.len() {
        let d = f[k - 1] - 2.0 * f[k] + f[k + 1];
        if d.abs() < 1e-12 { k as f64 } else { k as f64 + (0.5 * (f[k - 1] - f[k + 1]) / d).clamp(-0.5, 0.5) }
    } else {
        k as f64
    };
    let lam = (lo as f64 + kk) / u as f64;
    let rival = (0..f.len()).filter(|&i| i.abs_diff(k) >= 3 && (i == 0 || f[i] >= f[i - 1]) && (i + 1 == f.len() || f[i] >= f[i + 1])).map(|i| f[i]).fold(0.0, f64::max);
    let strength = if a[R] > 0.0 { (pk / a[R]).clamp(0.0, 1.0) } else { 0.0 };
    let conf = if pk > 0.0 && k + 1 < f.len() { ((pk - rival) / pk).clamp(0.0, 1.0) * strength } else { 0.0 };
    (lam / (1.0 - lam), conf)
}

pub fn swing(st: &Streams, bt: &[f64]) -> Swing {
    let none = Swing { ratio: f64::NAN, conf: 0.0, level: "none", ratio_8th: f64::NAN, conf_8th: 0.0, ratio_16th: f64::NAN, conf_16th: 0.0, scope: SCOPE };
    if bt.len() < 16 || st.all.len() < 8 {
        return none;
    }
    let hat_ok = st.hat.iter().cloned().fold(0f32, f32::max) > 0.05;
    let a8 = acf(&resample(&st.all, bt), R);
    let a16 = acf(&resample(if hat_ok { &st.hat } else { &st.all }, bt), R);
    let ((r8, c8), (r16, c16)) = (level(&a8, R), level(&a16, R / 2));
    let (ratio, conf, lv) = if c16 > c8 { (r16, c16, "16th") } else { (r8, c8, "8th") };
    Swing { ratio, conf, level: lv, ratio_8th: r8, conf_8th: c8, ratio_16th: r16, conf_16th: c16, scope: SCOPE }
}

#[cfg(test)]
mod tests {
    use crate::{analyze, drums::tests::groove_audio, synth::*};

    fn ratio(sw: f64) -> crate::swing::Swing {
        let x = groove_audio(110.0, 14, 0.0, sw, false);
        let (m, r) = pipeline(&x);
        analyze(&m, &r, None).swing
    }

    #[test]
    fn straight_reads_one_and_triplet_reads_two() {
        let (s1, s2) = (ratio(1.0), ratio(2.0));
        println!("straight {s1:?}\nswung {s2:?}");
        assert!((s1.ratio_8th - 1.0).abs() < 0.1, "straight 8th {}", s1.ratio_8th);
        assert!((s2.ratio_8th - 2.0).abs() < 0.2, "swung 8th {}", s2.ratio_8th);
        assert!(s2.conf_8th > 0.3 && s1.conf_8th > 0.3);
    }
}
