
const PHASES: usize = 8;
const TAPS: usize = 16;

fn i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..40 {
        term *= q / (k * k) as f64;
        sum += term;
    }
    sum
}

pub struct TruePeak {
    c: [[f32; TAPS]; PHASES],
}

impl Default for TruePeak {
    fn default() -> Self {
        Self::new()
    }
}

impl TruePeak {
    pub fn new() -> Self {
        let beta = 9.0;
        let norm = i0(beta);
        let mut c = [[0f32; TAPS]; PHASES];
        for (p, row) in c.iter_mut().enumerate() {
            let f = p as f64 / PHASES as f64;
            let h: Vec<f64> = (0..TAPS)
                .map(|k| {
                    let t = f - (k as f64 - 7.0);
                    let sinc = if t.abs() < 1e-12 { 1.0 } else { libm::sin(core::f64::consts::PI * t) / (core::f64::consts::PI * t) };
                    let u = t / (TAPS as f64 / 2.0);
                    sinc * i0(beta * libm::sqrt((1.0 - u * u).max(0.0))) / norm
                })
                .collect();
            let s: f64 = h.iter().sum();
            for k in 0..TAPS {
                row[k] = (h[k] / s) as f32;
            }
        }
        Self { c }
    }

    pub fn plane_peaks(&self, x: &[f32], block: usize, first: usize, sample_peak: f32, exact: bool, out: &mut [f32]) {
        let skip_below = if exact { 0.0 } else { 0.5 * sample_peak };
        for (b, o) in out.iter_mut().enumerate() {
            let (s, e) = ((first + b) * block, ((first + b + 1) * block).min(x.len()));
            let mut peak = x[s..e].iter().fold(0f32, |m, v| m.max(v.abs()));
            for m in s.max(7)..e.min(x.len().saturating_sub(9)) {
                if x[m].abs().max(x[m + 1].abs()) < skip_below {
                    continue;
                }
                let w = &x[m - 7..m + 9];
                for row in &self.c[1..] {
                    let mut acc = 0f32;
                    for k in 0..TAPS {
                        acc += row[k] * w[k];
                    }
                    peak = peak.max(acc.abs());
                }
            }
            *o = o.max(peak);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tp_db(x: &[f32]) -> f64 {
        let mut out = [0f32; 1];
        TruePeak::new().plane_peaks(x, x.len(), 0, 1.0, true, &mut out);
        20.0 * libm::log10(out[0] as f64)
    }

    #[test]
    fn quarter_fs_sine() {
        let x: Vec<f32> = (0..4000).map(|n| libm::sin(core::f64::consts::PI / 2.0 * n as f64 + core::f64::consts::PI / 4.0) as f32).collect();
        let sample_db = 20.0 * libm::log10(0.7071);
        assert!((sample_db + 3.01).abs() < 0.01);
        assert!(tp_db(&x).abs() < 0.2, "got {}", tp_db(&x));
    }

    #[test]
    fn near_nyquist_sine() {
        for (f, ph) in [(0.45, 0.3), (0.49, 1.1), (0.48, 2.0)] {
            let x: Vec<f32> = (0..8000).map(|n| libm::sin(2.0 * core::f64::consts::PI * f * n as f64 + ph) as f32).collect();
            assert!(tp_db(&x).abs() < 0.2, "f={f}: {}", tp_db(&x));
        }
    }
}
