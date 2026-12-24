
use crate::{drums::Drums, hpss::Hpss, Clock};

#[derive(Debug, Clone)]
pub struct Attack {
    pub ms: Option<f64>,
    pub n: usize,
    pub source: &'static str,
    pub resolution_ms: f64,
}

pub fn rise_time(env: &[f64], dt_ms: f64) -> Option<f64> {
    let imax = env.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
    let max = env[imax];
    if imax == 0 || max <= 0.0 {
        return None;
    }
    let cross = |th: f64| -> Option<f64> {
        let k = (0..imax).rev().find(|&k| env[k] < th)?;
        Some(k as f64 + (th - env[k]) / (env[k + 1] - env[k]).max(1e-12))
    };
    let t: Vec<f64> = (1..=9).map(|j| cross(max * j as f64 / 10.0)).collect::<Option<_>>()?;
    let d: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let m = d.iter().sum::<f64>() / d.len() as f64;
    let s = d.iter().position(|&x| x <= m * (1.0 + 1e-9))?;
    Some((imax as f64 - t[s]) * dt_ms)
}

pub fn attack(h: &Hpss, d: &Drums, clock: &Clock) -> Attack {
    let mut v: Vec<f64> = Vec::new();
    let fps = clock.fps;
    if let Some(n) = clock.native {
        let sr = n.rate as f64;
        let block = ((sr / 1000.0).round() as usize).max(1);
        const CHUNK: usize = 128;
        v = tonefold_dsp::par::map_chunks(d.hits.len().div_ceil(CHUNK), |ci| {
            d.hits[ci * CHUNK..((ci + 1) * CHUNK).min(d.hits.len())]
                .iter()
                .filter_map(|hit| {
                    let c = (hit.t / fps * sr) as isize;
                    let a = c - (0.010 * sr) as isize;
                    let nb = 80usize;
                    if a < 0 || (a as usize + (nb + 3) * block) > n.mono.len() {
                        return None;
                    }
                    let rms: Vec<f64> = (0..nb + 3).map(|k| { let s = &n.mono[a as usize + k * block..a as usize + (k + 1) * block]; libm::sqrt(s.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / block as f64) }).collect();
                    let env: Vec<f64> = (0..nb).map(|k| (rms[k] + rms[k + 1] + rms[k + 2]) / 3.0).collect();
                    rise_time(&env[..60], 1000.0 * block as f64 / sr)
                })
                .collect::<Vec<_>>()
        })
        .concat();
    } else {
        let amp: Vec<f64> = h.perc.iter().map(|e| libm::sqrt(*e as f64)).collect();
        for hit in &d.hits {
            let f = libm::round(hit.t) as isize;
            if f < 6 || f as usize + 4 > amp.len() {
                continue;
            }
            if let Some(t) = rise_time(&amp[f as usize - 5..f as usize + 4], 1000.0 / fps) {
                v.push(t);
            }
        }
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Attack { ms: (!v.is_empty()).then(|| v[v.len() / 2]), n: v.len(), source: if clock.native.is_some() { "native" } else { "rate_b" }, resolution_ms: if clock.native.is_some() { 1.0 } else { 1000.0 / fps } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_ramp_not_floor() {
        let env: Vec<f64> = (0..100).map(|i| if i < 40 { 0.02 * (i as f64 * 0.7).sin().abs() } else if i < 50 { 0.02 + (i - 40) as f64 * 0.098 } else { 1.0 - (i - 50) as f64 * 0.01 }).collect();
        let t = rise_time(&env, 1.0).unwrap();
        assert!((t - 10.0).abs() < 2.5, "rise {t}");
    }
}
