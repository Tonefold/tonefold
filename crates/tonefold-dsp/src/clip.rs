
#[derive(Debug, Clone, Copy)]
pub struct Clip {
    pub overs: usize,
    pub top_samples: usize,
    pub pileup_ratio: f64,
    pub clipped: bool,
}

const CHUNK: usize = 1 << 20;

pub fn peak(planes: &[Vec<f32>]) -> f32 {
    planes
        .iter()
        .flat_map(|p| crate::par::map_chunks(p.len().div_ceil(CHUNK), |c| p[c * CHUNK..((c + 1) * CHUNK).min(p.len())].iter().fold(0f32, |m, v| m.max(v.abs()))))
        .fold(0f32, f32::max)
}

pub fn analyze(planes: &[Vec<f32>], peak: f32) -> Clip {
    let (hi, lo) = (peak * 0.999, peak * 0.99);
    let (mut overs, mut top, mut near) = (0usize, 0usize, 0usize);
    for p in planes {
        for (o, t, n) in crate::par::map_chunks(p.len().div_ceil(CHUNK), |c| {
            let (mut o, mut t, mut n) = (0usize, 0usize, 0usize);
            for v in &p[c * CHUNK..((c + 1) * CHUNK).min(p.len())] {
                let a = v.abs();
                o += (a > 1.0) as usize;
                t += (a >= hi) as usize;
                n += (a >= lo && a < hi) as usize;
            }
            (o, t, n)
        }) {
            (overs, top, near) = (overs + o, top + t, near + n);
        }
    }
    let expect = (near as f64 / 9.0).max(1.0);
    let ratio = top as f64 / expect;
    Clip { overs, top_samples: top, pileup_ratio: ratio, clipped: peak > 0.1 && top >= 8 && ratio > 4.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(amp: f32) -> Vec<f32> {
        (0..48000).map(|n| amp * (libm::sin(0.01 * n as f64) as f32 + 0.5 * libm::sin(0.037 * n as f64) as f32 + 0.3 * libm::sin(0.0021 * n as f64) as f32)).collect()
    }

    #[test]
    fn detects_hard_clip_not_clean() {
        let clean = tone(0.5);
        assert!(!analyze(&[clean.clone()], peak(&[clean.clone()])).clipped);
        let clipped: Vec<f32> = tone(1.0).iter().map(|v| v.clamp(-0.8, 0.8)).collect();
        let pk = peak(&[clipped.clone()]);
        assert!(analyze(&[clipped], pk).clipped);
    }
}
