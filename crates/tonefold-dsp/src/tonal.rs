
use tonefold_fft::RealFft;

pub const N: usize = 4096;
pub const HOP: usize = 2048;
const BINS: usize = N / 2 + 1;
const CHUNK_FRAMES: usize = 128;
const THIRD_OCT: usize = 31;

#[derive(Debug, Clone)]
pub struct Tonal {
    pub bands_db: [f64; 5],
    pub third_octave_db: Vec<f64>,
    pub tilt_db_oct: f64,
    pub brightness_hz: f64,
    pub brightness_iqr_hz: f64,
    pub noisiness: f64,
    pub sharpness: f64,
    pub frames_used: usize,
    pub frames_total: usize,
}

fn third_center(k: usize) -> f64 {
    1000.0 * libm::pow(2.0, (k as f64 - 17.0) / 3.0)
}
fn bark(f: f64) -> f64 {
    13.0 * libm::atan(0.00076 * f) + 3.5 * libm::atan((f / 7500.0) * (f / 7500.0))
}
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let x = q * (sorted.len() - 1) as f64;
    let (i, f) = (x as usize, x - (x as usize) as f64);
    if i + 1 < sorted.len() { sorted[i] + f * (sorted[i + 1] - sorted[i]) } else { sorted[i] }
}
fn db(p: f64) -> f64 {
    if p > 0.0 { 10.0 * libm::log10(p) } else { f64::NEG_INFINITY }
}

pub fn analyze(planes: &[Vec<f32>], fs: u32) -> Tonal {
    let frames = planes.first().map_or(0, Vec::len);
    let total_frames = if frames >= N { (frames - N) / HOP + 1 } else { 0 };
    let ftab: Vec<f64> = (0..BINS).map(|k| k as f64 * fs as f64 / N as f64).collect();
    let fbin = |k: usize| ftab[k];
    let third_of: Vec<Option<usize>> = (0..BINS)
        .map(|k| {
            let f = fbin(k);
            (0..THIRD_OCT).find(|&b| f >= third_center(b) / libm::pow(2.0, 1.0 / 6.0) && f < third_center(b) * libm::pow(2.0, 1.0 / 6.0))
        })
        .collect();
    let mut third_bins = [0usize; THIRD_OCT];
    for b in third_of.iter().flatten() {
        third_bins[*b] += 1;
    }
    let win: Vec<f32> = (0..N).map(|n| (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * n as f64 / N as f64)) as f32).collect();
    let plan = RealFft::new(N);
    let mono = |i: usize| if planes.len() >= 2 { (planes[0][i] + planes[1][i]) * 0.5 } else { planes[0][i] };

    struct Part {
        bins: Vec<f64>,
        feat: Vec<(f64, f64)>,
    }
    let parts = crate::par::map_chunks(total_frames.div_ceil(CHUNK_FRAMES), |c| {
        let mut p = Part { bins: vec![0.0; BINS], feat: Vec::new() };
        let (mut x, mut scratch, mut out) = (vec![0f32; N], vec![0f32; plan.scratch_len()], vec![[0f32; 2]; plan.out_len()]);
        for fr in c * CHUNK_FRAMES..((c + 1) * CHUNK_FRAMES).min(total_frames) {
            let s = fr * HOP;
            let mut ms = 0f64;
            for i in 0..N {
                let v = mono(s + i);
                ms += (v * v) as f64;
                x[i] = v * win[i];
            }
            if ms / (N as f64) < 1e-6 {
                continue;
            }
            plan.forward(&x, &mut scratch, &mut out);
            let (mut num, mut den) = (0f64, 0f64);
            let mut band = [0f64; THIRD_OCT];
            for k in 1..BINS {
                let pw = (out[k][0] * out[k][0] + out[k][1] * out[k][1]) as f64;
                p.bins[k] += pw;
                num += ftab[k] * pw;
                den += pw;
                if let Some(b) = third_of[k] {
                    band[b] += pw;
                }
            }
            let (mut lsum, mut asum, mut cnt) = (0f64, 0f64, 0usize);
            for b in 0..THIRD_OCT {
                let d = band[b] / third_bins[b].max(1) as f64;
                if third_bins[b] > 0 && d > 0.0 {
                    lsum += libm::log(d);
                    asum += d;
                    cnt += 1;
                }
            }
            let flat = if cnt > 0 && asum > 0.0 { libm::exp(lsum / cnt as f64) / (asum / cnt as f64) } else { f64::NAN };
            p.feat.push((if den > 0.0 { num / den } else { f64::NAN }, flat));
        }
        p
    });
    let mut bins = vec![0f64; BINS];
    let (mut cent, mut flat) = (Vec::new(), Vec::new());
    for p in &parts {
        for (a, v) in bins.iter_mut().zip(&p.bins) {
            *a += v;
        }
        for &(c, f) in &p.feat {
            if c.is_finite() {
                cent.push(c);
            }
            if f.is_finite() {
                flat.push(f);
            }
        }
    }
    let used = parts.iter().map(|p| p.feat.len()).sum();
    let total: f64 = bins.iter().sum();
    let band_of = |lo: f64, hi: f64| (1..BINS).filter(|&k| fbin(k) >= lo && fbin(k) < hi).map(|k| bins[k]).sum::<f64>();
    let bands_db = [band_of(0.0, 60.0), band_of(60.0, 250.0), band_of(250.0, 2000.0), band_of(2000.0, 6000.0), band_of(6000.0, 1e9)].map(|b| db(b / total));
    let mut third = vec![0f64; THIRD_OCT];
    for (k, b) in third_of.iter().enumerate() {
        if let Some(b) = b {
            third[*b] += bins[k];
        }
    }
    let pts: Vec<(f64, f64)> = (0..THIRD_OCT)
        .filter(|&b| third_bins[b] > 0 && third_center(b) >= 100.0 && third_center(b) <= 10_000.0 && third[b] > 0.0)
        .map(|b| (libm::log2(third_center(b)), db(third[b] / third_bins[b] as f64)))
        .collect();
    let n = pts.len() as f64;
    let (sx, sy) = (pts.iter().map(|p| p.0).sum::<f64>(), pts.iter().map(|p| p.1).sum::<f64>());
    let (sxx, sxy) = (pts.iter().map(|p| p.0 * p.0).sum::<f64>(), pts.iter().map(|p| p.0 * p.1).sum::<f64>());
    let tilt = if pts.len() >= 3 { (n * sxy - sx * sy) / (n * sxx - sx * sx) } else { f64::NAN };
    let mut bark_p = [0f64; 24];
    for k in 1..BINS {
        let z = bark(fbin(k));
        if z < 24.0 {
            bark_p[z as usize] += bins[k];
        }
    }
    let (mut num, mut den) = (0f64, 0f64);
    for (i, p) in bark_p.iter().enumerate() {
        let (z, n) = (i as f64 + 0.5, libm::pow(p / total, 0.23));
        let g = if z <= 15.0 { 1.0 } else { 0.2 * libm::exp(0.308 * (z - 15.0)) + 0.8 };
        num += n * g * z;
        den += n;
    }
    cent.sort_by(|a, b| a.total_cmp(b));
    flat.sort_by(|a, b| a.total_cmp(b));
    Tonal {
        bands_db,
        third_octave_db: third.iter().map(|p| db(p / total)).collect(),
        tilt_db_oct: tilt,
        brightness_hz: percentile(&cent, 0.5),
        brightness_iqr_hz: percentile(&cent, 0.75) - percentile(&cent, 0.25),
        noisiness: percentile(&flat, 0.5),
        sharpness: if den > 0.0 { 0.11 * num / den } else { f64::NAN },
        frames_used: used,
        frames_total: total_frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize) -> Vec<f32> {
        let mut s = 0xDEAD_BEEFu32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
            })
            .collect()
    }

    #[test]
    fn white_noise_is_flat() {
        let t = analyze(&[noise(48000 * 10)], 48000);
        assert!(t.tilt_db_oct.abs() < 0.5, "tilt {}", t.tilt_db_oct);
        assert!((t.brightness_hz - 12000.0).abs() < 800.0, "centroid {}", t.brightness_hz);
        assert!(t.noisiness > 0.6, "flatness {}", t.noisiness);
    }

    #[test]
    fn sine_sits_in_low_mid() {
        let x: Vec<f32> = (0..48000 * 5).map(|n| (0.3 * libm::sin(2.0 * core::f64::consts::PI * 1000.0 * n as f64 / 48000.0)) as f32).collect();
        let t = analyze(&[x], 48000);
        assert!(t.bands_db[2] > -0.5, "{:?}", t.bands_db);
        assert!((t.brightness_hz - 1000.0).abs() < 60.0, "centroid {}", t.brightness_hz);
        assert!(t.noisiness < 0.2, "flatness {}", t.noisiness);
    }
}
