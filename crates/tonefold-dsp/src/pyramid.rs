
use tonefold_fft::RealFft;

const TAPS: usize = 63;
const CHUNK_OUT: usize = 4096;

fn i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..40 {
        term *= q / (k * k) as f64;
        sum += term;
    }
    sum
}

fn halfband() -> Vec<f32> {
    let (beta, c) = (8.0, (TAPS - 1) as f64 / 2.0);
    let h: Vec<f64> = (0..TAPS)
        .map(|k| {
            let t = k as f64 - c;
            let w = 2.0 * 0.23;
            let sinc = if t == 0.0 { w } else { libm::sin(core::f64::consts::PI * w * t) / (core::f64::consts::PI * t) };
            let u = t / c;
            sinc * i0(beta * libm::sqrt((1.0 - u * u).max(0.0))) / i0(beta)
        })
        .collect();
    let s: f64 = h.iter().sum();
    h.iter().map(|v| (v / s) as f32).collect()
}

pub fn decimate2(mono: &[f32]) -> Vec<f32> {
    let h = halfband();
    let half = (TAPS - 1) / 2;
    let pad = half / 2 + 1;
    let out_len = mono.len() / 2;
    let at = |i: isize| if i >= 0 && (i as usize) < mono.len() { mono[i as usize] } else { 0.0 };
    crate::par::map_chunks(out_len.div_ceil(CHUNK_OUT), |c| {
        let (a, b) = (c * CHUNK_OUT, ((c + 1) * CHUNK_OUT).min(out_len));
        let len = b - a;
        let xe: Vec<f32> = (0..len + 2 * pad).map(|j| at(2 * (a as isize + j as isize - pad as isize))).collect();
        let xo: Vec<f32> = (0..len + 2 * pad).map(|j| at(2 * (a as isize + j as isize - pad as isize) + 1)).collect();
        let mut out = vec![0f32; len];
        for (k, hk) in h.iter().enumerate() {
            let shift = k as isize - half as isize;
            let (src, off) = if shift % 2 == 0 { (&xe, shift / 2) } else { (&xo, (shift - 1) / 2) };
            let start = (pad as isize + off) as usize;
            for (o, v) in out.iter_mut().zip(&src[start..start + len]) {
                *o += hk * v;
            }
        }
        out
    })
    .concat()
}

pub fn mono(planes: &[Vec<f32>]) -> Vec<f32> {
    if planes.len() >= 2 {
        planes[0].iter().zip(&planes[1]).map(|(l, r)| (l + r) * 0.5).collect()
    } else {
        planes[0].clone()
    }
}

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { f / (200.0 / 3.0) } else { 15.0 + libm::log(f / 1000.0) / (libm::log(6.4) / 27.0) }
}
fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { m * (200.0 / 3.0) } else { 1000.0 * libm::exp((m - 15.0) * (libm::log(6.4) / 27.0)) }
}

pub fn mel_filters(fs: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<(usize, Vec<f32>)> {
    mel_filters_with(fs, n_fft, n_mels, fmin, fmax, true)
}

pub fn mel_filters_with(fs: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64, area_norm: bool) -> Vec<(usize, Vec<f32>)> {
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(hz_to_mel(fmin) + (hz_to_mel(fmax) - hz_to_mel(fmin)) * i as f64 / (n_mels + 1) as f64)).collect();
    let bin_hz = fs / n_fft as f64;
    (0..n_mels)
        .map(|m| {
            let (lo, mid, hi) = (pts[m], pts[m + 1], pts[m + 2]);
            let enorm = if area_norm { 2.0 / (hi - lo) } else { 1.0 };
            let first = (lo / bin_hz).floor() as usize;
            let last = ((hi / bin_hz).ceil() as usize).min(n_fft / 2);
            let w = (first..=last)
                .map(|k| {
                    let f = k as f64 * bin_hz;
                    let up = (f - lo) / (mid - lo);
                    let down = (hi - f) / (hi - mid);
                    (up.min(down).max(0.0) * enorm) as f32
                })
                .collect();
            (first, w)
        })
        .collect()
}

pub struct LogMel {
    pub fps: f64,
    pub n_mels: usize,
    pub data: Vec<f32>,
}

impl LogMel {
    pub fn frames(&self) -> usize {
        self.data.len() / self.n_mels
    }
    pub fn row(&self, t: usize) -> &[f32] {
        &self.data[t * self.n_mels..(t + 1) * self.n_mels]
    }
}

pub fn log_mel(x: &[f32], fs_b: f64) -> LogMel {
    const N: usize = 1024;
    const MELS: usize = 128;
    let hop = (fs_b / 50.0).round() as usize;
    let fmax = 11_000f64.min(fs_b / 2.0);
    let filters = mel_filters(fs_b, N, MELS, 30.0, fmax);
    let win: Vec<f32> = (0..N).map(|n| (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * n as f64 / N as f64)) as f32).collect();
    let plan = RealFft::new(N);
    let frames = if x.len() >= N { 1 + (x.len() - N) / hop } else { 0 };
    const CH: usize = 256;
    let parts = crate::par::map_chunks(frames.div_ceil(CH), |c| {
        let (mut buf, mut scratch, mut out) = (vec![0f32; N], vec![0f32; plan.scratch_len()], vec![[0f32; 2]; plan.out_len()]);
        let mut rows = Vec::with_capacity(CH * MELS);
        for t in c * CH..((c + 1) * CH).min(frames) {
            for i in 0..N {
                buf[i] = x[t * hop + i] * win[i];
            }
            plan.forward(&buf, &mut scratch, &mut out);
            let mag: Vec<f32> = out.iter().map(|b| libm::sqrtf(b[0] * b[0] + b[1] * b[1])).collect();
            for (first, w) in &filters {
                let mut acc = 0f32;
                for (j, wj) in w.iter().enumerate() {
                    acc += wj * mag[first + j];
                }
                rows.push(libm::logf(1.0 + 1000.0 * acc));
            }
        }
        rows
    });
    LogMel { fps: fs_b / hop as f64, n_mels: MELS, data: parts.concat() }
}

pub fn log_mel_beat_this(x: &[f32], fs_b: f64) -> LogMel {
    const N: usize = 1024;
    const MELS: usize = 128;
    let hop = (fs_b / 50.0).round() as usize;
    let pad = N / 2;
    let at = |i: isize| -> f32 {
        let n = x.len() as isize;
        let mut j = i;
        if j < 0 {
            j = -j;
        }
        if j >= n {
            j = 2 * (n - 1) - j;
        }
        x[j.clamp(0, n - 1) as usize]
    };
    let padded: Vec<f32> = (-(pad as isize)..(x.len() + pad) as isize).map(at).collect();
    let win: Vec<f32> = (0..N).map(|n| (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * n as f64 / N as f64)) as f32).collect();
    let norm = 1.0 / libm::sqrt(N as f64);
    let filters = mel_filters_with(fs_b, N, MELS, 30.0, 11_000f64.min(fs_b / 2.0), false);
    let plan = RealFft::new(N);
    let frames = x.len() / hop + 1;
    const CH: usize = 256;
    let parts = crate::par::map_chunks(frames.div_ceil(CH), |c| {
        let (mut buf, mut scratch, mut out) = (vec![0f32; N], vec![0f32; plan.scratch_len()], vec![[0f32; 2]; plan.out_len()]);
        let mut rows = Vec::with_capacity(CH * MELS);
        for t in c * CH..((c + 1) * CH).min(frames) {
            for i in 0..N {
                buf[i] = padded.get(t * hop + i).copied().unwrap_or(0.0) * win[i];
            }
            plan.forward(&buf, &mut scratch, &mut out);
            let mag: Vec<f32> = out.iter().map(|b| libm::sqrtf(b[0] * b[0] + b[1] * b[1]) * norm as f32).collect();
            for (first, w) in &filters {
                let mut acc = 0f32;
                for (j, wj) in w.iter().enumerate() {
                    acc += wj * mag[first + j];
                }
                rows.push(libm::logf(1.0 + 1000.0 * acc));
            }
        }
        rows
    });
    LogMel { fps: fs_b / hop as f64, n_mels: MELS, data: parts.concat() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beat_this_mel_frame_count() {
        let x = vec![0.1f32; 22050 * 3 + 100];
        assert_eq!(log_mel_beat_this(&x, 22050.0).frames(), x.len() / 441 + 1);
    }

    #[test]
    fn mel_scale_roundtrip_and_slaney_points() {
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-9);
        assert!((mel_to_hz(hz_to_mel(5000.0)) - 5000.0).abs() < 1e-6);
    }

    #[test]
    fn halfband_gain() {
        let fs = 44100.0;
        let tone = |f: f64| -> Vec<f32> { (0..20000).map(|n| libm::sin(2.0 * core::f64::consts::PI * f * n as f64 / fs) as f32).collect() };
        let rms = |v: &[f32]| libm::sqrt(v[2000..v.len() - 2000].iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / (v.len() - 4000) as f64);
        assert!((rms(&decimate2(&tone(1000.0))) - 0.7071).abs() < 0.01);
        assert!(rms(&decimate2(&tone(15000.0))) < 0.01);
    }
}
