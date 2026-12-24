
const PAR_MIN_OUTPUTS: usize = 2000;

const BETA: f64 = 9.0;
const SIDE: f64 = 64.0;
const MAX_TABLE_PHASES: usize = 640;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..60 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

pub struct Resampler {
    l: u64,
    m: u64,
    passthrough: bool,
    half: usize,
    fc: f64,
    table: Vec<Vec<f32>>,
    i0_beta: f64,
    buf: Vec<f32>,
    buf0: i64,
    next_out: u64,
    total_in: u64,
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "rates must be positive");
        let g = gcd(in_rate as u64, out_rate as u64);
        let (l, m) = (out_rate as u64 / g, in_rate as u64 / g);
        let ratio = (l as f64 / m as f64).min(1.0);
        let fc = 0.95 * ratio;
        let half = (SIDE / ratio).ceil() as usize;
        let mut r = Self { l, m, passthrough: l == m, half, fc, table: Vec::new(), i0_beta: bessel_i0(BETA), buf: Vec::new(), buf0: 0, next_out: 0, total_in: 0 };
        if !r.passthrough && (l as usize) <= MAX_TABLE_PHASES {
            r.table = (0..l as usize).map(|p| r.weights(p as f64 / l as f64)).collect();
        }
        r
    }

    fn weights(&self, frac: f64) -> Vec<f32> {
        let n = 2 * self.half;
        let mut w: Vec<f64> = (0..n)
            .map(|i| {
                let j = i as f64 + 1.0 - self.half as f64;
                let t = j - frac;
                let x = t / self.half as f64;
                if x.abs() >= 1.0 {
                    return 0.0;
                }
                let arg = core::f64::consts::PI * self.fc * t;
                let sinc = if arg.abs() < 1e-12 { 1.0 } else { libm::sin(arg) / arg };
                self.fc * sinc * bessel_i0(BETA * libm::sqrt(1.0 - x * x)) / self.i0_beta
            })
            .collect();
        let s: f64 = w.iter().sum();
        w.iter_mut().for_each(|v| *v /= s);
        w.into_iter().map(|v| v as f32).collect()
    }

    pub fn latency_in(&self) -> usize {
        if self.passthrough {
            0
        } else {
            self.half
        }
    }

    fn fast_tap(&self, phase: usize, start: usize) -> f32 {
        let w_owned;
        let w: &[f32] = if self.table.is_empty() {
            w_owned = self.weights(phase as f64 / self.l as f64);
            &w_owned
        } else {
            &self.table[phase]
        };
        let mut acc = 0f32;
        for (wi, xi) in w.iter().zip(&self.buf[start..start + w.len()]) {
            acc += wi * xi;
        }
        acc
    }

    fn emit(&mut self, out: &mut Vec<f32>, flushing: bool) {
        let end = self.buf0 + self.buf.len() as i64;
        let mut jobs: Vec<(usize, i64)> = Vec::new();
        let mut next_out = self.next_out;
        loop {
            let num = next_out * self.m;
            if flushing && num >= self.total_in * self.l {
                break;
            }
            let base = (num / self.l) as i64;
            if base + self.half as i64 >= end {
                break;
            }
            let phase = (num % self.l) as usize;
            let first = base + 1 - self.half as i64;
            jobs.push((phase, first - self.buf0));
            next_out += 1;
        }
        let mut results = vec![0f32; jobs.len()];
        let split = jobs.iter().position(|&(_, start)| start >= 0).unwrap_or(jobs.len());
        for (r, &(phase, start)) in results[..split].iter_mut().zip(&jobs) {
            let w_owned;
            let w: &[f32] = if self.table.is_empty() {
                w_owned = self.weights(phase as f64 / self.l as f64);
                &w_owned
            } else {
                &self.table[phase]
            };
            let mut acc = 0f32;
            for (i, wi) in w.iter().enumerate() {
                let idx = start + i as i64;
                if idx >= 0 {
                    acc += wi * self.buf[idx as usize];
                }
            }
            *r = acc;
        }
        let fast_jobs = &jobs[split..];
        let fast_out = &mut results[split..];
        if fast_jobs.len() >= PAR_MIN_OUTPUTS {
            let mid = fast_jobs.len() / 2;
            let (j1, j2) = fast_jobs.split_at(mid);
            let (o1, o2) = fast_out.split_at_mut(mid);
            crate::sys::scope(|s| {
                s.spawn(|| {
                    for (r, &(phase, start)) in o1.iter_mut().zip(j1) {
                        *r = self.fast_tap(phase, start as usize);
                    }
                });
                s.spawn(|| {
                    for (r, &(phase, start)) in o2.iter_mut().zip(j2) {
                        *r = self.fast_tap(phase, start as usize);
                    }
                });
            });
        } else {
            for (r, &(phase, start)) in fast_out.iter_mut().zip(fast_jobs) {
                *r = self.fast_tap(phase, start as usize);
            }
        }
        out.extend_from_slice(&results);
        self.next_out = next_out;
        let keep_from = ((self.next_out * self.m / self.l) as i64 + 1 - self.half as i64).max(self.buf0);
        let drop = ((keep_from - self.buf0) as usize).min(self.buf.len());
        if drop > 0 {
            self.buf.drain(..drop);
            self.buf0 += drop as i64;
        }
    }

    pub fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        if self.passthrough {
            out.extend_from_slice(x);
            self.total_in += x.len() as u64;
            self.next_out += x.len() as u64;
            return;
        }
        self.buf.extend_from_slice(x);
        self.total_in += x.len() as u64;
        self.emit(out, false);
    }

    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.passthrough {
            return;
        }
        self.buf.extend(std::iter::repeat_n(0.0, self.half + 2));
        self.emit(out, true);
    }

    pub fn out_len_for(in_len: usize, in_rate: u32, out_rate: u32) -> usize {
        let g = gcd(in_rate as u64, out_rate as u64);
        let (l, m) = (out_rate as u64 / g, in_rate as u64 / g);
        (in_len as u64 * l).div_ceil(m) as usize
    }
}

pub fn resample(x: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate {
        return x.to_vec();
    }
    let mut r = Resampler::new(in_rate, out_rate);
    let mut out = Vec::with_capacity(Resampler::out_len_for(x.len(), in_rate, out_rate));
    r.push(x, &mut out);
    r.finish(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f64, fs: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| libm::sin(2.0 * core::f64::consts::PI * f * i as f64 / fs) as f32).collect()
    }
    fn rms(x: &[f32]) -> f64 {
        libm::sqrt(x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64)
    }
    fn tone_amp(x: &[f32], f: f64, fs: f64) -> f64 {
        let w = 2.0 * core::f64::consts::PI * f / fs;
        let (mut s1, mut s2) = (0.0, 0.0);
        for v in x {
            let s = *v as f64 + 2.0 * libm::cos(w) * s1 - s2;
            s2 = s1;
            s1 = s;
        }
        2.0 * libm::sqrt(s1 * s1 + s2 * s2 - 2.0 * libm::cos(w) * s1 * s2) / x.len() as f64
    }
    fn db(a: f64) -> f64 {
        20.0 * libm::log10(a.max(1e-12))
    }

    #[test]
    fn lengths_and_passthrough() {
        let x = sine(440.0, 48000.0, 48000);
        assert_eq!(resample(&x, 48000, 16000).len(), 16000);
        assert_eq!(resample(&x, 48000, 16000).len(), Resampler::out_len_for(x.len(), 48000, 16000));
        assert_eq!(resample(&sine(1.0, 44100.0, 44100), 44100, 16000).len(), 16000);
        assert_eq!(resample(&sine(1.0, 8000.0, 8001), 8000, 16000).len(), 16002);
        assert_eq!(resample(&x, 16000, 16000), x, "same rate is bit-exact");
    }

    #[test]
    fn passband_gain_is_unity_for_every_common_rate() {
        for &fs in &[8000u32, 11025, 22050, 24000, 32000, 44100, 48000] {
            let f = 1000.0;
            let y = resample(&sine(f, fs as f64, fs as usize), fs, 16000);
            let mid = &y[y.len() / 4..3 * y.len() / 4];
            assert!((db(tone_amp(mid, f, 16000.0)) - db(1.0)).abs() < 0.02, "{fs}: {} dB", db(tone_amp(mid, f, 16000.0)));
        }
    }

    #[test]
    fn stopband_and_images_are_rejected() {
        let y = resample(&sine(12000.0, 48000.0, 48000), 48000, 16000);
        let mid = &y[y.len() / 4..3 * y.len() / 4];
        assert!(rms(mid) < 1e-3, "alias level {} dB", db(rms(mid)));
        let y = resample(&sine(1000.0, 8000.0, 16000), 8000, 16000);
        let mid = &y[y.len() / 4..3 * y.len() / 4];
        assert!(db(tone_amp(mid, 7000.0, 16000.0)) < -70.0, "image {} dB", db(tone_amp(mid, 7000.0, 16000.0)));
    }

    #[test]
    fn timing_is_preserved() {
        let fs = 44100.0;
        let x: Vec<f32> = (0..44100).map(|i| libm::exp(-((i as f64 - 22050.0) / 200.0).powi(2)) as f32).collect();
        let y = resample(&x, 44100, 16000);
        let peak = y.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!((peak as i64 - 8000).abs() <= 1, "peak at {peak}");
        let _ = fs;
    }

    #[test]
    fn streaming_equals_one_shot_for_any_chunking() {
        let x: Vec<f32> = (0..30011).map(|i| libm::sin(i as f64 * 0.37) as f32 * 0.5 + libm::cos(i as f64 * 0.011) as f32 * 0.3).collect();
        for &(a, b) in &[(44100u32, 16000u32), (8000, 16000), (48000, 16000), (22050, 16000)] {
            let whole = resample(&x, a, b);
            for chunk in [1usize, 7, 160, 441, 5000, 30011] {
                let mut r = Resampler::new(a, b);
                let mut out = Vec::new();
                for c in x.chunks(chunk) {
                    r.push(c, &mut out);
                }
                r.finish(&mut out);
                assert_eq!(out, whole, "{a}->{b} chunk {chunk}");
            }
        }
    }

    #[test]
    fn odd_rate_uses_the_on_the_fly_path() {
        let y = resample(&sine(1000.0, 44101.0, 44101), 44101, 16000);
        let mid = &y[y.len() / 4..3 * y.len() / 4];
        assert!((db(tone_amp(mid, 1000.0, 16000.0))).abs() < 0.02);
    }
}
