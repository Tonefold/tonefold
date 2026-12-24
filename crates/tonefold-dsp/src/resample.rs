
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
