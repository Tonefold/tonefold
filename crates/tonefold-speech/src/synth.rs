
use std::f64::consts::PI;

#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn sym(&mut self) -> f32 {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy)]
pub struct Biq {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}
impl Biq {
    fn from(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self { b: [b0 / a0, b1 / a0, b2 / a0], a: [a1 / a0, a2 / a0], z: [0.0; 2] }
    }
    pub fn lowpass(fs: f64, f: f64, q: f64) -> Self {
        let (w, al) = (2.0 * PI * f / fs, libm::sin(2.0 * PI * f / fs) / (2.0 * q));
        let c = libm::cos(w);
        Self::from((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + al, -2.0 * c, 1.0 - al)
    }
    pub fn highpass(fs: f64, f: f64, q: f64) -> Self {
        let (w, al) = (2.0 * PI * f / fs, libm::sin(2.0 * PI * f / fs) / (2.0 * q));
        let c = libm::cos(w);
        Self::from((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + al, -2.0 * c, 1.0 - al)
    }
    pub fn resonator(fs: f64, f: f64, bw: f64) -> Self {
        let r = libm::exp(-PI * bw / fs);
        let th = 2.0 * PI * f / fs;
        let (a1, a2) = (-2.0 * r * libm::cos(th), r * r);
        let g = 1.0 - r;
        Self { b: [g, 0.0, 0.0], a: [a1, a2], z: [0.0; 2] }
    }
    pub fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

#[derive(Clone, Copy)]
pub struct Voice {
    pub f0: f32,
    pub formants: [(f32, f32); 3],
    pub breath: f32,
}
impl Voice {
    pub fn low() -> Self {
        Self { f0: 115.0, formants: [(700.0, 90.0), (1220.0, 110.0), (2600.0, 160.0)], breath: 0.03 }
    }
    pub fn high() -> Self {
        Self { f0: 205.0, formants: [(780.0, 100.0), (1350.0, 120.0), (2900.0, 180.0)], breath: 0.04 }
    }
}

#[derive(Clone, Copy)]
pub enum Contour {
    Flat,
    Slide(f32),
    Wave(f32, f32),
}

#[derive(Clone, Copy)]
pub struct Utt {
    pub dur: f32,
    pub syl_rate: f32,
    pub contour: Contour,
    pub level_db: f32,
}
impl Utt {
    pub fn speech(dur: f32) -> Self {
        Self { dur, syl_rate: 4.5, contour: Contour::Wave(4.0, 0.6), level_db: 0.0 }
    }
    pub fn backchannel(dur: f32) -> Self {
        Self { dur, syl_rate: 3.0, contour: Contour::Slide(-1.0), level_db: -7.0 }
    }
}

const SPEECH_RMS: f64 = 0.05;

pub fn contour_st(c: Contour, t: f32, dur: f32) -> f32 {
    match c {
        Contour::Flat => 0.0,
        Contour::Slide(total) => total * (t / dur.max(1e-3) - 0.5),
        Contour::Wave(pp, hz) => 0.5 * pp * libm::sinf(2.0 * PI as f32 * hz * t),
    }
}

pub fn render(v: &Voice, u: &Utt, rate: u32, seed: u64) -> Vec<f32> {
    let fs = rate as f64;
    let n = (u.dur as f64 * fs) as usize;
    let mut rng = Rng::new(seed);
    let mut res: Vec<Biq> = v.formants.iter().map(|&(f, bw)| Biq::resonator(fs, f as f64, bw as f64)).collect();
    let mut asp = Biq::resonator(fs, 1800.0, 900.0);
    let mut fric = Biq::highpass(fs, 3500.0, 0.7);
    let (mut phase, mut prev_flow) = (0f64, 0f64);
    let period = 1.0 / u.syl_rate as f64;
    let (tp, tn) = (0.40, 0.16);
    let mut voiced = Vec::with_capacity(n);
    let mut bursts = Vec::with_capacity(n);
    let mut nuc_pow = 0f64;
    let mut nuc_n = 0usize;
    for i in 0..n {
        let t = i as f64 / fs;
        let f0 = v.f0 as f64 * libm::pow(2.0, contour_st(u.contour, t as f32, u.dur) as f64 / 12.0);
        phase += f0 / fs;
        phase -= libm::floor(phase);
        let flow = if phase < tp {
            0.5 * (1.0 - libm::cos(PI * phase / tp))
        } else if phase < tp + tn {
            libm::cos(PI * (phase - tp) / (2.0 * tn))
        } else {
            0.0
        };
        let src = (flow - prev_flow) * fs / 4000.0;
        prev_flow = flow;
        let mut y = src + v.breath as f64 * asp.run(rng.sym() as f64);
        for r in res.iter_mut() {
            y = r.run(y);
        }
        let pos = (t % period) / period;
        let (voiced_env, burst_env) = if pos < 0.65 {
            let edge = 0.12;
            let e = if pos < edge { 0.5 - 0.5 * libm::cos(PI * pos / edge) } else if pos > 0.65 - edge { 0.5 - 0.5 * libm::cos(PI * (0.65 - pos) / edge) } else { 1.0 };
            (e, 0.0)
        } else {
            (0.03, if pos > 0.72 && pos < 0.92 { 0.25 } else { 0.0 })
        };
        let ramp = (t / 0.005).min(1.0).min(((u.dur as f64 - t) / 0.015).max(0.0)).clamp(0.0, 1.0);
        let b = if burst_env > 0.0 { fric.run(rng.sym() as f64) * burst_env } else { fric.run(0.0) };
        if voiced_env > 0.99 {
            nuc_pow += y * y;
            nuc_n += 1;
        }
        voiced.push(y * voiced_env * ramp);
        bursts.push(b * ramp);
    }
    let rms = libm::sqrt(nuc_pow / nuc_n.max(1) as f64).max(1e-9);
    let brms = libm::sqrt(bursts.iter().map(|b| b * b).sum::<f64>() / bursts.iter().filter(|b| b.abs() > 0.0).count().max(1) as f64).max(1e-9);
    let lvl = libm::pow(10.0, u.level_db as f64 / 20.0);
    voiced.iter().zip(&bursts).map(|(v, b)| (v * SPEECH_RMS / rms * lvl + b * 0.25 * SPEECH_RMS / brms * lvl) as f32).collect()
}

#[derive(Clone, Copy)]
pub struct Say {
    pub ch: usize,
    pub t0: f32,
    pub voice: Voice,
    pub utt: Utt,
}

#[derive(Clone, Debug)]
pub struct Truth {
    pub ch: usize,
    pub t0: f32,
    pub t1: f32,
}

pub struct Call {
    pub rate: u32,
    pub planes: Vec<Vec<f32>>,
    pub truth: Vec<Truth>,
}

pub fn build_call(rate: u32, seconds: f32, channels: usize, says: &[Say], floor_dbfs: Option<f32>, seed: u64) -> Call {
    let n = (seconds as f64 * rate as f64) as usize;
    let mut planes = vec![vec![0f32; n]; channels];
    let mut truth = Vec::new();
    for (k, s) in says.iter().enumerate() {
        let y = render(&s.voice, &s.utt, rate, seed.wrapping_add(k as u64 * 7919));
        let off = (s.t0 as f64 * rate as f64) as usize;
        for (i, v) in y.iter().enumerate() {
            if off + i < n {
                planes[s.ch][off + i] += v;
            }
        }
        truth.push(Truth { ch: s.ch, t0: s.t0, t1: s.t0 + s.utt.dur });
    }
    if let Some(db) = floor_dbfs {
        let a = libm::pow(10.0, db as f64 / 20.0) as f32 * 1.732;
        for (c, p) in planes.iter_mut().enumerate() {
            let mut rng = Rng::new(seed ^ (0xABCD + c as u64));
            p.iter_mut().for_each(|v| *v += a * rng.sym());
        }
    }
    Call { rate, planes, truth }
}

pub fn scenario_genuine_repeat(seed: u64) -> Call {
    let voice = Voice::high();
    let utt = Utt::speech(2.5);
    build_call(16_000, 12.0, 2, &[Say { ch: 0, t0: 1.0, voice, utt }, Say { ch: 1, t0: 4.0, voice: Voice::low(), utt: Utt::speech(1.0) }, Say { ch: 0, t0: 6.0, voice, utt }], Some(-40.0), seed)
}

pub fn scenario_different_similar_length(seed: u64) -> Call {
    let voice = Voice::high();
    let first = Utt::speech(2.5);
    let different = Utt { dur: 2.5, syl_rate: 6.0, contour: Contour::Slide(-6.0), level_db: 0.0 };
    build_call(16_000, 12.0, 2, &[Say { ch: 0, t0: 1.0, voice, utt: first }, Say { ch: 1, t0: 4.0, voice: Voice::low(), utt: Utt::speech(1.0) }, Say { ch: 0, t0: 6.0, voice, utt: different }], Some(-40.0), seed)
}

pub fn telephony(x: &[f32], rate: u32) -> Vec<f32> {
    let fs = rate as f64;
    const Q: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let mut f = [Biq::highpass(fs, 300.0, Q), Biq::highpass(fs, 300.0, Q), Biq::lowpass(fs, 3400.0, Q), Biq::lowpass(fs, 3400.0, Q)];
    let banded: Vec<f32> = x.iter().map(|&s| f.iter_mut().fold(s as f64, |a, b| b.run(a)) as f32).collect();
    let narrow = tonefold_dsp::resample::resample(&banded, rate, 8000);
    narrow
        .iter()
        .map(|&s| {
            let mu = 255.0;
            let x = (s as f64).clamp(-1.0, 1.0);
            let c = x.signum() * libm::log(1.0 + mu * x.abs()) / libm::log(1.0 + mu);
            let q = libm::round(c * 127.0) / 127.0;
            (q.signum() * (libm::pow(1.0 + mu, q.abs()) - 1.0) / mu) as f32
        })
        .collect()
}

pub fn white(n: usize, rms_dbfs: f32, seed: u64) -> Vec<f32> {
    let a = libm::pow(10.0, rms_dbfs as f64 / 20.0) as f32 * 1.732;
    let mut rng = Rng::new(seed);
    (0..n).map(|_| a * rng.sym()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utterance_has_the_requested_pitch_syllables_and_level() {
        let v = Voice::low();
        let u = Utt { dur: 2.0, syl_rate: 4.0, contour: Contour::Flat, level_db: 0.0 };
        let x = render(&v, &u, 16000, 1);
        assert_eq!(x.len(), 32000);
        let mut fr = crate::frames::Front::new(16000);
        fr.push(&x);
        fr.finish_input();
        let frames: Vec<_> = std::iter::from_fn(|| fr.next(f32::NEG_INFINITY)).collect();
        let voiced: Vec<f32> = frames.iter().filter(|f| f.voicing > 0.85 && f.f0 > 0.0).map(|f| f.f0).collect();
        assert!(voiced.len() > 60, "voiced frames {}", voiced.len());
        let med = {
            let mut s = voiced.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            s[s.len() / 2]
        };
        assert!((med - 115.0).abs() < 2.0, "median f0 {med}");
        let loud = frames.iter().map(|f| f.db).fold(f32::NEG_INFINITY, f32::max);
        assert!((-31.0..-21.0).contains(&loud), "peak hop level {loud} dBFS");
    }

    #[test]
    fn telephony_is_narrowband_8k() {
        let x = render(&Voice::high(), &Utt::speech(1.0), 16000, 3);
        let t = telephony(&x, 16000);
        assert_eq!(t.len(), 8000);
        assert!(t.iter().any(|v| v.abs() > 0.01));
    }
}
