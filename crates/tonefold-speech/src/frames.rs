
use tonefold_dsp::{
    kweight::{self, Biquad},
    resample::Resampler,
};
use tonefold_fft::{RealFft, C32};

pub const RATE: u32 = 16_000;
pub const HOP: usize = 160;
pub const HOP_S: f64 = HOP as f64 / RATE as f64;
const N512: usize = 512;
pub const BINS: usize = N512 / 2 + 1;
pub const BIN_HZ: f64 = RATE as f64 / N512 as f64;
const N1024: usize = 1024;
pub const BINS_T: usize = N1024 / 2 + 1;
pub const BIN_HZ_T: f64 = RATE as f64 / N1024 as f64;
const YWIN: usize = 640;
const Y_W: usize = 400;
const TAU_MIN: usize = 40;
const TAU_MAX: usize = 228;
const YIN_THRESHOLD: f32 = 0.15;
const EPS: f32 = 1e-12;
pub const MEL_BANDS: usize = 20;

#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub db: f32,
    pub lk: f32,
    pub f0: f32,
    pub voicing: f32,
    pub flatness: f32,
    pub flux: f32,
    pub centroid_hz: f32,
    pub tonality2: f32,
    pub peaks: [(f32, f32); 2],
    pub band_share: f32,
    pub zcr: f32,
    pub zero: bool,
    pub peak: f32,
    pub mel: [f32; MEL_BANDS],
}

pub struct Front {
    rs: Resampler,
    rate: u32,
    pending: Vec<f32>,
    hist: Vec<f32>,
    kw: [Biquad; 2],
    fft512: RealFft,
    fft1024: RealFft,
    win512: Vec<f32>,
    win1024: Vec<f32>,
    scratch: Vec<f32>,
    spec: Vec<C32>,
    prev_log: Vec<f32>,
    primed: bool,
    d: Vec<f32>,
    cmnd: Vec<f32>,
    yu: Vec<C32>,
    ybuf: Vec<f32>,
    prefix_sq: Vec<f32>,
    hops: u64,
    pub power: Vec<f32>,
    pub cspec: Vec<C32>,
    pub power_t: Vec<f32>,
    pub hop: Vec<f32>,
}

pub(crate) struct Scratch {
    fft_scratch: Vec<f32>,
    spec: Vec<C32>,
    yu: Vec<C32>,
    ybuf: Vec<f32>,
    d: Vec<f32>,
    cmnd: Vec<f32>,
    prefix_sq: Vec<f32>,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Self {
            fft_scratch: vec![0.0; N1024],
            spec: vec![[0.0; 2]; BINS_T],
            yu: vec![[0.0; 2]; BINS_T],
            ybuf: vec![0.0; N1024],
            d: vec![0.0; TAU_MAX + 1],
            cmnd: vec![0.0; TAU_MAX + 1],
            prefix_sq: vec![0.0; Y_W + TAU_MAX + 1],
        }
    }
}

pub(crate) fn hop_window(buf: &[f32], i: usize) -> &[f32] {
    &buf[(i + 1) * HOP..(i + 1) * HOP + N1024]
}

pub(crate) struct MelBand {
    start: usize,
    weights: Vec<f32>,
}

fn mel_filterbank() -> &'static [MelBand; MEL_BANDS] {
    static TABLE: std::sync::OnceLock<[MelBand; MEL_BANDS]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let hz_to_mel = |hz: f64| 2595.0 * libm::log10(1.0 + hz / 700.0);
        let mel_to_hz = |m: f64| 700.0 * (libm::pow(10.0, m / 2595.0) - 1.0);
        let (lo, hi) = (hz_to_mel(80.0), hz_to_mel(3800.0));
        let mut points = [0.0f64; MEL_BANDS + 2];
        for (i, p) in points.iter_mut().enumerate() {
            *p = mel_to_hz(lo + (hi - lo) * i as f64 / (MEL_BANDS + 1) as f64);
        }
        std::array::from_fn(|b| {
            let (f0, f1, f2) = (points[b], points[b + 1], points[b + 2]);
            let first = ((f0 / BIN_HZ).ceil() as usize).max(0).min(BINS - 1);
            let last = ((f2 / BIN_HZ).floor() as usize).min(BINS - 1);
            let weights = (first..=last)
                .map(|k| {
                    let hz = k as f64 * BIN_HZ;
                    let w = if hz <= f0 || hz >= f2 {
                        0.0
                    } else if hz < f1 {
                        (hz - f0) / (f1 - f0)
                    } else {
                        (f2 - hz) / (f2 - f1)
                    };
                    w as f32
                })
                .collect();
            MelBand { start: first, weights }
        })
    })
}

fn mel_energy(bank: &[MelBand; MEL_BANDS], power: &[f32], out: &mut [f32; MEL_BANDS]) {
    for (b, slot) in bank.iter().zip(out.iter_mut()) {
        let e: f32 = b.weights.iter().zip(&power[b.start..b.start + b.weights.len()]).map(|(w, p)| w * p).sum();
        *slot = e.max(EPS).ln();
    }
}

pub(crate) fn measure(front: &Front, sc: &mut Scratch, window: &[f32], pitch_gate_db: f32, power_out: &mut [f32], cspec_out: &mut [C32], hop_out: &mut [f32]) -> Frame {
    debug_assert_eq!(window.len(), N1024);
    let hop = &window[N1024 - HOP..];
    hop_out.copy_from_slice(hop);
    let mut f = Frame::default();
    let (mut ms, mut zc, mut peak, mut zero) = (0f64, 0u32, 0f32, true);
    let mut prev = 0f32;
    for &s in hop {
        ms += (s as f64) * (s as f64);
        if (s >= 0.0) != (prev >= 0.0) {
            zc += 1;
        }
        prev = s;
        peak = peak.max(s.abs());
        zero &= s == 0.0;
    }
    f.db = (10.0 * libm::log10(ms / HOP as f64 + EPS as f64)) as f32;
    f.zcr = zc as f32 / HOP as f32;
    f.peak = peak;
    f.zero = zero;

    let mut buf512 = [0f32; N512];
    for i in 0..N512 {
        buf512[i] = window[N1024 - N512 + i] * front.win512[i];
    }
    let m = front.fft512.scratch_len();
    front.fft512.forward(&buf512, &mut sc.fft_scratch[..m], &mut sc.spec[..BINS]);
    cspec_out.copy_from_slice(&sc.spec[..BINS]);
    for k in 0..BINS {
        let c = sc.spec[k];
        power_out[k] = c[0] * c[0] + c[1] * c[1];
    }
    mel_energy(mel_filterbank(), power_out, &mut f.mel);
    let mut buf1024 = [0f32; N1024];
    for i in 0..N1024 {
        buf1024[i] = window[i] * front.win1024[i];
    }
    let m = front.fft1024.scratch_len();
    front.fft1024.forward(&buf1024, &mut sc.fft_scratch[..m], &mut sc.spec[..BINS_T]);
    let mut power_t = [0f32; BINS_T];
    for k in 0..BINS_T {
        let c = sc.spec[k];
        power_t[k] = c[0] * c[0] + c[1] * c[1];
    }

    let bin = |hz: f64| (hz / BIN_HZ).round() as usize;
    let (a, b) = (bin(200.0), bin(3400.0));
    let (mut lsum, mut asum) = (0f64, 0f64);
    for k in a..=b {
        let p = power_out[k] as f64 + 1e-12;
        lsum += libm::log(p);
        asum += p;
    }
    let cnt = (b - a + 1) as f64;
    f.flatness = libm::exp(lsum / cnt - libm::log(asum / cnt)).clamp(0.0, 1.0) as f32;

    let (fa, fb) = (bin(100.0), bin(4000.0));
    let (mut num, mut den) = (0f64, 0f64);
    for k in fa..=fb {
        num += k as f64 * BIN_HZ * power_out[k] as f64;
        den += power_out[k] as f64;
    }
    f.centroid_hz = if den > 1e-12 { (num / den) as f32 } else { 0.0 };

    let (ta, tb) = ((100.0 / BIN_HZ_T) as usize, (4000.0 / BIN_HZ_T) as usize);
    let total: f32 = power_t[ta..=tb].iter().sum();
    if total > 1e-12 {
        let cluster = |k: usize| power_t[k - 1] + power_t[k] + power_t[k + 1];
        let (mut k1, mut p1) = (ta + 1, 0f32);
        for k in ta + 1..tb {
            let c = cluster(k);
            if c > p1 {
                (k1, p1) = (k, c);
            }
        }
        let (mut k2, mut p2) = (0usize, 0f32);
        for k in ta + 1..tb {
            if k.abs_diff(k1) >= 5 {
                let c = cluster(k);
                if c > p2 {
                    (k2, p2) = (k, c);
                }
            }
        }
        let refine = |k: usize| -> f32 {
            let l = |i: usize| libm::log(power_t[i] as f64 + 1e-18);
            let (a, b, c) = (l(k - 1), l(k), l(k + 1));
            let den = a - 2.0 * b + c;
            let d = if den.abs() > 1e-9 { (0.5 * (a - c) / den).clamp(-1.0, 1.0) } else { 0.0 };
            ((k as f64 + d) * BIN_HZ_T) as f32
        };
        f.peaks[0] = (refine(k1), (p1 / total).min(1.0));
        if k2 > 0 {
            f.peaks[1] = (refine(k2), (p2 / total).min(1.0));
        }
        let (lo, hi) = (k1.saturating_sub(5).max(ta), (k1 + 5).min(tb));
        f.band_share = (power_t[lo..=hi].iter().sum::<f32>() / total).min(1.0);
        f.tonality2 = ((p1 + p2) / total).max(f.band_share).min(1.0);
    }

    if !zero && f.db >= pitch_gate_db {
        yin_measure(front, sc, window, &mut f);
    }
    f
}

fn yin_measure(front: &Front, sc: &mut Scratch, window: &[f32], f: &mut Frame) {
    let x = &window[window.len() - YWIN..];
    let e: f32 = x.iter().map(|v| v * v).sum();
    if e < 1e-9 {
        return;
    }
    let w = Y_W + TAU_MAX;
    sc.ybuf.iter_mut().for_each(|v| *v = 0.0);
    sc.ybuf[..Y_W].copy_from_slice(&x[..Y_W]);
    front.fft1024.forward(&sc.ybuf, &mut sc.fft_scratch, &mut sc.yu);
    sc.ybuf.iter_mut().for_each(|v| *v = 0.0);
    sc.ybuf[..w].copy_from_slice(&x[..w]);
    front.fft1024.forward(&sc.ybuf, &mut sc.fft_scratch, &mut sc.spec);
    for (u, v) in sc.yu.iter().zip(sc.spec.iter_mut()) {
        *v = [u[0] * v[0] + u[1] * v[1], u[0] * v[1] - u[1] * v[0]];
    }
    front.fft1024.inverse(&sc.spec, &mut sc.fft_scratch, &mut sc.ybuf);
    let mut psum = 0f64;
    sc.prefix_sq[0] = 0.0;
    for (i, &v) in x[..w].iter().enumerate() {
        psum += (v * v) as f64;
        sc.prefix_sq[i + 1] = psum as f32;
    }
    let e0 = sc.ybuf[0];
    for tau in 1..=TAU_MAX {
        let eshift = sc.prefix_sq[tau + Y_W] - sc.prefix_sq[tau];
        sc.d[tau] = (e0 - 2.0 * sc.ybuf[tau] + eshift).max(0.0);
    }
    let mut run = 0f32;
    sc.cmnd[0] = 1.0;
    for tau in 1..=TAU_MAX {
        run += sc.d[tau];
        sc.cmnd[tau] = if run > 0.0 { sc.d[tau] * tau as f32 / run } else { 1.0 };
    }
    let mut best = 0usize;
    let mut tau = TAU_MIN;
    while tau <= TAU_MAX {
        if sc.cmnd[tau] < YIN_THRESHOLD {
            while tau < TAU_MAX && sc.cmnd[tau + 1] < sc.cmnd[tau] {
                tau += 1;
            }
            best = tau;
            break;
        }
        tau += 1;
    }
    if best > 0 {
        let (a, b, c) = (sc.cmnd[best - 1], sc.cmnd[best], if best < TAU_MAX { sc.cmnd[best + 1] } else { sc.cmnd[best] });
        let den = a - 2.0 * b + c;
        let shift = if den.abs() > 1e-9 { 0.5 * (a - c) / den } else { 0.0 };
        let t = best as f32 + shift.clamp(-1.0, 1.0);
        f.f0 = RATE as f32 / t;
        f.voicing = (1.0 - sc.cmnd[best]).clamp(0.0, 1.0);
    } else {
        let m = sc.cmnd[TAU_MIN..=TAU_MAX].iter().copied().fold(f32::INFINITY, f32::min);
        f.voicing = (1.0 - m).clamp(0.0, 1.0);
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * i as f64 / n as f64)) as f32).collect()
}

impl Front {
    pub fn new(native_rate: u32) -> Self {
        let fft512 = RealFft::new(N512);
        let fft1024 = RealFft::new(N1024);
        let scratch = vec![0f32; fft1024.scratch_len().max(fft512.scratch_len())];
        Self {
            rs: Resampler::new(native_rate, RATE),
            rate: native_rate,
            pending: Vec::new(),
            hist: vec![0.0; N1024],
            kw: kweight::k_weighting(RATE as f64),
            win512: hann(N512),
            win1024: hann(N1024),
            spec: vec![[0.0; 2]; N1024 / 2 + 1],
            fft512,
            fft1024,
            scratch,
            prev_log: vec![0.0; BINS],
            primed: false,
            d: vec![0.0; TAU_MAX + 1],
            cmnd: vec![0.0; TAU_MAX + 1],
            yu: vec![[0.0; 2]; BINS_T],
            ybuf: vec![0.0; N1024],
            prefix_sq: vec![0.0; Y_W + TAU_MAX + 1],
            hops: 0,
            power: vec![0.0; BINS],
            cspec: vec![[0.0; 2]; BINS],
            power_t: vec![0.0; BINS_T],
            hop: vec![0.0; HOP],
        }
    }

    pub fn native_rate(&self) -> u32 {
        self.rate
    }
    pub fn hops(&self) -> u64 {
        self.hops
    }

    pub fn push(&mut self, x: &[f32]) {
        self.rs.push(x, &mut self.pending);
    }

    pub fn finish_input(&mut self) {
        self.rs.finish(&mut self.pending);
    }

    pub fn ready(&self) -> bool {
        self.pending.len() >= HOP
    }

    pub fn ready_hops(&self) -> usize {
        self.pending.len() / HOP
    }

    pub(crate) fn batch_window(&self, count: usize) -> Vec<f32> {
        let mut buf = Vec::with_capacity(N1024 + count * HOP);
        buf.extend_from_slice(&self.hist);
        buf.extend_from_slice(&self.pending[..count * HOP]);
        buf
    }

    pub(crate) fn commit_batch(&mut self, count: usize) {
        let consumed = count * HOP;
        if consumed >= N1024 {
            self.hist.copy_from_slice(&self.pending[consumed - N1024..consumed]);
        } else {
            let keep_old = N1024 - consumed;
            let n = self.hist.len();
            self.hist.copy_within(n - keep_old.., 0);
            self.hist[keep_old..].copy_from_slice(&self.pending[..consumed]);
        }
        self.pending.drain(..consumed);
        self.hops += count as u64;
    }

    pub(crate) fn finish_lk_flux(&mut self, frames: &mut [Frame], hop: &[f32], power: &[f32]) {
        let bin = |hz: f64| (hz / BIN_HZ).round() as usize;
        let (fa, fb) = (bin(100.0), bin(4000.0));
        for (i, f) in frames.iter_mut().enumerate() {
            let mut kms = 0f64;
            for &s in &hop[i * HOP..(i + 1) * HOP] {
                let k = kweight::chain(&mut self.kw, s as f64);
                kms += k * k;
            }
            f.lk = (kms / HOP as f64) as f32;

            let p = &power[i * BINS..(i + 1) * BINS];
            let mut flux = 0f32;
            for k in fa..=fb {
                let lp = libm::logf(p[k] + 1e-9);
                if self.primed {
                    flux += (lp - self.prev_log[k]).max(0.0);
                }
                self.prev_log[k] = lp;
            }
            self.primed = true;
            f.flux = flux / (fb - fa + 1) as f32;
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self, pitch_gate_db: f32) -> Option<Frame> {
        if self.pending.len() < HOP {
            return None;
        }
        self.hop.copy_from_slice(&self.pending[..HOP]);
        self.pending.drain(..HOP);
        self.hist.drain(..HOP);
        self.hist.extend_from_slice(&self.hop);
        self.hops += 1;

        let mut f = Frame::default();
        let (mut ms, mut kms, mut zc, mut peak, mut zero) = (0f64, 0f64, 0u32, 0f32, true);
        let mut prev = 0f32;
        for &s in &self.hop {
            ms += (s as f64) * (s as f64);
            let k = kweight::chain(&mut self.kw, s as f64);
            kms += k * k;
            if (s >= 0.0) != (prev >= 0.0) {
                zc += 1;
            }
            prev = s;
            peak = peak.max(s.abs());
            zero &= s == 0.0;
        }
        f.db = (10.0 * libm::log10(ms / HOP as f64 + EPS as f64)) as f32;
        f.lk = (kms / HOP as f64) as f32;
        f.zcr = zc as f32 / HOP as f32;
        f.peak = peak;
        f.zero = zero;

        self.spectra(&mut f);
        if !zero && f.db >= pitch_gate_db {
            self.yin(&mut f);
        }
        Some(f)
    }

    fn spectra(&mut self, f: &mut Frame) {
        let n = self.hist.len();
        let mut buf = [0f32; N512];
        for i in 0..N512 {
            buf[i] = self.hist[n - N512 + i] * self.win512[i];
        }
        let m = self.fft512.scratch_len();
        self.fft512.forward(&buf, &mut self.scratch[..m], &mut self.spec[..BINS]);
        self.cspec.copy_from_slice(&self.spec[..BINS]);
        for k in 0..BINS {
            let c = self.spec[k];
            self.power[k] = c[0] * c[0] + c[1] * c[1];
        }
        mel_energy(mel_filterbank(), &self.power, &mut f.mel);
        let mut b1024 = [0f32; N1024];
        for i in 0..N1024 {
            b1024[i] = self.hist[i] * self.win1024[i];
        }
        let m = self.fft1024.scratch_len();
        self.fft1024.forward(&b1024, &mut self.scratch[..m], &mut self.spec[..BINS_T]);
        for k in 0..BINS_T {
            let c = self.spec[k];
            self.power_t[k] = c[0] * c[0] + c[1] * c[1];
        }

        let bin = |hz: f64| (hz / BIN_HZ).round() as usize;
        let (a, b) = (bin(200.0), bin(3400.0));
        let (mut lsum, mut asum) = (0f64, 0f64);
        for k in a..=b {
            let p = self.power[k] as f64 + 1e-12;
            lsum += libm::log(p);
            asum += p;
        }
        let cnt = (b - a + 1) as f64;
        f.flatness = libm::exp(lsum / cnt - libm::log(asum / cnt)).clamp(0.0, 1.0) as f32;

        let (fa, fb) = (bin(100.0), bin(4000.0));
        let (mut flux, mut num, mut den) = (0f32, 0f64, 0f64);
        for k in fa..=fb {
            let lp = libm::logf(self.power[k] + 1e-9);
            if self.primed {
                flux += (lp - self.prev_log[k]).max(0.0);
            }
            self.prev_log[k] = lp;
            num += k as f64 * BIN_HZ * self.power[k] as f64;
            den += self.power[k] as f64;
        }
        self.primed = true;
        f.flux = flux / (fb - fa + 1) as f32;
        f.centroid_hz = if den > 1e-12 { (num / den) as f32 } else { 0.0 };

        let (ta, tb) = ((100.0 / BIN_HZ_T) as usize, (4000.0 / BIN_HZ_T) as usize);
        let total: f32 = self.power_t[ta..=tb].iter().sum();
        if total > 1e-12 {
            let cluster = |k: usize| self.power_t[k - 1] + self.power_t[k] + self.power_t[k + 1];
            let (mut k1, mut p1) = (ta + 1, 0f32);
            for k in ta + 1..tb {
                let c = cluster(k);
                if c > p1 {
                    (k1, p1) = (k, c);
                }
            }
            let (mut k2, mut p2) = (0usize, 0f32);
            for k in ta + 1..tb {
                if k.abs_diff(k1) >= 5 {
                    let c = cluster(k);
                    if c > p2 {
                        (k2, p2) = (k, c);
                    }
                }
            }
            let refine = |k: usize| -> f32 {
                let l = |i: usize| libm::log(self.power_t[i] as f64 + 1e-18);
                let (a, b, c) = (l(k - 1), l(k), l(k + 1));
                let den = a - 2.0 * b + c;
                let d = if den.abs() > 1e-9 { (0.5 * (a - c) / den).clamp(-1.0, 1.0) } else { 0.0 };
                ((k as f64 + d) * BIN_HZ_T) as f32
            };
            f.peaks[0] = (refine(k1), (p1 / total).min(1.0));
            if k2 > 0 {
                f.peaks[1] = (refine(k2), (p2 / total).min(1.0));
            }
            let (lo, hi) = (k1.saturating_sub(5).max(ta), (k1 + 5).min(tb));
            f.band_share = (self.power_t[lo..=hi].iter().sum::<f32>() / total).min(1.0);
            f.tonality2 = ((p1 + p2) / total).max(f.band_share).min(1.0);
        }
    }

    fn yin(&mut self, f: &mut Frame) {
        let x = &self.hist[self.hist.len() - YWIN..];
        let e: f32 = x.iter().map(|v| v * v).sum();
        if e < 1e-9 {
            return;
        }
        let w = Y_W + TAU_MAX;
        self.ybuf.iter_mut().for_each(|v| *v = 0.0);
        self.ybuf[..Y_W].copy_from_slice(&x[..Y_W]);
        self.fft1024.forward(&self.ybuf, &mut self.scratch, &mut self.yu);
        self.ybuf.iter_mut().for_each(|v| *v = 0.0);
        self.ybuf[..w].copy_from_slice(&x[..w]);
        self.fft1024.forward(&self.ybuf, &mut self.scratch, &mut self.spec);
        for (u, v) in self.yu.iter().zip(self.spec.iter_mut()) {
            *v = [u[0] * v[0] + u[1] * v[1], u[0] * v[1] - u[1] * v[0]];
        }
        self.fft1024.inverse(&self.spec, &mut self.scratch, &mut self.ybuf);
        let mut psum = 0f64;
        self.prefix_sq[0] = 0.0;
        for (i, &v) in x[..w].iter().enumerate() {
            psum += (v * v) as f64;
            self.prefix_sq[i + 1] = psum as f32;
        }
        let e0 = self.ybuf[0];
        for tau in 1..=TAU_MAX {
            let eshift = self.prefix_sq[tau + Y_W] - self.prefix_sq[tau];
            self.d[tau] = (e0 - 2.0 * self.ybuf[tau] + eshift).max(0.0);
        }
        let mut run = 0f32;
        self.cmnd[0] = 1.0;
        for tau in 1..=TAU_MAX {
            run += self.d[tau];
            self.cmnd[tau] = if run > 0.0 { self.d[tau] * tau as f32 / run } else { 1.0 };
        }
        let mut best = 0usize;
        let mut tau = TAU_MIN;
        while tau <= TAU_MAX {
            if self.cmnd[tau] < YIN_THRESHOLD {
                while tau < TAU_MAX && self.cmnd[tau + 1] < self.cmnd[tau] {
                    tau += 1;
                }
                best = tau;
                break;
            }
            tau += 1;
        }
        if best > 0 {
            let (a, b, c) = (self.cmnd[best - 1], self.cmnd[best], if best < TAU_MAX { self.cmnd[best + 1] } else { self.cmnd[best] });
            let den = a - 2.0 * b + c;
            let shift = if den.abs() > 1e-9 { 0.5 * (a - c) / den } else { 0.0 };
            let t = best as f32 + shift.clamp(-1.0, 1.0);
            f.f0 = RATE as f32 / t;
            f.voicing = (1.0 - self.cmnd[best]).clamp(0.0, 1.0);
        } else {
            let m = self.cmnd[TAU_MIN..=TAU_MAX].iter().copied().fold(f32::INFINITY, f32::min);
            f.voicing = (1.0 - m).clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f64, fs: f64, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|i| a * libm::sin(2.0 * core::f64::consts::PI * f * i as f64 / fs) as f32).collect()
    }

    fn frames(x: &[f32], rate: u32) -> Vec<Frame> {
        let mut fr = Front::new(rate);
        fr.push(x);
        fr.finish_input();
        std::iter::from_fn(|| fr.next(f32::NEG_INFINITY)).collect()
    }

    #[test]
    fn batch_path_matches_next_bit_for_bit() {
        let mut x: Vec<f32> = (0..16000 * 3)
            .map(|i| {
                let t = i as f64 / 16000.0;
                (libm::sin(2.0 * core::f64::consts::PI * 180.0 * t) * 0.3 + libm::sin(2.0 * core::f64::consts::PI * 2200.0 * t) * 0.05) as f32
            })
            .collect();
        for s in &mut x[16000..16000 + 4000] {
            *s = 0.0;
        }
        let want = frames(&x, 16000);

        let mut fr = Front::new(16000);
        fr.push(&x);
        fr.finish_input();
        let count = fr.ready_hops();
        assert_eq!(count, want.len());
        let window = fr.batch_window(count);
        let mid = count / 2;
        let mut got = vec![Frame::default(); count];
        let mut power = vec![0f32; count * BINS];
        let mut cspec = vec![[0f32; 2]; count * BINS];
        let mut hop = vec![0f32; count * HOP];
        let mut sc1 = Scratch::new();
        let mut sc2 = Scratch::new();
        let (g1, g2) = got.split_at_mut(mid);
        let (p1, p2) = power.split_at_mut(mid * BINS);
        let (c1, c2) = cspec.split_at_mut(mid * BINS);
        let (h1, h2) = hop.split_at_mut(mid * HOP);
        std::thread::scope(|s| {
            s.spawn(|| {
                for i in 0..mid {
                    g1[i] = measure(&fr, &mut sc1, hop_window(&window, i), f32::NEG_INFINITY, &mut p1[i * BINS..(i + 1) * BINS], &mut c1[i * BINS..(i + 1) * BINS], &mut h1[i * HOP..(i + 1) * HOP]);
                }
            });
            s.spawn(|| {
                for i in 0..count - mid {
                    let j = mid + i;
                    g2[i] = measure(&fr, &mut sc2, hop_window(&window, j), f32::NEG_INFINITY, &mut p2[i * BINS..(i + 1) * BINS], &mut c2[i * BINS..(i + 1) * BINS], &mut h2[i * HOP..(i + 1) * HOP]);
                }
            });
        });
        fr.finish_lk_flux(&mut got, &hop, &power);
        fr.commit_batch(count);

        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            let bits = |f: &Frame| -> [u32; 16] {
                [
                    f.db.to_bits(),
                    f.lk.to_bits(),
                    f.f0.to_bits(),
                    f.voicing.to_bits(),
                    f.flatness.to_bits(),
                    f.flux.to_bits(),
                    f.centroid_hz.to_bits(),
                    f.tonality2.to_bits(),
                    f.band_share.to_bits(),
                    f.zcr.to_bits(),
                    f.zero as u32,
                    f.peak.to_bits(),
                    f.peaks[0].0.to_bits(),
                    f.peaks[0].1.to_bits(),
                    f.peaks[1].0.to_bits(),
                    f.peaks[1].1.to_bits(),
                ]
            };
            assert_eq!(bits(w), bits(g), "hop {i}");
            assert_eq!(w.mel.map(f32::to_bits), g.mel.map(f32::to_bits), "hop {i} mel");
        }
    }

    fn batch_measure_all(fr: &mut Front, gate: f32) -> Vec<Frame> {
        let count = fr.ready_hops();
        let window = fr.batch_window(count);
        let mut got = vec![Frame::default(); count];
        let mut power = vec![0f32; count * BINS];
        let mut cspec = vec![[0f32; 2]; count * BINS];
        let mut hop = vec![0f32; count * HOP];
        let mut sc = Scratch::new();
        for i in 0..count {
            got[i] = measure(fr, &mut sc, hop_window(&window, i), gate, &mut power[i * BINS..(i + 1) * BINS], &mut cspec[i * BINS..(i + 1) * BINS], &mut hop[i * HOP..(i + 1) * HOP]);
        }
        fr.finish_lk_flux(&mut got, &hop, &power);
        fr.commit_batch(count);
        got
    }

    #[test]
    fn batch_path_continues_correctly_across_several_batches() {
        let x: Vec<f32> = (0..48000 * 3)
            .map(|i| {
                let t = i as f64 / 48000.0;
                (libm::sin(2.0 * core::f64::consts::PI * 220.0 * t) * 0.4 + libm::sin(2.0 * core::f64::consts::PI * 3000.0 * t) * 0.05) as f32
            })
            .collect();
        let want = frames(&x, 48000);

        let mut fr = Front::new(48000);
        let mut got = Vec::new();
        for chunk in x.chunks(37_000) {
            fr.push(chunk);
            got.extend(batch_measure_all(&mut fr, f32::NEG_INFINITY));
        }
        fr.finish_input();
        got.extend(batch_measure_all(&mut fr, f32::NEG_INFINITY));

        assert_eq!(want.len(), got.len());
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert_eq!(w.f0.to_bits(), g.f0.to_bits(), "hop {i} f0");
            assert_eq!(w.flux.to_bits(), g.flux.to_bits(), "hop {i} flux");
            assert_eq!(w.lk.to_bits(), g.lk.to_bits(), "hop {i} lk");
            assert_eq!(w.db.to_bits(), g.db.to_bits(), "hop {i} db");
        }
    }

    #[test]
    fn level_and_hop_count() {
        let fs = frames(&sine(1000.0, 16000.0, 16000, 0.5), 16000);
        assert_eq!(fs.len(), 100, "10 ms hops");
        let mid = fs[50];
        assert!((mid.db - (10.0 * libm::log10(0.125) as f32)).abs() < 0.05, "{}", mid.db);
        assert!(!mid.zero && frames(&vec![0.0; 1600], 16000).iter().all(|f| f.zero && f.f0 == 0.0));
    }

    #[test]
    fn yin_tracks_a_harmonic_tone() {
        for &(f0, rate) in &[(100.0, 16000u32), (180.0, 16000), (250.0, 8000), (130.0, 48000), (320.0, 16000)] {
            let x: Vec<f32> = (0..rate as usize)
                .map(|i| {
                    let t = i as f64 / rate as f64;
                    (1..=6).map(|h| libm::sin(2.0 * core::f64::consts::PI * f0 * h as f64 * t) / h as f64).sum::<f64>() as f32 * 0.3
                })
                .collect();
            let fs = frames(&x, rate);
            let mid = &fs[30..70];
            let ok = mid.iter().filter(|f| f.f0 > 0.0 && (f.f0 as f64 - f0).abs() / f0 < 0.01).count();
            assert!(ok >= 38, "{f0} Hz @ {rate}: {ok}/40 frames within 1%");
            assert!(mid.iter().all(|f| f.voicing > 0.9));
        }
    }

    #[test]
    fn noise_is_unvoiced_and_flat() {
        let mut s = 12345u64;
        let x: Vec<f32> = (0..16000)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.2
            })
            .collect();
        let fs = frames(&x, 16000);
        let mid = &fs[20..80];
        assert!(mid.iter().filter(|f| f.f0 > 0.0).count() <= 2, "noise reads as pitched");
        let mean = mid.iter().map(|f| f.flatness).sum::<f32>() / mid.len() as f32;
        assert!((0.48..0.66).contains(&mean), "noise flatness {mean}");
        let tone = frames(&sine(440.0, 16000.0, 16000, 0.3), 16000);
        assert!(tone[50].flatness < 0.15, "tone flatness {}", tone[50].flatness);
    }

    #[test]
    fn chunking_does_not_change_a_bit() {
        let x: Vec<f32> = (0..24000).map(|i| (libm::sin(i as f64 * 0.05) * 0.3 + libm::sin(i as f64 * 0.31) * 0.1) as f32).collect();
        let whole = frames(&x, 44100);
        let mut fr = Front::new(44100);
        let mut got = Vec::new();
        for c in x.chunks(333) {
            fr.push(c);
            while let Some(f) = fr.next(f32::NEG_INFINITY) {
                got.push(f);
            }
        }
        fr.finish_input();
        while let Some(f) = fr.next(f32::NEG_INFINITY) {
            got.push(f);
        }
        assert_eq!(whole.len(), got.len());
        for (a, b) in whole.iter().zip(&got) {
            assert_eq!((a.db.to_bits(), a.f0.to_bits(), a.flux.to_bits(), a.lk.to_bits()), (b.db.to_bits(), b.f0.to_bits(), b.flux.to_bits(), b.lk.to_bits()));
        }
    }

    #[test]
    fn mel_bands_are_nonzero_for_a_tone_in_band() {
        let x = sine(500.0, RATE as f64, HOP * 8, 0.5);
        let fr = frames(&x, RATE);
        let f = *fr.last().unwrap();
        let (peak_band, peak_val) = f.mel.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        let floor = EPS.ln();
        assert!(*peak_val > floor + 10.0, "band {peak_band} not energised: {:?}", f.mel);
        let far_at_floor = f.mel.iter().enumerate().filter(|(i, _)| i.abs_diff(peak_band) > 2).all(|(_, v)| *v < floor + 5.0);
        assert!(far_at_floor, "a band far from the 500 Hz peak carries energy: {:?}", f.mel);
    }

    #[test]
    fn mel_bands_work_on_8khz_resampled_input() {
        let x = sine(500.0, 8000.0, (8000.0 * 0.08) as usize, 0.5);
        let fr = frames(&x, 8000);
        let f = *fr.last().unwrap();
        let peak_val = f.mel.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(peak_val > EPS.ln() + 10.0, "{:?}", f.mel);
    }

    #[test]
    fn mel_is_bit_identical_across_two_runs() {
        let x = sine(500.0, RATE as f64, HOP * 8, 0.5);
        let a = frames(&x, RATE);
        let b = frames(&x, RATE);
        assert_eq!(a.len(), b.len());
        for (fa, fb) in a.iter().zip(&b) {
            for (ma, mb) in fa.mel.iter().zip(&fb.mel) {
                assert_eq!(ma.to_bits(), mb.to_bits());
            }
        }
    }
}
