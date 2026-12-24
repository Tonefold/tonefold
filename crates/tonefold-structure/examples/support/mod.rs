#![allow(dead_code)]
use std::path::Path;
use tonefold_dsp::{loudness, pyramid, rhythm};
use tonefold_fft::RealFft;
use tonefold_structure::Inputs;

pub struct Prepared {
    pub fs_b: f64,
    pub mono_b: Vec<f32>,
    pub mel: pyramid::LogMel,
    pub onset: Vec<f32>,
    pub beats_s: Vec<f64>,
    pub bars: Vec<usize>,
    pub chroma: Vec<[f32; 12]>,
    pub sub: Vec<f64>,
    pub seconds: f64,
}

pub fn stand_in_chroma(x: &[f32], fs: f64, beats_s: &[f64]) -> Vec<[f32; 12]> {
    const N: usize = 2048;
    const HOP: usize = 1024;
    let plan = RealFft::new(N);
    let win: Vec<f32> = (0..N).map(|n| (0.5 - 0.5 * libm::cos(core::f64::consts::TAU * n as f64 / N as f64)) as f32).collect();
    let (mut buf, mut scr, mut out) = (vec![0f32; N], vec![0f32; plan.scratch_len()], vec![[0f32; 2]; plan.out_len()]);
    let pc: Vec<Option<usize>> = (0..=N / 2)
        .map(|k| {
            let f = k as f64 * fs / N as f64;
            (100.0..2000.0).contains(&f).then(|| (libm::round(69.0 + 12.0 * libm::log2(f / 440.0)) as i64).rem_euclid(12) as usize)
        })
        .collect();
    let frames = if x.len() >= N { 1 + (x.len() - N) / HOP } else { 0 };
    let mut fr: Vec<[f32; 12]> = Vec::with_capacity(frames);
    for t in 0..frames {
        for i in 0..N {
            buf[i] = x[t * HOP + i] * win[i];
        }
        plan.forward(&buf, &mut scr, &mut out);
        let mut c = [0f32; 12];
        for (k, p) in pc.iter().enumerate() {
            if let Some(p) = p {
                c[*p] += libm::sqrtf(out[k][0] * out[k][0] + out[k][1] * out[k][1]);
            }
        }
        fr.push(c);
    }
    let ft = |t: f64| ((t * fs - N as f64 / 2.0) / HOP as f64).round().max(0.0) as usize;
    (0..beats_s.len())
        .map(|i| {
            let a = ft(beats_s[i]).min(fr.len().saturating_sub(1));
            let b = ft(beats_s.get(i + 1).copied().unwrap_or(beats_s[i] + 0.5)).clamp(a + 1, fr.len().max(a + 1));
            let mut c = [0f32; 12];
            for f in &fr[a..b.min(fr.len())] {
                (0..12).for_each(|k| c[k] += f[k]);
            }
            let m = c.iter().copied().fold(1e-9f32, f32::max);
            c.iter_mut().for_each(|v| *v /= m);
            c
        })
        .collect()
}

pub fn prepare(path: &Path) -> Prepared {
    let d = tonefold_decode::decode_file_parallel(path).expect("decode");
    let mono = pyramid::mono(&d.planes);
    let mono_b = pyramid::decimate2(&mono);
    let fs_b = d.rate as f64 / 2.0;
    let mel = pyramid::log_mel(&mono_b, fs_b);
    let r = rhythm::analyze(&mel);
    let beats_s: Vec<f64> = r.beats.iter().map(|&f| f as f64 / mel.fps).collect();
    let bars: Vec<usize> = (0..beats_s.len()).step_by(4).collect();
    let chroma = stand_in_chroma(&mono_b, fs_b, &beats_s);
    let sub: Vec<f64> = loudness::sub_blocks(&d.planes, d.rate).iter().map(|s| s[0] + s[1]).collect();
    Prepared { fs_b, mono_b, mel, onset: r.onset, beats_s, bars, chroma, sub, seconds: d.seconds() }
}

impl Prepared {
    pub fn inputs(&self, with_bars: bool) -> Inputs<'_> {
        Inputs {
        net_sections: None,
            mel: &self.mel,
            beats_s: &self.beats_s,
            bar_starts: if with_bars { &self.bars } else { &[] },
            chroma: &self.chroma,
            sub_power: &self.sub,
            onset: &self.onset,
            tempo_windows_bpm: &[],
            keys: &[],
            mono_b: Some((&self.mono_b, self.fs_b)),
        }
    }
}
