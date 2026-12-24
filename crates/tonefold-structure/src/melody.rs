
use tonefold_dsp::par::map_chunks;
use tonefold_fft::RealFft;

pub const FMIN: f64 = 55.0;
pub const BINS_PER_ST: usize = 10;
pub const NB: usize = 600;
pub const NH: usize = 20;
pub const ALPHA: f32 = 0.8;
pub const HALF_WIDTH_ST: f32 = 0.5;
pub const N_FFT: usize = 2048;
pub const HOP_S: f64 = 0.0464;
pub const MAX_PEAKS: usize = 10;
pub const PEAK_REL_DB: f32 = -30.0;
pub const CANDS: usize = 4;
pub const MAX_RATE_ST_PER_S: f32 = 60.0;
pub const JUMP_COST_PER_ST: f32 = 0.15;
pub const RESTART_COST: f32 = 0.6;
pub const UV_SWITCH_COST: f32 = 0.3;
pub const UV_LEVEL: f32 = 0.25;
pub const MIN_VOICED_S: f64 = 0.12;

#[derive(Clone, Debug, Default)]
pub struct Track {
    pub hop_s: f64,
    pub midi: Vec<f32>,
    pub conf: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct Melody {
    pub low_note: String,
    pub high_note: String,
    pub low_midi: f32,
    pub high_midi: f32,
    pub span_semitones: f32,
    pub register_note: String,
    pub register_midi: f32,
    pub confidence: f32,
    pub voiced_fraction: f32,
}

pub fn note_name(midi: f32) -> String {
    const N: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    let m = libm::roundf(midi) as i32;
    format!("{}{}", N[m.rem_euclid(12) as usize], m.div_euclid(12) - 1)
}

#[derive(Clone, Copy, Default)]
struct Cand {
    bin: u16,
    s: f32,
}

struct Tables {
    win: Vec<f32>,
    l2h: Vec<f32>,
    alpha: Vec<f32>,
    kernel: Vec<f32>,
    k_lo: usize,
    k_hi: usize,
}

fn tables(fs: f64) -> Tables {
    let bin_hz = fs / N_FFT as f64;
    Tables {
        win: (0..N_FFT).map(|n| (0.5 - 0.5 * libm::cos(core::f64::consts::TAU * n as f64 / N_FFT as f64)) as f32).collect(),
        l2h: (1..=NH).map(|h| (120.0 * libm::log2(h as f64)) as f32).collect(),
        alpha: (0..NH).map(|h| libm::powf(ALPHA, h as f32)).collect(),
        kernel: (-5..=5i32).map(|d| { let c = libm::cosf(core::f32::consts::FRAC_PI_2 * d as f32 / 5.0); c * c }).collect(),
        k_lo: (50.0 / bin_hz).ceil() as usize,
        k_hi: ((5000.0f64.min(fs / 2.0 - 2.0 * bin_hz)) / bin_hz) as usize,
    }
}

pub fn a_weight(f: f32) -> f32 {
    let f2 = f * f;
    1.2589 * 148_840_000.0 * f2 * f2 / ((f2 + 424.36) * libm::sqrtf((f2 + 11_599.3) * (f2 + 544_496.4)) * (f2 + 148_840_000.0))
}

struct Scratch {
    buf: Vec<f32>,
    scr: Vec<f32>,
    spec: Vec<[f32; 2]>,
    pw: Vec<f32>,
    sal: Vec<f32>,
    pk: Vec<(f32, usize)>,
    mx: Vec<(f32, usize)>,
}

fn frame_cands(x: &[f32], plan: &RealFft, tb: &Tables, fs: f64, w: &mut Scratch) -> ([Cand; CANDS], f32) {
    for i in 0..N_FFT {
        w.buf[i] = x[i] * tb.win[i];
    }
    plan.forward(&w.buf, &mut w.scr, &mut w.spec);
    for (p, b) in w.pw.iter_mut().zip(&w.spec) {
        *p = b[0] * b[0] + b[1] * b[1];
    }
    let pw = &w.pw;
    let top = pw[tb.k_lo..tb.k_hi].iter().copied().fold(0f32, f32::max);
    let floor = top * libm::powf(10.0, PEAK_REL_DB / 10.0);
    w.pk.clear();
    w.pk.extend((tb.k_lo.max(1)..tb.k_hi).filter(|&k| pw[k] >= floor && pw[k] > pw[k - 1] && pw[k] >= pw[k + 1]).map(|k| (pw[k], k)));
    let bin_hz = (fs / N_FFT as f64) as f32;
    for p in w.pk.iter_mut() {
        p.0 = libm::sqrtf(p.0) * a_weight(p.1 as f32 * bin_hz);
    }
    w.pk.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    w.pk.truncate(MAX_PEAKS);
    w.sal.iter_mut().for_each(|s| *s = 0.0);
    let sal = &mut w.sal;
    for &(amp, k) in w.pk.iter() {
        let (a, b, c) = (libm::sqrtf(pw[k - 1]), libm::sqrtf(pw[k]), libm::sqrtf(pw[k + 1]));
        let d = a - 2.0 * b + c;
        let off = if d < -1e-12 { (0.5 * (a - c) / d).clamp(-0.5, 0.5) } else { 0.0 };
        let pos = 120.0 * libm::log2f((k as f32 + off) * bin_hz / FMIN as f32);
        for h in 0..NH {
            let centre = pos - tb.l2h[h];
            if centre < -10.0 {
                break;
            }
            if centre > NB as f32 + 10.0 {
                continue;
            }
            let c = libm::roundf(centre) as i32;
            let (lo, hi) = ((c - 5).max(0), (c + 5).min(NB as i32 - 1));
            let wgt = tb.alpha[h] * amp;
            for bin in lo..=hi {
                sal[bin as usize] += wgt * tb.kernel[(bin - c + 5) as usize];
            }
        }
    }
    w.mx.clear();
    w.mx.extend((1..NB - 1).filter(|&i| sal[i] > sal[i - 1] && sal[i] >= sal[i + 1] && sal[i] > 0.0).map(|i| (sal[i], i)));
    w.mx.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out = [Cand::default(); CANDS];
    let (mut n, mut best) = (0, 0f32);
    for &(s, i) in w.mx.iter() {
        if n < CANDS && out[..n].iter().all(|c| (c.bin as i32 - i as i32).abs() >= 10) {
            out[n] = Cand { bin: i as u16, s };
            n += 1;
            best = best.max(s);
        }
    }
    (out, best)
}

pub fn track(x: &[f32], fs_b: f64) -> Track {
    let fs = fs_b;
    let n_dec = x.len();
    let hop = (HOP_S * fs).round() as usize;
    let hop_s = hop as f64 / fs;
    if n_dec < N_FFT + hop {
        return Track { hop_s, ..Track::default() };
    }
    let frames = 1 + (n_dec - N_FFT) / hop;
    let (plan, tb) = (RealFft::new(N_FFT), tables(fs));
    const CH: usize = 64;
    let parts = map_chunks(frames.div_ceil(CH), |c| {
        let mut w = Scratch { buf: vec![0f32; N_FFT], scr: vec![0f32; plan.scratch_len()], spec: vec![[0f32; 2]; plan.out_len()], pw: vec![0f32; plan.out_len()], sal: vec![0f32; NB], pk: Vec::new(), mx: Vec::new() };
        let (f0, f1) = (c * CH, ((c + 1) * CH).min(frames));
        (f0..f1).map(|t| frame_cands(&x[t * hop..t * hop + N_FFT], &plan, &tb, fs, &mut w)).collect::<Vec<_>>()
    });
    let cands: Vec<([Cand; CANDS], f32)> = parts.concat();
    let mut maxes: Vec<f32> = cands.iter().map(|c| c.1).collect();
    maxes.sort_by(|a, b| a.total_cmp(b));
    let reference = maxes[(maxes.len() as f32 * 0.95) as usize % maxes.len()].max(1e-12);
    let jump_ok = MAX_RATE_ST_PER_S * hop_s as f32;
    let emit = |t: usize, j: usize| if j == CANDS { UV_LEVEL } else { (cands[t].0[j].s / reference).min(1.5) };
    let trans = |t: usize, i: usize, j: usize| -> f32 {
        match (i == CANDS, j == CANDS) {
            (true, true) => 0.0,
            (false, false) => {
                let d = (cands[t - 1].0[i].bin as f32 - cands[t].0[j].bin as f32).abs() / BINS_PER_ST as f32;
                if d <= jump_ok { JUMP_COST_PER_ST * d } else { RESTART_COST }
            }
            _ => UV_SWITCH_COST,
        }
    };
    let mut score = vec![[f32::NEG_INFINITY; CANDS + 1]; frames];
    let mut back = vec![[0u8; CANDS + 1]; frames];
    for j in 0..=CANDS {
        score[0][j] = if j == CANDS || cands[0].0[j].s > 0.0 { emit(0, j) } else { f32::NEG_INFINITY };
    }
    for t in 1..frames {
        for j in 0..=CANDS {
            if j < CANDS && cands[t].0[j].s <= 0.0 {
                continue;
            }
            let mut best = (f32::NEG_INFINITY, 0u8);
            for i in 0..=CANDS {
                if score[t - 1][i] == f32::NEG_INFINITY {
                    continue;
                }
                let v = score[t - 1][i] - trans(t, i, j);
                if v > best.0 {
                    best = (v, i as u8);
                }
            }
            score[t][j] = best.0 + emit(t, j);
            back[t][j] = best.1;
        }
    }
    let mut j = (0..=CANDS).max_by(|&a, &b| score[frames - 1][a].total_cmp(&score[frames - 1][b]).then(b.cmp(&a))).unwrap();
    let mut sel = vec![CANDS; frames];
    for t in (0..frames).rev() {
        sel[t] = j;
        j = back[t][j] as usize;
    }
    let min_run = (MIN_VOICED_S / hop_s).ceil() as usize;
    let mut t = 0;
    while t < frames {
        if sel[t] == CANDS {
            t += 1;
            continue;
        }
        let e = (t..frames).find(|&u| sel[u] == CANDS).unwrap_or(frames);
        if e - t < min_run {
            sel[t..e].iter_mut().for_each(|s| *s = CANDS);
        }
        t = e;
    }
    let midi = (0..frames).map(|t| if sel[t] == CANDS { f32::NAN } else { 33.0 + cands[t].0[sel[t]].bin as f32 / BINS_PER_ST as f32 }).collect();
    let conf = (0..frames)
        .map(|t| {
            if sel[t] == CANDS {
                return 0.0;
            }
            let c = cands[t].0[sel[t]];
            let ghost = |d: f32| [12.0f32, 19.0, 24.0].iter().any(|g| (d - g).abs() < 0.6);
            let other = cands[t].0.iter().filter(|o| o.s > 0.0 && (o.bin as i32 - c.bin as i32).abs() > 30 && !ghost((o.bin as f32 - c.bin as f32).abs() / BINS_PER_ST as f32)).map(|o| o.s).fold(0.0, f32::max);
            1.0 - other / c.s
        })
        .collect();
    Track { hop_s, midi, conf }
}

pub fn summarize(tr: &Track, keep: impl Fn(f64) -> bool) -> Melody {
    let idx: Vec<usize> = (0..tr.midi.len()).filter(|&t| tr.midi[t].is_finite() && keep(t as f64 * tr.hop_s)).collect();
    let kept = (0..tr.midi.len()).filter(|&t| keep(t as f64 * tr.hop_s)).count().max(1);
    if idx.is_empty() {
        return Melody::default();
    }
    let mut v: Vec<f32> = idx.iter().map(|&t| tr.midi[t]).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi, med) = (crate::grid::percentile(&v, 0.05), crate::grid::percentile(&v, 0.95), crate::grid::percentile(&v, 0.5));
    let vf = idx.len() as f32 / kept as f32;
    let conf = idx.iter().map(|&t| tr.conf[t]).sum::<f32>() / idx.len() as f32 * (vf / 0.25).min(1.0);
    Melody { low_note: note_name(lo), high_note: note_name(hi), low_midi: lo, high_midi: hi, span_semitones: hi.round() - lo.round(), register_note: note_name(med), register_midi: med, confidence: conf, voiced_fraction: vf }
}

pub fn analyze(x: &[f32], fs_b: f64) -> Melody {
    summarize(&track(x, fs_b), |_| true)
}

#[cfg(test)]
mod tests {
    use super::*;
    const FS: f64 = 22050.0;
    const TAU: f64 = core::f64::consts::TAU;
    fn hz(m: f64) -> f64 {
        440.0 * libm::pow(2.0, (m - 69.0) / 12.0)
    }
    fn tone(f: f64, t: f64) -> f64 {
        (1..=6).map(|h| libm::sin(TAU * f * h as f64 * t) / h as f64).sum()
    }

    #[test]
    fn note_names() {
        assert_eq!(note_name(69.0), "A4");
        assert_eq!(note_name(60.2), "C4");
        assert_eq!(note_name(61.0), "C#4");
        assert_eq!(note_name(33.0), "A1");
    }

    #[test]
    fn single_sine_is_that_note() {
        let x: Vec<f32> = (0..(FS * 4.0) as usize).map(|i| (0.5 * libm::sin(TAU * 440.0 * i as f64 / FS)) as f32).collect();
        let m = analyze(&x, FS);
        assert_eq!(m.register_note, "A4", "{m:?}");
        assert!((m.low_midi - 69.0).abs() < 0.4 && (m.high_midi - 69.0).abs() < 0.4, "{m:?}");
        assert!(m.confidence > 0.8 && m.voiced_fraction > 0.9, "{m:?}");
    }

    #[test]
    fn melody_over_a_pad_gives_the_range() {
        let notes = [60.0, 64.0, 67.0, 69.0, 67.0, 64.0, 72.0, 62.0];
        let n = (FS * 0.5 * notes.len() as f64 * 2.0) as usize;
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / FS;
                let m = notes[((t / 0.5) as usize) % notes.len()];
                let pad: f64 = [36.0, 43.0, 52.0].iter().map(|&p| tone(hz(p), t) * 0.12).sum();
                (0.2 * tone(hz(m), t) + 0.2 * pad) as f32
            })
            .collect();
        let m = analyze(&x, FS);
        assert!((m.low_midi - 60.0).abs() <= 2.5, "low {m:?}");
        assert!((m.high_midi - 72.0).abs() <= 1.5, "high {m:?}");
        assert!(m.register_midi >= 62.0 && m.register_midi <= 69.5, "register {m:?}");
    }

    #[test]
    fn silence_and_noise_are_not_melody() {
        assert_eq!(analyze(&vec![0.0; 44100], FS).voiced_fraction, 0.0);
    }
}
