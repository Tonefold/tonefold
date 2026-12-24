
use ebur128::{EbuR128, Mode};
use std::path::Path;
use tonefold_dsp::measure;

fn oracle(planes: &[Vec<f32>], fs: u32) -> (f64, f64, f64) {
    let mut e = EbuR128::new(planes.len() as u32, fs, Mode::I | Mode::LRA | Mode::TRUE_PEAK).unwrap();
    let refs: Vec<&[f32]> = planes.iter().map(|p| p.as_slice()).collect();
    e.add_frames_planar_f32(&refs).unwrap();
    let tp = (0..planes.len() as u32).map(|c| e.true_peak(c).unwrap()).fold(0f64, f64::max);
    (e.loudness_global().unwrap(), e.loudness_range().unwrap(), 20.0 * tp.log10())
}

fn synth(fs: u32) -> Vec<Vec<f32>> {
    let mut l = Vec::new();
    let mut r = Vec::new();
    let mut noise = 0x1234_5678u32;
    for (secs, db) in [(10.0, -23.0), (6.0, -33.0), (3.0, -80.0), (6.0, -20.0)] {
        let a = 10f64.powf(db / 20.0);
        for n in 0..(secs * fs as f64) as usize {
            noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
            let w = (noise >> 8) as f64 / (1u32 << 24) as f64 - 0.5;
            let t = n as f64 / fs as f64;
            l.push((a * ((2.0 * std::f64::consts::PI * 997.0 * t).sin() * 0.8 + w * 0.4)) as f32);
            r.push((a * ((2.0 * std::f64::consts::PI * 1500.0 * t).sin() * 0.7 + w * 0.3)) as f32);
        }
    }
    vec![l, r]
}

fn check(name: &str, planes: &[Vec<f32>], fs: u32, lra_tol_10hz: f64) {
    let m = measure(planes, fs, true);
    let (oi, olra, otp) = oracle(planes, fs);
    println!("{name}: I {:.3} vs {:.3} | LRA {:.2} vs {:.2} | TP {:.2} vs {:.2} dBTP", m.integrated_lufs, oi, m.lra_lu, olra, m.true_peak_dbtp, otp);
    assert!((m.integrated_lufs - oi).abs() < 0.05, "{name}: integrated {} vs {}", m.integrated_lufs, oi);
    let subs = tonefold_dsp::loudness::sub_blocks(planes, fs);
    let p: Vec<f64> = subs.iter().map(|s| s[0] + s[1]).collect();
    let st1s: Vec<f64> = tonefold_dsp::loudness::short_term(&p).into_iter().step_by(10).collect();
    let lra1 = tonefold_dsp::loudness::lra(&st1s);
    assert!((lra1 - olra).abs() < 0.15, "{name}: LRA@1s {} vs {}", lra1, olra);
    assert!((m.lra_lu - olra).abs() < lra_tol_10hz, "{name}: LRA@10Hz {} vs {}", m.lra_lu, olra);
    assert!(m.true_peak_dbtp > otp - 0.1 && m.true_peak_dbtp < otp + 0.75, "{name}: TP {} vs {}", m.true_peak_dbtp, otp);
}

#[test]
fn synthetic_matches_oracle() {
    for fs in [44100, 48000] {
        check(&format!("synth {fs}"), &synth(fs), fs, 1.5);
    }
}

#[test]
fn real_files_match_oracle() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
    let Ok(rd) = std::fs::read_dir(&dir) else { return eprintln!("samples missing, skipped") };
    let mut files: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "mp3")).collect();
    files.sort();
    for f in files {
        let d = tonefold_decode::decode_file(&f).unwrap();
        check(f.file_name().unwrap().to_str().unwrap(), &d.planes, d.rate, 0.5);
    }
}

#[test]
fn mono_loss_known_answers() {
    let fs = 48000;
    let tone: Vec<f32> = (0..fs * 8).map(|n| (0.2 * (2.0 * std::f64::consts::PI * 440.0 * n as f64 / fs as f64).sin()) as f32).collect();
    let inv: Vec<f32> = tone.iter().map(|v| -v).collect();
    let other: Vec<f32> = (0..fs * 8).map(|n| (0.2 * (2.0 * std::f64::consts::PI * 1237.0 * n as f64 / fs as f64).sin()) as f32).collect();
    let dual = measure(&[tone.clone(), tone.clone()], fs, true);
    assert!(dual.mono_loss_lu.abs() < 0.01, "identical channels: {}", dual.mono_loss_lu);
    let unc = measure(&[tone.clone(), other], fs, true);
    assert!((unc.mono_loss_lu + 3.01).abs() < 0.1, "uncorrelated: {}", unc.mono_loss_lu);
    let out = measure(&[tone, inv], fs, true);
    assert!(out.mono_loss_lu < -40.0 || out.mono_loss_lu == f64::NEG_INFINITY || out.mono_loss_lu.is_nan() == false && out.mono_loss_lu < -40.0, "inverted: {}", out.mono_loss_lu);
}
