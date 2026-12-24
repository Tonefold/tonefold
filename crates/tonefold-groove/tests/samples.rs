use std::{path::PathBuf, time::Instant};
use tonefold_dsp::{pyramid::{decimate2, log_mel, mono}, rhythm};
use tonefold_groove::{analyze, bars, drums, hpss, Native};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../samples")
}

fn files() -> Vec<PathBuf> {
    let mut f: Vec<PathBuf> = std::fs::read_dir(dir()).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "mp3")).collect();
    f.sort();
    f
}

#[test]
#[ignore]
fn table() {
    println!("file | bpm | meter | bar_conf | gated | perc_share | swing(8th/16th/conf) | drums first-bar rows (conf) | micro rms ms (rateB / native)");
    for p in files() {
        let d = tonefold_decode::decode_file_parallel(&p).unwrap();
        let x = mono(&d.planes);
        let (rb, fs_b) = (decimate2(&x), d.rate as f64 / 2.0);
        let m = log_mel(&rb, fs_b);
        let r = rhythm::analyze(&m);
        let g = analyze(&m, &r, None);
        let gn = analyze(&m, &r, Some(Native { mono: &x, rate: d.rate }));
        let rows = g.drums.rows.join(" / ");
        println!(
            "{} | {:.1} | {}/{} | {:.2} | {} | {:.2} | {:.2}/{:.2}/{:.2} {} | {} ({:.2},{:.2},{:.2}) | {:.1} / {:.1} | sync {:?} | atk {:?}ms ({}) / {:?}ms ({})",
            p.file_name().unwrap().to_string_lossy(), r.beat_bpm, g.grid.beats_per_bar, if g.grid.downbeat_beats.is_empty() { "none" } else { "bars" }, g.grid.bar_conf, g.grid.downbeat_beats.is_empty(),
            g.hpss.perc_share, g.swing.ratio_8th, g.swing.ratio_16th, g.swing.conf, g.swing.level, rows, g.drums.conf[0], g.drums.conf[1], g.drums.conf[2], g.micro.rms_ms, gn.micro.rms_ms,
            g.sync.total, g.attack.ms.map(|v| v.round()), g.attack.n, gn.attack.ms.map(|v| v.round()), gn.attack.n
        );
    }
}

#[test]
#[ignore]
fn bars_evidence() {
    for p in files() {
        let d = tonefold_decode::decode_file_parallel(&p).unwrap();
        let m = log_mel(&decimate2(&mono(&d.planes)), d.rate as f64 / 2.0);
        let r = rhythm::analyze(&m);
        let (g, ev) = bars::bars_with_evidence(&m, &r);
        println!("{} M={} conf {:.2} phase {} z2/3/4 {:.1}/{:.1}/{:.1} profile {:.2?}", p.file_name().unwrap().to_string_lossy(), g.beats_per_bar, g.bar_conf, ev.phase, ev.z[2], ev.z[3], ev.z[4], ev.profile);
    }
}

#[test]
#[ignore]
fn timing() {
    let p = dir().join("Test.mp3");
    let d = tonefold_decode::decode_file_parallel(&p).unwrap();
    let x = mono(&d.planes);
    let m = log_mel(&decimate2(&x), d.rate as f64 / 2.0);
    let r = rhythm::analyze(&m);
    println!("Test.mp3: {:.1} s, {} frames, {} beats", d.seconds(), m.frames(), r.beats.len());
    let best = |f: &dyn Fn()| (0..5).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).fold(f64::MAX, f64::min);
    let hp = hpss::hpss(&m);
    let st = drums::streams(&hp, m.fps);
    let g = analyze(&m, &r, None);
    let nat = Native { mono: &x, rate: d.rate };
    println!("bars      {:.2} ms", best(&|| { std::hint::black_box(bars::bars(&m, &r)); }));
    println!("hpss      {:.2} ms", best(&|| { std::hint::black_box(hpss::hpss(&m)); }));
    println!("streams   {:.2} ms", best(&|| { std::hint::black_box(drums::streams(&hp, m.fps)); }));
    println!("drums(+beats, no native) {:.2} ms", best(&|| {
        let clock = tonefold_groove::Clock { fps: m.fps, native: None };
        let bt = tonefold_groove::beat_frames(&r.beats, &st, &clock);
        std::hint::black_box(drums::drums(&st, &g.grid, &bt, &clock));
    }));
    println!("analyze total (rate B only) {:.2} ms", best(&|| { std::hint::black_box(analyze(&m, &r, None)); }));
    println!("analyze total (+native)     {:.2} ms", best(&|| { std::hint::black_box(analyze(&m, &r, Some(nat))); }));
}

#[test]
#[ignore]
fn drum_coverage() {
    for p in files() {
        let d = tonefold_decode::decode_file_parallel(&p).unwrap();
        let m = log_mel(&decimate2(&mono(&d.planes)), d.rate as f64 / 2.0);
        let r = rhythm::analyze(&m);
        let g = analyze(&m, &r, None);
        let bt: Vec<f64> = g.grid.beats_s.iter().map(|s| s * m.fps).collect();
        let cov = |v: drums::Voice| {
            let ts: Vec<f64> = g.drums.hits.iter().filter(|h| h.voice == v).map(|h| h.t).collect();
            let n = ts.iter().count();
            let hit = bt.windows(2).filter(|w| ts.iter().any(|t| (*t - w[0]).abs() < 0.15 * (w[1] - w[0]))).count();
            (n, hit as f64 / (bt.len().max(2) - 1) as f64)
        };
        let (k, s, h) = (cov(drums::Voice::Kick), cov(drums::Voice::Snare), cov(drums::Voice::Hat));
        println!("{:24} beats {:4} | K n={} on-beat {:.2} | S n={} {:.2} | H n={} {:.2}", p.file_name().unwrap().to_string_lossy(), bt.len(), k.0, k.1, s.0, s.1, h.0, h.1);
    }
}

#[test]
#[ignore]
fn dump_mel() {
    let d = tonefold_decode::decode_file_parallel(&dir().join("Test.mp3")).unwrap();
    let m = log_mel(&decimate2(&mono(&d.planes)), d.rate as f64 / 2.0);
    let lin: Vec<u8> = m.data.iter().flat_map(|v| (libm_expm1(*v) * 1e-3).to_le_bytes()).collect();
    std::fs::write(std::env::var("DUMP").unwrap(), lin).unwrap();
    let h = hpss::hpss(&m);
    println!("rust perc_share {} harm_share {}", h.perc_share, h.harm_share);
}
fn libm_expm1(v: f32) -> f32 { (v as f64).exp_m1() as f32 }
