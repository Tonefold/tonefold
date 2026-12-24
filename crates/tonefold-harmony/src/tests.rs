use crate::*;
use std::path::Path;

const FS: f64 = 11025.0;
const PI: f64 = core::f64::consts::PI;

fn midi_hz(m: f64, cents: f64) -> f64 {
    440.0 * libm::exp2((m - 69.0 + cents / 100.0) / 12.0)
}

fn add_tone(x: &mut [f32], a: usize, b: usize, f0: f64, amp: f32) {
    for k in 1..=8 {
        let f = f0 * k as f64;
        let g = amp * libm::pow(0.6, (k - 1) as f64) as f32;
        for n in a..b {
            x[n] += g * libm::sin(2.0 * PI * f * n as f64 / FS) as f32;
        }
    }
}

fn synth(prog: &[(usize, bool, bool)], beats: usize, spb: f64, cents: f64) -> (Vec<f32>, Vec<f64>) {
    let seg = (beats as f64 * spb * FS) as usize;
    let mut x = vec![0f32; seg * prog.len()];
    for (i, &(r, minor, d7)) in prog.iter().enumerate() {
        let (a, b) = (i * seg, (i + 1) * seg);
        add_tone(&mut x, a, b, midi_hz((36 + r) as f64, cents), 0.25);
        let mut notes = vec![0, if minor { 3 } else { 4 }, 7];
        if d7 {
            notes.push(10);
        }
        for n in notes {
            add_tone(&mut x, a, b, midi_hz((60 + r + n) as f64, cents), 0.1);
        }
    }
    let beats_s = (0..=beats * prog.len()).map(|i| i as f64 * spb).collect();
    (x, beats_s)
}

fn argmax(v: &[f32; 12]) -> usize {
    (0..12).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
}

#[test]
fn single_tone_lands_on_its_pitch_class() {
    for (m, pc) in [(69.0, 9), (60.0, 0), (64.0, 4), (45.0, 9)] {
        let mut x = vec![0f32; 11025 * 4];
        add_tone(&mut x, 0, 11025 * 4, midi_hz(m, 0.0), 0.3);
        let c = nnls_chroma(&x, FS);
        let mid = c.treble.len() / 2;
        let t = c.treble[mid];
        assert_eq!(argmax(&t), pc, "midi {m}: {t:?}");
        assert!(t[pc] > 2.0 * (0..12).filter(|&k| k != pc).map(|k| t[k]).fold(0f32, f32::max), "midi {m}: {t:?}");
    }
}

#[test]
fn bass_note_harmonics_are_explained_by_the_fundamental() {
    let mut x = vec![0f32; 11025 * 4];
    add_tone(&mut x, 0, 11025 * 4, midi_hz(40.0, 0.0), 0.3);
    let c = nnls_chroma(&x, FS);
    let b = c.bass[c.bass.len() / 2];
    assert_eq!(argmax(&b), 4);
    assert!(b[4] > 4.0 * (0..12).filter(|&k| k != 4).map(|k| b[k]).fold(0f32, f32::max), "{b:?}");
}

#[test]
fn tuning_compensation() {
    let prog = [(9, true, false), (5, false, false)];
    let (a, _) = synth(&prog, 8, 0.5, 0.0);
    let (b, _) = synth(&prog, 8, 0.5, 40.0);
    let (ca, cb) = (nnls_chroma(&a, FS), nnls_chroma(&b, FS));
    let mut num = 0f64;
    let (mut na, mut nb) = (0f64, 0f64);
    for t in 3..ca.treble.len() - 3 {
        for k in 0..12 {
            let (x, y) = (ca.treble[t][k] as f64, cb.treble[t][k] as f64);
            num += x * y;
            na += x * x;
            nb += y * y;
        }
    }
    assert!(num / libm::sqrt(na * nb) > 0.9, "cosine {}", num / libm::sqrt(na * nb));
}

#[test]
fn silence_gives_zero_chroma_and_no_chord() {
    let x = vec![0f32; 11025 * 8];
    let beats: Vec<f64> = (0..=12).map(|i| i as f64 * 0.5).collect();
    let h = analyze(&x, FS, &beats, &[]);
    assert!(h.chroma.treble.iter().all(|r| r.iter().all(|v| *v == 0.0)));
    assert!(h.chords.iter().all(|c| c.label == "N"));
}

#[test]
fn synthetic_progression_decodes() {
    let one = [(9, true, false), (5, false, false), (0, false, false), (7, false, false)];
    let prog: Vec<_> = (0..4).flat_map(|_| one).collect();
    let (x, beats) = synth(&prog, 4, 0.5, 0.0);
    let bars: Vec<usize> = (0..prog.len()).map(|i| i * 4).collect();
    let h = analyze(&x, FS, &beats, &bars);
    assert!(h.key.name == "A minor" || h.key.name == "C major", "{}", h.key.name);
    let labels: Vec<_> = h.chords.iter().map(|c| c.label.as_str()).collect();
    let want: Vec<String> = prog.iter().map(|&(r, m, _)| format!("{}{}", TONICS[r], if m { "m" } else { "" })).collect();
    let n_beats = h.beat_chroma.len();
    let ok = (0..n_beats)
        .filter(|&i| h.chords.iter().find(|c| c.beat_start <= i && i < c.beat_end).unwrap().label == want[i / 4])
        .count();
    assert!(ok as f64 / n_beats as f64 >= 0.9, "{ok}/{n_beats}: {labels:?}");
    assert_eq!(h.beats_per_bar, 4);
    assert!(h.harmonic_rhythm > 0.7 && h.harmonic_rhythm < 1.3, "{}", h.harmonic_rhythm);
}

#[test]
fn synthetic_minor_key_and_roman_numerals() {
    let one = [(9, true, false), (2, true, false), (4, false, true), (9, true, false)];
    let prog: Vec<_> = (0..4).flat_map(|_| one).collect();
    let (x, beats) = synth(&prog, 4, 0.5, 0.0);
    let h = analyze(&x, FS, &beats, &[]);
    assert_eq!(h.key.name, "A minor", "{:?}", h.key);
    assert_eq!(h.key.camelot, "8A");
    assert_eq!(h.key.open_key, "1m");
    let rn = roman_progression(&h.key, &h.chords);
    assert!(rn.starts_with("i iv V"), "{rn} / {:?}", h.chords.iter().map(|c| &c.label).collect::<Vec<_>>());
}

#[test]
fn roman_numerals_follow_the_brief() {
    let key = |tonic, minor| KeyEstimate { tonic, minor, ..estimate_key(&[]) };
    let seg = |root: u8, quality| ChordSeg { beat_start: 0, beat_end: 1, t0_s: 0.0, t1_s: 1.0, label: String::new(), root: Some(root), quality, confidence: 1.0 };
    let am = key(9, true);
    let segs: Vec<_> = [(9, Quality::Minor), (5, Quality::Major), (0, Quality::Major), (7, Quality::Major)].iter().map(|&(r, q)| seg(r, q)).collect();
    assert_eq!(roman_progression(&am, &segs), "i VI III VII");
    assert_eq!(roman(&key(0, false), &seg(7, Quality::Dom7)), "V7");
    assert_eq!(roman(&key(0, false), &seg(2, Quality::Minor)), "ii");
    assert_eq!(roman(&key(0, false), &seg(11, Quality::Dim)), "vii°");
}

#[test]
fn bar_prior_pulls_changes_onto_bar_lines() {
    let c = |r: usize| {
        let mut t = [0f32; 12];
        for n in [0, 4, 7] {
            t[(r + n) % 12] = 1.0;
        }
        let mut b = [0f32; 12];
        b[r] = 1.0;
        (t, b)
    };
    let mut bc: Vec<_> = (0..16).map(|i| if i < 7 { c(0) } else { c(7) }).collect();
    let (a, b) = (c(0), c(7));
    bc[7] = (std::array::from_fn(|k| 0.5 * a.0[k] + 0.5 * b.0[k] + if k == 7 { 0.05 } else { 0.0 }), std::array::from_fn(|k| 0.5 * a.1[k] + 0.5 * b.1[k]));
    let beats: Vec<f64> = (0..=16).map(|i| i as f64 * 0.5).collect();
    let free = chords(&bc, &beats, None, &[]);
    let barred = chords(&bc, &beats, None, &[0, 4, 8, 12]);
    assert!(free.len() >= 2 && barred.len() >= 2);
    assert_eq!(barred[1].beat_start % 4, 0, "{barred:?}");
}

fn samples_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples")
}

fn load(path: &Path) -> (Vec<f32>, f64, Vec<f64>) {
    use tonefold_dsp::pyramid::{decimate2, log_mel, mono};
    let d = tonefold_decode::decode_file_parallel(path).expect("decode");
    let m = mono(&d.planes);
    let b = decimate2(&m);
    let m = log_mel(&b, d.rate as f64 / 2.0);
    let r = tonefold_dsp::rhythm::analyze(&m);
    let beats: Vec<f64> = r.beats.iter().map(|&f| f as f64 / r.fps).collect();
    (decimate2(&b), d.rate as f64 / 4.0, beats)
}

#[test]
fn real_samples_table() {
    let dir = samples_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else { eprintln!("no samples dir, skipping"); return };
    let mut files: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "mp3")).collect();
    files.sort();
    for p in files {
        let (x, fs, beats) = load(&p);
        let h = analyze(&x, fs, &beats, &[]);
        let mut counts = std::collections::BTreeMap::new();
        for c in &h.chords {
            *counts.entry(c.label.clone()).or_insert(0usize) += c.beat_end - c.beat_start;
        }
        let mut top: Vec<_> = counts.into_iter().collect();
        top.sort_by(|a, b| b.1.cmp(&a.1));
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        println!(
            "{name:24} {:10} {:4} {:4} agree {:.2} margin {:.3} clarity {:.2} | {} chords, {:.2}/bar | {:?}",
            h.key.name, h.key.camelot, h.key.open_key, h.key.agree, h.key.margin, h.key.clarity, h.chords.len(), h.harmonic_rhythm,
            top.iter().take(4).collect::<Vec<_>>()
        );
        assert!(h.chroma.treble.iter().flatten().all(|v| v.is_finite()));
        assert!(h.key.clarity >= 0.0 && h.key.clarity <= 1.0);
        if let Ok(out) = std::env::var("TONEFOLD_DUMP") {
            let mut mean = [0f64; 12];
            for r in &h.chroma.treble {
                for k in 0..12 {
                    mean[k] += r[k] as f64 / h.chroma.treble.len() as f64;
                }
            }
            let seq: Vec<_> = h.chords.iter().map(|c| c.label.clone()).collect();
            let j = format!("{{\"key\":\"{}\",\"camelot\":\"{}\",\"mean_treble\":{:?},\"chords\":{:?},\"beats\":{}}}", h.key.name, h.key.camelot, mean, seq, beats.len());
            std::fs::write(Path::new(&out).join(format!("{name}.json")), j).unwrap();
        }
    }
}

#[test]
#[ignore]
fn timing() {
    let p = samples_dir().join("Test.mp3");
    if !p.exists() {
        return;
    }
    let (x, fs, beats) = load(&p);
    let best = |f: &mut dyn FnMut()| (0..5).map(|_| { let t = std::time::Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).fold(f64::MAX, f64::min);
    let mut c = None;
    let t_chroma = best(&mut || c = Some(nnls_chroma(&x, fs)));
    let c = c.unwrap();
    let mut bc = Vec::new();
    let t_sync = best(&mut || bc = beat_sync(&c, &beats));
    let mut key = None;
    let t_key = best(&mut || key = Some(estimate_key(&bc)));
    let t_chords = best(&mut || { chords(&bc, &beats, key.as_ref(), &[]); });
    println!("frames {} beats {} | nnls_chroma {t_chroma:.2} ms | beat_sync {t_sync:.3} ms | key {t_key:.3} ms | chords {t_chords:.3} ms", c.treble.len(), beats.len());
}
