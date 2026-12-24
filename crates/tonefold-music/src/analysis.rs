
use crate::index::{Column, Index};
use std::path::Path;
use tonefold_dsp::sys::Instant;
use tonefold_dsp::{loudness, pyramid, rhythm, Measurements};
use tonefold_groove::{Groove, Native};
use tonefold_harmony::Harmony;
use tonefold_structure::{Inputs, Options, Structure};

pub struct Analysis {
    pub name: String,
    pub rate: u32,
    pub channels: usize,
    pub seconds: f64,
    pub skipped_packets: usize,
    pub m: Measurements,
    pub tonal: tonefold_dsp::tonal::Tonal,
    pub rhythm: rhythm::Rhythm,
    pub groove: Groove,
    pub harmony: Harmony,
    pub structure: Structure,
    pub index: Index,
    pub chord_by_unit: Vec<String>,
    pub timings: Vec<(&'static str, f64)>,
}

#[derive(Debug)]
pub enum Error {
    Decode(String),
    Empty,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Decode(e) => write!(f, "cannot decode: {e}"),
            Error::Empty => write!(f, "no audio"),
        }
    }
}
impl std::error::Error for Error {}

pub fn analyze_file(path: &Path) -> Result<Analysis, Error> {
    let t0 = Instant::now();
    let d = tonefold_decode::decode_file_parallel(path).map_err(|e| Error::Decode(e.to_string()))?;
    let decode_ms = t0.elapsed().as_secs_f64() * 1e3;
    if d.frames() == 0 || d.rate == 0 {
        return Err(Error::Empty);
    }
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("track").to_string();
    let mut a = analyze_planes(name, &d.planes, d.rate)?;
    a.skipped_packets = d.skipped_packets;
    a.timings.insert(0, ("decode", decode_ms));
    Ok(a)
}

pub fn analyze_planes(name: String, planes: &[Vec<f32>], rate: u32) -> Result<Analysis, Error> {
    let frames = planes.first().map_or(0, Vec::len);
    if frames == 0 {
        return Err(Error::Empty);
    }
    let mut timings = Vec::new();
    let mut lap = Instant::now();
    let mark = |n: &'static str, t: &mut Vec<(&'static str, f64)>, lap: &mut Instant| {
        t.push((n, lap.elapsed().as_secs_f64() * 1e3));
        *lap = Instant::now();
    };
    let mono = pyramid::mono(planes);
    let mono_b = pyramid::decimate2(&mono);
    let (fs_b, fs_c) = (rate as f64 / 2.0, rate as f64 / 4.0);
    mark("pyramid", &mut timings, &mut lap);

    let (m, tonal, rh, groove, harmony, structure, t_chain, neural_bpm) = tonefold_dsp::sys::scope(|s| {
        let hm = s.spawn(|| { let l = Instant::now(); (tonefold_dsp::measure(planes, rate, false), l.elapsed().as_secs_f64() * 1e3) });
        let ht = s.spawn(|| { let l = Instant::now(); (tonefold_dsp::tonal::analyze(planes, rate), l.elapsed().as_secs_f64() * 1e3) });
        let hnet = s.spawn(|| {
            let lap = Instant::now();
            let (b, sec) = match (crate::beatnet::get(), crate::secnet::get()) {
                (None, None) => (None, None),
                (bn, sn) => {
                    let lm = tonefold_dsp::pyramid::log_mel_beat_this(&mono_b, fs_b);
                    tonefold_dsp::sys::scope(|t| {
                        let hs = t.spawn(|| sn.and_then(|net| crate::secnet::run(net, &lm)));
                        let bb = bn.and_then(|net| crate::beatnet::run_on(net, &lm));
                        (bb, hs.join().unwrap())
                    })
                }
            };
            (b, sec, lap.elapsed().as_secs_f64() * 1e3)
        });
        let hchroma = s.spawn(|| {
            let l = Instant::now();
            let mono_c = pyramid::decimate2(&mono_b);
            (tonefold_harmony::nnls_chroma(&mono_c, fs_c), l.elapsed().as_secs_f64() * 1e3)
        });

        let mut t = Vec::new();
        let l = Instant::now();
        let mel = pyramid::log_mel(&mono_b, fs_b);
        let rh = rhythm::analyze(&mel);
        t.push(("rhythm", l.elapsed().as_secs_f64() * 1e3));
        let l = Instant::now();
        let prep = tonefold_groove::prepare(&mel, &rh, Some(Native { mono: &mono, rate }));
        t.push(("groove.prepare", l.elapsed().as_secs_f64() * 1e3));

        let (neural, net_sections, net_ms) = hnet.join().unwrap();
        t.push(("beatnet", net_ms));
        let (chroma, chroma_ms) = hchroma.join().unwrap();
        t.push(("chroma", chroma_ms));
        let neural_bpm = neural.as_ref().map(|n| n.bpm);

        let l = Instant::now();
        let (groove, harmony) = match neural {
            Some(n) => {
                let g = tonefold_groove::bars::Grid { beats_s: n.beats_s, downbeat_beats: n.downbeat_beats, beats_per_bar: n.beats_per_bar, bar_conf: n.bar_conf, source: "neural" };
                let (beats, downs) = (g.beats_s.clone(), g.downbeat_beats.clone());
                tonefold_dsp::sys::scope(|s2| {
                    let hg = s2.spawn(|| tonefold_groove::finish(prep, &mel, &rh, Some(g)));
                    let h = tonefold_harmony::analyze_chroma(chroma, &beats, &downs);
                    (hg.join().unwrap(), h)
                })
            }
            None => {
                let groove = tonefold_groove::finish(prep, &mel, &rh, None);
                let h = tonefold_harmony::analyze_chroma(chroma, &groove.grid.beats_s, &groove.grid.downbeat_beats);
                (groove, h)
            }
        };
        t.push(("groove.finish+harmony", l.elapsed().as_secs_f64() * 1e3));

        let (m, measure_ms) = hm.join().unwrap();
        t.push(("measure", measure_ms));
        let l = Instant::now();
        let beat_chroma: Vec<[f32; 12]> = harmony.beat_chroma.iter().map(|b| b.0).collect();
        let structure = tonefold_structure::analyze(
            &Inputs {
                net_sections: net_sections.as_deref(),
                mel: &mel,
                beats_s: &groove.grid.beats_s,
                bar_starts: &groove.grid.downbeat_beats,
                chroma: &beat_chroma,
                sub_power: &m.sub_power,
                onset: &rh.onset,
                tempo_windows_bpm: &[],
                keys: &[],
                mono_b: Some((&mono_b, fs_b)),
            },
            &Options::default(),
        );
        t.push(("structure", l.elapsed().as_secs_f64() * 1e3));
        let (tonal, tonal_ms) = ht.join().unwrap();
        t.push(("tonal", tonal_ms));
        (m, tonal, rh, groove, harmony, structure, t, neural_bpm)
    });
    let mut rh = rh;
    if let Some(bpm) = neural_bpm {
        rh.tempo.bpm = bpm;
        rh.tempo.alternates = vec![(bpm * 2.0, 0.5), (bpm * 0.5, 0.5)];
    }
    timings.extend(t_chain);
    mark("scope", &mut timings, &mut lap);

    let (index, chord_by_unit) = build_index(&structure, &harmony);
    mark("index", &mut timings, &mut lap);
    Ok(Analysis {
        name,
        rate,
        channels: planes.len(),
        seconds: frames as f64 / rate as f64,
        skipped_packets: 0,
        m,
        tonal,
        rhythm: rh,
        groove,
        harmony,
        structure,
        index,
        chord_by_unit,
        timings,
    })
}

fn build_index(s: &Structure, h: &Harmony) -> (Index, Vec<String>) {
    let c = &s.curves;
    let n = c.loud.len();
    let col = |name: &str, v: &[f32]| Column { name: name.into(), data: if v.len() == n { v.to_vec() } else { vec![0.0; n] } };
    let cols = vec![
        col("loud", &c.loud),
        col("activity", &c.activity),
        col("low", &c.low),
        col("mid", &c.mid),
        col("high", &c.high),
        col("bright", &c.bright),
        col("density", &c.density),
        col("novelty", &c.novelty),
        col("vocal", &s.vocal.likelihood),
    ];
    let chords: Vec<String> = (0..n)
        .map(|u| {
            let beat = s.grid.beat_of.get(u).copied().unwrap_or(0);
            h.chords.iter().find(|c| beat >= c.beat_start && beat < c.beat_end).map_or("N".to_string(), |c| c.label.clone())
        })
        .collect();
    (Index::new(cols), chords)
}

pub fn lufs_of(p: f64) -> f64 {
    loudness::lufs(p)
}
