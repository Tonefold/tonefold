
pub mod curves;
pub mod events;
pub mod grid;
pub mod melody;
pub mod repeats;
pub mod sections;
pub mod vocal;
mod vocal_model;

use events::{Event, KeySpan, Kind};
use grid::{Grid, Loud};
use tonefold_dsp::{par::map_chunks, pyramid::LogMel};

pub struct Inputs<'a> {
    pub mel: &'a LogMel,
    pub beats_s: &'a [f64],
    pub bar_starts: &'a [usize],
    pub chroma: &'a [[f32; 12]],
    pub sub_power: &'a [f64],
    pub onset: &'a [f32],
    pub net_sections: Option<&'a [(f64, f32)]>,
    pub tempo_windows_bpm: &'a [f64],
    pub keys: &'a [KeySpan],
    pub mono_b: Option<(&'a [f32], f64)>,
}

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub transposition_invariant: bool,
    pub melody_on_vocal_units: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub grid: Grid,
    pub sections: sections::Sections,
    pub repeats: repeats::Repeats,
    pub curves: curves::Curves,
    pub vocal: vocal::Vocal,
    pub melody: Option<melody::Melody>,
    pub events: Vec<Event>,
    pub story: String,
}

enum Stage {
    Sections(sections::Sections),
    Repeats(repeats::Repeats),
    Vocal(vocal::Vocal),
    Track(Option<melody::Track>),
}

pub const MIN_BEATS: usize = 16;

pub fn analyze(i: &Inputs, o: &Options) -> Structure {
    let g = Grid::new(i.beats_s, i.bar_starts);
    if i.beats_s.len() < MIN_BEATS || g.is_empty() || i.sub_power.is_empty() {
        return Structure { grid: g, ..Structure::default() };
    }
    let loud = Loud::new(i.sub_power);
    let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
    let mut st = map_chunks(4, |k| {
        let lap = tonefold_dsp::sys::Instant::now();
        let r = match k {
            0 => Stage::Sections(sections::analyze(i.mel, i.beats_s, i.chroma, &g, &loud, o.transposition_invariant, i.net_sections)),
            1 => Stage::Repeats(repeats::analyze(i.chroma, g.bpb)),
            2 => Stage::Vocal(vocal::analyze(i.mel, &g)),
            _ => Stage::Track(i.mono_b.map(|(x, fs)| melody::track(x, fs))),
        };
        if prof { eprintln!("  structure.{} {:.1} ms", ["sections", "repeats", "vocal", "melody"][k], lap.elapsed().as_secs_f64() * 1e3); }
        r
    })
    .into_iter();
    let (Some(Stage::Sections(sections)), Some(Stage::Repeats(rep)), Some(Stage::Vocal(voc)), Some(Stage::Track(tr))) = (st.next(), st.next(), st.next(), st.next()) else { unreachable!() };
    let melody = tr.map(|t| {
        if o.melody_on_vocal_units {
            melody::summarize(&t, |s| voc.likelihood.get(g.unit_at(s)).is_some_and(|&p| p > vocal::THRESHOLD))
        } else {
            melody::summarize(&t, |_| true)
        }
    });
    let fs = curves::FrameSeries::new(i.mel);
    let curves = curves::build(&g, &fs, &loud, i.onset, &sections.novelty);
    let drops = events::drops(&curves, &g);
    let mut ev = [events::buildups(&curves, &g, &drops), drops, events::arc_events(&curves, &g), events::layers(&curves, &g), events::silences(i.sub_power, &g), events::vocal_events(&voc, &g)].concat();
    if !i.tempo_windows_bpm.is_empty() {
        ev.extend(events::tempo_changes(i.tempo_windows_bpm, i.beats_s, &g));
    }
    ev.extend(events::key_changes(i.keys, &g));
    for r in &rep.repeats {
        let t = i.beats_s[r.beat.min(i.beats_s.len() - 1)];
        ev.push(Event { index: g.unit_at(t), t, kind: Kind::Repeat, strength: r.similarity.clamp(0.0, 1.0), cues: vec![("partner_t", i.beats_s[r.partner.min(i.beats_s.len() - 1)] as f32), ("len_beats", r.len_beats as f32), ("similarity", r.similarity)] });
    }
    for s in &rep.surprises {
        let t = i.beats_s[s.beat.min(i.beats_s.len() - 1)];
        ev.push(Event { index: g.unit_at(t), t, kind: Kind::Surprise, strength: (s.z / 4.0).clamp(0.0, 1.0), cues: vec![("z", s.z), ("len_beats", s.len_beats as f32)] });
    }
    events::sort(&mut ev);
    let story = events::story(&ev, &curves, &g);
    Structure { grid: g, sections, repeats: rep, curves, vocal: voc, melody, events: ev, story }
}
