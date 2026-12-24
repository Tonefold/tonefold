
use crate::Analysis;
use tonefold_core::words::{confidence_word, mmss, pick};
use tonefold_dsp::platform::{playback, PLATFORMS};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Tier {
    Brief,
    Standard,
    Full,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum For {
    Text,
    Audio,
    Small,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum KeyNotation {
    OpenKey,
    Camelot,
}
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub tier: Tier,
    pub audience: For,
    pub key_notation: KeyNotation,
    pub max_events: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self { tier: Tier::Standard, audience: For::Text, key_notation: KeyNotation::OpenKey, max_events: 12 }
    }
}

fn source_name(src: &str) -> &'static str {
    match src { "neural" => "a model trained on labelled music", _ => "the signal-processing tracker" }
}

fn rel(name: &str, v: f64, words: [&'static str; 5]) -> String {
    crate::relative::phrase(name, v, words).unwrap_or_else(|| words[2].to_string())
}

fn pct(name: &str, v: f64) -> String {
    crate::relative::percentile(name, v).map_or("no reference".to_string(), |p| format!("p{p}"))
}
fn word_only(name: &str, v: f64, words: [&'static str; 5]) -> &'static str {
    let s = crate::relative::phrase(name, v, words).unwrap_or_default();
    words.iter().copied().find(|w| s.starts_with(w)).unwrap_or(words[2])
}
fn loudness_word_plain(v: f64) -> &'static str { word_only("lufs", v, ["very quiet", "quiet", "moderate", "loud", "very loud"]) }
fn plr_word_plain(v: f64) -> &'static str { word_only("plr", v, ["heavily limited", "limited", "moderate dynamics", "dynamic", "very dynamic"]) }
fn lra_word_plain(v: f64) -> &'static str { word_only("lra", v, ["very narrow", "narrow", "moderate", "wide", "very wide"]) }
pub fn loudness_word(lufs: f64) -> String {
    rel("lufs", lufs, ["very quiet", "quiet", "moderate", "loud", "very loud"])
}
pub fn plr_word(plr: f64) -> String {
    rel("plr", plr, ["heavily limited", "limited", "moderate dynamics", "dynamic", "very dynamic"])
}
fn width_word(db: f64) -> String {
    rel("side_mid", db, ["very narrow", "narrow", "moderate", "wide", "very wide"])
}
fn tilt_word(t: f64) -> String {
    rel("tilt", t, ["very dark", "dark", "neutral", "bright", "very bright"])
}
fn corr_word(c: f64) -> &'static str {
    pick(c, &[(0.0, "phase issues"), (0.5, "careful")], "safe")
}

fn gain_text(a: &Analysis, name: &str) -> String {
    let p = PLATFORMS.iter().find(|p| p.name == name).unwrap();
    let g = playback(p, a.m.integrated_lufs, a.m.true_peak_dbtp);
    if g.gain_db.abs() < 0.05 {
        format!("{name}: unchanged{}", if g.headroom_limited { " (no peak headroom to turn up)" } else { "" })
    } else if g.gain_db < 0.0 {
        format!("{name}: turned down {:.1} dB", -g.gain_db)
    } else {
        format!("{name}: turned up {:.1} dB{}", g.gain_db, if g.headroom_limited { " (peak-capped)" } else { "" })
    }
}

pub const KEY_MIN_CLARITY: f32 = 0.4;

fn key_text(a: &Analysis, n: KeyNotation) -> String {
    let k = &a.harmony.key;
    if k.clarity < KEY_MIN_CLARITY {
        return format!("not called — too unclear (clarity {:.2}; below {KEY_MIN_CLARITY:.1} the engine is right only about 28% of the time)", k.clarity);
    }
    let code = if n == KeyNotation::Camelot { format!("Camelot {}", k.camelot) } else { format!("Open Key {}", k.open_key) };
    format!("{} ({code}, the DJ key-wheel code) — {}, clarity {:.2}", k.name, confidence_word(k.clarity as f64), k.clarity)
}

fn tempo_text(a: &Analysis) -> String {
    let t = &a.rhythm.tempo;
    if !t.bpm.is_finite() {
        return "no steady pulse found".into();
    }
    let alt = t.alternates.first().map_or(String::new(), |(b, _)| format!(" (or {:.0}: double/half-tempo alternative)", b));
    let word = if t.pulse_clarity >= 0.6 { "likely" } else if t.pulse_clarity >= 0.35 { "possible" } else { "unsure" };
    format!("{:.1} BPM{} — {}", t.bpm, alt, word)
}

fn bars_text(a: &Analysis) -> String {
    let g = &a.groove.grid;
    let n = a.structure.grid.beat_of.len();
    if g.downbeat_beats.is_empty() {
        format!("meter 4/4 assumed | bar grid not trusted (confidence {:.2}, from {}) — positions below are in beats and seconds", g.bar_conf, source_name(g.source))
    } else {
        let word = if g.bar_conf >= 0.75 { "solid" } else if g.bar_conf >= 0.4 { "fair" } else { "shaky" };
        let meter = if g.beats_per_bar == 2 { "2/4 (or 4/4 at half the tempo)".to_string() } else { format!("{}/4", g.beats_per_bar) };
        format!("meter {} | {} bars | bar grid {} (confidence {:.2}, from {})", meter, n, word, g.bar_conf.min(1.0), source_name(g.source))
    }
}

fn unit_name(a: &Analysis) -> &'static str {
    if matches!(a.structure.grid.unit, tonefold_structure::grid::Unit::Bar) { "bar" } else { "beat" }
}
fn seg_text(a: &Analysis, letter: char, start_unit: usize, end_unit: usize, t0: f64, t1: f64) -> String {
    let t1 = t1.min(a.seconds);
    let bpm = a.rhythm.tempo.bpm;
    let bpb = a.groove.grid.beats_per_bar.max(1) as f64;
    let expect = if bpm.is_finite() && bpm > 0.0 && end_unit > start_unit { (end_unit - start_unit) as f64 * bpb * 60.0 / bpm } else { 0.0 };
    let hole = if expect > 0.0 && t1 - t0 > 1.5 * expect { " (beat grid has a gap here)" } else { "" };
    if end_unit > start_unit + 1 { return format!("{letter} {}-{} ({}-{}){hole}", start_unit + 1, end_unit, mmss(t0), mmss(t1)); }
    format!("{letter} {} ({}-{}){hole}", start_unit + 1, mmss(t0), mmss(t1))
}
fn at(a: &Analysis, idx: usize) -> String {
    let t = a.structure.grid.t.get(idx).copied().unwrap_or(0.0);
    format!("{} {} ({})", unit_name(a), idx + 1, mmss(t))
}

fn form_text(a: &Analysis) -> String {
    let s = &a.structure.sections.sections;
    if s.is_empty() {
        return "not available — track too short".into();
    }
    let first = a.structure.grid.t.first().copied().unwrap_or(0.0);
    let from = if first > 1.0 { format!("{}s from the first downbeat at {}", unit_name(a), mmss(first)) } else { format!("{}s from 0:00", unit_name(a)) };
    format!("({from}) {}", s.iter().map(|x| seg_text(a, x.letter, x.start_unit, x.end_unit, x.t_start, x.t_end)).collect::<Vec<_>>().join(" | "))
}

fn events_lines(a: &Analysis, max: usize, kinds_skip: &[&str]) -> Vec<String> {
    let mut ev: Vec<_> = a.structure.events.iter().filter(|e| !kinds_skip.contains(&e.kind.as_str())).collect();
    ev.sort_by(|x, y| y.strength.total_cmp(&x.strength).then(x.index.cmp(&y.index)));
    ev.truncate(max);
    ev.sort_by_key(|e| e.index);
    let mut lines: Vec<String> = ev
        .iter()
        .map(|e| {
            let band = e.cues.iter().find(|c| c.0 == "band").map_or("", |c| match c.1 as i32 { 0 => " (low band)", 1 => " (mid band)", _ => " (high band)" });
            if e.kind.as_str() == "repeat" {
                if let Some(c) = e.cues.iter().find(|c| c.0 == "partner_t") {
                    let partner = at(a, a.structure.grid.unit_at(c.1 as f64)).split(" (").next().unwrap_or("").to_string();
                    return if (c.1 as f64) > e.t {
                        format!("the passage at {} returns at {partner}, strength {:.2}", at(a, e.index), e.strength)
                    } else {
                        format!("{} repeats {partner}, strength {:.2}", at(a, e.index), e.strength)
                    };
                }
            }
            let kind = match e.kind.as_str() {
                "surprise" => "surprise (unexpected change)",
                "layer in" | "layer_in" => "layer enters",
                "layer out" | "layer_out" => "layer leaves",
                k => k,
            }
            .replace('_', " ");
            format!("{kind}{band} at {}, strength {:.2}", at(a, e.index), e.strength)
        })
        .collect();
    lines.dedup();
    lines
}

fn chord_line(a: &Analysis) -> String {
    let labels: Vec<&str> = a.harmony.chords.iter().take(16).map(|c| c.label.as_str()).collect();
    if labels.is_empty() {
        return "not available — too few beats".into();
    }
    let n_note = if labels.iter().any(|l| *l == "N") { " (N = no chord)" } else { "" };
    let more = if a.harmony.chords.len() > 16 { format!(", first 16 of {}", a.harmony.chords.len()) } else { String::new() };
    format!("{}{n_note}{more} | {:.1} chord changes per bar", labels.join(" · "), a.harmony.harmonic_rhythm)
}

fn header(a: &Analysis) -> String {
    let ch = match a.channels { 1 => "mono".to_string(), 2 => "stereo".to_string(), n => format!("{n} channels") };
    format!("## {} | tonefold 3 | {} | {} Hz {ch} | (pNN) = percentile among {} reference tracks, e.g. p90 = louder/brighter than 90% of them | LUFS = loudness per the BS.1770 broadcast standard, LU = loudness units, dBTP = true-peak dB | exact measurements: loudness, peaks, mix bands, timbre · estimates with a confidence 0-1 (likely ≥ 0.67, possible ≥ 0.34, else unsure): tempo, bars, key, chords, vocals, form, events | bar 1 = the first bar of the beat grid", a.name, mmss(a.seconds), a.rate, crate::relative::corpus_size())
}

fn loud_line(a: &Analysis) -> String {
    let m = &a.m;
    let tp = if m.true_peak_dbtp > -1.0 { format!("true peak {:+.1} dBTP, over the -1 dBTP ceiling streaming platforms recommend", m.true_peak_dbtp) } else { format!("true peak {:+.1} dBTP", m.true_peak_dbtp) };
    format!(
        "{:.1} LUFS, {} ({}) | {} | dynamics: peak-to-loudness {:.1} dB, {} ({}) | loudness range {:.1} LU, {} ({}) | on Spotify: {}",
        m.integrated_lufs, loudness_word_plain(m.integrated_lufs), pct("lufs", m.integrated_lufs), tp,
        m.plr_db, plr_word_plain(m.plr_db), pct("plr", m.plr_db),
        m.lra_lu, lra_word_plain(m.lra_lu), pct("lra", m.lra_lu),
        gain_text(a, "spotify").trim_start_matches("spotify: ")
    )
}

fn balance_line(a: &Analysis) -> String {
    let t = &a.tonal;
    let b = t.bands_db;
    let band = |n: &str, v: f64| crate::relative::percentile(n, v).map_or(String::new(), |p| format!(" (p{p})"));
    let mut s = format!(
        "band levels in dB relative to the whole mix: sub (<60 Hz) {:.0}{} | low (60-250 Hz) {:.0}{} | low-mid (250 Hz-2 kHz) {:.0}{} | presence (2-6 kHz) {:.0}{} | air (>6 kHz) {:.0}{} | spectral tilt {:.1} dB/octave, {} (negative = more bass than treble)",
        b[0], band("sub", b[0]), b[1], band("low", b[1]), b[2], band("low_mid", b[2]), b[3], band("presence", b[3]), b[4], band("air", b[4]),
        t.tilt_db_oct, tilt_word(t.tilt_db_oct)
    );
    if let Some(st) = &a.m.stereo {
        s += &format!(" | stereo width {} | left/right correlation {:.2}, {}", width_word(st.side_mid_db), st.correlation, corr_word(st.correlation));
        if a.m.mono_loss_lu < -1.0 {
            s += &format!(" | folding to mono loses {:.1} LU", -a.m.mono_loss_lu);
        }
    }
    s
}

fn groove_line(a: &Analysis) -> String {
    let g = &a.groove;
    let mut parts = vec![format!("percussive share {:.0}% of the energy{}", g.hpss.perc_share * 100.0, crate::relative::percentile("perc_share", g.hpss.perc_share).map_or(String::new(), |p| format!(" (p{p})")))];
    if g.swing.conf >= 0.5 {
        let feel = if g.swing.ratio < 1.15 { "straight" } else if g.swing.ratio < 1.5 { "light swing" } else { "swung" };
        parts.push(format!("swing ratio {:.1}:1 measured on {} notes, {feel} (1.0 = straight)", g.swing.ratio, g.swing.level));
    }
    if let Some(v) = g.micro.vs_kick_ms[1] {
        if g.micro.n[1] >= 8 && g.micro.native {
            parts.push(format!("snare lands {:.0} ms {} the kick", v.abs(), if v >= 0.0 { "after" } else { "before" }));
        }
    }
    if !g.drums.experimental || g.drums.conf.iter().any(|c| *c >= 0.6) {
        let rows: Vec<String> = g.drums.rows.iter().enumerate().filter(|(i, _)| g.drums.conf[(*i).min(2)] >= 0.6).map(|(_, r)| {
            let name = match r.chars().next() { Some('K') => "kick", Some('S') => "snare", Some('H') => "hat", _ => "" };
            format!("{name}{}", r.get(1..).unwrap_or(""))
        }).collect();
        if !rows.is_empty() {
            parts.push(format!("drum pattern ({} steps per bar, x = hit): {}", g.drums.steps, rows.join(" / ")));
        }
    }
    parts.join(" | ")
}

fn vocal_line(a: &Analysis) -> String {
    let v = &a.structure.vocal;
    let entry = v.first_entry.map_or("no clear entry".to_string(), |i| format!("first heard at {}", at(a, i)));
    let g = &a.structure.grid;
    let span = g.t.last().copied().unwrap_or(a.seconds).min(a.seconds) - g.t.first().copied().unwrap_or(0.0);
    let share = if a.seconds > 0.0 { (v.vocal_share as f64 * span / a.seconds).clamp(0.0, 1.0) } else { v.vocal_share as f64 };
    format!("present in {:.0}% of the track | {} | estimate: a model fitted on openly licensed songs, right on 74% of held-out songs, tuned towards acoustic/indie material", share * 100.0, entry)
}

fn melody_line(a: &Analysis) -> String {
    a.structure.melody.as_ref().map_or("not tracked".into(), |m| {
        let c = if m.confidence >= 0.67 { "high" } else if m.confidence >= 0.34 { "moderate" } else { "low" };
        format!("range {}-{} ({:.0} semitones), centred on {} | pitch-tracking confidence {:.2} of 1, {c}", m.low_note, m.high_note, m.span_semitones, m.register_note, m.confidence)
    })
}

fn full_curves(a: &Analysis) -> String {
    let ix = &a.index;
    let names = ["loud", "activity", "low", "bright", "density", "vocal"];
    let n = ix.len();
    let step = n.div_ceil(64).max(1);
    let mut s = format!("{},t,{}\n", unit_name(a), names.join(","));
    for u in (0..n).step_by(step) {
        let t = a.structure.grid.t.get(u).copied().unwrap_or(0.0);
        let row: Vec<String> = names.iter().map(|c| format!("{:.1}", ix.values(c).map_or(0.0, |v| v[u]))).collect();
        s += &format!("{},{},{}\n", u + 1, mmss(t), row.join(","));
    }
    s
}

pub fn render(a: &Analysis, o: &Options) -> String {
    let story = &a.structure.story;
    match o.audience {
        For::Small => return small(a, o),
        For::Audio => return audio(a, o),
        For::Text => {}
    }
    let mut out = vec![header(a)];
    out.push(format!("tempo: {} | {}", tempo_text(a), bars_text(a)));
    out.push(format!("key: {}", key_text(a, o.key_notation)));
    out.push(format!("loudness: {}", loud_line(a)));
    if o.tier == Tier::Brief {
        out.push(format!("form: {}", form_text(a)));
        out.extend(events_lines(a, 2, &["repeat", "surprise", "layer_in", "layer_out", "vocal_in", "vocal_out"]).into_iter().map(|e| format!("note: {e}")));
        return out.join("\n");
    }
    out.push(format!("mix: {}", balance_line(a)));
    out.push(format!("groove: {}", groove_line(a)));
    out.push(format!("chords: {}", chord_line(a)));
    out.push(format!("vocals: {}", vocal_line(a)));
    out.push(format!("form: {} | arc: {}", form_text(a), if story.is_empty() { "n/a" } else { story }));
    out.push(format!("melody: {}", melody_line(a)));
    out.push(format!(
        "timbre: sharpness {:.2} acum{} (perceived edge; higher = harsher) | brightness {:.0} Hz{} (spectral centroid, where the energy's centre of mass sits) | noisiness {:.2} on a 0 (pure tones) to 1 (noise) scale",
        a.tonal.sharpness,
        crate::relative::percentile("sharpness", a.tonal.sharpness).map_or(String::new(), |p| format!(" (p{p})")),
        a.tonal.brightness_hz,
        crate::relative::percentile("brightness", a.tonal.brightness_hz).map_or(String::new(), |p| format!(" (p{p})")),
        a.tonal.noisiness
    ));
    out.push(format!("clipping: {} samples over 0 dBFS (decoder overshoot, not clipping) | flat-topped waveform {}", a.m.clip.overs, if a.m.clip.clipped { "detected" } else { "none" }));
    out.push("events (strength = size of the change, 0-1):".into());
    out.extend(events_lines(a, o.max_events, &[]).into_iter().map(|e| format!("  {e}")));
    if o.tier == Tier::Full {
        out.push(format!("curves (<=64 rows; raw via query):\n{}", full_curves(a).trim_end()));
    }
    out.join("\n")
}

fn audio(a: &Analysis, o: &Options) -> String {
    let mut out = vec![format!("{} {} | {} | {:.1} LUFS, TP {:.1}", tempo_text(a), bars_text(a), key_text(a, o.key_notation), a.m.integrated_lufs, a.m.true_peak_dbtp)];
    out.push(format!("sections ({}s): {}", unit_name(a), a.structure.sections.sections.iter().map(|s| seg_text(a, s.letter, s.start_unit, s.end_unit, s.t_start, s.t_end)).collect::<Vec<_>>().join(" | ")));
    out.push(format!("events: {}", events_lines(a, o.max_events, &["repeat", "surprise"]).join(" | ")));
    out.push(format!("chords: {}", chord_line(a)));
    if o.tier == Tier::Brief {
        out.truncate(2);
    }
    out.join("\n")
}

fn small(a: &Analysis, o: &Options) -> String {
    let t = &a.rhythm.tempo;
    let mut out = vec![format!("bpm: {:.0}", t.bpm), if a.harmony.key.clarity < KEY_MIN_CLARITY { "key: n/a — too unclear".to_string() } else { format!("key: {} ({})", a.harmony.key.name, if o.key_notation == KeyNotation::Camelot { &a.harmony.key.camelot } else { &a.harmony.key.open_key }) }];
    out.push(format!("loud: {} ({:.1} LUFS) -> {}", loudness_word(a.m.integrated_lufs), a.m.integrated_lufs, gain_text(a, "spotify")));
    out.push(if a.m.true_peak_dbtp > -1.0 { format!("peaks: too hot ({:.1} dBTP) -> lower to -1", a.m.true_peak_dbtp) } else { format!("peaks: ok ({:.1} dBTP)", a.m.true_peak_dbtp) });
    out.push(format!("bass: {}", if a.tonal.bands_db[1] > -4.0 || a.tonal.bands_db[0] > -4.0 { "heavy" } else { "normal" }));
    let v = &a.structure.vocal;
    out.push(match v.first_entry {
        Some(i) if v.vocal_share > 0.15 => format!("vocals: yes, from {}", at(a, i)),
        _ => "vocals: little or none".into(),
    });
    if let Some(e) = a.structure.events.iter().filter(|e| e.kind.as_str() == "drop").max_by(|x, y| x.strength.total_cmp(&y.strength)) {
        out.push(format!("drop: {}", at(a, e.index)));
    }
    if o.tier == Tier::Brief {
        out.truncate(5);
    }
    out.join("\n")
}

pub fn glossary() -> &'static str {
    "tonefold glossary v3\n\
exact measurements (standards-based): LUFS = integrated loudness, BS.1770-5; loudness range = EBU Tech 3342 at 10 Hz, in LU; true peak = 8x oversampled, dBTP; peak-to-loudness = true peak minus LUFS, in dB (low = heavily limited); samples over 0 dBFS = decoded values above full scale, usually lossy-decoder overshoot; flat-topped waveform = clipping found by the sample histogram; folding to mono loses = L_K((L+R)/sqrt2) - L_K(L,R).\n\
estimates, each shown with its confidence: tempo (the alternative is the double/half-tempo reading; 'likely' = exact tempo right 87-91% of the time on Ballroom, 'unsure' = 38-58%), bar grid (held-out downbeat F 0.81 from the trained net), key (trained net, 64% exact / 72% MIREX on GiantSteps; not called below clarity 0.4, where it is right only ~28% of the time), chords (67-75% major/minor class), form (boundary F 0.59 on held-out SALAMI; letters group similar sections), vocals (74% on held-out songs), drum pattern / swing / syncopation (experimental).\n\
(pNN) = percentile among the reference corpus named in the header: p90 means higher than 90% of those tracks. Words cut at p20/p40/p60/p80, so 'loud' always means the same share of real music.\n\
units: dB band levels are relative to the whole mix; acum = sharpness unit (DIN 45692); semitones = st; strengths and confidences run 0-1.\n"
}
