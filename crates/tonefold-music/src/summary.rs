
use crate::Analysis;
use serde_json::json;

pub fn summary_json(a: &Analysis) -> serde_json::Value {
    let k = &a.harmony.key;
    let b = a.tonal.bands_db;
    json!({
        "name": a.name, "seconds": a.seconds, "rate": a.rate, "channels": a.channels, "skipped_packets": a.skipped_packets,
        "confidence": "heuristic-uncalibrated",
        "tempo": { "bpm": a.rhythm.tempo.bpm, "alternates": a.rhythm.tempo.alternates, "pulse_clarity": a.rhythm.tempo.pulse_clarity },
        "grid": { "beats_per_bar": a.groove.grid.beats_per_bar, "bar_conf": a.groove.grid.bar_conf, "bars_trusted": !a.groove.grid.downbeat_beats.is_empty(), "source": a.groove.grid.source,
                  "beats_s": a.groove.grid.beats_s, "downbeats_s": a.groove.grid.downbeat_beats.iter().filter_map(|&i| a.groove.grid.beats_s.get(i).copied()).collect::<Vec<_>>() },
        "key": { "name": k.name, "open_key": k.open_key, "camelot": k.camelot, "clarity": k.clarity, "agree": k.agree },
        "loudness": { "lufs": a.m.integrated_lufs, "lra": a.m.lra_lu, "true_peak_dbtp": a.m.true_peak_dbtp, "plr": a.m.plr_db, "psr_median": a.m.psr_median_db, "mono_loss_lu": a.m.mono_loss_lu, "overs": a.m.clip.overs, "clipping": a.m.clip.clipped },
        "balance_db": { "sub": b[0], "low": b[1], "low_mid": b[2], "presence": b[3], "air": b[4], "tilt_db_oct": a.tonal.tilt_db_oct, "brightness_hz": a.tonal.brightness_hz, "sharpness_index": a.tonal.sharpness },
        "stereo": a.m.stereo.as_ref().map(|s| json!({ "correlation": s.correlation, "side_mid_db": s.side_mid_db, "low_correlation": s.low_correlation })),
        "sections": a.structure.sections.sections.iter().map(|s| json!({ "letter": s.letter.to_string(), "start": s.start_unit + 1, "end": s.end_unit, "t": s.t_start, "label_guess": s.label_guess })).collect::<Vec<_>>(),
        "events": a.structure.events.iter().map(|e| json!({ "kind": e.kind.as_str(), "index": e.index + 1, "t": e.t, "strength": e.strength })).collect::<Vec<_>>(),
        "chords": a.harmony.chords.iter().map(|c| json!({ "label": c.label, "t0": c.t0_s, "t1": c.t1_s, "conf": c.confidence })).collect::<Vec<_>>(),
        "vocal_share": a.structure.vocal.vocal_share,
        "melody": a.structure.melody.as_ref().map(|m| json!({ "low": m.low_note, "high": m.high_note, "register": m.register_note, "confidence": m.confidence })),
        "timings_ms": a.timings.iter().map(|(n, t)| json!({ (*n): t })).collect::<Vec<_>>(),
    })
}
