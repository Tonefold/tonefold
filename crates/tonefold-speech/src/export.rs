
use crate::{
    convo::OverlapClass,
    types::{CallAnalysis, OverlapOut, TurnOut},
};
use tonefold_core::{
    json::Json,
    reading::round,
    schema::{record, Attr},
};

pub mod key {
    pub const TURN: &str = "tonefold.turn";
    pub const TURN_INDEX: &str = "tonefold.turn.index";
    pub const TURN_ROLE: &str = "tonefold.turn.role";
    pub const TURN_START_S: &str = "tonefold.turn.start_s";
    pub const TURN_END_S: &str = "tonefold.turn.end_s";
    pub const PAUSE_S: &str = "tonefold.turn.pause_s";
    pub const PAUSE_VS_BASE_S: &str = "tonefold.turn.pause_vs_base_s";
    pub const LATENCY_S: &str = "tonefold.turn.latency_s";
    pub const PACE_SYL_S: &str = "tonefold.turn.pace_syl_per_s";
    pub const PACE_VS_BASE_PCT: &str = "tonefold.turn.pace_vs_base_pct";
    pub const PITCH_RANGE_ST: &str = "tonefold.turn.pitch_range_st";
    pub const PITCH_RANGE_VS_BASE_PCT: &str = "tonefold.turn.pitch_range_vs_base_pct";
    pub const LEVEL_LUFS: &str = "tonefold.turn.level_lufs";
    pub const OVERLAPS: &str = "tonefold.turn.overlaps";
    pub const BACKCHANNELS: &str = "tonefold.turn.backchannels";
    pub const CONFIDENCE: &str = "tonefold.confidence";
    pub const STT_TRUST: &str = "tonefold.turn.stt_trust";
    pub const LANG: &str = "tonefold.turn.lang";
    pub const OVERLAP: &str = "tonefold.overlap";
    pub const OVERLAP_CLASS: &str = "tonefold.overlap.class";
    pub const OVERLAP_DURATION_S: &str = "tonefold.overlap.spurt_s";
    pub const OVERLAP_BY: &str = "tonefold.overlap.by";
    pub const DEAD_AIR: &str = "tonefold.dead_air";
    pub const DEAD_AIR_S: &str = "tonefold.dead_air.duration_s";
}

fn opt(attrs: &mut Vec<Attr>, k: &str, v: Option<f64>) {
    if let Some(v) = v.filter(|v| v.is_finite()) {
        attrs.push(Attr::n(k, round(v, 3)));
    }
}

pub fn turn_attrs(t: &TurnOut) -> Vec<Attr> {
    let mut a = vec![
        Attr::i(key::TURN_INDEX, t.index as i64 + 1),
        Attr::s(key::TURN_ROLE, t.role.name()),
        Attr::n(key::TURN_START_S, round(t.t0, 3)),
        Attr::n(key::TURN_END_S, round(t.t1, 3)),
        Attr::i(key::OVERLAPS, t.overlaps as i64),
        Attr::i(key::BACKCHANNELS, t.backchannels as i64),
        Attr::s(key::CONFIDENCE, t.confidence.word()),
    ];
    a.push(Attr::s(key::STT_TRUST, t.stt_trust.word()));
    if let Some(l) = &t.lang {
        a.push(Attr::s(key::LANG, l.clone()));
    }
    let val = |id: &str| t.metric(id).and_then(|m| m.reading.value);
    let vs = |id: &str| t.metric(id).and_then(|m| m.vs_base);
    if t.role == tonefold_core::compliance::Role::Caller {
        opt(&mut a, key::PAUSE_S, val("pause"));
        opt(&mut a, key::PAUSE_VS_BASE_S, vs("pause"));
    } else {
        opt(&mut a, key::LATENCY_S, val("pause"));
    }
    opt(&mut a, key::PACE_SYL_S, val("pace"));
    opt(&mut a, key::PACE_VS_BASE_PCT, vs("pace"));
    opt(&mut a, key::PITCH_RANGE_ST, val("pitch_range"));
    opt(&mut a, key::PITCH_RANGE_VS_BASE_PCT, vs("pitch_range"));
    opt(&mut a, key::LEVEL_LUFS, val("level"));
    a
}

pub fn overlap_attrs(o: &OverlapOut) -> Vec<Attr> {
    vec![
        Attr::i(key::TURN_INDEX, o.turn as i64 + 1),
        Attr::s(key::OVERLAP_CLASS, o.class.name()),
        Attr::s(key::OVERLAP_BY, o.overlapper_role.name()),
        Attr::n(key::OVERLAP_DURATION_S, round(o.spurt_s, 3)),
        Attr::s(key::CONFIDENCE, o.confidence.word()),
    ]
}

pub fn otel_records(a: &CallAnalysis, base_unix_ns: u64) -> Vec<Json> {
    let mut rows: Vec<(f64, Json)> = Vec::new();
    for t in &a.turns {
        rows.push((t.t0, record(key::TURN, base_unix_ns, t.t0, &turn_attrs(t))));
    }
    for o in &a.overlaps {
        rows.push((o.t0, record(key::OVERLAP, base_unix_ns, o.t0, &overlap_attrs(o))));
    }
    for o in &a.outcomes {
        let mut at = vec![Attr::s("tonefold.outcome.kind", o.kind), Attr::s("tonefold.outcome.detail", o.detail.clone())];
        if let Some(v) = o.value {
            at.push(Attr::n("tonefold.outcome.value", round(v, 3)));
        }
        rows.push((o.t, record("tonefold.outcome", base_unix_ns, o.t, &at)));
    }
    for d in &a.dead_air {
        rows.push((d.t0, record(key::DEAD_AIR, base_unix_ns, d.t0, &[Attr::n(key::DEAD_AIR_S, round(d.t1 - d.t0, 3))])));
    }
    rows.sort_by(|x, y| x.0.total_cmp(&y.0));
    rows.into_iter().map(|r| r.1).collect()
}

pub fn otlp_logs(records: Vec<Json>) -> Json {
    Json::obj([(
        "resourceLogs",
        Json::Arr(vec![Json::obj([
            ("resource", Json::obj([("attributes", Json::Arr(vec![Json::obj([("key", Json::str("service.name")), ("value", Json::obj([("stringValue", Json::str("tonefold"))]))])]))])),
            ("scopeLogs", Json::Arr(vec![Json::obj([("scope", Json::obj([("name", Json::str("tonefold.speech"))])), ("logRecords", Json::Arr(records))])])),
        ])]),
    )])
}

pub fn summary_json(s: &crate::summary::Summary) -> Json {
    Json::obj([
        ("headline", Json::str(&s.headline)),
        ("attention", Json::str(s.attention.word())),
        ("reach", Json::obj([("kind", Json::str(s.reach.kind)), ("first_human_s", s.reach.first_human_s.map_or(Json::Null, |v| Json::Num(round(v, 2)))), ("detail", Json::str(&s.reach.detail))])),
        (
            "transcript_trust",
            Json::obj([
                ("level", Json::str(s.trust.level)),
                ("narrowband", Json::Bool(s.trust.narrowband)),
                ("low_trust_share", Json::Num(round(s.trust.low_trust_share, 3))),
                ("reasons", Json::Arr(s.trust.reasons.iter().map(|r| Json::str(r)).collect())),
            ]),
        ),
        (
            "reasons",
            Json::Arr(s.reasons.iter().map(|r| Json::obj([("id", Json::str(r.id)), ("attention", Json::str(r.attention.word())), ("text", Json::str(&r.text)), ("invisible_to_text", Json::Bool(r.invisible_to_text))])).collect()),
        ),
    ])
}

pub fn facts_json(a: &CallAnalysis) -> Json {
    to_json(a)
}

pub fn to_json(a: &CallAnalysis) -> Json {
    let turn = |t: &TurnOut| {
        Json::obj([
            ("index", Json::Num(t.index as f64 + 1.0)),
            ("role", Json::str(t.role.name())),
            ("start_s", Json::Num(round(t.t0, 3))),
            ("end_s", Json::Num(round(t.t1, 3))),
            ("speech_s", Json::Num(round(t.speech_s, 3))),
            ("gap_s", t.gap_s.map_or(Json::Null, |g| Json::Num(round(g, 3)))),
            ("overlaps", Json::Num(t.overlaps as f64)),
            ("overlapped", Json::Num(t.overlapped as f64)),
            ("backchannels", Json::Num(t.backchannels as f64)),
            ("confidence", Json::str(t.confidence.word())),
            ("lang", t.lang.clone().map_or(Json::Null, Json::Str)),
            ("code_switch", Json::Bool(t.code_switch)),
            ("stt_trust", Json::str(t.stt_trust.word())),
            ("baseline_ready", Json::Bool(t.baseline_ready)),
            (
                "repeat_of",
                t.repeat_of.as_ref().map_or(Json::Null, |r| Json::obj([("turn", Json::Num(r.turn as f64 + 1.0)), ("similarity", Json::Num(round(r.similarity, 3))), ("method", Json::str(r.method))])),
            ),
            (
                "readings",
                Json::Arr(
                    t.metrics
                        .iter()
                        .map(|m| {
                            let mut j = m.reading.to_json();
                            if let Json::Obj(o) = &mut j {
                                o.push(("vs_base".into(), m.vs_base.map_or(Json::Null, |v| Json::Num(round(v, 3)))));
                            }
                            j
                        })
                        .collect(),
                ),
            ),
            (
                "latency",
                t.latency.as_ref().map_or(Json::Null, |l| {
                    Json::obj([
                        ("gap_s", Json::Num(round(l.gap_s, 3))),
                        ("stages", Json::Obj(l.parts.iter().map(|(s, d)| (s.name().to_string(), Json::Num(round(*d, 3)))).collect())),
                        ("unexplained_s", Json::Num(round(l.unexplained_s, 3))),
                    ])
                }),
            ),
        ])
    };
    let overlap = |o: &OverlapOut| {
        Json::obj([
            ("turn", Json::Num(o.turn as f64 + 1.0)),
            ("by_turn", o.by_turn.map_or(Json::Null, |i| Json::Num(i as f64 + 1.0))),
            ("class", Json::str(o.class.name())),
            ("by", Json::str(o.overlapper_role.name())),
            ("by_channel", Json::Num(o.overlapper_ch as f64)),
            ("during_channel", Json::Num(o.holder_ch as f64)),
            ("during", Json::str(o.holder_role.name())),
            ("start_s", Json::Num(round(o.t0, 3))),
            ("end_s", Json::Num(round(o.t1, 3))),
            ("spurt_s", Json::Num(round(o.spurt_s, 3))),
            ("confidence", Json::str(o.confidence.word())),
            ("evidence", Json::Arr(o.evidence.iter().map(|e| Json::str(e.clone())).collect())),
            ("words", Json::Arr(o.words.iter().map(|w| Json::str(w.clone())).collect())),
            ("is_interruption", Json::Bool(o.class == OverlapClass::Interruption)),
        ])
    };
    Json::obj([
        ("schema", Json::str(a.schema)),
        ("duration_s", Json::Num(round(a.duration_s, 3))),
        (
            "channels",
            Json::Arr(
                a.channels
                    .iter()
                    .map(|c| {
                        Json::obj([
                            ("role", Json::str(c.role.name())),
                            ("rate", Json::Num(c.rate as f64)),
                            ("speech_s", Json::Num(round(c.speech_s, 3))),
                            ("talk_share", Json::Num(round(c.talk_share, 4))),
                            ("longest_turn_s", Json::Num(round(c.longest_turn_s, 3))),
                            (
                                "line",
                                Json::obj([
                                    ("verdict", Json::str(c.line.verdict.word())),
                                    ("stt_verdict", Json::str(c.line.stt_verdict.word())),
                                    ("bandwidth_hz", c.line.bandwidth_hz.map_or(Json::Null, |v| Json::Num(round(v, 0)))),
                                    ("noise_dbfs", c.line.noise_dbfs.map_or(Json::Null, |v| Json::Num(round(v, 1)))),
                                    ("snr_db", c.line.snr_db.map_or(Json::Null, |v| Json::Num(round(v, 1)))),
                                    ("clipped_share", Json::Num(round(c.line.clipped_share, 5))),
                                    ("dropouts", Json::Num(c.line.dropouts as f64)),
                                    ("reasons", Json::Arr(c.line.reasons.iter().map(|r| Json::str(r.clone())).collect())),
                                ]),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("warnings", Json::Arr(a.warnings.iter().map(|w| Json::str(w.clone())).collect())),
        (
            "couplings",
            Json::Arr(
                a.couplings
                    .iter()
                    .map(|c| {
                        Json::obj([
                            ("kind", Json::str(if c.is_echo() { "echo" } else { "bleed" })),
                            ("target", Json::str(c.target_role.name())),
                            ("target_channel", Json::Num(c.target_ch as f64)),
                            ("source", Json::str(c.source_role.name())),
                            ("source_channel", Json::Num(c.source_ch as f64)),
                            ("delay_ms", Json::Num((c.delay_s * 1000.0).round())),
                            ("explained", Json::Num(round(c.explained, 3))),
                            ("return_loss_db", Json::Num(round(c.return_loss_db, 1))),
                            ("discarded_s", Json::Num(round(c.discarded_s, 2))),
                            ("discarded_runs", Json::Num(c.discarded_runs as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("outcomes", Json::Arr(a.outcomes.iter().map(|o| Json::obj([("kind", Json::str(o.kind)), ("t_s", Json::Num(round(o.t, 3))), ("value", o.value.map_or(Json::Null, |v| Json::Num(round(v, 3)))), ("detail", Json::str(o.detail.clone()))])).collect())),
        ("segments", Json::Arr(a.segments.iter().map(|s| Json::obj([("channel", Json::Num(s.ch as f64)), ("start_s", Json::Num(round(s.t0, 3))), ("end_s", Json::Num(round(s.t1, 3)))])).collect())),
        ("turns", Json::Arr(a.turns.iter().map(turn).collect())),
        ("overlaps", Json::Arr(a.overlaps.iter().map(overlap).collect())),
        ("dead_air", Json::Arr(a.dead_air.iter().map(|d| Json::obj([("start_s", Json::Num(round(d.t0, 3))), ("end_s", Json::Num(round(d.t1, 3)))])).collect())),
        (
            "answer_evidence",
            Json::Arr(a.answer.iter().map(|e| Json::obj([("kind", Json::str(e.kind)), ("channel", Json::Num(e.ch as f64)), ("start_s", Json::Num(round(e.t0, 3))), ("end_s", Json::Num(round(e.t1, 3))), ("detail", Json::str(e.detail.clone()))])).collect()),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{stream::analyze_planes, synth::*, types::Config};

    #[test]
    fn json_and_otel_round_trip_and_stay_small() {
        let says = [
            Say { ch: 1, t0: 1.0, voice: Voice::high(), utt: Utt::speech(2.0) },
            Say { ch: 0, t0: 4.0, voice: Voice::low(), utt: Utt::speech(2.0) },
            Say { ch: 1, t0: 7.0, voice: Voice::high(), utt: Utt::speech(2.0) },
        ];
        let c = build_call(16000, 12.0, 2, &says, Some(-62.0), 5);
        let a = analyze_planes(&c.planes, Config::call(16000));
        let j = to_json(&a);
        assert_eq!(Json::parse(&j.to_string()).unwrap(), j);
        assert_eq!(j.get("schema").unwrap().as_str(), Some("tonefold.speech/1"));
        let recs = otel_records(&a, 1_700_000_000_000_000_000);
        assert_eq!(recs.len(), a.turns.len() + a.overlaps.len() + a.dead_air.len());
        let first = recs[0].to_string();
        assert!(first.contains(r#""stringValue":"tonefold.turn""#) && first.contains("tonefold.turn.role"), "{first}");
        let per_turn = a.turns.iter().map(|t| Json::Arr(turn_attrs(t).iter().map(|x| Json::str(x.key.clone())).collect()).to_string().len()).max().unwrap();
        assert!(per_turn < 1024, "{per_turn}");
    }

    #[test]
    fn repeat_fact_appears_in_json_when_present() {
        let says = [
            Say { ch: 1, t0: 0.5, voice: Voice::high(), utt: Utt::speech(1.5) },
            Say { ch: 0, t0: 3.0, voice: Voice::low(), utt: Utt::speech(2.5) },
            Say { ch: 1, t0: 6.5, voice: Voice::high(), utt: Utt::speech(1.5) },
            Say { ch: 0, t0: 9.0, voice: Voice::low(), utt: Utt::speech(2.5) },
        ];
        let c = build_call(16000, 12.0, 2, &says, Some(-62.0), 11);
        let a = analyze_planes(&c.planes, Config::call(16000));
        let caller_with_repeat = a.turns.iter().find(|t| t.repeat_of.is_some()).expect("the second caller line should match the first");
        let j = to_json(&a);
        let turns = j.get("turns").and_then(Json::as_arr).unwrap();
        let tj = &turns[caller_with_repeat.index];
        let rj = tj.get("repeat_of").expect("repeat_of key present");
        assert_eq!(rj.get("turn").and_then(Json::as_f64), Some(caller_with_repeat.repeat_of.as_ref().unwrap().turn as f64 + 1.0));
        assert_eq!(rj.get("method").and_then(Json::as_str), Some("mfcc-dtw"));
        assert!(rj.get("similarity").and_then(Json::as_f64).is_some());

        if let Some(none_turn) = a.turns.iter().find(|t| t.role == tonefold_core::compliance::Role::Caller && t.repeat_of.is_none()) {
            assert_eq!(turns[none_turn.index].get("repeat_of"), Some(&Json::Null));
        }
    }
}
