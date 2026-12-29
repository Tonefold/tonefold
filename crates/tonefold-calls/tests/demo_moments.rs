
use tonefold_calls::hear::{self, HearArgs, Hearing};

const DEMO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/demo");

#[test]
fn demo_calls_give_the_expected_moments_and_a_clean_payload() {
    let hearing = Hearing::new();
    let pack = hear::resolve_pack(None, None).unwrap();
    for (name, kinds) in [("late-yes", &[("delayed_reply", 8)][..]), ("talk-over", &[("talk_over", 10), ("talk_over", 15)][..]), ("dead-air", &[("delayed_reply", 12), ("slow_agent_reply", 6), ("slow_agent_reply", 18)][..])] {
        let h_track = format!("{}/../../fixtures/demo/{name}.mp3", env!("CARGO_MANIFEST_DIR"));
        let (h, _) = hearing.hear(&HearArgs { track: h_track.clone(), music: Some(false), ..Default::default() }).unwrap();
        let mut got: Vec<_> = h.moments.iter().map(|m| (m.kind, m.start.round() as i32)).collect();
        got.sort();
        let mut want = kinds.to_vec();
        want.sort();
        assert_eq!(got.len(), want.len(), "{name}: {:?}", h.moments);
        for (g, w) in got.iter().zip(&want) {
            assert!(g.0 == w.0 && (g.1 - w.1).abs() <= 1, "{name}: got {got:?}, want {want:?}");
        }
        // what `known_at` promises: the audio up to then is enough
        let d = tonefold_decode::decode_file(std::path::Path::new(&h_track)).unwrap();
        for m in &h.moments {
            let n = ((m.known_at + 0.5) * d.rate as f64) as usize;
            let cut: Vec<Vec<f32>> = d.planes.iter().map(|p| p[..n.min(p.len())].to_vec()).collect();
            let (_, seen) = tonefold_speech::moments::analyze(&cut, tonefold_speech::Config::call(d.rate), &pack.expectations);
            assert!(seen.iter().any(|s| s.id == m.id), "{name}: {} not there at known_at {}: {seen:?}", m.id, m.known_at);
        }
        println!("{}", hear::render_moments(&h));
        let json = hear::render_call(&h, &pack).to_string();
        assert!(!json.contains(":null") && !json.contains("[]") && !json.contains("{}"), "{name}: {json}");

        assert!(h.a.turns.iter().filter_map(|t| t.repeat_of.as_ref()).all(|r| r.similarity >= 0.15), "{name}");
        let (by, on) = h.a.turns.iter().fold((0, 0), |s, t| (s.0 + t.overlaps, s.1 + t.overlapped));
        assert_eq!(by, on, "{name}");
        assert!(h.a.overlaps.iter().all(|o| o.by_turn.is_some() == (o.class.name() != "backchannel")), "{name}");
    }
}

/// Without a transcript the three numeric moments are judged by their thresholds: the same call fails, a looser limit passes.
#[test]
fn saved_numeric_moments_fail_and_pass_without_a_transcript() {
    use tonefold_calls::cases;
    use tonefold_speech::synth::*;
    let dir = std::env::temp_dir().join(format!("tonefold-numeric-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let say = |ch: usize, t0: f32, dur: f32| Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) };
    let hearing = Hearing::new();
    let args = |track: &str| HearArgs { track: track.into(), music: Some(false), ..Default::default() };
    // the agent speaks, nobody answers for 7 s, the agent speaks again
    let p = build_call(16000, 16.0, 2, &[say(1, 0.5, 2.0), say(0, 3.0, 1.5), say(1, 5.0, 2.0), say(1, 14.0, 1.5)], Some(-62.0), 9).planes;
    let quiet = dir.join("quiet.wav");
    cases::write_wav(&quiet, &[&p[0], &p[1]], 16000).unwrap();
    let demo = |name: &str| format!("{}/{name}.mp3", DEMO);
    let mut seen = std::collections::BTreeSet::new();
    for track in [demo("talk-over"), demo("dead-air"), quiet.to_string_lossy().into_owned()] {
        for case in cases::save(&hearing, &args(&track), &dir.join("cases"), None).unwrap() {
            let file = case.join("case.json");
            let text = std::fs::read_to_string(&file).unwrap();
            let kind = ["slow_agent_reply", "dead_air", "talk_over"].into_iter().find(|k| case.to_string_lossy().contains(k));
            let Some(kind) = kind else { continue };
            seen.insert(kind);
            let same = cases::test(&hearing, &case, &args(&track)).unwrap();
            assert_eq!(same.exit_code(), 1, "{kind}: {same:?}");
            let loose = text.replace("\"max_gap_s\": 2.0", "\"max_gap_s\": 60.0").replace("\"max_s\": 5.0", "\"max_s\": 60.0").replace("\"max_overlap_s\": 1.0", "\"max_overlap_s\": 60.0");
            std::fs::write(&file, loose).unwrap();
            let pass = cases::test(&hearing, &case, &args(&track)).unwrap();
            assert_eq!(pass.exit_code(), 0, "{kind}: {pass:?}");
        }
    }
    assert_eq!(seen.into_iter().collect::<Vec<_>>(), ["dead_air", "slow_agent_reply", "talk_over"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A call `batch` flags never reads "nothing to check", with or without a moment.
#[test]
fn nothing_to_check_only_when_batch_has_no_reason() {
    use tonefold_speech::synth::*;
    let say = |ch: usize, t0: f32, dur: f32| Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) };
    let pack = hear::resolve_pack(None, None).unwrap();
    let out = |says: &[Say], secs: f32| {
        let p = build_call(16000, secs, 2, says, Some(-62.0), 9).planes;
        let (a, m) = tonefold_speech::moments::analyze(&p, tonefold_speech::Config::call(16000), &pack.expectations);
        let sm = tonefold_speech::summary::summarize(&a, 0.0);
        (tonefold_speech::moments::render(&a, &m, &sm), sm.reasons.len(), m.len())
    };
    // nobody ever answers the agent: no moment, but batch says no person was reached
    let (text, reasons, moments) = out(&[say(1, 1.0, 2.5)], 6.0);
    assert!(reasons > 0 && moments == 0 && !text.contains("nothing to check") && text.contains("why: no person reached"), "{text}");
    let (text, reasons, _) = out(&[say(1, 0.5, 2.0), say(0, 3.0, 1.5), say(1, 5.0, 2.0), say(0, 7.5, 1.5), say(1, 9.5, 2.0)], 12.0);
    assert!(reasons == 0 && text.ends_with("nothing to check"), "{text}");
}
