
use tonefold_calls::hear::{self, HearArgs, Hearing};

#[test]
fn demo_calls_give_the_expected_moments_and_a_clean_payload() {
    let hearing = Hearing::new();
    let pack = hear::resolve_pack(None, None).unwrap();
    for (name, starts) in [("late-yes", &[8.3][..]), ("talk-over", &[][..]), ("dead-air", &[12.0][..])] {
        let track = format!("{}/../../fixtures/demo/{name}.mp3", env!("CARGO_MANIFEST_DIR"));
        let (h, _) = hearing.hear(&HearArgs { track, music: Some(false), ..Default::default() }).unwrap();
        assert_eq!(h.moments.len(), starts.len(), "{name}: {:?}", h.moments);
        for (m, want) in h.moments.iter().zip(starts) {
            assert_eq!(m.kind, "delayed_reply", "{name}");
            assert!((m.start - want).abs() < 0.6, "{name}: starts at {}", m.start);
        }
        if starts.is_empty() {
            assert_eq!(hear::render_moments(&h).lines().count(), 1, "nothing to check is one line");
        }
        let json = hear::render_call(&h, &pack).to_string();
        assert!(!json.contains(":null") && !json.contains("[]") && !json.contains("{}"), "{name}: {json}");

        assert!(h.a.turns.iter().filter_map(|t| t.repeat_of.as_ref()).all(|r| r.similarity >= 0.15), "{name}");
        let (by, on) = h.a.turns.iter().fold((0, 0), |s, t| (s.0 + t.overlaps, s.1 + t.overlapped));
        assert_eq!(by, on, "{name}");
        assert!(h.a.overlaps.iter().all(|o| o.by_turn.is_some() == (o.class.name() != "backchannel")), "{name}");
    }
}
