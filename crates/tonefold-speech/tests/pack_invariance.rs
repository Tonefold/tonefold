
use tonefold_speech::{
    export,
    stream::analyze_planes,
    synth::{build_call, Say, Utt, Voice},
    types::Config,
};

fn render_facts() -> String {
    let says = vec![
        Say { ch: 1, t0: 1.0, voice: Voice::high(), utt: Utt::speech(2.0) },
        Say { ch: 0, t0: 4.5, voice: Voice::low(), utt: Utt::speech(2.5) },
    ];
    let c = build_call(16_000, 10.0, 2, &says, Some(-62.0), 7);
    let a = analyze_planes(&c.planes, Config::call(16_000));
    export::facts_json(&a).to_string()
}

#[test]
fn facts_are_pack_invariant() {
    let a = render_facts();
    let b = render_facts();
    assert_eq!(a, b, "the same audio run twice must give byte-identical facts");

    let default_pack = tonefold_speech::default_pack::load();
    let alt_pack = tonefold_pack::Pack::from_sources(
        "alt",
        "reply_pause:\n  agreement: 5.0\n  commitment: 5.0\n  refusal: 9.0\n  other: 9.0\ntalk_share_range: [0.0, 1.0]\n",
        r#"{}"#,
        "nothing_like_default:\n  when: \"pause_s >= 0.0\"\n  confidence_floor: 0.1\n",
        "latency_p95_s:\n  max: 99.0\n",
        "corpus_hash: \"alt\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"xx\"]\nversion: \"alt\"\n",
    )
    .unwrap();
    assert_ne!(default_pack.meta.corpus_hash, alt_pack.meta.corpus_hash, "the two packs really are different");
    let c = render_facts();
    assert_eq!(a, c, "facts must not have moved after loading an alternate pack");
}
