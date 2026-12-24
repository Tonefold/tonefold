use tempfile::TempDir;

fn write(dir: &std::path::Path, name: &str, body: &str) {
    std::fs::write(dir.join(name), body).unwrap();
}

fn minimal_pack(dir: &std::path::Path) {
    write(dir, "norms.yaml", "reply_pause:\n  agreement: 0.3\n  commitment: 0.3\n  refusal: 0.45\n  other: 0.4\ntalk_share_range: [0.3, 0.7]\n");
    write(dir, "percentiles.json", r#"{"level": {"quiet": -24.0, "loud": -6.0}, "pace": {"slow": 2.0, "fast": 5.0}}"#);
    write(dir, "situations.yaml", "weak_agreement:\n  when: \"reply_type in [agreement, commitment] and pause_z >= 2.0\"\n  confidence_floor: 0.7\n");
    write(dir, "assertions.yaml", "latency_p95_s:\n  max: 1.5\n");
    write(dir, "meta.yaml", "corpus_hash: \"deadbeef\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"2026-11\"\n");
}

#[test]
fn rejects_unknown_field() {
    let dir = TempDir::new().unwrap();
    minimal_pack(dir.path());
    write(dir.path(), "situations.yaml", "weak_agreement:\n  when: \"pause_z >= 2.0\"\n  tresholds: 1\n");
    let err = tonefold_pack::Pack::from_dir(dir.path()).unwrap_err();
    assert!(matches!(err, tonefold_pack::PackError::UnknownField { .. }), "got {err:?}");
}

#[test]
fn loads_minimal_pack() {
    let dir = TempDir::new().unwrap();
    minimal_pack(dir.path());
    let pack = tonefold_pack::Pack::from_dir(dir.path()).unwrap();
    assert_eq!(pack.situations.len(), 1);
    assert_eq!(pack.meta.corpus_hash, "deadbeef");
}
