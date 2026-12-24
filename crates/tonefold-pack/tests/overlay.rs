use tempfile::TempDir;

fn write(dir: &std::path::Path, name: &str, body: &str) {
    std::fs::write(dir.join(name), body).unwrap();
}

fn base_pack() -> tonefold_pack::Pack {
    tonefold_pack::Pack::from_sources(
        "base",
        "reply_pause:\n  agreement: 0.3\n  commitment: 0.3\n  refusal: 0.45\n  other: 0.4\ntalk_share_range: [0.3, 0.7]\n",
        r#"{}"#,
        "weak_agreement:\n  when: \"pause_z >= 2.0\"\n  confidence_floor: 0.7\ndelayed_reply:\n  when: \"pause_s >= 1.5\"\n  confidence_floor: 0.7\n",
        "latency_p95_s:\n  max: 1.5\ndead_air_max_s:\n  max: 8.0\n",
        "corpus_hash: \"base\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"base\"\n",
    )
    .unwrap()
}

#[test]
fn overlay_changes_only_the_named_situation() {
    let base = base_pack();
    let overlay_dir = TempDir::new().unwrap();
    write(overlay_dir.path(), "situations.yaml", "weak_agreement:\n  when: \"pause_z >= 2.0\"\n  confidence_floor: 0.9\n");
    let merged = base.with_overlay(overlay_dir.path()).unwrap();

    let changed = merged.situations.iter().find(|s| s.name == "weak_agreement").unwrap();
    assert_eq!(changed.confidence_floor, 0.9);
    let untouched = merged.situations.iter().find(|s| s.name == "delayed_reply").unwrap();
    assert_eq!(untouched.confidence_floor, 0.7, "a situation not named in the overlay keeps the base pack's value");
}

#[test]
fn overlay_changes_only_the_named_assertion() {
    let base = base_pack();
    let overlay_dir = TempDir::new().unwrap();
    write(overlay_dir.path(), "assertions.yaml", "latency_p95_s:\n  max: 2.5\n");
    let merged = base.with_overlay(overlay_dir.path()).unwrap();

    assert_eq!(merged.assertions.0.get("latency_p95_s").unwrap().max, Some(2.5));
    assert_eq!(merged.assertions.0.get("dead_air_max_s").unwrap().max, Some(8.0), "an untouched assertion keeps the base value");
}

#[test]
fn overlay_with_no_matching_files_leaves_the_pack_unchanged() {
    let base = base_pack();
    let overlay_dir = TempDir::new().unwrap();
    let merged = base_pack().with_overlay(overlay_dir.path()).unwrap();
    assert_eq!(merged.situations.len(), base.situations.len());
    assert_eq!(merged.meta.corpus_hash, base.meta.corpus_hash);
}

#[test]
fn overlay_norms_replaces_the_whole_file() {
    let base = base_pack();
    let overlay_dir = TempDir::new().unwrap();
    write(overlay_dir.path(), "norms.yaml", "reply_pause:\n  agreement: 9.9\n  commitment: 9.9\n  refusal: 9.9\n  other: 9.9\ntalk_share_range: [0.0, 1.0]\n");
    let merged = base.with_overlay(overlay_dir.path()).unwrap();
    assert_eq!(merged.norms.reply_pause.get("agreement"), Some(&9.9));
}
