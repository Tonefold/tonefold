fn default_pack() -> tonefold_pack::Pack {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs/default");
    tonefold_pack::Pack::from_dir(&dir).unwrap()
}

#[test]
fn default_pack_has_the_spec_table_tags() {
    let pack = default_pack();
    let names: Vec<&str> = pack.tts_tags.iter().map(|t| t.tag.as_str()).collect();
    for want in ["whispers", "shouts", "excited", "sad", "tired", "laughs", "sighs"] {
        assert!(names.contains(&want), "missing {want} in {names:?}");
    }
}

#[test]
fn core_delivery_tags_are_marked_verifiable() {
    let pack = default_pack();
    for t in &pack.tts_tags {
        assert!(t.verifiable, "core tag {} should not be marked unverifiable", t.tag);
    }
}
