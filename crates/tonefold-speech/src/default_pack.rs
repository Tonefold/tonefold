
use std::sync::OnceLock;
use tonefold_pack::Pack;

fn build() -> Pack {
    Pack::from_sources(
        "default",
        include_str!("../../../packs/default/norms.yaml"),
        include_str!("../../../packs/default/percentiles.json"),
        include_str!("../../../packs/default/situations.yaml"),
        include_str!("../../../packs/default/assertions.yaml"),
        include_str!("../../../packs/default/meta.yaml"),
    )
    .expect("the compiled-in default pack must always parse")
    .with_tts_tags(include_str!("../../../packs/default/tts_tags.yaml"))
    .expect("the compiled-in default pack's tts_tags.yaml must always parse")
}

pub fn load() -> Pack {
    build()
}

pub fn get() -> &'static Pack {
    static PACK: OnceLock<Pack> = OnceLock::new();
    PACK.get_or_init(build)
}
