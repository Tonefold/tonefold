
use std::path::{Path, PathBuf};
use tonefold_music::{
    query,
    render::{render, For, Options, Tier},
    analyze_file,
};

fn samples() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut v: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "mp3")).collect();
    v.sort();
    v
}

#[test]
fn every_sample_renders_every_tier() {
    for f in samples() {
        let a = analyze_file(&f).unwrap_or_else(|e| panic!("{f:?}: {e}"));
        for tier in [Tier::Brief, Tier::Standard, Tier::Full] {
            for audience in [For::Text, For::Audio, For::Small] {
                let c = render(&a, &Options { tier, audience, ..Options::default() });
                assert!(c.lines().count() >= 2 && !c.contains("NaN") && !c.contains("inf"), "{f:?} {tier:?} {audience:?}:\n{c}");
            }
        }
    }
}

#[test]
fn same_file_same_card() {
    for f in samples().into_iter().take(4) {
        let o = Options { tier: Tier::Full, ..Options::default() };
        let (a, b) = (analyze_file(&f).unwrap(), analyze_file(&f).unwrap());
        assert_eq!(render(&a, &o), render(&b, &o), "{f:?}");
    }
}

#[test]
fn compare_and_rank_are_sane() {
    let s = samples();
    if s.len() < 3 {
        return;
    }
    let (a, b, c) = (analyze_file(&s[0]).unwrap(), analyze_file(&s[1]).unwrap(), analyze_file(&s[2]).unwrap());
    let r = query::rank(&[&a, &b, &c], &a);
    assert_eq!(r[0].0, 0, "a track must be closest to itself");
    assert!(r[0].1 < 1e-9);
    assert!(query::compare(&a, &a, 3).contains("+0.0"));
    assert!(query::compare(&a, &b, 3).contains("vs reference"));
}

#[test]
fn compare_to_target_orders_by_effect_and_flags_unknown() {
    let s = samples();
    let Some(f) = s.first() else { return };
    let a = analyze_file(f).unwrap();
    let r = query::compare_to_target(&a, &[("lufs".into(), a.m.integrated_lufs + 6.0), ("lra".into(), a.m.lra_lu + 0.1), ("bogus".into(), 1.0)]);
    let lines: Vec<&str> = r.lines().collect();
    assert!(lines[1].starts_with("lufs") && lines[1].contains("(-6.0, large)"), "{r}");
    assert!(lines[2].starts_with("lra"), "{r}");
    assert!(r.contains("unknown targets: bogus"));
}
