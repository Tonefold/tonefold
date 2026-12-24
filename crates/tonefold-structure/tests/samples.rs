#[path = "../examples/support/mod.rs"]
mod support;
use tonefold_structure::*;

#[test]
fn test_mp3_end_to_end_invariants() {
    let f = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples/Test.mp3");
    if !f.exists() {
        return;
    }
    let p = support::prepare(&f);
    for bars in [true, false] {
        let s = analyze(&p.inputs(bars), &Options::default());
        let n = s.grid.len();
        assert!(n > 20, "grid {n}");
        let c = &s.curves;
        for v in [&c.loud, &c.activity, &c.low, &c.mid, &c.high, &c.bright, &c.density, &c.novelty] {
            assert_eq!(v.len(), n);
            assert!(v.iter().all(|x| x.is_finite()));
        }
        assert_eq!(s.vocal.likelihood.len(), n);
        assert!(!s.sections.sections.is_empty());
        assert_eq!(s.sections.sections.first().unwrap().start_beat, 0);
        assert!(s.sections.sections.windows(2).all(|w| w[0].end_beat == w[1].start_beat && w[0].t_end <= w[1].t_start + 1e-9));
        assert!(s.events.windows(2).all(|w| w[0].t <= w[1].t));
        assert!(s.melody.is_some() && !s.story.is_empty());
        if bars {
            assert!(s.sections.boundaries.iter().all(|b| p.bars.contains(&b.beat)), "bar-snapped");
        } else {
            assert!(s.sections.boundaries.iter().all(|b| b.beat % 4 == 0));
        }
        let s2 = analyze(&p.inputs(bars), &Options::default());
        assert_eq!(format!("{:?}", s.curves), format!("{:?}", s2.curves));
        assert_eq!(format!("{:?}", s.events), format!("{:?}", s2.events));
        assert_eq!(format!("{:?}", s.sections), format!("{:?}", s2.sections));
        assert_eq!(format!("{:?}", s.melody), format!("{:?}", s2.melody));
    }
}
