use std::collections::HashMap;
use tonefold_pack::expr::{parse, Context};

struct Map(HashMap<&'static str, f64>, HashMap<&'static str, &'static str>);
impl Context for Map {
    fn number(&self, field: &str) -> Option<f64> {
        self.0.get(field).copied()
    }
    fn string(&self, field: &str) -> Option<&str> {
        self.1.get(field).copied()
    }
}

#[test]
fn weak_agreement_example_from_spec() {
    let e = parse("reply_type in [agreement, promise] and pause > 2.5 * speaker_norm and level < baseline - 4dB").unwrap();
    let mut nums = HashMap::new();
    nums.insert("pause", 3.0);
    nums.insert("speaker_norm", 1.0);
    nums.insert("level", -20.0);
    nums.insert("baseline", -14.0);
    let mut strs = HashMap::new();
    strs.insert("reply_type", "agreement");
    let ctx = Map(nums, strs);
    assert!(e.eval(&ctx));
}

#[test]
fn rejects_unknown_syntax_rather_than_executing_arbitrary_code() {
    assert!(parse("std::process::exit(1)").is_err());
}

#[test]
fn leading_negative_literal_parses() {
    let e = parse("level_vs_base <= -4.0").unwrap();
    let mut nums = HashMap::new();
    nums.insert("level_vs_base", -9.0);
    let ctx = Map(nums, HashMap::new());
    assert!(e.eval(&ctx));
}

#[test]
fn missing_field_makes_comparison_false_not_panic() {
    let e = parse("pause_z >= 2.0").unwrap();
    let ctx = Map(HashMap::new(), HashMap::new());
    assert!(!e.eval(&ctx));
}
