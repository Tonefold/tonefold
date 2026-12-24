
use tonefold_core::{
    compliance::Role,
    reading::{Confidence, Reading},
};
use tonefold_speech::{
    cues::{surprise, Text},
    interpret::situations,
    turnout::Baseline,
    types::{Metric, TurnOut},
};

fn text(s: &str) -> Text {
    let raw: Vec<String> = s.split_whitespace().map(String::from).collect();
    let norm = raw.iter().map(|w| w.chars().filter(|c| c.is_alphanumeric() || *c == '\'').flat_map(char::to_lowercase).collect()).collect();
    Text { raw, norm, floor_bids: (0, 0.0), host_kind: None }
}

fn turn(pause: f64, pace: f64, range: f64, level_vs: f64, slope: Option<f64>, ready: bool) -> TurnOut {
    let m = |id: &'static str, v: f64, vs: Option<f64>| Metric { reading: Reading::exact(id, v, ""), vs_base: vs };
    let mut metrics = vec![m("pace", pace, Some((pace - 4.0) / 4.0 * 100.0)), m("pitch_range", range, Some((range - 8.0) / 8.0 * 100.0)), m("level", -30.0 + level_vs, Some(level_vs))];
    if let Some(s) = slope {
        metrics.push(m("end_slope", s, None));
    }
    TurnOut {
        index: 5,
        ch: 0,
        role: Role::Caller,
        t0: 10.0,
        t1: 12.0,
        speech_s: 1.5,
        gap_s: Some(pause),
        after: Some(4),
        metrics,
        overlaps: 0,
        overlapped: 0,
        backchannels: 0,
        confidence: Confidence::High,
        lang: None,
        code_switch: false,
        stt_trust: Confidence::High,
        baseline_ready: ready,
        latency: None,
        surprise: None,
            repeat_of: None,
    }
}

fn usual() -> Baseline {
    Baseline { pause: vec![0.4, 0.5, 0.6, 0.5, 0.45], pace: vec![3.8, 4.0, 4.2, 4.1, 3.9], range: vec![7.0, 8.0, 9.0, 8.5, 7.5], level: vec![-30.0; 5] }
}

fn fires(t: &TurnOut, b: &Baseline, text: &Text, want: &str) -> bool {
    let pack = tonefold_speech::default_pack::load();
    let facts = surprise(t, b, text).expect("caller turn");
    situations(&facts, &pack).into_iter().any(|s| s.name == want)
}

fn confidence_of(t: &TurnOut, b: &Baseline, text: &Text, want: &str) -> Option<Confidence> {
    let pack = tonefold_speech::default_pack::load();
    let facts = surprise(t, b, text).expect("caller turn");
    situations(&facts, &pack).into_iter().find(|s| s.name == want).map(|s| s.confidence)
}

#[test]
fn weak_agreement_still_fires_for_a_late_slow_flat_promise() {
    assert!(fires(&turn(1.7, 2.6, 3.0, -2.0, None, true), &usual(), &text("I'll pay on Friday."), "weak_agreement"));
    assert_eq!(confidence_of(&turn(1.7, 2.6, 3.0, -2.0, None, true), &usual(), &text("I'll pay on Friday."), "weak_agreement"), Some(Confidence::High));
    assert!(!fires(&turn(0.5, 4.0, 8.0, 0.0, None, true), &usual(), &text("I'll pay on Friday."), "weak_agreement"), "said like their usual: nothing to add");
}

#[test]
fn weak_agreement_respects_hedging() {
    assert!(!fires(&turn(1.7, 2.6, 3.0, -2.0, None, true), &usual(), &text("Maybe I'll pay on Friday"), "weak_agreement"));
    assert!(!fires(&turn(1.7, 2.6, 3.0, -2.0, None, true), &usual(), &text("um yes I guess"), "weak_agreement"));
}

#[test]
fn weak_agreement_fires_from_norms_alone_without_history() {
    let empty = Baseline::default();
    assert!(fires(&turn(1.9, 4.0, 8.0, 0.0, None, false), &empty, &text("yes that's fine"), "weak_agreement"));
    assert_eq!(confidence_of(&turn(1.9, 4.0, 8.0, 0.0, None, false), &empty, &text("yes that's fine"), "weak_agreement"), Some(Confidence::Medium), "capped without a baseline");
    assert!(!fires(&turn(0.4, 4.0, 8.0, 0.0, None, false), &empty, &text("yes that's fine"), "weak_agreement"));
}

#[test]
fn delayed_reply_fires_for_an_unexpected_silence_but_a_late_refusal_is_expected() {
    assert!(!fires(&turn(1.8, 4.0, 8.0, 0.0, None, true), &usual(), &text("No, I can't do Friday"), "delayed_reply"));
    assert!(fires(&turn(2.6, 4.0, 8.0, 0.0, None, true), &usual(), &text("The blue form from last week"), "delayed_reply"));
    assert!(fires(&turn(2.6, 4.0, 8.0, 0.0, None, true), &usual(), &Text::default(), "delayed_reply"));
}

#[test]
fn rising_statement_fires_but_a_question_may_rise() {
    assert!(fires(&turn(0.5, 4.0, 8.0, 0.0, Some(7.0), true), &usual(), &text("my account number is four two"), "rising_statement"));
    assert!(!fires(&turn(0.5, 4.0, 8.0, 0.0, Some(7.0), true), &usual(), &text("is it four two?"), "rising_statement"), "a question may rise");
}

#[test]
fn quieter_slower_fires() {
    assert!(fires(&turn(0.5, 2.5, 8.0, -9.0, None, true), &usual(), &text("the second one"), "quieter_slower"));
}

#[test]
fn repeated_talk_over_fires() {
    let mut t = turn(0.0, 4.0, 8.0, 0.0, None, true);
    t.gap_s = Some(-0.3);
    let mut x = text("no wait Friday");
    x.floor_bids = (3, 40.0);
    assert!(fires(&t, &usual(), &x, "repeated_talk_over"));
}

#[test]
fn agents_get_no_facts_at_all() {
    let mut a = turn(1.7, 2.6, 3.0, -9.0, None, true);
    a.role = Role::AiAgent;
    assert!(surprise(&a, &usual(), &text("I'll pay on Friday")).is_none());
}
