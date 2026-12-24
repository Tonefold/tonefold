
use crate::types::{CallAnalysis, TurnOut};
use crate::convo::OverlapClass;
use tonefold_core::{
    compliance::Role,
    signals::{EndedBy, ExternalSignals},
};

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub kind: &'static str,
    pub t: f64,
    pub value: Option<f64>,
    pub detail: String,
}

const INTERRUPTION_LOOKBACK_S: f64 = 60.0;
const REPEAT_SIMILARITY: f64 = 0.6;
const MIN_CONTENT_WORDS: usize = 3;
const STOP: &[&str] = &["the", "a", "an", "is", "are", "to", "of", "and", "i", "you", "it", "in", "on", "that", "this", "my", "me", "we", "for", "so", "ok", "okay", "yes", "no", "haan", "ji", "hai", "to", "ka", "ki", "ke", "mein", "main", "aap", "um", "uh", "hmm"];

fn content_words(sig: &ExternalSignals, t: &TurnOut) -> Vec<String> {
    let mut v: Vec<String> = sig.words_in(t.ch, t.t0, t.t1).iter().map(|w| w.norm()).filter(|w| w.len() > 1 && !STOP.contains(&w.as_str())).collect();
    v.sort();
    v.dedup();
    v
}

fn jaccard(a: &[String], b: &[String]) -> f64 {
    let inter = a.iter().filter(|x| b.contains(x)).count();
    let uni = a.len() + b.len() - inter;
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

pub fn evidence(a: &CallAnalysis, sig: &ExternalSignals) -> Vec<Outcome> {
    let mut out = Vec::new();
    if let Some(end) = sig.call_end {
        if let Some(t) = a.turns.iter().find(|t| t.role != Role::Caller && t.t0 <= end.t && end.t <= t.t1 + 0.3) {
            if end.by == EndedBy::Caller {
                out.push(Outcome { kind: "hangup_mid_agent_turn", t: end.t, value: Some(end.t - t.t0), detail: format!("caller ended the call {:.1} s into agent turn t{}", end.t - t.t0, t.index + 1) });
            }
        }
        let n = a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption && o.overlapper_role == Role::Caller && o.t0 <= end.t && end.t - o.t0 <= INTERRUPTION_LOOKBACK_S).count();
        if n > 0 && end.by == EndedBy::Caller {
            let last_lat = a.turns.iter().rev().filter(|t| t.role != Role::Caller && t.t0 <= end.t).find_map(|t| t.latency.as_ref().map(|l| l.gap_s));
            out.push(Outcome {
                kind: "hangup_after_interruptions",
                t: end.t,
                value: Some(n as f64),
                detail: format!("{n} interruption{} by the caller in the last {:.0} s{}", if n == 1 { "" } else { "s" }, INTERRUPTION_LOOKBACK_S, last_lat.map_or(String::new(), |l| format!(", last_latency_ms: {:.0}", l * 1000.0))),
            });
        }
        if let Some(d) = a.dead_air.iter().find(|d| d.t0 <= end.t && end.t <= d.t1 + 1.0 && end.by == EndedBy::Caller) {
            out.push(Outcome { kind: "abandoned_during_dead_air", t: end.t, value: Some(end.t - d.t0), detail: format!("caller ended the call {:.1} s into a silence", end.t - d.t0) });
        }
    }
    if !sig.words.is_empty() {
        let mut seen: Vec<Vec<String>> = Vec::new();
        let mut repeats = 0;
        for t in a.turns.iter().filter(|t| t.role == Role::Caller) {
            let w = content_words(sig, t);
            if w.len() < MIN_CONTENT_WORDS {
                continue;
            }
            if seen.iter().any(|s| jaccard(s, &w) >= REPEAT_SIMILARITY) {
                repeats += 1;
            }
            seen.push(w);
        }
        if repeats > 0 {
            out.push(Outcome { kind: "repeat_count", t: a.duration_s, value: Some(repeats as f64), detail: format!("the caller repeated earlier content {repeats} time{}", if repeats == 1 { "" } else { "s" }) });
        }
    }
    if let Some(tt) = sig.transfer_at {
        let idx = a.turns.iter().rposition(|t| t.t0 <= tt);
        out.push(Outcome { kind: "transfer_requested_after_turn", t: tt, value: idx.map(|i| (i + 1) as f64), detail: match idx { Some(i) => format!("a transfer was requested at {tt:.1} s, after turn t{}", i + 1), None => format!("a transfer was requested at {tt:.1} s, before any turn") } });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{stream::analyze_planes, synth::*, types::Config};
    use tonefold_core::signals::{CallEnd, Word};

    fn call(sig: ExternalSignals) -> CallAnalysis {
        let says = [
            Say { ch: 1, t0: 1.0, voice: Voice::high(), utt: Utt::speech(3.0) },
            Say { ch: 0, t0: 4.6, voice: Voice::low(), utt: Utt::speech(2.0) },
            Say { ch: 0, t0: 8.2, voice: Voice::low(), utt: Utt::speech(2.0) },
            Say { ch: 1, t0: 11.5, voice: Voice::high(), utt: Utt::speech(9.0) },
            Say { ch: 0, t0: 14.0, voice: Voice::low(), utt: Utt::speech(2.5) },
        ];
        let c = build_call(16000, 24.0, 2, &says, Some(-62.0), 4);
        let mut cfg = Config::call(16000);
        cfg.signals = sig.clone();
        let mut a = analyze_planes(&c.planes, cfg);
        a.outcomes = evidence(&a, &sig);
        a
    }

    fn w(ch: usize, t: f64, text: &str) -> Word {
        Word { text: text.into(), t0: t, t1: t + 0.3, confidence: 0.9, channel: ch }
    }

    #[test]
    fn hangup_mid_agent_turn_and_after_interruptions() {
        let sig = ExternalSignals { call_end: Some(CallEnd { t: 17.0, by: EndedBy::Caller }), ..Default::default() };
        let a = call(sig);
        let kinds: Vec<_> = a.outcomes.iter().map(|o| o.kind).collect();
        assert!(kinds.contains(&"hangup_mid_agent_turn"), "{kinds:?} {:?}", a.turns.iter().map(|t| (t.role.name(), t.t0, t.t1)).collect::<Vec<_>>());
        assert!(kinds.contains(&"hangup_after_interruptions"), "{kinds:?}");
        let mid = a.outcomes.iter().find(|o| o.kind == "hangup_mid_agent_turn").unwrap();
        assert!((mid.value.unwrap() - 5.5).abs() < 0.3, "{mid:?}");
        let a = call(ExternalSignals { call_end: Some(CallEnd { t: 17.0, by: EndedBy::Agent }), ..Default::default() });
        assert!(a.outcomes.is_empty(), "{:?}", a.outcomes);
        assert!(call(ExternalSignals::default()).outcomes.is_empty());
    }

    #[test]
    fn repeats_and_transfer_need_the_hosts_words() {
        let words: Vec<Word> = ["send", "the", "statement", "to", "my", "email"].iter().enumerate().map(|(i, x)| w(0, 4.7 + i as f64 * 0.3, x))
            .chain(["please", "send", "statement", "email", "again"].iter().enumerate().map(|(i, x)| w(0, 8.3 + i as f64 * 0.3, x)))
            .chain(["something", "else", "entirely", "different", "now"].iter().enumerate().map(|(i, x)| w(0, 14.1 + i as f64 * 0.3, x)))
            .collect();
        let a = call(ExternalSignals { words, transfer_at: Some(15.0), ..Default::default() });
        let rep = a.outcomes.iter().find(|o| o.kind == "repeat_count").expect("repeat found");
        assert_eq!(rep.value, Some(1.0));
        let tr = a.outcomes.iter().find(|o| o.kind == "transfer_requested_after_turn").unwrap();
        assert!(tr.value.unwrap() >= 4.0, "{tr:?}");
    }
}
