
use crate::{turnout::Baseline, types::TurnOut};
use tonefold_core::compliance::Role;

pub const FLOOR_WINDOW_S: f64 = 60.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    Agreement,
    Commitment,
    Refusal,
    Question,
    Other,
    Unknown,
}

#[derive(Clone, Debug, Default)]
pub struct Text {
    pub raw: Vec<String>,
    pub norm: Vec<String>,
    pub floor_bids: (usize, f64),
    pub host_kind: Option<String>,
}

const AGREE: &[&str] = &[
    "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "fine", "right", "alright", "agreed", "deal", "done", "perfect", "great", "good", "correct", "absolutely",
    "haan", "han", "haanji", "ji", "theek", "thik", "accha", "achha", "acha", "bilkul", "sahi", "हाँ", "हां", "जी", "ठीक", "अच्छा", "बिल्कुल",
];
const AGREE_GLUE: &[&str] = &["that", "that's", "thats", "is", "it", "works", "work", "sounds", "for", "me", "with", "i'm", "im", "am", "then", "so", "hai", "है", "oh", "well"];
const FUTURE: &[&str] = &["i'll", "ill", "we'll", "will", "promise", "definitely", "dunga", "dungi", "denge", "karunga", "karungi", "करूंगा", "दूंगा"];
const REFUSE: &[&str] = &["no", "nope", "nah", "not", "can't", "cant", "cannot", "won't", "wont", "don't", "dont", "nahi", "nahin", "mat", "नहीं"];
const HEDGE: &[&str] = &["maybe", "perhaps", "probably", "guess", "think", "suppose", "unsure", "shayad", "शायद", "um", "umm", "uh", "hmm", "possibly", "try"];
const ASK: &[&str] = &["what", "when", "where", "why", "how", "who", "which", "can", "could", "do", "does", "is", "are", "will", "would", "kya", "kab", "kaise", "kyun", "kahan", "क्या"];

pub const MIN_MODEL_CONFIDENCE: f32 = 0.6;

pub fn reply_kind_str(t: &Text) -> Option<String> {
    if let Some(k) = t.host_kind.as_deref() {
        return Some(k.to_string());
    }
    if t.raw.is_empty() {
        return None;
    }
    crate::reply_model::classify(&t.raw.join(" ")).filter(|c| c.1 >= MIN_MODEL_CONFIDENCE).map(|c| c.0.to_string())
}

pub fn reply_kind(t: &Text) -> Reply {
    match reply_kind_str(t).as_deref() {
        Some("agreement") => return Reply::Agreement,
        Some("commitment") => return Reply::Commitment,
        Some("refusal") => return Reply::Refusal,
        Some("question") => return Reply::Question,
        Some("hedge") | Some("other") => return Reply::Other,
        _ => {}
    }
    reply_kind_from_lists(t)
}

fn reply_kind_from_lists(t: &Text) -> Reply {
    let w = &t.norm;
    if w.is_empty() {
        return Reply::Unknown;
    }
    if t.raw.last().is_some_and(|x| x.ends_with('?')) || (w.len() >= 3 && ASK.contains(&w[0].as_str())) {
        return Reply::Question;
    }
    if w.len() <= 6 && REFUSE.contains(&w[0].as_str()) || w.iter().any(|x| matches!(x.as_str(), "can't" | "cant" | "cannot" | "won't" | "wont")) {
        return Reply::Refusal;
    }
    if w.iter().any(|x| FUTURE.contains(&x.as_str())) {
        return Reply::Commitment;
    }
    if w.len() <= 6 && w.iter().any(|x| AGREE.contains(&x.as_str())) && w.iter().all(|x| AGREE.contains(&x.as_str()) || AGREE_GLUE.contains(&x.as_str())) {
        return Reply::Agreement;
    }
    Reply::Other
}

pub fn hedged(t: &Text) -> bool {
    reply_kind_str(t).as_deref() == Some("hedge") || t.norm.iter().any(|x| HEDGE.contains(&x.as_str()))
}

pub(crate) fn centre(hist: &[f64], floor: f64) -> Option<(f64, f64)> {
    let tail = &hist[hist.len().saturating_sub(crate::turnout::BASE_WINDOW)..];
    if tail.len() < crate::turnout::BASE_MIN {
        return None;
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
    };
    let m = med(&mut tail.to_vec());
    let mad = med(&mut tail.iter().map(|x| (x - m).abs()).collect());
    Some((m, (1.4826 * mad).max(floor)))
}

fn surprise_z(v: Option<f64>, hist: &[f64], floor: f64) -> Option<f64> {
    let (m, s) = centre(hist, floor)?;
    Some((v? - m) / s)
}

#[derive(Clone, Debug)]
pub struct Surprise {
    pub reply_type: Reply,
    pub pause_s: Option<f64>,
    pub pause_baseline: Option<(f64, f64)>,
    pub pace_z: Option<f64>,
    pub range_z: Option<f64>,
    pub level_vs_base: Option<f64>,
    pub pace_vs_base: Option<f64>,
    pub range_vs_base: Option<f64>,
    pub end_slope: Option<f64>,
    pub word_count: usize,
    pub floor_bids: (usize, f64),
    pub hedged: bool,
    pub started_over: bool,
    pub baseline_ready: bool,
}

pub fn surprise(t: &TurnOut, b: &Baseline, text: &Text) -> Option<Surprise> {
    if t.role != Role::Caller {
        return None;
    }
    let value = |id: &str| t.metric(id).and_then(|m| m.reading.value);
    Some(Surprise {
        reply_type: reply_kind(text),
        pause_s: t.gap_s.filter(|g| *g >= 0.0),
        pause_baseline: centre(&b.pause, 0.3),
        pace_z: surprise_z(value("pace"), &b.pace, 0.4),
        range_z: surprise_z(value("pitch_range"), &b.range, 1.0),
        level_vs_base: t.metric("level").and_then(|m| m.vs_base),
        pace_vs_base: t.metric("pace").and_then(|m| m.vs_base),
        range_vs_base: t.metric("pitch_range").and_then(|m| m.vs_base),
        end_slope: value("end_slope"),
        word_count: text.norm.len(),
        floor_bids: text.floor_bids,
        hedged: hedged(text),
        started_over: t.gap_s.is_some_and(|g| g < 0.0),
        baseline_ready: t.baseline_ready,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Metric;
    use tonefold_core::reading::{Confidence, Reading};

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

    #[test]
    fn agents_get_no_surprise_facts() {
        let mut a = turn(1.7, 2.6, 3.0, -9.0, None, true);
        a.role = Role::AiAgent;
        assert!(surprise(&a, &usual(), &text("I'll pay on Friday")).is_none());
    }

    #[test]
    fn a_turn_too_short_for_prosody_still_has_its_pause() {
        let mut n = turn(4.4, 0.0, 0.0, 0.0, None, false);
        n.metrics.retain(|m| m.reading.id == "level");
        let s = surprise(&n, &Baseline::default(), &text("Yes. That works.")).unwrap();
        assert_eq!(s.pause_s, Some(4.4));
        assert_eq!(s.pace_z, None);
        assert_eq!(s.range_z, None);
        assert_eq!(s.reply_type, Reply::Agreement);
    }

    #[test]
    fn surprise_is_pack_independent_by_construction() {
        let s1 = surprise(&turn(1.7, 2.6, 3.0, -2.0, None, true), &usual(), &text("I'll pay on Friday.")).unwrap();
        let s2 = surprise(&turn(1.7, 2.6, 3.0, -2.0, None, true), &usual(), &text("I'll pay on Friday.")).unwrap();
        assert_eq!(s1.pause_s, s2.pause_s);
        assert_eq!(s1.pause_baseline, s2.pause_baseline);
        assert_eq!(s1.pace_z, s2.pace_z);
    }

    #[test]
    fn reply_kinds() {
        assert_eq!(reply_kind(&text("Yes. That works.")), Reply::Agreement);
        assert_eq!(reply_kind(&text("theek hai")), Reply::Agreement);
        assert_eq!(reply_kind(&text("I will send it today")), Reply::Commitment);
        assert_eq!(reply_kind(&text("nahi abhi nahi")), Reply::Refusal);
        assert_eq!(reply_kind(&text("what time is it?")), Reply::Question);
        assert_eq!(reply_kind(&text("The blue one near the door")), Reply::Other);
        assert_eq!(reply_kind(&Text::default()), Reply::Unknown);
    }

    #[test]
    fn hedged_words_are_flagged() {
        assert!(hedged(&text("Maybe I'll pay on Friday")));
        assert!(hedged(&text("um yes I guess")));
        assert!(!hedged(&text("Yes that's fine")));
    }
}
