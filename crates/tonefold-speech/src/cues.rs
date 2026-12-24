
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
