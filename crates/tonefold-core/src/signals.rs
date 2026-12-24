
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub t0: f64,
    pub t1: f64,
    pub confidence: f32,
    pub channel: usize,
}

impl Word {
    pub fn norm(&self) -> String {
        self.text.chars().filter(|&c| c.is_alphanumeric() || c == '\'' || is_indic_mark(c)).flat_map(|c| c.to_lowercase()).collect()
    }
}

fn is_indic_mark(c: char) -> bool {
    (0x0900..=0x0DFF).contains(&(c as u32)) && !matches!(c, '\u{0964}' | '\u{0965}' | '\u{0970}')
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prob {
    pub t: f64,
    pub p: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Stt,
    Llm,
    Tts,
    Network,
    Other,
}

impl Stage {
    pub fn parse(s: &str) -> Stage {
        match s.to_ascii_lowercase().as_str() {
            "stt" | "asr" | "transcription" => Stage::Stt,
            "llm" | "model" => Stage::Llm,
            "tts" | "synthesis" => Stage::Tts,
            "network" | "net" | "transport" => Stage::Network,
            _ => Stage::Other,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Stage::Stt => "stt",
            Stage::Llm => "llm",
            Stage::Tts => "tts",
            Stage::Network => "network",
            Stage::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceSpan {
    pub stage: Stage,
    pub t0: f64,
    pub t1: f64,
    pub turn: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LangSpan {
    pub t0: f64,
    pub t1: f64,
    pub lang: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndedBy {
    Caller,
    Agent,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallEnd {
    pub t: f64,
    pub by: EndedBy,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExternalSignals {
    pub words: Vec<Word>,
    pub interrupt_prob: Vec<Prob>,
    pub end_of_turn_prob: Vec<Prob>,
    pub language: Vec<LangSpan>,
    pub trace: Vec<TraceSpan>,
    pub call_end: Option<CallEnd>,
    pub transfer_at: Option<f64>,
    pub replies: Vec<ReplySpan>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplySpan {
    pub t0: f64,
    pub t1: f64,
    pub channel: usize,
    pub kind: String,
}

impl ExternalSignals {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn reply_in(&self, channel: usize, t0: f64, t1: f64) -> Option<&str> {
        self.replies.iter().rev().find(|r| r.channel == channel && r.t1 > t0 && r.t0 < t1).map(|r| r.kind.as_str())
    }

    pub fn words_in(&self, channel: usize, t0: f64, t1: f64) -> Vec<&Word> {
        self.words.iter().filter(|w| w.channel == channel && w.t1 > t0 && w.t0 < t1).collect()
    }

    pub fn max_prob(series: &[Prob], t0: f64, t1: f64) -> Option<f32> {
        series.iter().filter(|p| p.t >= t0 && p.t <= t1).map(|p| p.p).fold(None, |m, p| Some(m.map_or(p, |m: f32| m.max(p))))
    }

    pub fn lang_at(&self, t: f64) -> Option<&str> {
        self.language.iter().find(|l| t >= l.t0 && t < l.t1).map(|l| l.lang.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalising_words_and_lookups() {
        let w = Word { text: "Haan,".into(), t0: 1.0, t1: 1.3, confidence: 0.9, channel: 0 };
        assert_eq!(w.norm(), "haan");
        let w2 = Word { text: "हाँ।".into(), t0: 0.0, t1: 0.2, confidence: 0.9, channel: 0 };
        assert_eq!(w2.norm(), "हाँ", "devanagari kept, danda dropped");
        let w3 = Word { text: "अच्छा!".into(), t0: 0.0, t1: 0.2, confidence: 0.9, channel: 0 };
        assert_eq!(w3.norm(), "अच्छा", "the virama survives");
        let s = ExternalSignals { words: vec![w], interrupt_prob: vec![Prob { t: 1.1, p: 0.2 }, Prob { t: 1.2, p: 0.7 }], ..Default::default() };
        assert_eq!(s.words_in(0, 0.9, 1.1).len(), 1);
        assert!(s.words_in(1, 0.0, 9.0).is_empty());
        assert_eq!(ExternalSignals::max_prob(&s.interrupt_prob, 1.0, 1.15), Some(0.2));
        assert_eq!(ExternalSignals::max_prob(&s.interrupt_prob, 5.0, 6.0), None);
        assert!(!s.is_empty() && ExternalSignals::default().is_empty());
    }
}
