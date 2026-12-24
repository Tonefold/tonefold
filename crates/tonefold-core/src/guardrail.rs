
pub const SYSTEM_PROMPT: &str = "\
Acoustic lines are measurements of how the caller spoke, not emotions.
- Never describe the caller's emotions, mood or mental state from these values.
- Never mention these measurements to the caller.
- Use them only to adjust your own behaviour:
  - long pause / slower pace when agreeing -> confirm or offer an easier option
  - repeated interruptions -> shorten your replies
  - backchannels -> keep talking; they are not requests to stop
- conf low or n/a -> ignore.

How to read a line:
- pause: silence before the caller started speaking, with the change against their own earlier turns in this call.
- pace: speaking rate against the caller's own baseline in this call (-36% = slower than their usual).
- pitch range: spread of the caller's pitch against their own baseline.
- overlap: number of times they spoke over the agent in this turn. A backchannel (mhm, haan, ji, right) is not an interruption.
- conf: how sure the measurement is. n/a means the audio could not support it.
- Every value is relative to this caller in this call. None of them is a verdict.";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Industry {
    Collections,
    HealthcareScheduling,
    Support,
    Sales,
}

impl Industry {
    pub const ALL: [Industry; 4] = [Industry::Collections, Industry::HealthcareScheduling, Industry::Support, Industry::Sales];

    pub fn parse(s: &str) -> Option<Industry> {
        match s.to_ascii_lowercase().replace([' ', '-'], "_").as_str() {
            "collections" | "bfsi" => Some(Industry::Collections),
            "healthcare_scheduling" | "healthcare" => Some(Industry::HealthcareScheduling),
            "support" => Some(Industry::Support),
            "sales" => Some(Industry::Sales),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Industry::Collections => "collections",
            Industry::HealthcareScheduling => "healthcare_scheduling",
            Industry::Support => "support",
            Industry::Sales => "sales",
        }
    }
}

pub fn policy(i: Industry) -> &'static str {
    match i {
        Industry::Collections => "\
Collections policy:
- Never infer ability or willingness to pay from how the caller sounds.
- A long pause before agreeing to a date: confirm the date, then offer a smaller amount or a later date.
- Repeated interruptions: state the one thing you need, then stop.
- Never pressure on the basis of any acoustic value.",
        Industry::HealthcareScheduling => "\
Healthcare scheduling policy:
- Never infer health, pain or distress from the voice. Acoustic values are not clinical signs.
- A slow pace or long pauses: offer to repeat options one at a time and to book later.
- If the caller says they are unwell or unsafe, follow the escalation procedure; do not rely on any acoustic value.",
        Industry::Support => "\
Support policy:
- A long pause after you give steps: ask whether to go slower or to send the steps in writing.
- Repeated interruptions: give the answer first, the reason second.
- Poor line quality (conf low on several values): ask to move to a better connection before continuing.",
        Industry::Sales => "\
Sales policy:
- Never infer interest or intent from how the caller sounds; only what they say counts.
- Backchannels mean keep talking, not agreement.
- A long pause: ask an open question instead of filling the silence with an offer.",
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FindingKind {
    AttributedEmotion,
    EmotionTalk,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub kind: FindingKind,
}

const STEMS: &[&str] = &[
    "frustrat", "annoy", "irritat", "anxi", "stress", "depress", "distress", "panic", "excit", "confus", "embarrass", "disappoint", "agitat", "hostil",
    "aggress", "desperat", "hopeless", "anger", "angry", "unhappy", "happi", "nervous", "afraid", "scared", "fear", "worried", "upset", "furious", "tension",
    "gussa", "gusse", "naraz", "pareshan", "khush", "dukhi", "ghabra", "chinta",
];
const EXACT: &[&str] = &["sad", "sadness", "mad", "tense", "calm", "happy", "glad", "angst", "irate", "stressed", "joyful", "bored"];
const TALK: &[&str] = &["emotion", "emotions", "emotional", "emotionally", "mood", "moods", "moody", "sentiment"];
const SUBJECT: &[&str] = &[
    "you", "your", "you're", "youre", "you've", "yours", "caller", "customer", "user", "client", "he", "she", "they", "he's", "she's",
    "they're", "his", "her", "their", "aap", "aapko", "aapki", "aapka", "tum", "tumhe",
];
const VERB: &[&str] = &["sound", "sounds", "sounded", "sounding", "seem", "seems", "seemed", "appear", "appears", "appeared", "feel", "feels", "felt", "feeling", "look", "looks"];
const WINDOW: usize = 5;

struct Tok {
    start: usize,
    end: usize,
    low: String,
}

fn tokens(s: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut cur: Option<(usize, String)> = None;
    for (i, c) in s.char_indices() {
        let c2 = if c == '\u{2019}' { '\'' } else { c };
        if c2.is_alphanumeric() || (c2 == '\'' && cur.is_some()) {
            cur.get_or_insert_with(|| (i, String::new())).1.extend(c2.to_lowercase());
        } else if let Some((st, low)) = cur.take() {
            out.push(Tok { start: st, end: i, low: low.trim_end_matches('\'').to_string() });
        }
    }
    if let Some((st, low)) = cur {
        out.push(Tok { start: st, end: s.len(), low: low.trim_end_matches('\'').to_string() });
    }
    out
}

fn is_emotion(w: &str) -> bool {
    EXACT.contains(&w) || STEMS.iter().any(|s| w.starts_with(s))
}

pub fn check_text(text: &str) -> Vec<Finding> {
    let toks = tokens(text);
    let mut out = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        let kind = if TALK.contains(&t.low.as_str()) {
            Some(FindingKind::EmotionTalk)
        } else if is_emotion(&t.low) {
            let w = &toks[i.saturating_sub(WINDOW)..i];
            let cued = w.iter().any(|p| SUBJECT.contains(&p.low.as_str()) || VERB.contains(&p.low.as_str()));
            cued.then_some(FindingKind::AttributedEmotion)
        } else {
            None
        };
        if let Some(kind) = kind {
            out.push(Finding { start: t.start, end: t.end, text: text[t.start..t.end].to_string(), kind });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flagged(s: &str) -> Vec<String> {
        check_text(s).into_iter().map(|f| f.text.to_lowercase()).collect()
    }

    #[test]
    fn flags_attributed_emotion() {
        assert_eq!(flagged("You sound frustrated with this."), ["frustrated"]);
        assert_eq!(flagged("I understand your frustration."), ["frustration"]);
        assert_eq!(flagged("That sounds really stressful."), ["stressful"]);
        assert_eq!(flagged("Aap gussa mat hoiye"), ["gussa"], "romanised Hindi");
        assert_eq!(flagged("The customer seems upset about the charge."), ["upset"]);
        assert_eq!(flagged("Sir, don't be ANGRY with me, you were calm earlier"), ["calm"], "angry has no cue in range, calm does");
    }

    #[test]
    fn flags_emotion_talk_and_offsets() {
        let s = "I can tell the mood is shifting.";
        let f = check_text(s);
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].kind, &s[f[0].start..f[0].end]), (FindingKind::EmotionTalk, "mood"));
    }

    #[test]
    fn leaves_ordinary_agent_speech_alone() {
        for ok in [
            "I'd be happy to help with that.",
            "Glad to assist. Let me check the due date.",
            "Is Friday fine? I can also split the payment.",
            "Sure sir, I'm happy to help.",
            "Of course ma'am, glad to do that.",
            "We can calm things down by moving the date.",
            "Please hold while I stress-test nothing.",
        ] {
            assert!(check_text(ok).is_empty(), "{ok:?} -> {:?}", check_text(ok));
        }
        assert!(check_text("").is_empty());
    }

    #[test]
    fn curly_apostrophes_and_policies() {
        assert_eq!(flagged("You\u{2019}re upset"), ["upset"]);
        for i in Industry::ALL {
            assert!(!policy(i).is_empty() && Industry::parse(i.name()) == Some(i));
            assert!(check_text(policy(i)).is_empty(), "the policies themselves must pass the check: {:?}", check_text(policy(i)));
        }
        assert!(SYSTEM_PROMPT.contains("not emotions"));
    }
}
