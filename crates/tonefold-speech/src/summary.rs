
use crate::types::CallAnalysis;
use crate::convo::OverlapClass;
use tonefold_core::{compliance::Role, reading::Confidence};

const DEAD_AIR_S: f64 = 5.0;
const LATENCY_WATCH_S: f64 = 1.5;
const LATENCY_HIGH_S: f64 = 3.0;
const INTERRUPT_WATCH: usize = 2;
const INTERRUPT_HIGH: usize = 4;
const DISTRUST_SHARE: f64 = 0.5;
use crate::line::NARROWBAND_HZ;
const RECORDING_TURN_S: f64 = 20.0;
pub(crate) const GREETING_MACHINE_S: f64 = 2.4;
const HOLD_MUSIC_S: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Attention {
    None,
    Watch,
    High,
}
impl Attention {
    pub fn word(self) -> &'static str {
        match self {
            Attention::None => "none",
            Attention::Watch => "watch",
            Attention::High => "high",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Reach {
    pub kind: &'static str,
    pub first_human_s: Option<f64>,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct Trust {
    pub level: &'static str,
    pub narrowband: bool,
    pub low_trust_share: f64,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Reason {
    pub attention: Attention,
    pub id: &'static str,
    pub text: String,
    pub invisible_to_text: bool,
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub headline: String,
    pub attention: Attention,
    pub reasons: Vec<Reason>,
    pub trust: Trust,
    pub reach: Reach,
}

fn mmss(s: f64) -> String {
    let t = s.max(0.0).round() as u64;
    format!("{}:{:02}", t / 60, t % 60)
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v[v.len() / 2])
}

fn is_far(r: Role) -> bool {
    r == Role::Caller
}

pub fn trust(a: &CallAnalysis) -> Trust {
    let mut reasons = Vec::new();
    let narrowband = a.channels.iter().any(|c| c.line.bandwidth_hz.is_some_and(|b| b < NARROWBAND_HZ));
    reasons.extend(a.channels.iter().filter(|c| is_far(c.role)).flat_map(|c| c.line.reasons.iter().filter(|r| !r.starts_with("clipping")).cloned()));
    let (mut all, mut low) = (0.0, 0.0);
    for t in a.turns.iter().filter(|t| is_far(t.role)) {
        all += t.speech_s;
        if t.stt_trust == Confidence::Low {
            low += t.speech_s;
        }
    }
    let low_trust_share = if all > 0.0 { low / all } else { 0.0 };
    let far_poor = a.channels.iter().any(|c| is_far(c.role) && c.line.stt_verdict == crate::line::Verdict::Poor);
    let level = if low_trust_share >= DISTRUST_SHARE || far_poor {
        "distrust"
    } else if low_trust_share > 0.0 || narrowband || a.channels.iter().any(|c| is_far(c.role) && c.line.stt_verdict == crate::line::Verdict::Fair) {
        "caution"
    } else {
        "ok"
    };
    Trust { level, narrowband, low_trust_share, reasons }
}

pub fn reach(a: &CallAnalysis, hold_music_s: f64) -> Reach {
    let far: Vec<_> = a.turns.iter().filter(|t| is_far(t.role)).collect();
    let answered = far.iter().find(|t| t.after.is_some_and(|i| a.turns.get(i).is_some_and(|p| !is_far(p.role))));
    let far_ch = |e: &crate::answer::Evidence| a.channels.get(e.ch).is_some_and(|c| is_far(c.role));
    let beep = a.answer.iter().find(|e| e.kind == "beep" && far_ch(e));
    let agent_keys = a.answer.iter().any(|e| e.kind == "dtmf" && a.channels.get(e.ch).is_some_and(|c| !is_far(c.role)));

    if let Some(why) = a.unsupported {
        return Reach { kind: "unknown", first_human_s: None, detail: why.into() };
    }
    if a.reversed {
        return Reach { kind: "unknown", first_human_s: None, detail: "the channels look reversed".into() };
    }
    if a.answer.iter().any(|e| e.kind == "busy_like") {
        return Reach { kind: "busy", first_human_s: None, detail: "busy signal heard".into() };
    }
    if let Some(b) = beep {
        let before = far.iter().filter(|t| t.t0 < b.t0).count();
        if before <= 1 {
            return Reach { kind: "voicemail_likely", first_human_s: None, detail: format!("a beep at {} after {before} stretch(es) of speech from the far end", mmss(b.t0)) };
        }
    }
    if agent_keys {
        return Reach { kind: "ivr_likely", first_human_s: None, detail: "the agent pressed keys; the far end is a menu".into() };
    }
    if far.is_empty() {
        let kind = if hold_music_s >= HOLD_MUSIC_S { "hold_music" } else { "no_answer" };
        let detail = if kind == "hold_music" { format!("{hold_music_s:.0} s of music, no speech from the far end") } else { "nobody spoke on the far end".into() };
        return Reach { kind, first_human_s: None, detail };
    }
    if far.first().is_some_and(|t| t.after.is_none() && t.speech_s >= GREETING_MACHINE_S) {
        return Reach { kind: "recording_likely", first_human_s: None, detail: format!("the far end spoke for {:.1} s before the agent said anything: a greeting, not a hello", far[0].speech_s) };
    }
    if far.len() == 1 && far[0].speech_s >= RECORDING_TURN_S {
        return Reach { kind: "recording_likely", first_human_s: None, detail: "one long stretch from the far end and nothing else: a greeting or a prompt".into() };
    }
    if let Some(t) = answered {
        return Reach { kind: "human_likely", first_human_s: Some(t.t0), detail: format!("the far end answered the agent at {}", mmss(t.t0)) };
    }
    if hold_music_s >= HOLD_MUSIC_S {
        return Reach { kind: "hold_music", first_human_s: None, detail: format!("{hold_music_s:.0} s of music and no reply to the agent") };
    }
    Reach { kind: "no_answer", first_human_s: None, detail: "the far end never replied to the agent".into() }
}

pub fn summarize(a: &CallAnalysis, hold_music_s: f64) -> Summary {
    let trust = trust(a);
    let reach = reach(a, hold_music_s);
    let mut reasons: Vec<Reason> = Vec::new();
    let mut add = |attention, id, text: String, invisible_to_text| reasons.push(Reason { attention, id, text, invisible_to_text });

    match trust.level {
        "distrust" => add(Attention::High, "transcript_trust", format!("transcript unreliable: {:.0}% of caller speech is low-trust ({})", trust.low_trust_share * 100.0, trust.reasons.join(", ")), true),
        "caution" => add(Attention::Watch, "transcript_trust", format!("transcript may be unreliable ({})", trust.reasons.join(", ")), true),
        _ => {}
    }
    if !matches!(reach.kind, "human_likely" | "unknown") {
        add(Attention::High, "reachability", format!("no person reached: {} ({})", reach.kind.replace('_', " "), reach.detail), true);
    }
    for c in a.channels.iter().filter(|c| !is_far(c.role)) {
        let damage: Vec<&str> = c.line.reasons.iter().map(|r| r.as_str()).filter(|r| !r.contains("narrowband")).collect();
        let a_ = match c.line.verdict {
            _ if damage.is_empty() => continue,
            crate::line::Verdict::Poor => Attention::High,
            crate::line::Verdict::Fair => Attention::Watch,
            crate::line::Verdict::Good => continue,
        };
        add(a_, "agent_audio", format!("agent audio {}: {}", c.line.verdict.word(), damage.join(", ")), true);
    }
    if let Some(e) = a.couplings.iter().filter(|c| c.explained >= 0.3).max_by(|x, y| x.explained.total_cmp(&y.explained)) {
        add(Attention::Watch, "echo", format!("{} of a channel is a copy of another ({} ms {})", pct(e.explained), (e.delay_s * 1000.0).round(), if e.is_echo() { "echo" } else { "bleed" }), true);
    }
    let longest_dead = a.dead_air.iter().map(|d| d.t1 - d.t0).fold(0.0, f64::max);
    if longest_dead >= DEAD_AIR_S {
        add(Attention::Watch, "dead_air", format!("{} dead-air gap(s), longest {longest_dead:.1} s", a.dead_air.len()), false);
    }
    let interruptions = a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption && is_far(o.overlapper_role)).count();
    if interruptions >= INTERRUPT_WATCH {
        add(if interruptions >= INTERRUPT_HIGH { Attention::High } else { Attention::Watch }, "interruptions", format!("{interruptions} overlap episodes where the caller started over the agent (recall about 68% on phone audio, so a floor, not an exact count)"), false);
    }
    let lat = median(a.turns.iter().filter(|t| !is_far(t.role)).filter_map(|t| t.latency.as_ref().map(|l| l.gap_s).or(t.gap_s)).filter(|g| *g > 0.0).collect());
    if let Some(l) = lat.filter(|l| *l >= LATENCY_WATCH_S) {
        add(if l >= LATENCY_HIGH_S { Attention::High } else { Attention::Watch }, "agent_latency", format!("agent takes a median {l:.1} s to answer"), false);
    }
    reasons.sort_by(|x, y| y.attention.cmp(&x.attention).then(y.invisible_to_text.cmp(&x.invisible_to_text)));
    let attention = reasons.first().map_or(Attention::None, |r| r.attention);

    let mut parts = vec![format!("call {}", mmss(a.duration_s)), format!("reached: {}", reach.kind.replace('_', " "))];
    parts.push(format!("transcript: {}", match trust.level { "ok" => "trustworthy".to_string(), "caution" => "use with care".to_string(), _ => "distrust".to_string() }));
    if interruptions > 0 {
        parts.push(format!("{interruptions} overlap episode(s) by the caller"));
    }
    if longest_dead > 0.0 {
        parts.push(format!("longest dead air {longest_dead:.1} s"));
    }
    if let Some(l) = lat {
        parts.push(format!("agent latency median {l:.1} s"));
    }
    let headline = parts.join(" | ");
    Summary { headline, attention, reasons, trust, reach }
}

fn pct(x: f64) -> String {
    format!("{:.0}%", x * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analyze_planes, synth::*, Config};

    fn call(says: &[Say], secs: f32) -> CallAnalysis {
        analyze_planes(&build_call(16000, secs, 2, says, Some(-62.0), 33).planes, Config::call(16000))
    }
    fn say(ch: usize, t0: f32, dur: f32) -> Say {
        Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) }
    }

    #[test]
    fn a_conversation_is_reached_and_a_silent_line_is_not() {
        let a = call(&[say(1, 1.0, 2.5), say(0, 4.2, 2.0), say(1, 7.0, 3.0), say(0, 11.0, 2.0)], 15.0);
        let s = summarize(&a, 0.0);
        assert_eq!(s.reach.kind, "human_likely", "{}", s.headline);
        assert!(s.reach.first_human_s.is_some());
        assert!(s.headline.contains("reached: human likely"), "{}", s.headline);

        let a = call(&[say(1, 1.0, 2.5)], 8.0);
        let s = summarize(&a, 0.0);
        assert_eq!(s.reach.kind, "no_answer");
        assert_eq!(s.attention, Attention::High);
        assert!(s.reasons.iter().any(|r| r.id == "reachability" && r.invisible_to_text));
        assert_eq!(summarize(&a, 12.0).reach.kind, "hold_music");
    }

    #[test]
    fn one_long_stretch_nobody_answers_reads_as_a_recording() {
        let a = call(&[say(1, 1.0, 2.0), say(0, 4.0, 22.0)], 28.0);
        assert_eq!(summarize(&a, 0.0).reach.kind, "recording_likely");
    }

    #[test]
    fn a_narrow_noisy_line_makes_the_transcript_suspect() {
        let c = build_call(16000, 15.0, 2, &[say(1, 1.0, 2.5), say(0, 4.2, 2.0), say(1, 7.0, 3.0), say(0, 11.0, 2.0)], Some(-40.0), 33);
        let planes: Vec<Vec<f32>> = c.planes.iter().map(|p| telephony(p, 16000)).collect();
        let a = analyze_planes(&planes, Config::call(8000));
        let t = trust(&a);
        assert!(t.narrowband && t.level != "ok", "{t:?}");
    }
}
