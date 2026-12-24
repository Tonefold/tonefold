
use crate::{
    convo::OverlapClass,
    types::{CallAnalysis, Event, Metric, OverlapOut, TurnOut},
};
use tonefold_core::{
    compliance::Role,
    guardrail::SYSTEM_PROMPT,
    reading::{fmt_delta_secs, fmt_pct, fmt_secs},
    signals::Stage,
    words::mmss,
};

pub const SLOW_AGENT_S: f64 = 1.2;
pub const NOTABLE_LEVEL_DB: f64 = 6.0;
pub const NOTABLE_SLOPE: f64 = 4.0;

fn role_word(r: Role) -> &'static str {
    r.name()
}

fn metric_na(m: Option<&Metric>) -> Option<&str> {
    m.filter(|m| m.reading.is_na()).map(|m| m.reading.note.as_str())
}

pub fn turn_line(t: &TurnOut) -> String {
    let mut parts: Vec<String> = Vec::new();
    let n = t.index + 1;
    let head = format!("[acoustic t{n} {}]", role_word(t.role));
    if let Some(p) = t.metric("pause") {
        let v = p.reading.value.unwrap_or(0.0);
        let label = if t.role == Role::Caller { "pause" } else { "latency" };
        if t.gap_s.is_some_and(|g| g < 0.0) {
            let over = if t.role == Role::Caller { "agent" } else { "caller" };
            parts.push(format!("{label} 0s (started over the {over})"));
        } else {
            let mut s = format!("{label} {}", fmt_secs(v));
            if let Some(d) = p.vs_base {
                s += &format!(" ({} vs base)", fmt_delta_secs(d));
            }
            parts.push(s);
        }
    }
    if t.role == Role::Caller {
        let (pace, range) = (t.metric("pace"), t.metric("pitch_range"));
        if let (Some(why), Some(_)) = (metric_na(pace), metric_na(range)) {
            parts.push(format!("prosody n/a ({why})"));
        } else {
            for (label, m) in [("pace", pace), ("pitch range", range)] {
                let Some(m) = m else { continue };
                parts.push(match (m.reading.value, m.vs_base) {
                    (Some(_), Some(d)) => format!("{label} {}", fmt_pct(d)),
                    (Some(v), None) => format!("{label} {v:.1}{}", if m.reading.id == "pace" { "/s" } else { " st" }),
                    (None, _) => format!("{label} n/a"),
                });
            }
            if let Some(d) = t.metric("level").and_then(|m| m.vs_base).filter(|d| d.abs() >= NOTABLE_LEVEL_DB) {
                parts.push(format!("level {}{:.0} dB", if d < 0.0 { "-" } else { "+" }, d.abs()));
            }
            if let Some(s) = t.metric("end_slope").and_then(|m| m.reading.value).filter(|s| s.abs() >= NOTABLE_SLOPE) {
                parts.push(format!("end {}", if s > 0.0 { "rising" } else { "falling" }));
            }
        }
    }
    parts.push(if t.backchannels > 0 { format!("overlap {} ({} backchannel)", t.overlaps, t.backchannels) } else { format!("overlap {}", t.overlaps) });
    if t.role == Role::Caller {
        parts.push(format!("conf {}", t.confidence.word()));
        if let Some(l) = &t.lang {
            parts.push(format!("lang {l}{}", if t.code_switch { " (mixed)" } else { "" }));
        }
        if t.stt_trust != tonefold_core::reading::Confidence::High {
            parts.push(format!("stt trust {}", t.stt_trust.word()));
        }
        if !t.baseline_ready && t.confidence != tonefold_core::reading::Confidence::NotAvailable {
            parts.push("baseline warming".to_string());
        }
    }
    format!("{head} {}", parts.join(" | "))
}

pub fn overlap_line(o: &OverlapOut) -> String {
    let n = o.turn + 1;
    let said = if o.words.is_empty() { String::new() } else { format!(" \"{}\"", o.words.join(" ")) };
    let low = if o.confidence == tonefold_core::reading::Confidence::Low { " | conf low" } else { "" };
    match o.class {
        OverlapClass::Backchannel => {
            let what = if said.is_empty() { format!(" ({:.1}s)", o.spurt_s) } else { said };
            format!("[event t{n}] backchannel{what} during {} turn (not an interruption){low}", role_word(o.holder_role))
        }
        OverlapClass::Interruption => {
            let what = if said.is_empty() { format!(" ({:.1}s)", o.spurt_s) } else { format!(" ({:.1}s,{said})", o.spurt_s) };
            let rate = o.recent.map_or(String::new(), |(k, w)| format!(" | {k} in {w:.0}s"));
            format!("[event t{n}] interruption by {}{what}{rate}{low}", role_word(o.overlapper_role))
        }
        OverlapClass::SimultaneousStart => format!("[event t{n}] both started speaking together{low}"),
    }
}

pub fn situation_lines(t: &TurnOut, pack: &tonefold_pack::Pack) -> Vec<String> {
    t.surprise.as_ref().map(|s| crate::interpret::situations(s, pack).into_iter().map(|sit| format!("[situation t{} caller] {} (conf {})", t.index + 1, sit.name, sit.confidence.word())).collect()).unwrap_or_default()
}

pub fn repeat_line(t: &TurnOut) -> Option<String> {
    t.repeat_of.as_ref().map(|r| format!("[repeat t{} caller] resembles t{} (similarity {:.2}, {})", t.index + 1, r.turn + 1, r.similarity, r.method))
}

pub fn turn_events(t: &TurnOut) -> Vec<String> {
    let Some(l) = t.latency.as_ref().filter(|l| l.gap_s >= SLOW_AGENT_S) else { return vec![] };
    let prev = t.after.map_or(String::new(), |a| format!(" on t{}", a + 1));
    let mut s = format!("[event t{}] {} latency {}{prev}", t.index + 1, role_word(t.role), fmt_secs(l.gap_s));
    if !l.parts.is_empty() {
        let parts: Vec<String> = l.parts.iter().map(|(st, d)| format!("{} {}", st.name(), fmt_secs(*d))).collect();
        s += &format!(" ({}{})", parts.join(", "), if l.unexplained_s >= 0.05 { format!(", unexplained {}", fmt_secs(l.unexplained_s)) } else { String::new() });
    }
    vec![s]
}

pub fn event_lines(e: &Event, pack: &tonefold_pack::Pack) -> Vec<String> {
    match e {
        Event::Turn(t) => {
            let mut v = vec![turn_line(t)];
            v.extend(situation_lines(t, pack));
            v.extend(repeat_line(t));
            v.extend(turn_events(t));
            v
        }
        Event::Overlap(o) => vec![overlap_line(o)],
        Event::DeadAir(d) => vec![format!("[event] dead air {} at {}", fmt_secs(d.t1 - d.t0), mmss(d.t0))],
        Event::Tone(_) => vec![],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lines {
    CallerOnly,
    All,
}

pub fn transcript(a: &CallAnalysis, which: Lines, pack: &tonefold_pack::Pack) -> String {
    let mut rows: Vec<(f64, u8, String)> = Vec::new();
    for t in &a.turns {
        if which == Lines::All || t.role == Role::Caller {
            rows.push((t.t0, 0, turn_line(t)));
        }
        rows.extend(situation_lines(t, pack).into_iter().map(|l| (t.t0, 1, l)));
        rows.extend(repeat_line(t).map(|l| (t.t0, 1, l)));
        for l in turn_events(t) {
            rows.push((t.t0, 1, l));
        }
    }
    for o in &a.overlaps {
        rows.push((o.t0, 1, overlap_line(o)));
    }
    for d in &a.dead_air {
        rows.push((d.t0, 1, format!("[event] dead air {} at {}", fmt_secs(d.t1 - d.t0), mmss(d.t0))));
    }
    for e in &a.answer {
        rows.push((e.t0, 1, format!("[event] {} {} at {} ({} channel)", e.kind.replace('_', " "), e.detail, mmss(e.t0), a.channels.get(e.ch).map_or("?", |c| role_word(c.role)))));
    }
    rows.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    for o in &a.outcomes {
        rows.push((o.t, 2, format!("[outcome] {}: {}", o.kind, o.detail)));
    }
    let talk: Vec<String> = a.channels.iter().map(|c| format!("{} {:.0}%", role_word(c.role), c.talk_share * 100.0)).collect();
    let mut out = String::new();
    for w in &a.warnings {
        out += &format!("warning: {w}\n");
    }
    out += &format!("call {} | talk {} | {} turns\n", mmss(a.duration_s), talk.join(" / "), a.turns.len());
    for (_, _, l) in rows {
        out += &l;
        out.push('\n');
    }
    let lines: Vec<String> = a
        .channels
        .iter()
        .map(|c| {
            let why = if c.line.reasons.is_empty() { String::new() } else { format!(" ({})", c.line.reasons.join(", ")) };
            format!("{} {}{why}", role_word(c.role), c.line.verdict.word())
        })
        .collect();
    out += &format!("line: {}\n", lines.join("; "));
    out
}

pub fn glossary() -> String {
    format!(
        "tonefold speech glossary v1\n\n{SYSTEM_PROMPT}\n\n\
fields:\n\
- t<N>: turn number, counted from 1 over the whole call. A turn is one party holding the floor; a backchannel does not start one.\n\
- pause (caller) / latency (agent): silence between the end of the other party's turn and the start of this one. Exact, from voice activity at 10 ms resolution. '(+1.2s vs base)' is the change from this speaker's median in earlier turns of this call.\n\
- pace: syllable rate relative to this speaker's earlier turns (a proxy for speech rate; it is not words per minute). Needs at least 0.5 s of speech.\n\
- pitch range: spread (p90 - p10, semitones) of the voiced pitch, relative to this speaker's earlier turns. Needs 0.25 s of voiced speech.\n\
- level: printed only when at least {NOTABLE_LEVEL_DB:.0} dB from this speaker's usual. end rising / falling: pitch slope over the last 0.5 s, printed only beyond {NOTABLE_SLOPE:.0} semitones/s.\n\
- overlap N: non-backchannel overlaps that began during this turn. '(M backchannel)': short acknowledgements from the other party that did not take the floor.\n\
- baseline warming: fewer than 3 earlier turns from this speaker, so no 'vs base' yet and confidence is capped at medium.\n\
- conf: high / medium / low from the line and the amount of speech; n/a when the audio cannot support the value.\n\
- lang: the language tag the host supplied for the turn, '(mixed)' when it tagged more than one inside it. stt trust: printed only when not high; how far a transcript of this turn can be trusted given the line, the turn's own noise, and code-switching. A hint, not a gate.\n\
- [event] backchannel / interruption: classified from duration, position, level, and, when the host supplies them, words and vendor probabilities. Hand-set rules; the confidence shown is the margin of the vote. 'conf low' marks a close call.\n\
- [event] agent latency: the agent took at least {SLOW_AGENT_S:.1} s to start; with a host trace it is split into stages.\n\
- [event] dead air: nobody spoke for 2 s or more.\n\
- line: bandwidth, noise, clipping and dropouts per channel. 'narrowband' is a phone line (about 3.4 kHz).\n\
- [situation tN caller] name (conf word): a named situation the active pack's thresholds matched against this turn's delivery vs its own words and vs this speaker's history — never against population norms. Most turns have none. The pack decides the names and thresholds, not this engine; ask for the active pack's version to see what it means by each name. A situation is evidence about delivery, not about what the person feels.\n\
exact: pause, latency, level, dead air, line measurements. estimates: pace, pitch range, end slope, voice quality, backchannel/interruption.\n"
    )
}

pub fn stage_name(s: Stage) -> &'static str {
    s.name()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{stream::analyze_planes, synth::*, types::Config};

    #[test]
    fn lines_match_the_documented_shape() {
        let says = [
            Say { ch: 1, t0: 1.0, voice: Voice::high(), utt: Utt::speech(2.5) },
            Say { ch: 0, t0: 4.2, voice: Voice::low(), utt: Utt::speech(2.0) },
            Say { ch: 1, t0: 7.0, voice: Voice::high(), utt: Utt::speech(6.0) },
            Say { ch: 0, t0: 9.0, voice: Voice::low(), utt: Utt::backchannel(0.4) },
            Say { ch: 0, t0: 11.5, voice: Voice::low(), utt: Utt::speech(3.0) },
        ];
        let c = build_call(16000, 16.0, 2, &says, Some(-62.0), 33);
        let a = analyze_planes(&c.planes, Config::call(16000));
        let pack = crate::default_pack::load();
        let text = transcript(&a, Lines::CallerOnly, &pack);
        let first = text.lines().nth(1).unwrap();
        assert!(first.starts_with("[acoustic t2 caller] pause 0.7"), "{text}");
        assert!(turn_line_for_test().contains("started over the agent"));
        assert!(first.contains("| overlap 0") && first.contains("| conf ") && first.contains("baseline warming"), "{first}");
        assert!(text.contains("backchannel (0.4s) during agent turn (not an interruption)"), "{text}");
        assert!(text.contains("interruption by caller"), "{text}");
        assert!(text.contains("line: caller good; agent good"), "{text}");
        assert!(!text.contains("[acoustic t1 agent]"), "caller-only hides agent lines");
        assert!(transcript(&a, Lines::All, &pack).contains("[acoustic t1 agent]"));
        for l in text.lines().filter(|l| l.starts_with("[acoustic")) {
            assert!(l.len() < 170, "{l}");
        }
    }

    fn turn_line_for_test() -> String {
        use tonefold_core::reading::{Confidence, Reading};
        let m = |id, v: f64| crate::types::Metric { reading: Reading::exact(id, v, "s"), vs_base: None };
        let t = TurnOut {
            index: 1,
            ch: 0,
            role: Role::Caller,
            t0: 3.0,
            t1: 4.0,
            speech_s: 1.0,
            gap_s: Some(-0.4),
            after: Some(0),
            metrics: vec![m("pause", 0.0)],
            overlaps: 1,
            overlapped: 0,
            backchannels: 0,
            confidence: Confidence::NotAvailable,
            lang: None,
            code_switch: false,
            stt_trust: Confidence::High,
            baseline_ready: false,
            latency: None,
            surprise: None,
            repeat_of: None,
        };
        turn_line(&t)
    }

    #[test]
    fn a_repeated_caller_line_gets_its_own_text_line() {
        let says = [
            Say { ch: 1, t0: 0.5, voice: Voice::high(), utt: Utt::speech(1.5) },
            Say { ch: 0, t0: 3.0, voice: Voice::low(), utt: Utt::speech(2.5) },
            Say { ch: 1, t0: 6.5, voice: Voice::high(), utt: Utt::speech(1.5) },
            Say { ch: 0, t0: 9.0, voice: Voice::low(), utt: Utt::speech(2.5) },
        ];
        let c = build_call(16000, 12.0, 2, &says, Some(-62.0), 11);
        let a = analyze_planes(&c.planes, Config::call(16000));
        let pack = crate::default_pack::load();
        let text = transcript(&a, Lines::CallerOnly, &pack);
        assert!(text.contains("[repeat t4 caller]"), "{text}");
        assert!(text.contains("resembles t2"), "{text}");
    }

    #[test]
    fn glossary_carries_the_guardrail() {
        let g = glossary();
        assert!(g.contains("not emotions") && g.contains("baseline warming") && g.contains("backchannels -> keep talking"));
        assert!(tonefold_core::guardrail::check_text(&g).iter().all(|f| f.kind == tonefold_core::guardrail::FindingKind::EmotionTalk), "the glossary may talk about emotions only to forbid them");
    }
}
