
use crate::{
    convo::OverlapClass,
    stream::{analyze_planes, Stream},
    summary::Summary,
    types::{CallAnalysis, Config},
};
use tonefold_core::{compliance::Role, json::Json, reading::round, signals::ExternalSignals};
use tonefold_pack::model::{DelayedReply, Expectations};

pub const SCHEMA: &str = "tonefold.moment/1";
const STEP_S: f64 = 0.1;

#[derive(Clone, Copy, Debug)]
pub struct Turn {
    pub ch: usize,
    pub role: Role,
    pub t0: f64,
    pub t1: f64,
    pub gap_s: Option<f64>,
    pub after: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Fail,
    NotJudged,
    Pass,
}

impl Verdict {
    pub fn word(self) -> &'static str {
        match self {
            Verdict::Fail => "fail",
            Verdict::NotJudged => "not_judged",
            Verdict::Pass => "pass",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Moment {
    pub id: String,
    pub kind: &'static str,
    pub start: f64,
    pub end: f64,
    pub speaker: &'static str,
    pub evidence: Json,
    pub confidence: &'static str,
    pub known_at: f64,
    pub expectation: &'static str,
    pub verdict: Verdict,
    pub reason: String,
    pub severity: &'static str,
}

impl Moment {
    pub fn to_json(&self) -> Json {
        Json::obj([
            ("schema", Json::str(SCHEMA)),
            ("id", Json::str(&self.id)),
            ("type", Json::str(self.kind)),
            ("start", num(self.start)),
            ("end", num(self.end)),
            ("speaker", Json::str(self.speaker)),
            ("evidence", self.evidence.clone()),
            ("confidence", Json::str(self.confidence)),
            ("known_at", num(self.known_at)),
            ("expectation", Json::str(self.expectation)),
            ("verdict", Json::str(self.verdict.word())),
            ("reason", Json::str(&self.reason)),
            ("severity", Json::str(self.severity)),
        ])
    }
}

fn num(v: f64) -> Json {
    Json::Num(round(v, 2))
}

pub fn reply_gap(turns: &[Turn], i: usize) -> Option<f64> {
    let t = &turns[i];
    let prev = turns.get(t.after?)?;
    (t.role == Role::Caller && prev.role != Role::Caller).then_some(t.gap_s?).filter(|g| *g >= 0.0)
}

fn usual_gap(turns: &[Turn], i: usize, c: &DelayedReply) -> (f64, bool) {
    let mut v: Vec<f64> = (0..i).filter_map(|k| reply_gap(turns, k)).collect();
    if v.len() < c.usual_min_turns.max(1) {
        return (c.default_usual_s, true);
    }
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], false)
}

fn late_replies(turns: &[Turn], c: &DelayedReply) -> Vec<(usize, f64, f64, bool)> {
    (0..turns.len())
        .filter_map(|i| {
            let g = reply_gap(turns, i)?;
            let (usual, default) = usual_gap(turns, i, c);
            (g >= c.min_gap_s && g >= usual + c.above_usual_s).then_some((i, g, usual, default))
        })
        .collect()
}

pub fn said(sig: &ExternalSignals, ch: usize, t0: f64, t1: f64) -> Option<String> {
    let w: Vec<&str> = sig.words_in(ch, t0, t1).iter().map(|w| w.text.as_str()).collect();
    (!w.is_empty()).then(|| w.join(" "))
}

pub fn next_agent(turns: &[Turn], i: usize) -> Option<&Turn> {
    turns[i + 1..].iter().find(|t| t.role != Role::Caller)
}

pub fn judge_reply(c: &DelayedReply, agent_next: Option<&str>) -> (Verdict, String) {
    if c.agent_reply_contains.is_empty() {
        return (Verdict::NotJudged, "whether the agent confirmed needs your judgement; set agent_reply_contains to check it".into());
    }
    let Some(text) = agent_next else { return (Verdict::NotJudged, "no transcript of an agent turn after the reply".into()) };
    let low = text.to_lowercase();
    match c.agent_reply_contains.iter().find(|p| low.contains(&p.to_lowercase())) {
        Some(p) => (Verdict::Pass, format!("the agent's next turn contains \"{p}\"")),
        None => (Verdict::Fail, format!("the agent's next turn contains none of {:?}", c.agent_reply_contains)),
    }
}

/// A measured number against its limit.
pub fn judge_limit(what: &str, value: f64, limit: f64) -> (Verdict, String) {
    if value > limit {
        (Verdict::Fail, format!("{what} {value:.1}s; the limit is {limit:.1}s"))
    } else {
        (Verdict::Pass, format!("{what} {value:.1}s, within {limit:.1}s"))
    }
}

/// How long the agent took to answer the caller, when turn `i` is such an answer.
pub fn agent_gap(a: &CallAnalysis, i: usize) -> Option<f64> {
    let t = a.turns.get(i)?;
    let asked = a.turns.get(t.after?)?;
    (t.role != Role::Caller && asked.role == Role::Caller).then_some(t.latency.as_ref()?.gap_s)
}

/// How long nobody spoke after turn `k`.
pub fn silence_after(a: &CallAnalysis, k: usize) -> Option<f64> {
    let end = a.turns.get(k)?.t1;
    let next = a.turns.iter().map(|t| t.t0).filter(|t0| *t0 >= end).fold(a.duration_s, f64::min);
    Some((next - end).max(0.0))
}

/// How long turn `i` spoke at the same time as the turn it started over; 0 when it did not.
pub fn overlap_of(a: &CallAnalysis, i: usize) -> f64 {
    a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption && o.by_turn == Some(i)).map(|o| o.t1 - o.t0).fold(0.0, f64::max)
}

fn measured(kind: &'static str, start: f64, end: f64, speaker: &'static str, verdict: (Verdict, String), severity: &'static str, confidence: &'static str, expectation: &'static str, evidence: Vec<(&'static str, Json)>) -> Moment {
    Moment {
        id: format!("{kind}-{}", (start * 10.0).round() as i64),
        kind,
        start,
        end,
        speaker,
        evidence: Json::Obj(evidence.into_iter().map(|(k, v)| (k.to_string(), v)).collect()),
        confidence,
        known_at: end,
        expectation,
        verdict: verdict.0,
        reason: verdict.1,
        severity,
    }
}

fn slow_agent_replies<'a>(a: &'a CallAnalysis, max: f64) -> impl Iterator<Item = Moment> + 'a {
    (0..a.turns.len()).filter_map(move |i| {
        let gap = agent_gap(a, i).filter(|g| *g > max)?;
        let t = &a.turns[i];
        let severity = if gap >= 2.0 * max { "high" } else { "medium" };
        let ev = vec![("gap_s", num(gap)), ("max_gap_s", num(max))];
        Some(measured("slow_agent_reply", t.t0 - gap, t.t0, t.role.name(), judge_limit("the agent took", gap, max), severity, "high", "the agent answers within max_gap_s", ev))
    })
}

/// Silences nobody took up: the same side went on, or the call ended. A silence the other side ended is a reply.
fn dead_airs<'a>(a: &'a CallAnalysis, max: f64) -> impl Iterator<Item = Moment> + 'a {
    a.dead_air.iter().filter_map(move |d| {
        let len = d.t1 - d.t0;
        let before = a.turns.iter().filter(|t| t.t1 <= d.t0 + 0.3).max_by(|x, y| x.t1.total_cmp(&y.t1));
        let after = a.turns.iter().find(|t| (t.t0 - d.t1).abs() < 0.3);
        let taken = before.zip(after).is_some_and(|(b, n)| b.ch != n.ch);
        if taken || len < max {
            return None;
        }
        let severity = if len >= 2.0 * max { "high" } else { "medium" };
        let ev = vec![("silence_s", num(len)), ("max_s", num(max))];
        let verdict = (Verdict::Fail, format!("nobody spoke for {len:.1}s; the limit is {max:.1}s"));
        Some(measured("dead_air", d.t0, d.t1, "nobody", verdict, severity, "high", "no silence reaches max_s", ev))
    })
}

fn talk_overs<'a>(a: &'a CallAnalysis, max: f64) -> impl Iterator<Item = Moment> + 'a {
    a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption).map(move |o| {
        let len = o.t1 - o.t0;
        let over = if o.overlapper_role == Role::Caller { o.holder_role } else { Role::Caller };
        let ev = vec![("overlap_s", num(len)), ("max_overlap_s", num(max)), ("over", Json::str(over.name())), ("experimental", Json::Bool(true))];
        measured("talk_over", o.t0, o.t1, o.overlapper_role.name(), judge_limit("both spoke for", len, max), "low", o.confidence.word(), "one side stops within max_overlap_s", ev)
    })
}

/// Fail, then not judged, then pass; within each, the more severe first.
fn order(m: &Moment) -> (u8, u8, i64) {
    let verdict = match m.verdict {
        Verdict::Fail => 0,
        Verdict::NotJudged => 1,
        Verdict::Pass => 2,
    };
    let severity = match m.severity {
        "high" => 0,
        "medium" => 1,
        _ => 2,
    };
    (verdict, severity, (m.start * 100.0) as i64)
}

fn clock(s: f64) -> String {
    let t = s.max(0.0) as u64;
    format!("{}:{:02}", t / 60, t % 60)
}

/// The default output: one summary line, then the moments to check. "nothing to check" only when there is no open
/// moment and the call summary (what `batch` sorts by) has no reason to look either.
pub fn render(a: &CallAnalysis, moments: &[Moment], summary: &Summary) -> String {
    let open: Vec<&Moment> = moments.iter().filter(|m| m.verdict != Verdict::Pass).collect();
    let mut head = vec![format!("call {}", clock(a.duration_s))];
    if let Some(why) = a.unsupported {
        head.push(format!("turn-taking not supported: {why}"));
    }
    if a.reversed {
        head.push("channels look reversed (if channel 0 is the agent, use --roles agent,caller)".into());
    }
    match open.len() {
        0 if a.unsupported.is_some() => {}
        0 if summary.reasons.is_empty() => head.push("nothing to check".into()),
        0 => head.push("no moments, but the call is worth a look".into()),
        1 => head.push("1 moment to check".into()),
        n => head.push(format!("{n} moments to check")),
    }
    let mut s = head.join(" | ");
    if open.is_empty() {
        for r in &summary.reasons {
            s += &format!("\nwhy: {}", r.text);
        }
    }
    for m in open {
        let n = |k: &str| m.evidence.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let mut name = m.kind.to_string();
        let (what, check) = match m.kind {
            "slow_agent_reply" => (format!("agent took {:.1}s to answer", n("gap_s")), "what made the agent slow here?"),
            "dead_air" => (format!("nobody spoke for {:.1}s", n("silence_s")), "who should have spoken?"),
            "talk_over" => {
                name += " (experimental)";
                let over = m.evidence.get("over").and_then(Json::as_str).unwrap_or("other side");
                (format!("{} started over the {over}, both spoke for {:.1}s", m.speaker, n("overlap_s")), "did one side stop, and was what was said over them answered?")
            }
            _ => (format!("caller took {:.1}s to answer", n("gap_s")), "if they agreed, did the agent confirm before going on?"),
        };
        let verdict = m.verdict.word().replace('_', " ").to_uppercase();
        s += &format!("\n{}  {name}  {what}   {verdict}", clock(m.start));
        if m.verdict == Verdict::Fail {
            s += &format!("\n      why: {}", m.reason);
        }
        s += &format!("\n      check: {check}");
        s += &format!("\n      confidence: {}", m.confidence);
        if m.kind == "delayed_reply" {
            let usual = if m.evidence.get("baseline").and_then(Json::as_str) == Some("default") { "not known yet".into() } else { format!("{:.1}s", n("usual_gap_s")) };
            s += &format!(" | caller's usual gap: {usual}");
        }
    }
    s
}

pub fn turns_of(a: &CallAnalysis) -> Vec<Turn> {
    a.turns.iter().map(|t| Turn { ch: t.ch, role: t.role, t0: t.t0, t1: t.t1, gap_s: t.gap_s, after: t.after }).collect()
}

pub fn analyze(planes: &[Vec<f32>], cfg: Config, exp: &Expectations) -> (CallAnalysis, Vec<Moment>) {
    let a = analyze_planes(planes, cfg.clone());
    let m = find(&a, planes, cfg, exp);
    (a, m)
}

pub fn find(a: &CallAnalysis, planes: &[Vec<f32>], cfg: Config, exp: &Expectations) -> Vec<Moment> {
    if a.unsupported.is_some() {
        return vec![];
    }
    let c = &exp.delayed_reply;
    let turns = turns_of(a);
    let sig = &cfg.signals;
    let mut out: Vec<Moment> = late_replies(&turns, c)
        .into_iter()
        .map(|(i, gap, usual, default)| {
            let t = turns[i];
            let start = t.t0 - gap;
            let span = |t: &Turn| {
                let mut o = vec![("start".to_string(), num(t.t0)), ("end".to_string(), num(t.t1))];
                o.extend(said(sig, t.ch, t.t0, t.t1).map(|s| ("text".to_string(), Json::str(s))));
                Json::Obj(o)
            };
            let next = next_agent(&turns, i);
            let next_text = next.and_then(|n| said(sig, n.ch, n.t0, n.t1));
            let (verdict, reason) = judge_reply(c, next_text.as_deref());
            let mut ev = vec![
                ("gap_s".to_string(), num(gap)),
                ("usual_gap_s".to_string(), num(usual)),
                ("baseline".to_string(), Json::str(if default { "default" } else { "call" })),
                ("min_gap_s".to_string(), num(c.min_gap_s)),
                ("above_usual_s".to_string(), num(c.above_usual_s)),
                ("reply".to_string(), span(&t)),
            ];
            ev.extend(next.map(|n| ("agent_next".to_string(), span(n))));
            Moment {
                id: format!("delayed_reply-{}", (start * 10.0).round() as i64),
                kind: "delayed_reply",
                start,
                end: t.t0,
                speaker: "caller",
                evidence: Json::Obj(ev),
                confidence: if default { "medium" } else { "high" },
                known_at: a.duration_s,
                expectation: "if the reply was agreement, the agent confirms before going on",
                verdict,
                reason,
                severity: match verdict {
                    Verdict::Fail => "high",
                    _ if gap >= 2.0 * (usual + c.above_usual_s) => "medium",
                    _ => "low",
                },
            }
        })
        .collect();
    if !out.is_empty() {
        known_at(&mut out, planes, cfg, c);
    }
    out.extend(slow_agent_replies(a, exp.slow_agent_reply.max_gap_s));
    out.extend(dead_airs(a, exp.dead_air.max_s));
    out.extend(talk_overs(a, exp.talk_over.max_overlap_s));
    out.sort_by_key(order);
    out
}

fn known_at(moments: &mut [Moment], planes: &[Vec<f32>], cfg: Config, c: &DelayedReply) {
    let rates: Vec<u32> = cfg.channels.iter().map(|c| c.rate).collect();
    let mut st = Stream::new(cfg);
    let mut since: Vec<Option<f64>> = vec![None; moments.len()];
    let longest = planes.iter().zip(&rates).map(|(p, &r)| p.len() as f64 / r as f64).fold(0.0, f64::max);
    for step in 1..=(longest / STEP_S).ceil() as usize {
        let now = step as f64 * STEP_S;
        for (ch, p) in planes.iter().enumerate() {
            let at = |s: f64| ((s * rates[ch] as f64).round() as usize).min(p.len());
            st.push(ch, &p[at(now - STEP_S)..at(now)]);
        }
        let turns = st.live_turns();
        let seen = late_replies(&turns, c);
        for (m, s) in moments.iter().zip(since.iter_mut()) {
            if seen.iter().any(|&(i, ..)| (turns[i].t0 - m.end).abs() < 0.3) {
                s.get_or_insert(now);
            } else {
                *s = None;
            }
        }
    }
    for (m, s) in moments.iter_mut().zip(since) {
        m.known_at = s.unwrap_or(m.known_at).min(longest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::*;

    fn say(ch: usize, t0: f32, dur: f32) -> Say {
        Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) }
    }
    fn late() -> Vec<Vec<f32>> {
        build_call(16000, 17.0, 2, &[say(1, 0.5, 2.0), say(0, 3.0, 1.5), say(1, 5.0, 2.0), say(0, 10.0, 1.5), say(1, 12.0, 2.0)], Some(-62.0), 9).planes
    }

    #[test]
    fn a_late_reply_is_a_moment_and_prompt_ones_are_not() {
        let (_, m) = analyze(&late(), Config::call(16000), &Expectations::default());
        assert_eq!(m.len(), 1, "{m:?}");
        assert!((m[0].start - 7.0).abs() < 0.2 && (m[0].end - 10.0).abs() < 0.2, "{m:?}");
        assert_eq!((m[0].verdict, m[0].confidence), (Verdict::NotJudged, "medium"));
        assert_eq!(m[0].evidence.get("baseline").and_then(Json::as_str), Some("default"));
    }

    #[test]
    fn audio_cut_at_known_at_still_produces_the_moment() {
        let planes = late();
        let exp = Expectations::default();
        let (_, full) = analyze(&planes, Config::call(16000), &exp);
        let n = (full[0].known_at * 16000.0).round() as usize;
        assert!(full[0].known_at < full[0].end + 1.0, "known soon after the caller starts: {full:?}");
        let cut: Vec<Vec<f32>> = planes.iter().map(|p| p[..n].to_vec()).collect();
        let (_, m) = analyze(&cut, Config::call(16000), &exp);
        assert_eq!(m.len(), 1, "cut at {}: {m:?}", full[0].known_at);
        assert_eq!(m[0].id, full[0].id);
    }

    #[test]
    fn the_expectation_judges_the_agents_next_turn() {
        let mut c = DelayedReply::default();
        assert_eq!(judge_reply(&c, Some("Booked.")).0, Verdict::NotJudged);
        c.agent_reply_contains = vec!["to confirm".into()];
        assert_eq!(judge_reply(&c, Some("Just TO CONFIRM, Friday?")).0, Verdict::Pass);
        assert_eq!(judge_reply(&c, Some("Booked.")).0, Verdict::Fail);
        assert_eq!(judge_reply(&c, None).0, Verdict::NotJudged);
    }

    #[test]
    fn mono_and_duplicated_channels_are_unsupported() {
        let p = late();
        let mut mono = Config::call(16000);
        mono.channels.truncate(1);
        let (a, m) = analyze(&p[..1], mono, &Expectations::default());
        assert!(a.unsupported.is_some() && m.is_empty());
        assert_eq!(crate::summary::reach(&a, 0.0).kind, "unknown");
        let (a, _) = analyze(&[p[0].clone(), p[0].clone()], Config::call(16000), &Expectations::default());
        assert!(a.unsupported.is_some(), "{:?}", a.warnings);
    }

    #[test]
    fn swapped_channels_are_warned_about() {
        let says = [say(1, 0.5, 4.0), say(0, 5.0, 1.5), say(1, 7.0, 3.0), say(0, 10.5, 1.0)];
        let p = build_call(16000, 13.0, 2, &says, Some(-62.0), 9).planes;
        let straight = analyze_planes(&p, Config::call(16000));
        let swapped = analyze_planes(&[p[1].clone(), p[0].clone()], Config::call(16000));
        assert!(!straight.reversed && swapped.reversed, "{:?}", swapped.warnings);
        assert!(swapped.warnings.iter().any(|w| w.contains("reversed")));
    }

    #[test]
    fn talking_on_after_an_interruption_is_not_latency() {
        let says = [say(1, 0.5, 6.0), say(0, 2.0, 1.5), say(1, 8.0, 2.0)];
        let p = build_call(16000, 11.0, 2, &says, Some(-62.0), 9).planes;
        let a = analyze_planes(&p, Config::call(16000));
        assert!(a.turns.iter().filter(|t| t.role != Role::Caller).all(|t| t.latency.is_none()), "{:?}", a.turns.iter().map(|t| (t.ch, t.t0, t.gap_s)).collect::<Vec<_>>());
    }
}
