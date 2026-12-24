
use crate::{
    stream::{analyze_planes, Stream},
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
    out.sort_by(|x, y| (x.verdict != Verdict::Fail, x.verdict == Verdict::Pass, x.start).partial_cmp(&(y.verdict != Verdict::Fail, y.verdict == Verdict::Pass, y.start)).unwrap_or(std::cmp::Ordering::Equal));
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
