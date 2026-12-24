
use crate::{convo::OverlapClass, line::Verdict, types::CallAnalysis};
use tonefold_core::{compliance::Role, json::Json, signals::ExternalSignals};

pub const DEFAULT_SPEC: &str = include_str!("../../../specs/default.json");

#[derive(Clone, Debug)]
pub struct CheckResult {
    pub id: String,
    pub ok: bool,
    pub value: Option<f64>,
    pub limit: String,
    pub detail: String,
}

fn agent_turns(a: &CallAnalysis) -> impl Iterator<Item = &crate::types::TurnOut> {
    a.turns.iter().filter(|t| t.role != Role::Caller)
}

fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v[v.len() / 2])
}

fn percentile(v: &mut [f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let rank = (p * v.len() as f64).ceil().max(1.0) as usize;
    Some(v[rank.min(v.len()) - 1])
}

fn latencies(a: &CallAnalysis) -> Vec<f64> {
    agent_turns(a).filter_map(|t| t.latency.as_ref().map(|l| l.gap_s)).collect()
}

fn agent_median(a: &CallAnalysis, id: &str) -> Option<f64> {
    let mut v: Vec<f64> = agent_turns(a).filter_map(|t| t.metric(id).and_then(|m| m.reading.value)).collect();
    median(&mut v)
}

pub fn measure(id: &str, a: &CallAnalysis, reference: Option<&CallAnalysis>) -> Result<(Option<f64>, String), String> {
    let agent_ch = a.channels.iter().find(|c| c.role != Role::Caller);
    let drift = |metric: &str, pct: bool| -> Result<(Option<f64>, String), String> {
        let r = reference.ok_or_else(|| format!("{id} needs a reference call"))?;
        let (c, b) = (agent_median(a, metric), agent_median(r, metric));
        Ok(match (c, b) {
            (Some(c), Some(b)) if !pct => (Some(c - b), format!("agent median {c:.2} vs reference {b:.2}")),
            (Some(c), Some(b)) if b.abs() > 1e-9 => (Some((c - b) / b * 100.0), format!("agent median {c:.2} vs reference {b:.2}")),
            _ => (None, "not enough agent speech in one of the calls".into()),
        })
    };
    Ok(match id {
        "latency_p50_s" => (median(&mut latencies(a)), "agent response gaps".into()),
        "latency_p95_s" => (percentile(&mut latencies(a), 0.95), "agent response gaps, nearest rank".into()),
        "latency_max_s" => (latencies(a).into_iter().reduce(f64::max), "slowest agent response".into()),
        "dead_air_max_s" => (Some(a.dead_air.iter().map(|d| d.t1 - d.t0).fold(0.0, f64::max)), "longest silence nobody filled".into()),
        "dead_air_count" => (Some(a.dead_air.len() as f64), "silences of 2 s or more".into()),
        "interruptions_by_caller" => (Some(a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption && o.overlapper_role == Role::Caller).count() as f64), String::new()),
        "interruptions_by_agent" => (Some(a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption && o.overlapper_role != Role::Caller).count() as f64), "the agent talking over the caller".into()),
        "backchannels" => (Some(a.overlaps.iter().filter(|o| o.class == OverlapClass::Backchannel).count() as f64), String::new()),
        "turns" => (Some(a.turns.len() as f64), String::new()),
        "talk_share_agent" => (a.channels.iter().find(|c| c.role != Role::Caller).map(|c| c.talk_share), "share of all speech time".into()),
        "agent_clipping" => (agent_ch.map(|c| c.line.clipped_share), "share of the agent's speech samples at full scale".into()),
        "agent_dropouts" => (agent_ch.map(|c| c.line.dropouts as f64), "gaps of exact zeros inside the agent's speech".into()),
        "agent_line_quality" => (agent_ch.map(|c| match c.line.verdict { Verdict::Good => 2.0, Verdict::Fair => 1.0, Verdict::Poor => 0.0 }), agent_ch.map_or(String::new(), |c| c.line.reasons.join(", "))),
        "echo_explained" => (Some(a.couplings.iter().filter(|c| c.is_echo()).map(|c| c.explained).fold(0.0, f64::max)), "largest share of a channel that is an echo of another".into()),
        "agent_pace_drift_pct" => drift("pace", true)?,
        "agent_level_drift_db" => drift("level", false)?,
        "agent_pitch_range_drift_st" => drift("pitch_range", false)?,
        other => return Err(format!("unknown check '{other}'")),
    })
}

pub fn run(a: &CallAnalysis, spec: &Json, reference: Option<&CallAnalysis>) -> Result<Vec<CheckResult>, String> {
    let checks = spec.get("checks").and_then(Json::as_arr).ok_or("spec needs a \"checks\" array")?;
    let mut out = Vec::new();
    for c in checks {
        let id = c.get("id").and_then(Json::as_str).ok_or("every check needs an id")?.to_string();
        let (min, max) = (c.get("min").and_then(Json::as_f64), c.get("max").and_then(Json::as_f64));
        if min.is_none() && max.is_none() {
            return Err(format!("check '{id}' needs min and/or max"));
        }
        let limit = match (min, max) {
            (Some(lo), Some(hi)) => format!("{lo} to {hi}"),
            (Some(lo), None) => format!(">= {lo}"),
            (None, Some(hi)) => format!("<= {hi}"),
            _ => unreachable!(),
        };
        let (value, note) = measure(&id, a, reference)?;
        let v_cmp = value.map(|v| if id.ends_with("_drift_pct") || id.ends_with("_drift_db") || id.ends_with("_drift_st") { v.abs() } else { v });
        let ok = match v_cmp {
            Some(v) => min.is_none_or(|lo| v >= lo) && max.is_none_or(|hi| v <= hi),
            None => false,
        };
        let detail = if value.is_none() { format!("could not be measured: {note}") } else { note };
        out.push(CheckResult { id, ok, value, limit, detail });
    }
    Ok(out)
}

pub fn to_json(results: &[CheckResult]) -> Json {
    Json::obj([
        ("passed", Json::Bool(results.iter().all(|r| r.ok))),
        (
            "checks",
            Json::Arr(
                results
                    .iter()
                    .map(|r| Json::obj([("id", Json::str(r.id.clone())), ("ok", Json::Bool(r.ok)), ("value", r.value.map_or(Json::Null, |v| Json::Num((v * 1000.0).round() / 1000.0))), ("limit", Json::str(r.limit.clone())), ("detail", Json::str(r.detail.clone()))]))
                    .collect(),
            ),
        ),
    ])
}

#[derive(Clone, Debug)]
pub struct ReplayRow {
    pub name: String,
    pub turns: usize,
    pub backchannels: usize,
    pub interruptions: usize,
    pub median_latency_s: Option<f64>,
    pub stt_trust_low_turns: usize,
}

pub fn replay(planes: &[Vec<f32>], base: &crate::types::Config, variants: &[(String, ExternalSignals)]) -> Vec<ReplayRow> {
    variants
        .iter()
        .map(|(name, sig)| {
            let mut cfg = base.clone();
            cfg.signals = sig.clone();
            let a = crate::stream::analyze_planes(planes, cfg);
            ReplayRow {
                name: name.clone(),
                turns: a.turns.len(),
                backchannels: a.overlaps.iter().filter(|o| o.class == OverlapClass::Backchannel).count(),
                interruptions: a.overlaps.iter().filter(|o| o.class == OverlapClass::Interruption).count(),
                median_latency_s: median(&mut latencies(&a)),
                stt_trust_low_turns: a.turns.iter().filter(|t| t.stt_trust < tonefold_core::reading::Confidence::High).count(),
            }
        })
        .collect()
}

pub fn replay_table(rows: &[ReplayRow]) -> String {
    let mut s = String::from("variant                 turns  backchannels  interruptions  median latency  low stt-trust turns\n");
    for r in rows {
        s += &format!("{:<22} {:>6} {:>13} {:>14} {:>15} {:>20}\n", r.name, r.turns, r.backchannels, r.interruptions, r.median_latency_s.map_or("n/a".into(), |l| format!("{l:.2}s")), r.stt_trust_low_turns);
    }
    s
}
