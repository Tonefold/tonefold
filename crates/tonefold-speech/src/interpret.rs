
use crate::cues::{Reply, Surprise};
use tonefold_core::reading::Confidence;
use tonefold_pack::{expr::Context, Pack};

#[derive(Clone, Debug, PartialEq)]
pub struct Situation {
    pub name: String,
    pub confidence: Confidence,
}

fn reply_key(r: Reply) -> &'static str {
    match r {
        Reply::Agreement => "agreement",
        Reply::Commitment => "commitment",
        Reply::Refusal => "refusal",
        Reply::Question | Reply::Other | Reply::Unknown => "other",
    }
}

fn expected_pause(reply_type: Reply, baseline: Option<(f64, f64)>, pack: &Pack) -> (f64, f64) {
    let norm = |k: &str| *pack.norms.reply_pause.get(k).unwrap_or(&0.4);
    let this_norm = norm(reply_key(reply_type));
    match baseline {
        Some((centre, spread)) => ((centre + (this_norm - norm("other"))).max(0.2), spread),
        None => (this_norm, 0.4),
    }
}

struct Ctx {
    s: Surprise,
    pause_z: Option<f64>,
}

impl Context for Ctx {
    fn number(&self, field: &str) -> Option<f64> {
        match field {
            "pause_z" => self.pause_z,
            "pace_z" => self.s.pace_z,
            "range_z" => self.s.range_z,
            "level_vs_base" => self.s.level_vs_base,
            "pace_vs_base" => self.s.pace_vs_base,
            "range_vs_base" => self.s.range_vs_base,
            "end_slope" => self.s.end_slope,
            "pause_s" => self.s.pause_s,
            "word_count" => Some(self.s.word_count as f64),
            "floor_bids_count" => Some(self.s.floor_bids.0 as f64),
            "floor_bids_span_s" => Some(self.s.floor_bids.1),
            "hedged" => Some(if self.s.hedged { 1.0 } else { 0.0 }),
            "started_over" => Some(if self.s.started_over { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
    fn string(&self, field: &str) -> Option<&str> {
        match field {
            "reply_type" => Some(match self.s.reply_type {
                Reply::Agreement => "agreement",
                Reply::Commitment => "commitment",
                Reply::Refusal => "refusal",
                Reply::Question => "question",
                Reply::Other => "other",
                Reply::Unknown => "unknown",
            }),
            _ => None,
        }
    }
}

pub fn situations(facts: &Surprise, pack: &Pack) -> Vec<Situation> {
    let (exp_pause, pause_unit) = expected_pause(facts.reply_type, facts.pause_baseline, pack);
    let pause_z = facts.pause_s.map(|p| (p - exp_pause) / pause_unit);
    let ctx = Ctx { s: facts.clone(), pause_z };
    pack.situations
        .iter()
        .filter(|rule| rule.when.eval(&ctx))
        .map(|rule| {
            let confidence = Confidence::from_score(rule.confidence_floor);
            let confidence = if facts.baseline_ready { confidence } else { confidence.min(Confidence::Medium) };
            Situation { name: rule.name.clone(), confidence }
        })
        .collect()
}
