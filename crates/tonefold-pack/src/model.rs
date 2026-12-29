
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Norms {
    pub reply_pause: BTreeMap<String, f64>,
    pub talk_share_range: (f64, f64),
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct PercentileBand {
    pub quiet: Option<f64>,
    pub loud: Option<f64>,
    pub slow: Option<f64>,
    pub fast: Option<f64>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct PercentilesRaw(pub BTreeMap<String, PercentileBand>);

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct SituationSpec {
    pub when: String,
    pub confidence_floor: f64,
}

#[derive(Deserialize, Debug, Clone)]
pub struct SituationsRaw(pub BTreeMap<String, SituationSpec>);

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct AssertionLimit {
    pub max: Option<f64>,
    pub min: Option<f64>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Assertions(pub BTreeMap<String, AssertionLimit>);

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct TagSpec {
    pub when: String,
}

#[derive(Deserialize, Debug, Clone)]
pub struct TagsRaw(pub BTreeMap<String, TagSpec>);

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    pub corpus_hash: String,
    pub date: String,
    pub language_mix: Vec<String>,
    pub version: String,
}

#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Expectations {
    pub delayed_reply: DelayedReply,
    pub slow_agent_reply: SlowAgentReply,
    pub dead_air: DeadAirLimit,
    pub talk_over: TalkOverLimit,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SlowAgentReply {
    pub max_gap_s: f64,
}

impl Default for SlowAgentReply {
    fn default() -> Self {
        Self { max_gap_s: 2.0 }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeadAirLimit {
    pub max_s: f64,
}

impl Default for DeadAirLimit {
    fn default() -> Self {
        Self { max_s: 5.0 }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TalkOverLimit {
    pub max_overlap_s: f64,
}

impl Default for TalkOverLimit {
    fn default() -> Self {
        Self { max_overlap_s: 1.0 }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DelayedReply {
    pub min_gap_s: f64,
    pub above_usual_s: f64,
    pub default_usual_s: f64,
    pub usual_min_turns: usize,
    pub agent_reply_contains: Vec<String>,
}

impl Default for DelayedReply {
    fn default() -> Self {
        Self { min_gap_s: 0.7, above_usual_s: 0.5, default_usual_s: 0.7, usual_min_turns: 3, agent_reply_contains: vec![] }
    }
}
