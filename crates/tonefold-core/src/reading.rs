
use crate::json::Json;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Exact,
    Estimate,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Confidence {
    NotAvailable,
    Low,
    Medium,
    High,
}

impl Confidence {
    pub fn word(self) -> &'static str {
        match self {
            Confidence::High => "high",
            Confidence::Medium => "medium",
            Confidence::Low => "low",
            Confidence::NotAvailable => "n/a",
        }
    }
    pub fn from_score(p: f64) -> Self {
        if p >= 0.67 {
            Confidence::High
        } else if p >= 0.34 {
            Confidence::Medium
        } else {
            Confidence::Low
        }
    }
    pub fn min(self, o: Self) -> Self {
        std::cmp::min(self, o)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Span {
    pub t0: f64,
    pub t1: f64,
}

#[derive(Clone, Debug)]
pub struct Reading {
    pub id: &'static str,
    pub value: Option<f64>,
    pub unit: &'static str,
    pub kind: Kind,
    pub confidence: Confidence,
    pub evidence: Vec<Span>,
    pub note: String,
}

impl Reading {
    pub fn exact(id: &'static str, value: f64, unit: &'static str) -> Self {
        Self { id, value: Some(value), unit, kind: Kind::Exact, confidence: Confidence::High, evidence: vec![], note: String::new() }
    }
    pub fn estimate(id: &'static str, value: f64, unit: &'static str, confidence: Confidence) -> Self {
        Self { id, value: Some(value), unit, kind: Kind::Estimate, confidence, evidence: vec![], note: String::new() }
    }
    pub fn na(id: &'static str, unit: &'static str, reason: impl Into<String>) -> Self {
        Self { id, value: None, unit, kind: Kind::Estimate, confidence: Confidence::NotAvailable, evidence: vec![], note: reason.into() }
    }
    pub fn at(mut self, t0: f64, t1: f64) -> Self {
        self.evidence.push(Span { t0, t1 });
        self
    }
    pub fn because(mut self, note: impl Into<String>) -> Self {
        self.note = note.into();
        self
    }
    pub fn is_na(&self) -> bool {
        self.value.is_none()
    }

    pub fn to_json(&self) -> Json {
        Json::obj([
            ("id", Json::str(self.id)),
            ("value", self.value.map_or(Json::Null, Json::Num)),
            ("unit", Json::str(self.unit)),
            ("kind", Json::str(if self.kind == Kind::Exact { "exact" } else { "estimate" })),
            ("confidence", Json::str(self.confidence.word())),
            ("evidence", Json::Arr(self.evidence.iter().map(|s| Json::Arr(vec![Json::Num(round(s.t0, 3)), Json::Num(round(s.t1, 3))])).collect())),
            ("note", if self.note.is_empty() { Json::Null } else { Json::str(self.note.clone()) }),
        ])
    }
}

pub fn round(v: f64, dp: i32) -> f64 {
    let m = libm::pow(10.0, dp as f64);
    libm::round(v * m) / m
}

pub fn fmt_secs(s: f64) -> String {
    if s.abs() >= 10.0 {
        format!("{:.0}s", s)
    } else if s.abs() >= 1.0 {
        format!("{:.1}s", s)
    } else {
        format!("{:.2}s", s)
    }
}

pub fn fmt_delta_secs(s: f64) -> String {
    format!("{}{}", if s < 0.0 { "-" } else { "+" }, fmt_secs(s.abs()))
}

pub fn fmt_pct(p: f64) -> String {
    let r = libm::round(p);
    if r == 0.0 {
        "0%".into()
    } else {
        format!("{}{}%", if r < 0.0 { "-" } else { "+" }, r.abs() as i64)
    }
}
