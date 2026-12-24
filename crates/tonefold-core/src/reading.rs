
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatting() {
        assert_eq!(fmt_secs(1.7), "1.7s");
        assert_eq!(fmt_secs(0.354), "0.35s");
        assert_eq!(fmt_secs(42.0), "42s");
        assert_eq!(fmt_delta_secs(1.2), "+1.2s");
        assert_eq!(fmt_delta_secs(-0.4), "-0.40s");
        assert_eq!((fmt_pct(-36.4), fmt_pct(0.2), fmt_pct(12.0)), ("-36%".to_string(), "0%".to_string(), "+12%".to_string()));
        assert_eq!(round(1.23456, 2), 1.23);
    }

    #[test]
    fn confidence_ordering_and_json() {
        assert_eq!(Confidence::High.min(Confidence::Low), Confidence::Low);
        assert_eq!(Confidence::from_score(0.9), Confidence::High);
        let r = Reading::estimate("pace", -36.0, "%", Confidence::Medium).at(1.0, 2.5).because("syllable nuclei");
        let j = r.to_json().to_string();
        assert_eq!(j, r#"{"id":"pace","value":-36,"unit":"%","kind":"estimate","confidence":"medium","evidence":[[1,2.5]],"note":"syllable nuclei"}"#);
        let n = Reading::na("jitter", "%", "narrowband line");
        assert!(n.is_na() && n.confidence == Confidence::NotAvailable);
        assert!(n.to_json().to_string().contains(r#""value":null"#));
    }
}
