
use crate::json::Json;

pub const SPEECH_SCHEMA: &str = "tonefold.speech/1";

#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Str(String),
    Num(f64),
    Int(i64),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attr {
    pub key: String,
    pub value: AttrValue,
}

impl Attr {
    pub fn s(key: &str, v: impl Into<String>) -> Self {
        Self { key: key.into(), value: AttrValue::Str(v.into()) }
    }
    pub fn n(key: &str, v: f64) -> Self {
        Self { key: key.into(), value: AttrValue::Num(v) }
    }
    pub fn i(key: &str, v: i64) -> Self {
        Self { key: key.into(), value: AttrValue::Int(v) }
    }
    pub fn b(key: &str, v: bool) -> Self {
        Self { key: key.into(), value: AttrValue::Bool(v) }
    }
}

pub fn record(name: &str, base_unix_ns: u64, t_s: f64, attrs: &[Attr]) -> Json {
    let ns = base_unix_ns.saturating_add((t_s.max(0.0) * 1e9) as u64);
    let any = |v: &AttrValue| match v {
        AttrValue::Str(s) => Json::obj([("stringValue", Json::str(s.clone()))]),
        AttrValue::Num(n) => Json::obj([("doubleValue", Json::Num(*n))]),
        AttrValue::Int(i) => Json::obj([("intValue", Json::Str(i.to_string()))]),
        AttrValue::Bool(b) => Json::obj([("boolValue", Json::Bool(*b))]),
    };
    let mut all = vec![Attr::s("tonefold.schema", SPEECH_SCHEMA)];
    all.extend(attrs.iter().cloned());
    Json::obj([
        ("timeUnixNano", Json::Str(ns.to_string())),
        ("severityText", Json::str("INFO")),
        ("body", Json::obj([("stringValue", Json::str(name))])),
        ("attributes", Json::Arr(all.iter().map(|a| Json::obj([("key", Json::str(a.key.clone())), ("value", any(&a.value))])).collect())),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn otlp_shape_and_timestamp() {
        let j = record("tonefold.turn", 1_000_000_000, 1.5, &[Attr::n("tonefold.turn.pause_s", 1.7), Attr::i("tonefold.turn.index", 6), Attr::b("x", true)]);
        let s = j.to_string();
        assert!(s.starts_with(r#"{"timeUnixNano":"2500000000","severityText":"INFO","body":{"stringValue":"tonefold.turn"}"#), "{s}");
        assert!(s.contains(r#"{"key":"tonefold.schema","value":{"stringValue":"tonefold.speech/1"}}"#));
        assert!(s.contains(r#"{"key":"tonefold.turn.index","value":{"intValue":"6"}}"#));
        assert_eq!(Json::parse(&s).unwrap(), j);
    }
}
