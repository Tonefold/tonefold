
pub mod bundle;
pub mod expr;
pub mod model;
pub mod sign;

use model::*;
use std::path::Path;

#[derive(Debug)]
pub enum PackError {
    UnknownField { file: String, field: String },
    Parse { file: String, detail: String },
    Missing { file: String },
}

#[derive(Clone, Debug)]
pub struct SituationRule {
    pub name: String,
    pub when: expr::Expr,
    pub confidence_floor: f64,
}

#[derive(Clone, Debug)]
pub struct Percentiles(pub std::collections::BTreeMap<String, PercentileBand>);

#[derive(Clone, Debug)]
pub struct TagRule {
    pub tag: String,
    pub when: expr::Expr,
    pub verifiable: bool,
}

#[derive(Clone, Debug)]
pub struct Pack {
    pub name: String,
    pub norms: Norms,
    pub percentiles: Percentiles,
    pub situations: Vec<SituationRule>,
    pub assertions: Assertions,
    pub meta: Meta,
    pub tts_tags: Vec<TagRule>,
    pub expectations: Expectations,
}

impl Pack {
    pub fn id(&self) -> String {
        format!("{}@{}", self.name, self.meta.version)
    }

    pub fn from_dir(dir: &Path) -> Result<Pack, PackError> {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("pack").to_string();
        let read = |file: &str| -> Result<String, PackError> {
            std::fs::read_to_string(dir.join(file)).map_err(|_| PackError::Missing { file: file.into() })
        };
        let pack = Self::from_sources(&name, &read("norms.yaml")?, &read("percentiles.json")?, &read("situations.yaml")?, &read("assertions.yaml")?, &read("meta.yaml")?)?;
        let mut pack = pack;
        if dir.join("expectations.yaml").exists() {
            pack.expectations = parse_yaml("expectations.yaml", &read("expectations.yaml")?)?;
        }
        match dir.join("tts_tags.yaml").exists() {
            true => pack.with_tts_tags(&read("tts_tags.yaml")?),
            false => Ok(pack),
        }
    }

    pub fn from_sources(name: &str, norms_src: &str, percentiles_src: &str, situations_src: &str, assertions_src: &str, meta_src: &str) -> Result<Pack, PackError> {
        let norms: Norms = parse_yaml("norms.yaml", norms_src)?;
        let percentiles_raw: PercentilesRaw = serde_json::from_str(percentiles_src).map_err(|e| to_pack_error("percentiles.json", &e.to_string()))?;
        let situations_raw: SituationsRaw = parse_yaml("situations.yaml", situations_src)?;
        let assertions: Assertions = parse_yaml("assertions.yaml", assertions_src)?;
        let meta: Meta = parse_yaml("meta.yaml", meta_src)?;

        let situations = situations_raw
            .0
            .into_iter()
            .map(|(name, spec)| -> Result<SituationRule, PackError> {
                let when = expr::parse(&spec.when).map_err(|detail| PackError::Parse { file: "situations.yaml".into(), detail })?;
                Ok(SituationRule { name, when, confidence_floor: spec.confidence_floor })
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Pack { name: name.to_string(), norms, percentiles: Percentiles(percentiles_raw.0), situations, assertions, meta, tts_tags: Vec::new(), expectations: Expectations::default() })
    }

    pub fn with_tts_tags(mut self, tts_tags_src: &str) -> Result<Pack, PackError> {
        let raw: TagsRaw = parse_yaml("tts_tags.yaml", tts_tags_src)?;
        self.tts_tags = raw
            .0
            .into_iter()
            .map(|(tag, spec)| -> Result<TagRule, PackError> {
                let when = expr::parse(&spec.when).map_err(|detail| PackError::Parse { file: "tts_tags.yaml".into(), detail })?;
                Ok(TagRule { tag, when, verifiable: true })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self)
    }

    pub fn with_overlay(mut self, overlay_dir: &Path) -> Result<Pack, PackError> {
        let read = |file: &str| -> Option<Result<String, PackError>> {
            let path = overlay_dir.join(file);
            path.exists().then(|| std::fs::read_to_string(&path).map_err(|_| PackError::Missing { file: file.into() }))
        };

        if let Some(src) = read("norms.yaml") {
            self.norms = parse_yaml("norms.yaml", &src?)?;
        }
        if let Some(src) = read("percentiles.json") {
            let raw: PercentilesRaw = serde_json::from_str(&src?).map_err(|e| to_pack_error("percentiles.json", &e.to_string()))?;
            self.percentiles = Percentiles(raw.0);
        }
        if let Some(src) = read("situations.yaml") {
            let raw: SituationsRaw = parse_yaml("situations.yaml", &src?)?;
            for (name, spec) in raw.0 {
                let when = expr::parse(&spec.when).map_err(|detail| PackError::Parse { file: "situations.yaml".into(), detail })?;
                let rule = SituationRule { name: name.clone(), when, confidence_floor: spec.confidence_floor };
                match self.situations.iter_mut().find(|r| r.name == name) {
                    Some(existing) => *existing = rule,
                    None => self.situations.push(rule),
                }
            }
        }
        if let Some(src) = read("assertions.yaml") {
            let raw: Assertions = parse_yaml("assertions.yaml", &src?)?;
            for (id, limit) in raw.0 {
                self.assertions.0.insert(id, limit);
            }
        }
        if let Some(src) = read("expectations.yaml") {
            self.expectations = parse_yaml("expectations.yaml", &src?)?;
        }
        if let Some(src) = read("meta.yaml") {
            self.meta = parse_yaml("meta.yaml", &src?)?;
        }
        Ok(self)
    }
}

fn parse_yaml<T: serde::de::DeserializeOwned>(file: &str, body: &str) -> Result<T, PackError> {
    serde_yaml::from_str(body).map_err(|e| to_pack_error(file, &e.to_string()))
}

fn to_pack_error(file: &str, detail: &str) -> PackError {
    if let Some(at) = detail.find("unknown field `") {
        let rest = &detail[at + "unknown field `".len()..];
        if let Some(end) = rest.find('`') {
            return PackError::UnknownField { file: file.into(), field: rest[..end].into() };
        }
    }
    PackError::Parse { file: file.into(), detail: detail.into() }
}
