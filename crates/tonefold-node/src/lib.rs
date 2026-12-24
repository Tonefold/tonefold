
use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::{path::Path, sync::{Arc, OnceLock}};
use tonefold_music::{
    cache::Engine,
    query,
    render::{self, For, KeyNotation, Options, Tier},
    Analysis,
};

fn engine() -> &'static Engine {
    static E: OnceLock<Engine> = OnceLock::new();
    E.get_or_init(|| Engine::new(32))
}

async fn load(track: String) -> Result<Arc<Analysis>> {
    tokio::task::spawn_blocking(move || engine().analyze(Path::new(&track)).map(|r| r.0))
        .await
        .map_err(|e| Error::from_reason(e.to_string()))?
        .map_err(|e| Error::from_reason(e.to_string()))
}

#[napi(object)]
pub struct AnalyzeOptions {
    pub tier: Option<String>,
    pub audience: Option<String>,
    pub key_notation: Option<String>,
    pub max_events: Option<u32>,
}

#[napi(object)]
pub struct QueryOptions {
    pub range: Option<String>,
    pub fields: Option<Vec<String>>,
    pub expr: Option<String>,
    pub kinds: Option<Vec<String>>,
}

#[napi(object)]
pub struct Ranked {
    pub index: u32,
    pub distance: f64,
}

#[napi]
pub async fn analyze(track: String, options: Option<AnalyzeOptions>) -> Result<String> {
    let a = load(track).await?;
    let o = options.unwrap_or(AnalyzeOptions { tier: None, audience: None, key_notation: None, max_events: None });
    let opts = Options {
        tier: match o.tier.as_deref() { Some("brief") => Tier::Brief, Some("full") => Tier::Full, _ => Tier::Standard },
        audience: match o.audience.as_deref() { Some("audio") => For::Audio, Some("small") => For::Small, _ => For::Text },
        key_notation: if o.key_notation.as_deref() == Some("camelot") { KeyNotation::Camelot } else { KeyNotation::OpenKey },
        max_events: o.max_events.unwrap_or(12) as usize,
    };
    Ok(render::render(&a, &opts))
}

#[napi]
pub async fn query_track(track: String, op: String, options: Option<QueryOptions>) -> Result<String> {
    let a = load(track).await?;
    let o = options.unwrap_or(QueryOptions { range: None, fields: None, expr: None, kinds: None });
    let f = o.fields.unwrap_or_else(|| ["loud", "activity", "low", "density"].map(String::from).to_vec());
    let f: Vec<&str> = f.iter().map(|s| s.as_str()).collect();
    let k = o.kinds.unwrap_or_default();
    let k: Vec<&str> = k.iter().map(|s| s.as_str()).collect();
    match op.as_str() {
        "stats" => Ok(query::stats(&a, o.range.as_deref(), &f)),
        "zoom" => Ok(query::zoom(&a, o.range.as_deref().ok_or_else(|| Error::from_reason("zoom needs range"))?, &f, 64)),
        "events" => Ok(query::events(&a, o.range.as_deref(), &k)),
        "where" => Ok(query::where_(&a, o.expr.as_deref().ok_or_else(|| Error::from_reason("where needs expr"))?)),
        "repeats" => Ok(query::repeats(&a)),
        other => Err(Error::from_reason(format!("unknown op '{other}'"))),
    }
}

#[napi]
pub async fn compare(a: String, b: String, k: Option<u32>) -> Result<String> {
    let (a, b) = (load(a).await?, load(b).await?);
    Ok(query::compare(&a, &b, k.unwrap_or(4) as usize))
}

#[napi]
pub async fn rank(tracks: Vec<String>, reference: String) -> Result<Vec<Ranked>> {
    let r = load(reference).await?;
    let mut takes = Vec::new();
    for t in tracks {
        takes.push(load(t).await?);
    }
    let refs: Vec<&Analysis> = takes.iter().map(|a| a.as_ref()).collect();
    Ok(query::rank(&refs, &r).into_iter().map(|(i, d)| Ranked { index: i as u32, distance: d }).collect())
}

#[napi]
pub fn glossary() -> String {
    render::glossary().to_string()
}

use std::sync::Mutex;
use tonefold_core::{
    adapters,
    compliance::{Compliance, Role},
    guardrail::{self, Industry},
    json::Json,
};
use tonefold_speech::{
    export,
    render::{self as srender, Lines},
    ChannelSpec, Config, Event, Stream,
};

fn event_lines(ev: &[Event], pack: &tonefold_pack::Pack) -> Vec<String> {
    ev.iter().flat_map(|e| srender::event_lines(e, pack)).collect()
}

fn resolve_pack(path: Option<&str>) -> Result<tonefold_pack::Pack> {
    match path {
        Some(p) => tonefold_pack::Pack::from_dir(std::path::Path::new(p)).map_err(|e| Error::from_reason(format!("pack '{p}': {e:?}"))),
        None => Ok(tonefold_speech::default_pack::get().clone()),
    }
}

#[napi(object)]
pub struct CallOptions {
    pub sample_rate: Option<u32>,
    pub roles: Option<Vec<String>>,
    pub signals_json: Option<String>,
    pub human_agent_prosody: Option<bool>,
    pub reveal_dtmf: Option<bool>,
    pub sample_rates: Option<Vec<u32>>,
    pub pack: Option<String>,
}

#[napi]
pub struct CallStream {
    inner: Mutex<Stream>,
    pack: tonefold_pack::Pack,
}

#[napi]
impl CallStream {
    #[napi(constructor)]
    pub fn new(options: Option<CallOptions>) -> Result<Self> {
        let o = options.unwrap_or(CallOptions { sample_rate: None, roles: None, signals_json: None, human_agent_prosody: None, reveal_dtmf: None, sample_rates: None, pack: None });
        let rate = o.sample_rate.unwrap_or(16000);
        let roles: Vec<Role> = o
            .roles
            .unwrap_or_else(|| vec!["caller".into(), "agent".into()])
            .iter()
            .map(|r| Role::parse(r).ok_or_else(|| Error::from_reason(format!("unknown role '{r}': use caller | agent | human_agent"))))
            .collect::<Result<_>>()?;
        let mut cfg = Config::call(rate);
        if o.sample_rates.as_ref().is_some_and(|r| r.len() != roles.len()) {
            return Err(Error::from_reason("sampleRates needs one rate per role"));
        }
        cfg.channels = roles.iter().enumerate().map(|(i, &role)| ChannelSpec { role, rate: o.sample_rates.as_ref().map_or(rate, |r| r[i]) }).collect();
        cfg.compliance = Compliance { human_agent_prosody: o.human_agent_prosody.unwrap_or(false), reveal_dtmf: o.reveal_dtmf.unwrap_or(false), ..Compliance::default() };
        if let Some(j) = o.signals_json {
            cfg.signals = adapters::from_json(&Json::parse(&j).map_err(|e| Error::from_reason(format!("signalsJson: {e}")))?);
        }
        Ok(Self { inner: Mutex::new(Stream::new(cfg)), pack: resolve_pack(o.pack.as_deref())? })
    }

    fn push(&self, channel: u32, x: Vec<f32>) -> Result<Vec<String>> {
        let mut s = self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?;
        if channel as usize >= s.config().channels.len() {
            return Err(Error::from_reason("no such channel"));
        }
        Ok(event_lines(&s.push(channel as usize, &x), &self.pack))
    }

    #[napi]
    pub fn push_pcm16(&self, channel: u32, data: Buffer) -> Result<Vec<String>> {
        self.push(channel, data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect())
    }

    #[napi]
    pub fn push_f32(&self, channel: u32, data: Buffer) -> Result<Vec<String>> {
        self.push(channel, data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    #[napi]
    pub fn peek(&self, channel: Option<u32>) -> Result<Option<String>> {
        let s = self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?;
        let ch = channel.unwrap_or(0) as usize;
        if ch >= s.config().channels.len() {
            return Err(Error::from_reason("no such channel"));
        }
        Ok(s.peek_turn(ch).map(|t| srender::turn_line(&t)))
    }

    #[napi]
    pub fn add_signals(&self, json: String) -> Result<()> {
        let sig = adapters::from_json(&Json::parse(&json).map_err(|e| Error::from_reason(format!("signals: {e}")))?);
        self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?.add_signals(sig);
        Ok(())
    }

    #[napi]
    pub fn finish(&self) -> Result<Vec<String>> {
        let ev = self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?.finish();
        Ok(event_lines(&ev, &self.pack))
    }

    #[napi]
    pub fn transcript(&self, lines: Option<String>) -> Result<String> {
        let s = self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(srender::transcript(&s.analysis(), if lines.as_deref() == Some("all") { Lines::All } else { Lines::CallerOnly }, &self.pack))
    }

    #[napi]
    pub fn analysis_json(&self) -> Result<String> {
        let s = self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(export::to_json(&s.analysis()).to_string())
    }

    #[napi]
    pub fn otlp_json(&self) -> Result<String> {
        let s = self.inner.lock().map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(export::otlp_logs(export::otel_records(&s.analysis(), s.config().base_unix_ns)).to_string())
    }
}

#[napi]
pub fn speech_glossary() -> String {
    srender::glossary()
}

#[napi]
pub fn guardrail_text(industry: Option<String>) -> Result<String> {
    match industry {
        None => Ok(guardrail::SYSTEM_PROMPT.to_string()),
        Some(i) => {
            let ind = Industry::parse(&i).ok_or_else(|| Error::from_reason(format!("unknown industry '{i}'")))?;
            Ok(format!("{}\n\n{}", guardrail::SYSTEM_PROMPT, guardrail::policy(ind)))
        }
    }
}

#[napi(object)]
pub struct Finding {
    pub word: String,
    pub start: u32,
    pub end: u32,
    pub kind: String,
}

#[napi]
pub fn check_text(text: String) -> Vec<Finding> {
    guardrail::check_text(&text)
        .into_iter()
        .map(|f| Finding { word: f.text, start: f.start as u32, end: f.end as u32, kind: if f.kind == guardrail::FindingKind::AttributedEmotion { "attributed".into() } else { "talk".into() } })
        .collect()
}
