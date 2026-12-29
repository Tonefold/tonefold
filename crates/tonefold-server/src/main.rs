
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router, transport::stdio, ErrorData, ServerHandler, ServiceExt,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use std::{path::Path, sync::Arc};
use tonefold_music::{
    cache::Engine,
    query,
    render::{self, For, KeyNotation, Options, Tier},
    Analysis,
};

use tonefold_calls::{cases, conform_cmd, hear};
mod push;

type Res = Result<String, String>;

struct Api {
    engine: Engine,
    gate: tokio::sync::Semaphore,
    hearing: hear::Hearing,
}

fn decode_hex32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 {
        return Err(format!("expected 64 hex characters (32 bytes), got {}", s.len()));
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|_| format!("not valid hex at byte {i}"))?;
    }
    Ok(out)
}

async fn pull_pack(name: &str, dest: &std::path::Path) -> Result<(), String> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return Err(format!("pack name '{name}' is not a plain alphanumeric/-/_ name"));
    }
    let registry = std::env::var("TONEFOLD_PACK_REGISTRY").map_err(|_| "set TONEFOLD_PACK_REGISTRY to the pack registry's base URL".to_string())?;
    let pubkey_hex = std::env::var("TONEFOLD_PACK_PUBKEY").map_err(|_| "set TONEFOLD_PACK_PUBKEY (64 hex chars) to the registry's publishing key".to_string())?;
    let pubkey = decode_hex32(&pubkey_hex)?;

    let bundle_json = push::fetch_bytes(&format!("{registry}/{name}.json")).await?;
    let signature = push::fetch_bytes(&format!("{registry}/{name}.json.sig")).await?;
    let _pack = tonefold_pack::bundle::verify_and_parse_bundle(&bundle_json, &signature, &pubkey).map_err(|e| format!("pack '{name}': {e:?}"))?;
    let v: serde_json::Value = serde_json::from_slice(&bundle_json).map_err(|e| e.to_string())?;
    let field = |k: &str| v.get(k).and_then(|x| x.as_str()).ok_or_else(|| format!("bundle missing '{k}'"));
    std::fs::create_dir_all(dest).map_err(|e| e.to_string())?;
    for (file, key) in [("norms.yaml", "norms"), ("percentiles.json", "percentiles"), ("situations.yaml", "situations"), ("assertions.yaml", "assertions"), ("meta.yaml", "meta")] {
        std::fs::write(dest.join(file), field(key)?).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn flag(rest: &[String], name: &str) -> Option<String> {
    rest.iter().position(|a| a == name).and_then(|i| rest.get(i + 1)).cloned()
}

fn call_args(track: String, rest: &[String]) -> Result<hear::HearArgs, String> {
    let signals = flag(rest, "--transcript").map(|p| std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))).transpose()?;
    let roles = flag(rest, "--roles").map(|r| r.split(',').map(str::to_string).collect());
    Ok(hear::HearArgs { track, signals, roles, pack: flag(rest, "--pack"), ..Default::default() })
}

fn tier(s: Option<&str>) -> Tier {
    match s { Some("brief") => Tier::Brief, Some("full") => Tier::Full, _ => Tier::Standard }
}
fn audience(s: Option<&str>) -> For {
    match s { Some("audio") => For::Audio, Some("small") => For::Small, _ => For::Text }
}

impl Api {
    fn new() -> Self {
        Self { engine: Engine::new(32), gate: tokio::sync::Semaphore::new(1), hearing: hear::Hearing::new() }
    }

    async fn load(self: &Arc<Self>, track: String) -> Result<(Arc<Analysis>, bool), String> {
        let me = self.clone();
        let _permit = self.gate.acquire().await.map_err(|e| e.to_string())?;
        tokio::task::spawn_blocking(move || me.engine.analyze(Path::new(&track)))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{e}. Check the path exists and is mp3/flac/wav/aac/ogg."))
    }

    async fn hear(self: &Arc<Self>, p: hear::HearArgs) -> Res {
        let pack = hear::resolve_pack(p.pack.as_deref(), p.pack_overlay.as_deref())?;
        let (me, q) = (self.clone(), p.clone());
        let (h, cached) = tokio::task::spawn_blocking(move || me.hearing.hear(&q)).await.map_err(|e| e.to_string())??;
        let mut out = match p.format.as_deref() {
            Some("json") => hear::render_call(&h, &pack).to_string(),
            Some("full") => hear::render_json(&h, &pack).to_string(),
            Some("otel") => hear::render_otlp(&h).to_string(),
            Some("verbose") => hear::render_text(&h, hear::lines_of(p.lines.as_deref()), cached, &pack),
            _ => hear::render_moments(&h),
        };
        if let Some(url) = &p.webhook_to {
            out += &match push::post_json(url, &hear::render_json(&h, &pack).to_string()).await {
                Ok(code) => format!("\nwebhook {url}: HTTP {code}"),
                Err(e) => format!("\nwebhook not sent: {e}"),
            };
        }
        if let Some(url) = &p.push_to {
            let body = hear::render_otlp(&h).to_string();
            out += &match push::post_json(url, &body).await {
                Ok(code) => format!("\npushed {} records to {url}: HTTP {code}", h.a.turns.len() + h.a.overlaps.len() + h.a.dead_air.len()),
                Err(e) => format!("\nnot pushed: {e}"),
            };
        }
        Ok(out)
    }

    async fn assert_call(self: &Arc<Self>, p: hear::AssertArgs) -> Result<(String, bool), String> {
        let me = self.clone();
        tokio::task::spawn_blocking(move || hear::assertions(&me.hearing, &p)).await.map_err(|e| e.to_string())?
    }

    async fn turn(self: &Arc<Self>, p: hear::TurnArgs) -> Res {
        let me = self.clone();
        let call = p.call.clone();
        let (h, _) = tokio::task::spawn_blocking(move || me.hearing.hear(&call)).await.map_err(|e| e.to_string())??;
        hear::turn_json(&h, p.turn)
    }

    async fn analyze(self: &Arc<Self>, p: AnalyzeArgs) -> Res {
        let (a, cached) = self.load(p.track).await?;
        if p.format.as_deref() == Some("json") {
            return Ok(tonefold_music::summary::summary_json(&a).to_string());
        }
        let o = Options { tier: tier(p.tier.as_deref()), audience: audience(p.audience.as_deref()), key_notation: if p.key_notation.as_deref() == Some("camelot") { KeyNotation::Camelot } else { KeyNotation::OpenKey }, max_events: p.max_events.unwrap_or(12) };
        let total: f64 = a.timings.iter().map(|t| t.1).sum();
        Ok(format!("{}\n(analysis {total:.0} ms{})", render::render(&a, &o), if cached { ", cached" } else { "" }))
    }

    async fn query(self: &Arc<Self>, p: QueryArgs) -> Res {
        let (a, _) = self.load(p.track).await?;
        let fields: Vec<&str> = p.fields.iter().flatten().map(|s| s.as_str()).collect();
        let fields = if fields.is_empty() { vec!["loud", "activity", "low", "density"] } else { fields };
        let kinds: Vec<&str> = p.kinds.iter().flatten().map(|s| s.as_str()).collect();
        Ok(match p.op.as_str() {
            "stats" => query::stats(&a, p.range.as_deref(), &fields),
            "zoom" => query::zoom(&a, p.range.as_deref().ok_or("zoom needs range, e.g. \"bars 29-36\"")?, &fields, 64),
            "events" => query::events(&a, p.range.as_deref(), &kinds),
            "where" => query::where_(&a, p.expr.as_deref().ok_or("where needs expr, e.g. \"low < -10\"")?),
            "repeats" => query::repeats(&a),
            other => return Err(format!("unknown op '{other}': use stats|zoom|events|where|repeats")),
        })
    }

    async fn compare(self: &Arc<Self>, p: CompareArgs) -> Res {
        let (a, _) = self.load(p.a).await?;
        let (b, _) = self.load(p.b).await?;
        Ok(query::compare(&a, &b, p.k.unwrap_or(4)))
    }

    async fn rank_scored(self: &Arc<Self>, reference: String, tracks: &[String]) -> Result<Vec<(usize, f64)>, String> {
        let (r, _) = self.load(reference).await?;
        let mut takes = Vec::new();
        for t in tracks {
            takes.push(self.load(t.clone()).await?.0);
        }
        let refs: Vec<&Analysis> = takes.iter().map(|a| a.as_ref()).collect();
        Ok(query::rank(&refs, &r))
    }

    async fn rank(self: &Arc<Self>, p: RankArgs) -> Res {
        let order = self.rank_scored(p.reference, &p.tracks).await?;
        Ok(order.iter().enumerate().map(|(rank, (i, d))| format!("{}. {} (distance {d:.2})", rank + 1, p.tracks[*i])).collect::<Vec<_>>().join("\n"))
    }
}

#[derive(Deserialize, JsonSchema)]
struct AnalyzeArgs {
    /// Path to an audio file on the server's disk.
    track: String,
    /// brief | standard (default) | full
    tier: Option<String>,
    /// Reader: text (default) | audio (only what audio models get wrong) | small
    #[serde(rename = "for")]
    audience: Option<String>,
    /// text (default) | json (exact values)
    format: Option<String>,
    /// open (default) | camelot
    key_notation: Option<String>,
    max_events: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
struct QueryArgs {
    track: String,
    /// stats | zoom | events | where | repeats
    op: String,
    /// e.g. "bars 33-48" (1-based, inclusive)
    range: Option<String>,
    /// columns: loud activity low mid high bright density novelty vocal
    fields: Option<Vec<String>>,
    /// for op=where: "<field> <|>|<=|>= <number>"
    expr: Option<String>,
    /// for op=events: drop, buildup, breakdown, peak, layer_in, layer_out, silence, vocal_in, vocal_out, repeat, surprise
    kinds: Option<Vec<String>>,
}

#[derive(Deserialize, JsonSchema)]
struct CompareArgs {
    a: String,
    /// reference
    b: String,
    k: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
struct RankArgs {
    tracks: Vec<String>,
    reference: String,
}

#[derive(Clone)]
struct Mcp {
    api: Arc<Api>,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl Mcp {
    fn new(api: Arc<Api>) -> Self {
        Self { api, tool_router: Self::tool_router() }
    }

    #[tool(description = "Describe how an audio file sounds: tempo/bars/key, loudness vs streaming platforms, tonal balance, groove, chords, form, events. Exact measurements are marked apart from heuristic estimates.")]
    async fn tonefold_analyze(&self, Parameters(p): Parameters<AnalyzeArgs>) -> Result<String, ErrorData> {
        self.api.analyze(p).await.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Ask a bounded question about a track by bar range: stats, zoom (per-bar rows), events, where (find ranges), repeats.")]
    async fn tonefold_query(&self, Parameters(p): Parameters<QueryArgs>) -> Result<String, ErrorData> {
        self.api.query(p).await.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Compare track a to reference b, loudness-matched: top differences by effect size.")]
    async fn tonefold_compare(&self, Parameters(p): Parameters<CompareArgs>) -> Result<String, ErrorData> {
        self.api.compare(p).await.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Rank several takes by closeness to a reference track (0 = identical).")]
    async fn tonefold_rank(&self, Parameters(p): Parameters<RankArgs>) -> Result<String, ErrorData> {
        self.api.rank(p).await.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Meaning of every field, units, word bands and what is measured vs estimated.")]
    async fn tonefold_glossary(&self) -> String {
        render::glossary().to_string()
    }

    #[tool(description = "Check a call recording. By default: one summary line, then moments to check (worst first, each with a verdict pass/fail/not_judged); format=json returns the moments and a compact record, format=verbose or full every measurement: pause before speaking, pace, pitch range (each against that speaker's own earlier turns), overlaps split into backchannels and real interruptions, agent latency, dead air, line quality, tones. Measured facts with confidence, never emotions. Needs the caller and the agent on separate channels for turn-taking; optional host signals (ASR words, vendor probabilities, trace) sharpen it.")]
    async fn tonefold_hear(&self, Parameters(p): Parameters<hear::HearArgs>) -> Result<String, ErrorData> {
        self.api.hear(p).await.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Pull one turn of a call recording as JSON with every reading, its evidence and its reason when n/a. Use turn numbers as printed in tonefold_hear lines (t6 -> 6).")]
    async fn tonefold_turn(&self, Parameters(p): Parameters<hear::TurnArgs>) -> Result<String, ErrorData> {
        self.api.turn(p).await.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Check text the agent produced for emotion words said of the caller (\"you sound frustrated\"). Returns findings with offsets. A review aid, deliberately conservative.")]
    async fn tonefold_check(&self, Parameters(p): Parameters<hear::CheckArgs>) -> String {
        hear::check(&p.text)
    }

    #[tool(description = "Run acoustic assertions on a call recording, for CI or for checking an agent after a provider change. spec: {\"checks\":[{\"id\":..., \"min\":..., \"max\":...}]}. Ids: latency_p50_s, latency_p95_s, latency_max_s, dead_air_max_s, dead_air_count, interruptions_by_caller, interruptions_by_agent, backchannels, turns, talk_share_agent, agent_clipping, agent_dropouts, agent_line_quality (0 poor, 1 fair, 2 good), echo_explained, and, given a reference recording of the same agent, agent_pace_drift_pct, agent_level_drift_db, agent_pitch_range_drift_st. Returns each check with the measured value.")]
    async fn tonefold_assert(&self, Parameters(p): Parameters<hear::AssertArgs>) -> Result<String, ErrorData> {
        self.api.assert_call(p).await.map(|r| r.0).map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Analyse one recording under several sets of host signals (different ASR, a vendor turn model, audio only) and tabulate how the backchannel/interruption counts, latency and speech-to-text trust change.")]
    async fn tonefold_replay(&self, Parameters(p): Parameters<hear::ReplayArgs>) -> Result<String, ErrorData> {
        tokio::task::spawn_blocking(move || hear::replay(&p)).await.map_err(|e| ErrorData::internal_error(e.to_string(), None))?.map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Erase a caller's stored cross-call baseline (the right to be forgotten). Returns whether one existed.")]
    async fn tonefold_forget_baseline(&self, Parameters(p): Parameters<hear::ForgetArgs>) -> Result<String, ErrorData> {
        let dir = std::env::var_os("TONEFOLD_BASELINE_DIR").map(std::path::PathBuf::from).ok_or_else(|| ErrorData::invalid_params("TONEFOLD_BASELINE_DIR is not set", None))?;
        hear::forget_baseline(&dir, &p.baseline_id).map(|d| if d { "deleted".to_string() } else { "there was no baseline for that id".to_string() }).map_err(|e| ErrorData::invalid_params(e, None))
    }

    #[tool(description = "Meaning of every field in the per-turn lines and events from tonefold_hear, and what is exact versus estimated.")]
    async fn tonefold_speech_glossary(&self) -> String {
        tonefold_speech::render::glossary()
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Mcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions("Tonefold analyses audio files by path. MUSIC: start with tonefold_analyze (tier=brief for a quick read), then tonefold_query for bar-level detail. CALLS: tonefold_hear describes how the caller sounded per turn (measured, never emotions). Values marked 'heuristic' or 'estimate' are uncalibrated.")
    }
}

mod rest {
    use super::*;
    use axum::{
        body::Bytes,
        extract::{Multipart, Query, State},
        http::{header, HeaderMap, StatusCode},
        response::{IntoResponse, Response},
        routing::{get, post},
        Router,
    };
    use std::collections::HashMap;

    type St = State<Arc<Api>>;

    const MAX_BODY: usize = 100 << 20;

    fn bad(e: String) -> Response {
        (StatusCode::UNPROCESSABLE_ENTITY, [(header::CONTENT_TYPE, "application/json")], serde_json::json!({ "detail": e }).to_string()).into_response()
    }
    fn ok(content_type: &'static str, body: String) -> Response {
        ([(header::CONTENT_TYPE, content_type)], body).into_response()
    }

    fn save(bytes: &[u8], filename: &str) -> Result<String, String> {
        if bytes.is_empty() {
            return Err("empty audio upload".into());
        }
        let ext = filename.rsplit_once('.').map_or("mp3", |x| x.1);
        let ext: String = ext.chars().filter(|c| c.is_ascii_alphanumeric()).take(5).collect();
        let p = std::env::temp_dir().join(format!("tonefold-{:016x}.{}", tonefold_music::cache::hash_bytes(bytes), if ext.is_empty() { "mp3" } else { &ext }));
        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
        Ok(p.to_string_lossy().into_owned())
    }

    async fn analyze(State(api): St, Query(q): Query<HashMap<String, String>>, headers: HeaderMap, body: Bytes) -> Response {
        let track = if let Some(p) = q.get("path") {
            p.clone()
        } else {
            let name = headers.get("x-filename").and_then(|v| v.to_str().ok()).unwrap_or("upload.mp3");
            match save(&body, name) {
                Ok(p) => p,
                Err(_) => return bad("send the audio as the request body, or ?path=<server path>".into()),
            }
        };
        let json = q.get("format").map(String::as_str) == Some("json");
        let shown = headers.get("x-filename").and_then(|v| v.to_str().ok()).map(display_name).filter(|n| !n.is_empty());
        let stored = Path::new(&track).file_stem().map(|s| s.to_string_lossy().into_owned());
        let args = AnalyzeArgs { track, tier: q.get("tier").cloned(), audience: q.get("for").cloned(), format: q.get("format").cloned(), key_notation: q.get("key").cloned(), max_events: q.get("max_events").and_then(|v| v.parse().ok()) };
        match api.analyze(args).await {
            Ok(t) => {
                let t = match (&shown, &stored) {
                    (Some(shown), Some(stored)) if q.get("path").is_none() => t.replace(stored.as_str(), shown),
                    _ => t,
                };
                ok(if json { "application/json" } else { "text/plain; charset=utf-8" }, t)
            }
            Err(e) => bad(e),
        }
    }

    fn display_name(filename: &str) -> String {
        let base = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
        let stem = base.rsplit_once('.').map_or(base, |x| x.0);
        stem.chars().filter(|c| !c.is_control() && *c != '"' && *c != '\\').take(80).collect::<String>().trim().to_string()
    }

    async fn files(mut m: Multipart) -> Result<Vec<(String, String, Vec<u8>)>, String> {
        let mut out = Vec::new();
        while let Some(f) = m.next_field().await.map_err(|e| e.to_string())? {
            let (field, name) = (f.name().unwrap_or("").to_string(), f.file_name().unwrap_or("upload.mp3").to_string());
            out.push((field, name, f.bytes().await.map_err(|e| e.to_string())?.to_vec()));
        }
        Ok(out)
    }

    async fn compare(State(api): St, Query(q): Query<HashMap<String, String>>, m: Multipart) -> Response {
        let up = match files(m).await {
            Ok(u) => u,
            Err(e) => return bad(e),
        };
        let pick = |field: &str| up.iter().find(|u| u.0 == field).ok_or(format!("missing multipart field '{field}'"));
        let paths = (|| -> Result<(String, String), String> {
            let (a, b) = (pick("file_a")?, pick("file_b")?);
            Ok((save(&a.2, &a.1)?, save(&b.2, &b.1)?))
        })();
        match paths {
            Ok((a, b)) => match api.compare(CompareArgs { a, b, k: q.get("k").and_then(|v| v.parse().ok()) }).await {
                Ok(t) => ok("text/plain; charset=utf-8", t),
                Err(e) => bad(e),
            },
            Err(e) => bad(e),
        }
    }

    async fn rank(State(api): St, m: Multipart) -> Response {
        let up = match files(m).await {
            Ok(u) => u,
            Err(e) => return bad(e),
        };
        let Some(reference) = up.iter().find(|u| u.0 == "reference") else { return bad("missing multipart field 'reference'".into()) };
        let takes: Vec<&(String, String, Vec<u8>)> = up.iter().filter(|u| u.0 == "files").collect();
        if takes.is_empty() {
            return bad("send at least one multipart field 'files'".into());
        }
        let saved = (|| -> Result<(String, Vec<String>), String> { Ok((save(&reference.2, &reference.1)?, takes.iter().map(|t| save(&t.2, &t.1)).collect::<Result<Vec<_>, _>>()?)) })();
        let (rp, tp) = match saved {
            Ok(v) => v,
            Err(e) => return bad(e),
        };
        match api.rank_scored(rp, &tp).await {
            Ok(order) => ok("application/json", serde_json::json!({ "ranking": order.iter().enumerate().map(|(rank, (i, d))| serde_json::json!({ "rank": rank + 1, "name": takes[*i].1, "distance": d })).collect::<Vec<_>>() }).to_string()),
            Err(e) => bad(e),
        }
    }

    async fn hear_route(State(api): St, Query(q): Query<HashMap<String, String>>, m: Multipart) -> Response {
        let up = match files(m).await {
            Ok(u) => u,
            Err(e) => return bad(e),
        };
        let track = match (q.get("path"), up.iter().find(|u| u.0 == "file")) {
            (Some(p), _) => p.clone(),
            (None, Some(f)) => match save(&f.2, &f.1) {
                Ok(p) => p,
                Err(e) => return bad(e),
            },
            _ => return bad("send multipart field 'file', or ?path=<server path>".into()),
        };
        let flag = |k: &str| q.get(k).map(|v| v == "true");
        let args = hear::HearArgs {
            track,
            roles: q.get("roles").map(|r| r.split(',').map(str::to_string).collect()),
            signals: up.iter().find(|u| u.0 == "signals").map(|s| String::from_utf8_lossy(&s.2).into_owned()),
            format: q.get("format").cloned(),
            lines: q.get("lines").cloned(),
            human_agent_prosody: flag("human_agent_prosody"),
            reveal_dtmf: flag("reveal_dtmf"),
            music: flag("music"),
            mono_mixed: flag("mono_mixed"),
            push_to: q.get("push_to").cloned(),
            webhook_to: q.get("webhook_to").cloned(),
            baseline_id: q.get("baseline_id").cloned(),
            cross_call_baselines: flag("cross_call_baselines"),
            pack: q.get("pack").cloned(),
            pack_overlay: q.get("pack_overlay").cloned(),
        };
        let json = matches!(args.format.as_deref(), Some("json" | "full" | "otel"));
        match api.hear(args).await {
            Ok(t) => ok(if json { "application/json" } else { "text/plain; charset=utf-8" }, t),
            Err(e) => bad(e),
        }
    }

    async fn check_route(body: String) -> Response {
        ok("application/json", hear::check(&body))
    }

    pub async fn serve(api: Arc<Api>, addr: &str) -> std::io::Result<()> {
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/glossary", get(|| async { render::glossary() }))
            .route("/analyze", post(analyze))
            .route("/compare", post(compare))
            .route("/rank", post(rank))
            .route("/hear", post(hear_route))
            .route("/check", post(check_route))
            .route("/speech-glossary", get(|| async { tonefold_speech::render::glossary() }))
            .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY))
            .with_state(api);
        let l = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("tonefold http on {addr}");
        axum::serve(l, app).await
    }
}

const HELP: &str = "tonefold: hears what happened on a voice agent's call

usage: tonefold <command>   (no command: MCP server on stdio)
  hear <call> [--verbose|--json] [--transcript t.json]   one call: the moments to check
  batch <dir>                                            a folder of calls, worst first
  save <call> [--moment <id>]                            keep a moment as a test case
  test <case dir>... --against <call> [--transcript t.json]
  assert <call> default|<spec.json> [reference]          exit 1 if a limit is broken
  card <track>                                           describe a music track
  conform | conform-batch                                check TTS output against its script
  pull-pack <name> [dest]
  http [addr]                                            REST server
  mcp                                                    MCP server on stdio
  --version, --help";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next();
    match cmd.as_deref() {
        Some("--version" | "-V" | "version") => {
            println!("tonefold {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("--help" | "-h" | "help") => {
            println!("{HELP}");
            return Ok(());
        }
        Some("http" | "card" | "assert" | "batch" | "pull-pack" | "conform" | "conform-batch" | "hear" | "save" | "test" | "mcp") => {}
        // bare `tonefold` is how MCP clients start it
        None => {}
        Some(other) => {
            eprintln!("unknown command '{other}'\n\n{HELP}");
            std::process::exit(1);
        }
    }
    let api = Arc::new(Api::new());
    match cmd.as_deref() {
        Some("http") => rest::serve(api, &args.next().unwrap_or_else(|| "127.0.0.1:8090".into())).await?,
        Some("card") => {
            let p = AnalyzeArgs { track: args.next().ok_or("usage: card <file>")?, tier: args.next(), audience: args.next(), format: None, key_notation: None, max_events: None };
            println!("{}", api.analyze(p).await?);
        }
        Some("assert") => {
            let (track, spec) = (args.next().ok_or("usage: assert <call.wav> <spec.json> [reference.wav]")?, args.next().ok_or("usage: assert <call.wav> <spec.json> [reference.wav]")?);
            let spec = if spec == "default" { tonefold_speech::checks::DEFAULT_SPEC.to_string() } else { std::fs::read_to_string(&spec).map_err(|e| format!("{spec}: {e}"))? };
            let (out, passed) = api.assert_call(hear::AssertArgs { call: hear::HearArgs { track, music: Some(false), ..Default::default() }, spec, reference: args.next() }).await?;
            println!("{out}");
            if !passed {
                std::process::exit(1);
            }
        }
        Some("batch") => {
            let dir = args.next().ok_or("usage: batch <dir> [--no-music]")?;
            let rest: Vec<String> = args.collect();
            let music = !rest.iter().any(|a| a == "--no-music");
            let out = hear::batch(&api.hearing, std::path::Path::new(&dir), music)?;
            if let Some(url) = rest.iter().position(|a| a == "--alert-to").and_then(|i| rest.get(i + 1)) {
                let high: Vec<_> = match out.get("calls") {
                    Some(tonefold_core::json::Json::Arr(c)) => c.iter().filter(|c| c.get("attention").and_then(|a| a.as_str()) == Some("high")).cloned().collect(),
                    _ => vec![],
                };
                if !high.is_empty() {
                    let body = tonefold_core::json::Json::obj([("schema", tonefold_core::json::Json::str("tonefold.alert/1")), ("calls", tonefold_core::json::Json::Arr(high))]).to_string();
                    match push::post_json(url, &body).await {
                        Ok(code) => eprintln!("alert: sent, HTTP {code}"),
                        Err(e) => eprintln!("alert: not sent: {e}"),
                    }
                }
            }
            println!("{out}");
        }
        Some("pull-pack") => {
            let name = args.next().ok_or("usage: pull-pack <name> [dest]")?;
            let dest = args.next().unwrap_or_else(|| format!("packs/{name}"));
            pull_pack(&name, std::path::Path::new(&dest)).await?;
            eprintln!("pack {name} verified and written to {dest}");
        }
        Some("conform") => {
            let rest: Vec<String> = args.collect();
            let flag = |k: &str| rest.iter().position(|a| a == k).and_then(|i| rest.get(i + 1)).cloned();
            let (script, audio, voice_baseline) = (
                flag("--script").ok_or("usage: conform --script s.txt --audio out.wav --voice-baseline ref.wav [--word-timings t.json] [--pack <dir>]")?,
                flag("--audio").ok_or("usage: conform --script s.txt --audio out.wav --voice-baseline ref.wav [--word-timings t.json] [--pack <dir>]")?,
                flag("--voice-baseline").ok_or("usage: conform --script s.txt --audio out.wav --voice-baseline ref.wav [--word-timings t.json] [--pack <dir>]")?,
            );
            let (reports, passed) = conform_cmd::run(&conform_cmd::ConformArgs { script, audio, voice_baseline, word_timings: flag("--word-timings"), pack: flag("--pack") })?;
            println!("{}", conform_cmd::report_json(&reports));
            if !passed {
                std::process::exit(1);
            }
        }
        Some("conform-batch") => {
            let manifest_path = args.next().ok_or("usage: conform-batch <manifest.json>")?;
            let body = std::fs::read_to_string(&manifest_path).map_err(|e| format!("{manifest_path}: {e}"))?;
            #[derive(serde::Deserialize)]
            struct Prompt {
                script: String,
                audio: String,
                voice_baseline: String,
                word_timings: Option<String>,
                pack: Option<String>,
            }
            let prompts: Vec<Prompt> = serde_json::from_str(&body).map_err(|e| format!("{manifest_path}: {e}"))?;
            let mut all_passed = true;
            let rows: Vec<tonefold_core::json::Json> = prompts
                .into_iter()
                .map(|p| {
                    let audio = p.audio.clone();
                    match conform_cmd::run(&conform_cmd::ConformArgs { script: p.script, audio: p.audio, voice_baseline: p.voice_baseline, word_timings: p.word_timings, pack: p.pack }) {
                        Ok((reports, passed)) => {
                            all_passed &= passed;
                            tonefold_core::json::Json::obj([("audio", tonefold_core::json::Json::str(audio)), ("result", conform_cmd::report_json(&reports))])
                        }
                        Err(e) => {
                            all_passed = false;
                            tonefold_core::json::Json::obj([("audio", tonefold_core::json::Json::str(audio)), ("error", tonefold_core::json::Json::str(e))])
                        }
                    }
                })
                .collect();
            println!("{}", tonefold_core::json::Json::Arr(rows));
            if !all_passed {
                std::process::exit(1);
            }
        }
        Some("hear") => {
            const USAGE: &str = "usage: hear <call.wav> [text|json|full|otel] [--json] [--verbose] [--transcript t.json] [--roles caller,agent] [--pack <dir>]";
            let track = args.next().ok_or(USAGE)?;
            let rest: Vec<String> = args.collect();
            let mut call = call_args(track, &rest)?;
            call.format = rest.first().filter(|a| !a.starts_with("--")).cloned();
            for (flag, format) in [("--json", "json"), ("--verbose", "verbose")] {
                if rest.iter().any(|a| a == flag) {
                    call.format = Some(format.into());
                }
            }
            println!("{}", api.hear(call).await?);
        }
        Some("save") => {
            const USAGE: &str = "usage: save <call.wav> [--moment <id>] [--out <dir>] [--transcript t.json] [--roles caller,agent] [--pack <dir>]";
            let track = args.next().ok_or(USAGE)?;
            let rest: Vec<String> = args.collect();
            let out = flag(&rest, "--out").unwrap_or_else(|| "tonefold-cases".into());
            let saved = cases::save(&api.hearing, &call_args(track, &rest)?, Path::new(&out), flag(&rest, "--moment").as_deref())?;
            if saved.is_empty() {
                println!("no moments to save");
            }
            for dir in saved {
                println!("saved {}", dir.display());
                if dir.to_string_lossy().contains("delayed_reply") {
                    println!("  to judge it: put a phrase the agent should say in \"agent_reply_contains\" in case.json, then test with --transcript");
                }
            }
        }
        Some("test") => {
            const USAGE: &str = "usage: test <case dir>... --against <recording> [--transcript t.json] [--roles caller,agent] [--json]";
            let rest: Vec<String> = args.collect();
            let cases: Vec<&String> = rest.iter().take_while(|a| !a.starts_with("--")).collect();
            let against = flag(&rest, "--against").filter(|_| !cases.is_empty()).ok_or(USAGE)?;
            let call = call_args(against, &rest)?;
            // a fail outranks a not-judged, which outranks a pass
            let mut worst = 0;
            let many = cases.len() > 1;
            for case in cases {
                let code = match cases::test(&api.hearing, Path::new(case), &call) {
                    Ok(r) => {
                        let name = if many { format!("{}: ", Path::new(case).file_name().map_or(case.as_str().into(), |n| n.to_string_lossy())) } else { String::new() };
                        println!("{}", if rest.iter().any(|a| a == "--json") { r.to_json().to_string() } else { name + &r.line() });
                        r.exit_code()
                    }
                    // a test that could not run is not a pass, and not a fail of the agent
                    Err(e) => {
                        eprintln!("not run: {e}");
                        2
                    }
                };
                if code == 1 || worst == 0 {
                    worst = code;
                }
            }
            std::process::exit(worst);
        }
        _ => {
            let s = Mcp::new(api).serve(stdio()).await?;
            s.waiting().await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod pull_pack_tests {
    use super::decode_hex32;

    #[test]
    fn decodes_64_hex_chars_to_32_bytes() {
        let hex = "0707070707070707070707070707070707070707070707070707070707070707070707070707070707070707070707070707070707070707070707070707";
        let sixty_four = "7".repeat(64);
        let got = decode_hex32(&sixty_four).unwrap();
        assert_eq!(got, [0x77; 32]);
        assert!(decode_hex32(hex).is_err(), "128 hex chars is not 32 bytes");
    }

    #[test]
    fn rejects_non_hex_characters() {
        assert!(decode_hex32(&"zz".repeat(32)).is_err());
    }
}
