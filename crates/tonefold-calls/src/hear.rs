
use schemars::JsonSchema;
use serde::Deserialize;
use std::{path::{Path, PathBuf}, sync::Arc};
use tonefold_core::{
    adapters,
    cache::Cache,
    compliance::{Compliance, Role},
    guardrail,
    hash::hash_bytes,
    json::Json,
    reading::round,
    signals::ExternalSignals,
};
use tonefold_speech::{
    export,
    moments::{self, Moment, Verdict},
    render::{self, Lines},
    stream::analyze_planes_with,
    turnout::Baseline,
    types::{CallAnalysis, ChannelSpec, Config},
};

#[derive(Deserialize, JsonSchema, Clone, Default)]
pub struct HearArgs {
    /// Path to a call recording on the server's disk. Two channels (caller, agent) are needed to measure turn-taking
    /// and overlaps; a mono file gives the caller's own measurements only.
    pub track: String,
    /// Role of each channel in order: caller | agent | human_agent. Default: caller, agent.
    pub roles: Option<Vec<String>>,
    /// Optional host signals as a JSON string: ASR words (Deepgram / Whisper shapes or {"words":[{"text","t0","t1","channel"}]}),
    /// interrupt_prob, end_of_turn_prob, language, trace, call_end, transfer_at.
    pub signals: Option<String>,
    /// text (default: one line, then moments to check) | verbose (every turn) | json (compact, moments first) |
    /// full (every measurement) | otel
    pub format: Option<String>,
    /// caller (default: the lines an LLM wants) | all
    pub lines: Option<String>,
    /// Emit prosody for a human agent's channel (off by default; check your rules first).
    pub human_agent_prosody: Option<bool>,
    /// Include which DTMF keys were pressed (off by default: they can be PINs).
    pub reveal_dtmf: Option<bool>,
    /// Look for hold music in the gaps (default true).
    pub music: Option<bool>,
    /// The file is ONE channel with both voices on it. The voices are split by pitch, level and spectral centre into two
    /// virtual speakers. Experimental: on real phone calls about 66-81% of single-speaker frames were attributed correctly
    /// (chance is 50%); overlaps and hand-offs without a pause are not separated.
    pub mono_mixed: Option<bool>,
    /// POST the OTLP/JSON records to this http:// URL; the URL must match TONEFOLD_PUSH_ALLOW.
    pub push_to: Option<String>,
    /// POST the full analysis JSON to this http:// URL (a webhook); same allow-list.
    pub webhook_to: Option<String>,
    /// Opaque id of the caller (never a phone number) whose baseline from earlier calls should be used and updated. Needs
    /// `cross_call_baselines: true` and TONEFOLD_BASELINE_DIR.
    pub baseline_id: Option<String>,
    /// The caller's consent to keep and use a baseline across calls. Without it, no baseline is read or written.
    pub cross_call_baselines: Option<bool>,
    /// Path to a pack directory to interpret facts with (default/norms.yaml etc.). Falls back to the TONEFOLD_PACK
    /// env var, then the compiled-in default pack. Never changes `facts`, only `interpretation`.
    pub pack: Option<String>,
    /// Path to an overlay directory, merged over `pack` (or whichever pack was resolved): a customer override of
    /// individual thresholds without forking the whole pack. Only the files present in the overlay are merged in.
    pub pack_overlay: Option<String>,
}

pub fn resolve_pack(explicit: Option<&str>, overlay: Option<&str>) -> Result<tonefold_pack::Pack, String> {
    let from_dir = |path: &str, source: &str| tonefold_pack::Pack::from_dir(Path::new(path)).map_err(|e| format!("pack '{path}' ({source}): {e:?}"));
    let base = if let Some(path) = explicit {
        from_dir(path, "--pack")?
    } else if let Ok(path) = std::env::var("TONEFOLD_PACK") {
        from_dir(&path, "TONEFOLD_PACK")?
    } else {
        tonefold_speech::default_pack::get().clone()
    };
    match overlay {
        Some(path) => base.with_overlay(Path::new(path)).map_err(|e| format!("pack overlay '{path}': {e:?}")),
        None => Ok(base),
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct AssertArgs {
    #[serde(flatten)]
    pub call: HearArgs,
    /// The checks as a JSON string: {"checks":[{"id":"latency_p95_s","max":1.5}, ...]}. Ids are listed in the tool description.
    pub spec: String,
    /// A reference recording of the same agent (path), for the drift checks.
    pub reference: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Variant {
    pub name: String,
    /// Host signals for this variant (ASR words, probabilities, trace) as a JSON string; empty for audio only.
    pub signals: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct ReplayArgs {
    #[serde(flatten)]
    pub call: HearArgs,
    pub variants: Vec<Variant>,
}

#[derive(Deserialize, JsonSchema)]
pub struct ForgetArgs {
    /// The baseline id to delete from the store.
    pub baseline_id: String,
}

#[derive(Deserialize, JsonSchema)]
pub struct TurnArgs {
    #[serde(flatten)]
    pub call: HearArgs,
    /// Turn number as printed in the lines (t6 -> 6).
    pub turn: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct CheckArgs {
    /// Text produced by the agent (a reply, a log line) to check for emotion words attributed to the caller.
    pub text: String,
}

pub struct MusicSpan {
    pub ch: usize,
    pub t0: f64,
    pub t1: f64,
    pub bpm: f64,
    pub lufs: f64,
}

pub struct Heard {
    pub a: CallAnalysis,
    pub music: Vec<MusicSpan>,
    pub notes: Vec<String>,
    pub ms: f64,
    pub moments: Vec<Moment>,
    pub signals: ExternalSignals,
    pub id: String,
    pub file: String,
}

pub struct Hearing {
    cache: Cache<Heard>,
}

impl Hearing {
    pub fn new() -> Self {
        Self { cache: Cache::new(16) }
    }

    pub fn hear(&self, p: &HearArgs) -> Result<(Arc<Heard>, bool), String> {
        let bytes = std::fs::read(&p.track).map_err(|e| format!("{}: {e}", p.track))?;
        let id = hash_bytes(&bytes);
        let pack = resolve_pack(p.pack.as_deref(), p.pack_overlay.as_deref())?;
        let key = id ^ hash_bytes(format!("{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}", p.roles, p.signals, p.human_agent_prosody, p.reveal_dtmf, p.music, p.baseline_id, p.cross_call_baselines, p.mono_mixed, pack.expectations).as_bytes()).rotate_left(17);
        drop(bytes);
        self.cache.get_or_try_insert(key, || run(p).map(|h| Heard { id: format!("{id:016x}"), ..h }))
    }
}

pub fn baseline_dir() -> Result<PathBuf, String> {
    std::env::var_os("TONEFOLD_BASELINE_DIR").map(PathBuf::from).ok_or_else(|| "set TONEFOLD_BASELINE_DIR to a directory to keep baselines in".to_string())
}

pub fn baseline_path(dir: &Path, id: &str) -> PathBuf {
    let a = hash_bytes(id.as_bytes());
    let b = hash_bytes(format!("tonefold-baseline:{id}").as_bytes());
    dir.join(format!("{a:016x}{b:016x}.json"))
}

pub fn load_baseline(dir: &Path, id: &str) -> Option<Baseline> {
    let text = std::fs::read_to_string(baseline_path(dir, id)).ok()?;
    Some(Baseline::from_json(&Json::parse(&text).ok()?))
}

pub fn save_baseline(dir: &Path, id: &str, b: &Baseline) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(baseline_path(dir, id), b.to_json().to_string()).map_err(|e| e.to_string())
}

pub fn forget_baseline(dir: &Path, id: &str) -> Result<bool, String> {
    match std::fs::remove_file(baseline_path(dir, id)) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.to_string()),
    }
}

fn run(p: &HearArgs) -> Result<Heard, String> {
    let t0 = std::time::Instant::now();
    let d = tonefold_decode::decode_file(Path::new(&p.track)).map_err(|e| format!("cannot decode: {e}. Check the path exists and is wav/mp3/flac/aac/ogg."))?;
    if d.frames() == 0 {
        return Err("no audio".into());
    }
    let mut notes = Vec::new();
    let mut d = d;
    let mut mono_roles = None;
    if p.mono_mixed == Some(true) {
        if d.planes.len() != 1 {
            return Err(format!("mono_mixed needs a one-channel file; this one has {} channels, so the voices are already separate", d.planes.len()));
        }
        match tonefold_speech::mono::split(&d.planes[0], d.rate) {
            None => return Err("too little speech to separate two voices on one channel".into()),
            Some(sp) => {
                notes.push(("one channel with both voices: they were split by pitch, level and spectral centre (experimental; about 66-81% of single-speaker frames were attributed correctly on real phone calls). Overlaps and hand-offs without a pause are not separated, and which voice is the caller is not known, so both are labelled caller").to_string());
                if !sp.reliable {
                    notes.push(format!("the two voices are too alike to attribute reliably (two-humped score {:.2}, gaps {:.1} st / {:.1} dB / {:.0} Hz): treat who-spoke-when below as a guess", sp.separation, sp.gaps[0], sp.gaps[1], sp.gaps[2]));
                }
                d.planes = sp.planes;
                mono_roles = Some(vec![Role::Caller, Role::Caller]);
            }
        }
    }
    let roles: Vec<Role> = match &p.roles {
        _ if mono_roles.is_some() => mono_roles.unwrap(),
        Some(r) => r.iter().map(|s| Role::parse(s).ok_or(format!("unknown role '{s}': use caller | agent | human_agent"))).collect::<Result<_, _>>()?,
        None if d.planes.len() >= 2 => vec![Role::Caller, Role::AiAgent],
        None => vec![Role::Caller],
    };
    if roles.len() > d.planes.len() {
        return Err(format!("{} roles given but the file has {} channel(s)", roles.len(), d.planes.len()));
    }
    if roles.len() == 1 && p.mono_mixed != Some(true) {
        notes.push("one channel: pauses, pace and pitch are measured, but turn-taking, overlaps and latency need the agent on a second channel".to_string());
    }
    let mut cfg = Config::call(d.rate);
    cfg.channels = roles.iter().map(|&role| ChannelSpec { role, rate: d.rate }).collect();
    cfg.compliance = Compliance { human_agent_prosody: p.human_agent_prosody.unwrap_or(false), reveal_dtmf: p.reveal_dtmf.unwrap_or(false), ..Compliance::default() };
    if let Some(s) = &p.signals {
        cfg.signals = adapters::from_json(&Json::parse(s).map_err(|e| format!("signals is not valid JSON: {e}"))?);
    }
    let planes: Vec<Vec<f32>> = d.planes.iter().take(roles.len()).cloned().collect();
    let caller_ch = roles.iter().position(|r| *r == Role::Caller);
    let keep = p.baseline_id.as_ref().filter(|_| p.cross_call_baselines == Some(true)).zip(caller_ch);
    if p.baseline_id.is_some() && keep.is_none() {
        notes.push("a baseline_id was given without cross_call_baselines: true, so no baseline was read or written".to_string());
    }
    let mut priors: Vec<Option<Baseline>> = vec![None; roles.len()];
    let dir = if keep.is_some() { Some(baseline_dir()?) } else { None };
    if let (Some((id, ch)), Some(dir)) = (keep, &dir) {
        cfg.compliance.cross_call_baselines = true;
        priors[ch] = load_baseline(dir, id);
        if priors[ch].is_some() {
            notes.push("baseline from earlier calls in use for the caller".to_string());
        }
    }
    let expectations = resolve_pack(p.pack.as_deref(), p.pack_overlay.as_deref())?.expectations;
    let signals = cfg.signals.clone();
    let again = cfg.clone();
    let (a, ends) = analyze_planes_with(&planes, cfg, priors);
    let found = moments::find(&a, &planes, again, &expectations);
    if let (Some((id, ch)), Some(dir)) = (keep, &dir) {
        save_baseline(dir, id, &ends[ch])?;
    }
    let music = if p.music.unwrap_or(true) { hold_music(&planes, d.rate, &a) } else { vec![] };
    let file = Path::new(&p.track).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    Ok(Heard { a, music, notes, ms: t0.elapsed().as_secs_f64() * 1e3, moments: found, signals, id: String::new(), file })
}

const MIN_MUSIC_GAP_S: f64 = 8.0;
const MIN_LUFS: f64 = -50.0;
const MUSIC_WINDOW_S: f64 = 20.0;
const MIN_PULSE: f64 = 0.25;

fn quiet_of_speech(a: &CallAnalysis, ch: usize) -> Vec<(f64, f64)> {
    let mut busy: Vec<(f64, f64)> = a.segments.iter().filter(|s| s.ch == ch).map(|s| (s.t0, s.t1)).chain(a.tones.iter().filter(|t| t.ch == ch).map(|t| (t.seg.t0, t.seg.t1))).collect();
    busy.sort_by(|x, y| x.0.total_cmp(&y.0));
    let (mut out, mut at) = (vec![], 0.0f64);
    for (b0, b1) in busy.into_iter().chain(std::iter::once((a.duration_s, a.duration_s))) {
        if b0 - at >= MIN_MUSIC_GAP_S {
            out.push((at, b0));
        }
        at = at.max(b1);
    }
    out
}

pub fn music_like(slice: &[f32], rate: u32) -> Option<(f64, f64)> {
    let m = tonefold_music::analyze_planes("gap".into(), &[slice.to_vec()], rate).ok()?;
    (m.m.integrated_lufs > MIN_LUFS && m.rhythm.tempo.pulse_clarity >= MIN_PULSE).then_some((m.rhythm.tempo.bpm, m.m.integrated_lufs))
}

fn hold_music(planes: &[Vec<f32>], rate: u32, a: &CallAnalysis) -> Vec<MusicSpan> {
    let mut out = vec![];
    for (ch, plane) in planes.iter().enumerate() {
        for (t0, t1) in quiet_of_speech(a, ch) {
            let (mid, half) = (0.5 * (t0 + t1), (0.5 * (t1 - t0 - 1.0)).min(MUSIC_WINDOW_S / 2.0));
            let (s0, s1) = (((mid - half) * rate as f64) as usize, (((mid + half) * rate as f64) as usize).min(plane.len()));
            if s1 > s0 {
                if let Some((bpm, lufs)) = music_like(&plane[s0..s1], rate) {
                    out.push(MusicSpan { ch, t0, t1, bpm, lufs });
                }
            }
        }
    }
    out
}

fn summary_of(h: &Heard) -> tonefold_speech::summary::Summary {
    tonefold_speech::summary::summarize(&h.a, h.music.iter().map(|m| m.t1 - m.t0).sum())
}

pub fn render_text(h: &Heard, which: Lines, cached: bool, pack: &tonefold_pack::Pack) -> String {
    let sm = summary_of(h);
    let mut s = format!("verdict: {} [attention {}]\n", sm.headline, sm.attention.word());
    for r in &sm.reasons {
        s += &format!("why: {}{}\n", r.text, if r.invisible_to_text { " (audio only)" } else { "" });
    }
    for n in &h.notes {
        s += &format!("note: {n}\n");
    }
    s += &render::transcript(&h.a, which, pack);
    for m in &h.music {
        let who = h.a.channels.get(m.ch).map_or("?", |c| c.role.name());
        s += &format!("[event] music-like audio on the {who} channel {:.0}s-{:.0}s (about {:.0} BPM, {:.0} LUFS): hold music, if this is a hold\n", m.t0, m.t1, m.bpm, m.lufs);
    }
    s += &format!("pack: {}\n", pack.id());
    s + &format!("(analysis {:.0} ms{})", h.ms, if cached { ", cached" } else { "" })
}

pub fn render_json(h: &Heard, pack: &tonefold_pack::Pack) -> Json {
    let facts = export::facts_json(&h.a);
    let situations: Vec<Json> = h
        .a
        .turns
        .iter()
        .filter_map(|t| t.surprise.as_ref().map(|s| (t.index, s)))
        .flat_map(|(idx, s)| tonefold_speech::interpret::situations(s, pack).into_iter().map(move |sit| (idx, sit)))
        .map(|(idx, sit)| Json::obj([("turn", Json::Num(idx as f64 + 1.0)), ("name", Json::str(sit.name)), ("confidence", Json::str(sit.confidence.word()))]))
        .collect();
    let mut j = Json::obj([
        ("facts", facts),
        ("interpretation", Json::obj([("pack", Json::str(pack.id())), ("corpus_hash", Json::str(pack.meta.corpus_hash.clone())), ("situations", Json::Arr(situations))])),
    ]);
    if let Json::Obj(o) = &mut j {
        o.push(("summary".into(), export::summary_json(&summary_of(h))));
        o.push(("notes".into(), Json::Arr(h.notes.iter().map(|n| Json::str(n.clone())).collect())));
        o.push((
            "music_like".into(),
            Json::Arr(h.music.iter().map(|m| Json::obj([("channel", Json::Num(m.ch as f64)), ("start_s", Json::Num(m.t0)), ("end_s", Json::Num(m.t1)), ("bpm", Json::Num(m.bpm.round())), ("lufs", Json::Num((m.lufs * 10.0).round() / 10.0))])).collect()),
        ));
    }
    j
}

fn clock(s: f64) -> String {
    let t = s.max(0.0) as u64;
    format!("{}:{:02}", t / 60, t % 60)
}

pub fn render_moments(h: &Heard) -> String {
    let open: Vec<&Moment> = h.moments.iter().filter(|m| m.verdict != Verdict::Pass).collect();
    let mut head = vec![format!("call {}", clock(h.a.duration_s))];
    if let Some(why) = h.a.unsupported {
        head.push(format!("turn-taking not supported: {why}"));
    } else {
        if h.a.reversed {
            head.push("channels look reversed (if channel 0 is the agent, use --roles agent,caller)".into());
        }
        head.push(match open.len() {
            0 => "nothing to check".into(),
            1 => "1 moment to check".into(),
            n => format!("{n} moments to check"),
        });
    }
    let mut s = head.join(" | ");
    for m in open {
        let n = |k: &str| m.evidence.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let usual = if m.evidence.get("baseline").and_then(Json::as_str) == Some("default") { "not known yet".into() } else { format!("{:.1}s", n("usual_gap_s")) };
        let verdict = m.verdict.word().replace('_', " ").to_uppercase();
        s += &format!("\n{}  {}  caller took {:.1}s to answer   {verdict}", clock(m.start), m.kind, n("gap_s"));
        if m.verdict == Verdict::Fail {
            s += &format!("\n      why: {}", m.reason);
        }
        s += "\n      check: if they agreed, did the agent confirm before going on?";
        s += &format!("\n      confidence: {} | caller's usual gap: {usual}", m.confidence);
    }
    s
}

fn prune(j: Json) -> Option<Json> {
    match j {
        Json::Null => None,
        Json::Arr(a) => Some(a.into_iter().filter_map(prune).collect::<Vec<_>>()).filter(|a| !a.is_empty()).map(Json::Arr),
        Json::Obj(o) => Some(o.into_iter().filter_map(|(k, v)| prune(v).map(|v| (k, v))).collect::<Vec<_>>()).filter(|o| !o.is_empty()).map(Json::Obj),
        other => Some(other),
    }
}

pub fn render_call(h: &Heard, pack: &tonefold_pack::Pack) -> Json {
    let num = |v: f64| Json::Num(round(v, 2));
    let at = |v: usize| Json::Num(v as f64);
    let mut lat: Vec<f64> = h.a.turns.iter().filter_map(|t| t.latency.as_ref().map(|l| l.gap_s)).collect();
    lat.sort_by(f64::total_cmp);
    let latency = if lat.is_empty() {
        Json::Null
    } else {
        let p = |q: f64| num(lat[((q * lat.len() as f64).ceil() as usize).clamp(1, lat.len()) - 1]);
        Json::obj([("agent_s", Json::obj([("count", at(lat.len())), ("p50", p(0.5)), ("p95", p(0.95)), ("max", p(1.0))]))])
    };
    let turns = h.a.turns.iter().map(|t| {
        let count = |n: usize| if n == 0 { Json::Null } else { at(n) };
        Json::obj([
            ("turn", at(t.index + 1)),
            ("role", Json::str(t.role.name())),
            ("start_s", num(t.t0)),
            ("end_s", num(t.t1)),
            ("gap_s", t.gap_s.map_or(Json::Null, num)),
            ("overlaps", count(t.overlaps)),
            ("overlapped", count(t.overlapped)),
            ("text", moments::said(&h.signals, t.ch, t.t0, t.t1).map_or(Json::Null, Json::Str)),
        ])
    });
    let overlaps = h.a.overlaps.iter().map(|o| {
        Json::obj([
            ("turn", at(o.turn + 1)),
            ("by_turn", o.by_turn.map_or(Json::Null, |i| at(i + 1))),
            ("by", Json::str(o.overlapper_role.name())),
            ("class", Json::str(o.class.name())),
            ("start_s", num(o.t0)),
            ("end_s", num(o.t1)),
            ("confidence", Json::str(o.confidence.word())),
        ])
    });
    let situations = h.a.turns.iter().filter_map(|t| t.surprise.as_ref().map(|s| (t.index, s))).flat_map(|(i, s)| {
        tonefold_speech::interpret::situations(s, pack).into_iter().map(move |x| Json::obj([("turn", at(i + 1)), ("name", Json::str(x.name)), ("confidence", Json::str(x.confidence.word()))]))
    });
    let strings = |v: &[String]| Json::Arr(v.iter().map(|s| Json::str(s.clone())).collect());
    let sm = summary_of(h);
    let j = Json::obj([
        ("schema", Json::str("tonefold.call/2")),
        ("call", Json::obj([("id", Json::str(h.id.clone())), ("file", Json::str(h.file.clone())), ("duration_s", num(h.a.duration_s)), ("channels", at(h.a.channels.len()))])),
        ("moments", Json::Arr(h.moments.iter().map(Moment::to_json).collect())),
        ("unsupported", h.a.unsupported.map_or(Json::Null, Json::str)),
        ("warnings", strings(&h.a.warnings)),
        ("notes", strings(&h.notes)),
        ("latency", latency),
        ("summary", Json::obj([("headline", Json::str(sm.headline)), ("attention", Json::str(sm.attention.word())), ("reach", Json::str(sm.reach.kind))])),
        ("turns", Json::Arr(turns.collect())),
        ("overlaps", Json::Arr(overlaps.collect())),
        ("dead_air", Json::Arr(h.a.dead_air.iter().map(|d| Json::obj([("start_s", num(d.t0)), ("end_s", num(d.t1))])).collect())),
        ("situations", Json::Arr(situations.collect())),
        ("pack", Json::str(pack.id())),
    ]);
    prune(j).unwrap_or(Json::Null)
}

pub fn call_row(name: &str, h: &Heard) -> Json {
    let sm = summary_of(h);
    let mut j = export::summary_json(&sm);
    if let Json::Obj(o) = &mut j {
        o.insert(0, ("call".into(), Json::str(name)));
        o.insert(1, ("duration_s".into(), Json::Num(h.a.duration_s.round())));
        let why: Vec<Json> = sm.reasons.iter().map(|r| Json::str(r.text.clone())).collect();
        o.push(("why_here".into(), Json::Arr(why)));
        o.push(("invisible_to_text".into(), Json::Num(sm.reasons.iter().filter(|r| r.invisible_to_text).count() as f64)));
        let num = |v: Option<f64>| v.map_or(Json::Null, |x| Json::Num((x * 100.0).round() / 100.0));
        let lines = h.a.channels.iter().map(|c| Json::obj([("role", Json::str(c.role.name())), ("verdict", Json::str(c.line.verdict.word())), ("stt_verdict", Json::str(c.line.stt_verdict.word())), ("bandwidth_hz", num(c.line.bandwidth_hz)), ("snr_db", num(c.line.snr_db)), ("clipped_share", Json::Num(c.line.clipped_share)), ("dropouts", Json::Num(c.line.dropouts as f64))])).collect();
        o.push(("line".into(), Json::Arr(lines)));
    }
    j
}

pub fn batch(hearing: &Hearing, dir: &Path, music: bool) -> Result<Json, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| matches!(x.to_str(), Some("wav" | "mp3" | "flac" | "ogg" | "m4a")))).collect();
    files.sort();
    let mut rows: Vec<(u8, usize, Json)> = Vec::new();
    let (mut distrust, mut caution, mut narrow, mut agent_audio) = (0, 0, 0, 0);
    let mut reach: std::collections::BTreeMap<&'static str, usize> = Default::default();
    let mut failed = vec![];
    for f in &files {
        let name = f.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let args = HearArgs { track: f.to_string_lossy().into_owned(), music: Some(music), ..Default::default() };
        match hearing.hear(&args) {
            Ok((h, _)) => {
                let sm = summary_of(&h);
                match sm.trust.level {
                    "distrust" => distrust += 1,
                    "caution" => caution += 1,
                    _ => {}
                }
                narrow += sm.trust.narrowband as usize;
                agent_audio += sm.reasons.iter().any(|r| r.id == "agent_audio") as usize;
                *reach.entry(sm.reach.kind).or_default() += 1;
                rows.push((sm.attention as u8, sm.reasons.len(), call_row(&name, &h)));
            }
            Err(e) => failed.push(Json::obj([("call", Json::str(name)), ("error", Json::str(e))])),
        }
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let total = rows.len();
    Ok(Json::obj([
        ("schema", Json::str("tonefold.calls/1")),
        (
            "report",
            Json::obj([
                ("calls", Json::Num(total as f64)),
                ("transcript_distrust", Json::Num(distrust as f64)),
                ("transcript_caution", Json::Num(caution as f64)),
                ("narrowband", Json::Num(narrow as f64)),
                ("agent_audio_flagged", Json::Num(agent_audio as f64)),
                ("reach", Json::Obj(reach.into_iter().map(|(k, v)| (k.to_string(), Json::Num(v as f64))).collect())),
            ]),
        ),
        ("calls", Json::Arr(rows.into_iter().map(|r| r.2).collect())),
        ("failed", Json::Arr(failed)),
    ]))
}

pub fn render_otlp(h: &Heard) -> Json {
    export::otlp_logs(export::otel_records(&h.a, 0))
}

pub fn assertions(hearing: &Hearing, p: &AssertArgs) -> Result<(String, bool), String> {
    let (h, _) = hearing.hear(&p.call)?;
    let spec = Json::parse(&p.spec).map_err(|e| format!("spec is not valid JSON: {e}"))?;
    let reference = match &p.reference {
        Some(path) => Some(hearing.hear(&HearArgs { track: path.clone(), roles: p.call.roles.clone(), music: Some(false), ..Default::default() })?.0),
        None => None,
    };
    let results = tonefold_speech::checks::run(&h.a, &spec, reference.as_ref().map(|r| &r.a))?;
    let passed = results.iter().all(|r| r.ok);
    Ok((tonefold_speech::checks::to_json(&results).to_string(), passed))
}

pub fn replay(p: &ReplayArgs) -> Result<String, String> {
    let d = tonefold_decode::decode_file(Path::new(&p.call.track)).map_err(|e| format!("cannot decode: {e}"))?;
    let roles: Vec<Role> = match &p.call.roles {
        Some(r) => r.iter().map(|s| Role::parse(s).ok_or(format!("unknown role '{s}'"))).collect::<Result<_, _>>()?,
        None if d.planes.len() >= 2 => vec![Role::Caller, Role::AiAgent],
        None => vec![Role::Caller],
    };
    let mut cfg = Config::call(d.rate);
    cfg.channels = roles.iter().map(|&role| ChannelSpec { role, rate: d.rate }).collect();
    let planes: Vec<Vec<f32>> = d.planes.iter().take(roles.len()).cloned().collect();
    let mut variants = Vec::new();
    for v in &p.variants {
        let sig = match v.signals.as_deref().filter(|s| !s.trim().is_empty()) {
            Some(s) => adapters::from_json(&Json::parse(s).map_err(|e| format!("variant '{}': signals is not valid JSON: {e}", v.name))?),
            None => Default::default(),
        };
        variants.push((v.name.clone(), sig));
    }
    Ok(tonefold_speech::checks::replay_table(&tonefold_speech::checks::replay(&planes, &cfg, &variants)))
}

pub fn lines_of(s: Option<&str>) -> Lines {
    if s == Some("all") {
        Lines::All
    } else {
        Lines::CallerOnly
    }
}

pub fn turn_json(h: &Heard, n: usize) -> Result<String, String> {
    let all = export::to_json(&h.a);
    let turns = all.get("turns").and_then(Json::as_arr).ok_or("no turns")?;
    let t = turns.get(n.wrapping_sub(1)).ok_or_else(|| format!("turn {n} does not exist; the call has {} turns", turns.len()))?;
    let line = h.a.turns.get(n - 1).map(render::turn_line).unwrap_or_default();
    Ok(Json::obj([("line", Json::str(line)), ("turn", t.clone())]).to_string())
}

pub fn check(text: &str) -> String {
    let f = guardrail::check_text(text);
    Json::obj([
        ("clean", Json::Bool(f.is_empty())),
        (
            "findings",
            Json::Arr(
                f.iter()
                    .map(|x| {
                        Json::obj([
                            ("word", Json::str(x.text.clone())),
                            ("start", Json::Num(x.start as f64)),
                            ("end", Json::Num(x.end as f64)),
                            ("kind", Json::str(if x.kind == guardrail::FindingKind::AttributedEmotion { "emotion attributed to the caller" } else { "talks about emotion or mood" })),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonefold_speech::synth::*;

    fn minimal_pack_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tonefold-pack-{}-{}", std::process::id(), line!()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("norms.yaml"), "reply_pause:\n  agreement: 9.9\n  commitment: 9.9\n  refusal: 9.9\n  other: 9.9\ntalk_share_range: [0.0, 1.0]\n").unwrap();
        std::fs::write(dir.join("percentiles.json"), "{}").unwrap();
        std::fs::write(dir.join("situations.yaml"), "x:\n  when: \"pause_s >= 0.0\"\n  confidence_floor: 0.1\n").unwrap();
        std::fs::write(dir.join("assertions.yaml"), "latency_p95_s:\n  max: 1.0\n").unwrap();
        std::fs::write(dir.join("meta.yaml"), "corpus_hash: \"custom\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"custom\"\n").unwrap();
        dir
    }

    #[test]
    fn resolve_pack_explicit_path_wins() {
        let dir = minimal_pack_dir();
        let pack = resolve_pack(Some(dir.to_str().unwrap()), None).unwrap();
        assert_eq!(pack.meta.corpus_hash, "custom");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_pack_applies_an_overlay_without_forking_the_base_pack() {
        let overlay_dir = std::env::temp_dir().join(format!("tonefold-overlay-{}-{}", std::process::id(), line!()));
        std::fs::create_dir_all(&overlay_dir).unwrap();
        std::fs::write(overlay_dir.join("meta.yaml"), "corpus_hash: \"overlaid\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"2026-11\"\n").unwrap();
        let pack = resolve_pack(None, Some(overlay_dir.to_str().unwrap())).unwrap();
        assert_eq!(pack.name, "default", "overlay changes thresholds, not the base pack's identity");
        assert_eq!(pack.meta.corpus_hash, "overlaid");
        let _ = std::fs::remove_dir_all(&overlay_dir);
    }

    #[test]
    fn resolve_pack_falls_back_to_the_compiled_in_default() {
        let pack = resolve_pack(None, None).unwrap();
        assert_eq!(pack.name, "default");
    }

    #[test]
    fn render_json_wraps_facts_and_interpretation_and_facts_stay_pack_invariant() {
        let track = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/demo/late-yes.mp3");
        let h = run(&HearArgs { track: track.to_string_lossy().into_owned(), music: Some(false), ..Default::default() }).unwrap();
        let default_pack = resolve_pack(None, None).unwrap();
        let default_out = render_json(&h, &default_pack);
        let facts = default_out.get("facts").cloned();
        assert!(facts.is_some(), "{default_out}");
        let interp = default_out.get("interpretation").expect("interpretation key");
        assert_eq!(interp.get("pack").and_then(Json::as_str), Some("default@2026-11"));

        let dir = minimal_pack_dir();
        let alt_pack = resolve_pack(Some(dir.to_str().unwrap()), None).unwrap();
        let alt_out = render_json(&h, &alt_pack);
        let alt_interp = alt_out.get("interpretation").unwrap();
        assert_ne!(alt_interp.get("pack").and_then(Json::as_str), Some("default@2026-11"));
        assert_eq!(alt_interp.get("corpus_hash").and_then(Json::as_str), Some("custom"));
        assert_eq!(alt_out.get("facts"), facts.as_ref(), "facts must not move when only the pack changes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_pack_bad_path_is_a_clear_error_not_a_silent_default() {
        let err = resolve_pack(Some("/no/such/pack/dir"), None).unwrap_err();
        assert!(err.contains("--pack"), "{err}");
    }

    #[test]
    fn baselines_are_stored_by_hashed_id_and_can_be_erased() {
        let dir = std::env::temp_dir().join(format!("tonefold-bl-{}", std::process::id()));
        let b = Baseline { pause: vec![0.8, 0.9, 1.0], pace: vec![4.0, 4.2, 4.1], range: vec![6.0, 7.0, 6.5], level: vec![-30.0, -31.0, -29.0] };
        assert!(load_baseline(&dir, "caller-1").is_none());
        save_baseline(&dir, "caller-1", &b).unwrap();
        let back = load_baseline(&dir, "caller-1").unwrap();
        assert!(back.ready() && back.pace == b.pace);
        assert!(load_baseline(&dir, "caller-2").is_none(), "another id sees nothing");
        let evil = baseline_path(&dir, "../../etc/passwd");
        assert!(evil.starts_with(&dir) && !evil.to_string_lossy().contains("passwd"));
        assert_eq!(forget_baseline(&dir, "caller-1"), Ok(true));
        assert_eq!(forget_baseline(&dir, "caller-1"), Ok(false));
        assert!(load_baseline(&dir, "caller-1").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn check_roundtrip() {
        let c = Json::parse(&check("You sound frustrated with this.")).unwrap();
        assert_eq!(c.get("clean"), Some(&Json::Bool(false)));
        assert_eq!(Json::parse(&check("Happy to help.")).unwrap().get("clean"), Some(&Json::Bool(true)));
    }

    #[test]
    fn quiet_stretches_exclude_speech_and_tones() {
        let says = [Say { ch: 0, t0: 1.0, voice: Voice::low(), utt: Utt::speech(2.0) }, Say { ch: 0, t0: 20.0, voice: Voice::low(), utt: Utt::speech(2.0) }];
        let c = build_call(16000, 24.0, 1, &says, Some(-62.0), 1);
        let mut cfg = Config::call(16000);
        cfg.channels.truncate(1);
        let a = tonefold_speech::stream::analyze_planes(&c.planes, cfg);
        let g = quiet_of_speech(&a, 0);
        assert_eq!(g.len(), 1, "{g:?}");
        assert!((g[0].0 - 3.0).abs() < 0.3 && (g[0].1 - 20.0).abs() < 0.3);
    }

    #[test]
    fn music_check_separates_music_from_noise_and_silence() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
        let mut tracks: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "mp3")).collect();
        tracks.sort();
        let mut hits = 0;
        for t in &tracks {
            let d = tonefold_decode::decode_file(t).unwrap();
            let mono = tonefold_dsp::pyramid::mono(&d.planes);
            let slice = &mono[(5.0 * d.rate as f64) as usize..(25.0 * d.rate as f64) as usize];
            if music_like(slice, d.rate).is_some() {
                hits += 1;
            }
        }
        eprintln!("music-like: {hits}/{} sample tracks", tracks.len());
        assert!(tracks.is_empty() || hits as f64 / tracks.len() as f64 >= 0.8, "only {hits}/{} sample tracks read as music", tracks.len());
        let noise = white(16000 * 20, -35.0, 3);
        assert!(music_like(&noise, 16000).is_none(), "white noise at -35 dBFS");
        assert!(music_like(&vec![0.0; 16000 * 20], 16000).is_none(), "silence");
        let tone: Vec<f32> = (0..16000 * 20).map(|i| 0.1 * libm_sin(i)).collect();
        assert!(music_like(&tone, 16000).is_none(), "a steady tone");
        let room = white(16000 * 20, -52.0, 9);
        assert!(music_like(&room, 16000).is_none(), "room tone");
    }

    fn libm_sin(i: usize) -> f32 {
        (2.0 * std::f64::consts::PI * 425.0 * i as f64 / 16000.0).sin() as f32
    }
}
