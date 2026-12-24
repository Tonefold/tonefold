
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{path::Path, sync::OnceLock};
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

fn load(py: Python<'_>, track: &str) -> PyResult<std::sync::Arc<Analysis>> {
    let p = track.to_string();
    py.detach(move || engine().analyze(Path::new(&p)).map(|r| r.0)).map_err(|e| PyValueError::new_err(format!("{e}")))
}

#[pyfunction]
#[pyo3(signature = (track, tier="standard", audience="text", key_notation="open", max_events=12))]
fn analyze(py: Python<'_>, track: &str, tier: &str, audience: &str, key_notation: &str, max_events: usize) -> PyResult<String> {
    let a = load(py, track)?;
    let o = Options {
        tier: match tier { "brief" => Tier::Brief, "full" => Tier::Full, _ => Tier::Standard },
        audience: match audience { "audio" => For::Audio, "small" => For::Small, _ => For::Text },
        key_notation: if key_notation == "camelot" { KeyNotation::Camelot } else { KeyNotation::OpenKey },
        max_events,
    };
    Ok(render::render(&a, &o))
}

#[pyfunction]
#[pyo3(signature = (track, op, range=None, fields=None, expr=None, kinds=None))]
fn query_track(py: Python<'_>, track: &str, op: &str, range: Option<String>, fields: Option<Vec<String>>, expr: Option<String>, kinds: Option<Vec<String>>) -> PyResult<String> {
    let a = load(py, track)?;
    let f: Vec<String> = fields.unwrap_or_else(|| ["loud", "activity", "low", "density"].map(String::from).to_vec());
    let f: Vec<&str> = f.iter().map(|s| s.as_str()).collect();
    let k = kinds.unwrap_or_default();
    let k: Vec<&str> = k.iter().map(|s| s.as_str()).collect();
    match op {
        "stats" => Ok(query::stats(&a, range.as_deref(), &f)),
        "zoom" => Ok(query::zoom(&a, range.as_deref().ok_or_else(|| PyValueError::new_err("zoom needs range"))?, &f, 64)),
        "events" => Ok(query::events(&a, range.as_deref(), &k)),
        "where" => Ok(query::where_(&a, expr.as_deref().ok_or_else(|| PyValueError::new_err("where needs expr"))?)),
        "repeats" => Ok(query::repeats(&a)),
        other => Err(PyValueError::new_err(format!("unknown op '{other}'"))),
    }
}

#[pyfunction]
#[pyo3(signature = (a, b, k=4))]
fn compare(py: Python<'_>, a: &str, b: &str, k: usize) -> PyResult<String> {
    Ok(query::compare(&*load(py, a)?, &*load(py, b)?, k))
}

#[pyfunction]
fn rank(py: Python<'_>, tracks: Vec<String>, reference: &str) -> PyResult<Vec<(usize, f64)>> {
    let r = load(py, reference)?;
    let takes: Vec<_> = tracks.iter().map(|t| load(py, t)).collect::<PyResult<_>>()?;
    let refs: Vec<&Analysis> = takes.iter().map(|a| a.as_ref()).collect();
    Ok(query::rank(&refs, &r))
}

#[pyfunction]
fn glossary() -> &'static str {
    render::glossary()
}

use tonefold_calls::{conform_cmd, hear as calls};
use tonefold_core::guardrail;
use tonefold_speech::render as srender;

fn hearing() -> &'static calls::Hearing {
    static H: OnceLock<calls::Hearing> = OnceLock::new();
    H.get_or_init(calls::Hearing::new)
}

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

#[allow(clippy::too_many_arguments)]
fn call_args(track: &str, roles: Option<Vec<String>>, signals: Option<String>, music: bool, mono_mixed: bool, human_agent_prosody: bool, reveal_dtmf: bool, baseline_id: Option<String>, cross_call_baselines: bool, pack: Option<String>, pack_overlay: Option<String>) -> calls::HearArgs {
    calls::HearArgs {
        track: track.to_string(),
        roles,
        signals,
        music: Some(music),
        mono_mixed: Some(mono_mixed),
        human_agent_prosody: Some(human_agent_prosody),
        reveal_dtmf: Some(reveal_dtmf),
        baseline_id,
        cross_call_baselines: Some(cross_call_baselines),
        pack,
        pack_overlay,
        ..Default::default()
    }
}

#[pyfunction]
#[pyo3(signature = (track, format="text", lines="caller", roles=None, signals=None, music=true, mono_mixed=false, human_agent_prosody=false, reveal_dtmf=false, baseline_id=None, cross_call_baselines=false, pack=None, pack_overlay=None))]
#[allow(clippy::too_many_arguments)]
fn hear(py: Python<'_>, track: &str, format: &str, lines: &str, roles: Option<Vec<String>>, signals: Option<String>, music: bool, mono_mixed: bool, human_agent_prosody: bool, reveal_dtmf: bool, baseline_id: Option<String>, cross_call_baselines: bool, pack: Option<String>, pack_overlay: Option<String>) -> PyResult<String> {
    let args = call_args(track, roles, signals, music, mono_mixed, human_agent_prosody, reveal_dtmf, baseline_id, cross_call_baselines, pack, pack_overlay);
    let (format, lines) = (format.to_string(), lines.to_string());
    py.detach(move || {
        let pack = calls::resolve_pack(args.pack.as_deref(), args.pack_overlay.as_deref())?;
        let (h, cached) = hearing().hear(&args)?;
        Ok(match format.as_str() {
            "json" => calls::render_call(&h, &pack).to_string(),
            "full" => calls::render_json(&h, &pack).to_string(),
            "otel" => calls::render_otlp(&h).to_string(),
            "text" => calls::render_moments(&h),
            "verbose" => calls::render_text(&h, calls::lines_of(Some(&lines)), cached, &pack),
            other => return Err(format!("unknown format '{other}': use text, json or otel")),
        })
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (track, turn, roles=None, signals=None))]
fn turn(py: Python<'_>, track: &str, turn: usize, roles: Option<Vec<String>>, signals: Option<String>) -> PyResult<String> {
    let args = call_args(track, roles, signals, true, false, false, false, None, false, None, None);
    py.detach(move || {
        let (h, _) = hearing().hear(&args)?;
        calls::turn_json(&h, turn)
    })
    .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (track, spec="default", reference=None, roles=None))]
fn assert_call(py: Python<'_>, track: &str, spec: &str, reference: Option<String>, roles: Option<Vec<String>>) -> PyResult<(String, bool)> {
    let spec = if spec == "default" { tonefold_speech::checks::DEFAULT_SPEC.to_string() } else { spec.to_string() };
    let args = calls::AssertArgs { call: call_args(track, roles, None, false, false, false, false, None, false, None, None), spec, reference };
    py.detach(move || calls::assertions(hearing(), &args)).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (folder, music=true))]
fn batch(py: Python<'_>, folder: &str, music: bool) -> PyResult<String> {
    let folder = folder.to_string();
    py.detach(move || calls::batch(hearing(), Path::new(&folder), music).map(|j| j.to_string())).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (script, audio, voice_baseline, word_timings=None, pack=None))]
fn conform(py: Python<'_>, script: String, audio: String, voice_baseline: String, word_timings: Option<String>, pack: Option<String>) -> PyResult<(String, bool)> {
    py.detach(move || {
        let (reports, passed) = conform_cmd::run(&conform_cmd::ConformArgs { script, audio, voice_baseline, word_timings, pack })?;
        Ok((conform_cmd::report_json(&reports).to_string(), passed))
    })
    .map_err(err)
}

#[pyfunction]
fn forget_baseline(baseline_id: &str) -> PyResult<bool> {
    calls::forget_baseline(&calls::baseline_dir().map_err(err)?, baseline_id).map_err(err)
}

#[pyfunction]
fn speech_glossary() -> String {
    srender::glossary()
}

#[pyfunction]
fn check_text(text: &str) -> Vec<(String, usize, usize, String)> {
    guardrail::check_text(text)
        .into_iter()
        .map(|f| (f.text, f.start, f.end, if f.kind == guardrail::FindingKind::AttributedEmotion { "attributed".to_string() } else { "talk".to_string() }))
        .collect()
}

#[pymodule]
fn tonefold(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [wrap_pyfunction!(hear, m)?, wrap_pyfunction!(turn, m)?, wrap_pyfunction!(assert_call, m)?, wrap_pyfunction!(batch, m)?, wrap_pyfunction!(conform, m)?, wrap_pyfunction!(forget_baseline, m)?] {
        m.add_function(f)?;
    }
    m.add_function(wrap_pyfunction!(speech_glossary, m)?)?;
    m.add_function(wrap_pyfunction!(check_text, m)?)?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add_function(wrap_pyfunction!(query_track, m)?)?;
    m.add_function(wrap_pyfunction!(compare, m)?)?;
    m.add_function(wrap_pyfunction!(rank, m)?)?;
    m.add_function(wrap_pyfunction!(glossary, m)?)?;
    Ok(())
}
