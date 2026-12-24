
use std::path::Path;
use tonefold_core::json::Json;
use tonefold_speech::conform::{self, AlignedSpan, TagReport, TagVerdict};

pub struct ConformArgs {
    pub script: String,
    pub audio: String,
    pub voice_baseline: String,
    pub word_timings: Option<String>,
    pub pack: Option<String>,
}

fn read_word_timings(path: &str) -> Result<Vec<(f64, f64)>, String> {
    let body = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let v: Vec<(f64, f64)> = serde_json::from_str(&body).map_err(|e| format!("{path}: not a JSON array of [t0,t1] pairs: {e}"))?;
    Ok(v)
}

pub fn run(args: &ConformArgs) -> Result<(Vec<TagReport>, bool), String> {
    let script = std::fs::read_to_string(&args.script).map_err(|e| format!("{}: {e}", args.script))?;
    let spans = conform::parse_script(&script);
    let audio = tonefold_decode::decode_file(Path::new(&args.audio)).map_err(|e| format!("{}: {e}", args.audio))?;
    let baseline_audio = tonefold_decode::decode_file(Path::new(&args.voice_baseline)).map_err(|e| format!("{}: {e}", args.voice_baseline))?;
    let render = conform::RenderMeasurements::from_samples(&audio.planes[0], audio.rate);
    let baseline = conform::RenderMeasurements::from_samples(&baseline_audio.planes[0], baseline_audio.rate).whole();

    let total_words = spans.last().map_or(0, |s| s.word_end);
    let total_voiced_t1 = audio.planes[0].len() as f64 / audio.rate as f64;
    let word_timings = args.word_timings.as_deref().map(read_word_timings).transpose()?;
    let aligned: Vec<AlignedSpan> = conform::align(&spans, word_timings.as_deref(), 0.0, total_voiced_t1, total_words);

    let pack = crate::hear::resolve_pack(args.pack.as_deref(), None)?;
    let reports = conform::check_spans(&aligned, &render, &baseline, &pack);
    let passed = !reports.iter().any(|r| r.verdict == TagVerdict::Fail);
    Ok((reports, passed))
}

pub fn report_json(reports: &[TagReport]) -> Json {
    Json::obj([
        ("passed", Json::Bool(!reports.iter().any(|r| r.verdict == TagVerdict::Fail))),
        (
            "tags",
            Json::Arr(
                reports
                    .iter()
                    .map(|r| {
                        Json::obj([
                            ("tag", Json::str(r.tag.clone())),
                            ("t0", Json::Num(r.t0)),
                            ("t1", Json::Num(r.t1)),
                            ("align", Json::str(if r.align == conform::AlignMethod::WordTimings { "word_timings" } else { "proportional" })),
                            (
                                "verdict",
                                Json::str(match r.verdict {
                                    TagVerdict::Pass => "pass",
                                    TagVerdict::Fail => "fail",
                                    TagVerdict::NotVerifiable => "not_verifiable",
                                }),
                            ),
                            ("measured", Json::Obj(r.measured.iter().map(|(k, v)| (k.clone(), Json::Num(*v))).collect())),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}
