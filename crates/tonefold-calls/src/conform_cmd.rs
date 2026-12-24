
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

#[cfg(test)]
mod tests {
    use super::*;
    use tonefold_speech::synth::{render, Contour, Utt, Voice};

    fn write_wav(path: &std::path::Path, samples: &[f32], rate: u32) {
        let data_len = samples.len() * 2;
        let mut buf = Vec::with_capacity(44 + data_len);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&rate.to_le_bytes());
        buf.extend_from_slice(&(rate * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&(data_len as u32).to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    struct Scratch(std::path::PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("tonefold-conform-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self, name: &str) -> std::path::PathBuf {
            self.0.join(name)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_prompt(dir: &Scratch, script_body: &str, utt: Utt, seed: u64) -> (String, String, String) {
        let script_path = dir.path("script.txt");
        std::fs::write(&script_path, script_body).unwrap();
        let baseline_path = dir.path("baseline.wav");
        write_wav(&baseline_path, &render(&Voice::high(), &Utt::speech(2.0), 16_000, seed), 16_000);
        let audio_path = dir.path("render.wav");
        write_wav(&audio_path, &render(&Voice::high(), &utt, 16_000, seed), 16_000);
        (script_path.to_string_lossy().into_owned(), audio_path.to_string_lossy().into_owned(), baseline_path.to_string_lossy().into_owned())
    }

    fn tired_utt() -> Utt {
        Utt { dur: 2.0, syl_rate: 2.6, contour: Contour::Wave(0.8, 0.6), level_db: 0.0 }
    }

    #[test]
    fn single_conform_reports_measured_values_per_tag() {
        let dir = Scratch::new("single");
        let (script, audio, voice_baseline) = write_prompt(&dir, "[tired] a slow flat line", tired_utt(), 11);
        let (reports, passed) = run(&ConformArgs { script, audio, voice_baseline, word_timings: None, pack: None }).unwrap();
        assert_eq!(reports.len(), 1);
        assert!(reports[0].measured.iter().any(|(k, _)| k == "pace_delta_pct"), "{:?}", reports[0].measured);
        assert!(passed, "{:?}", reports[0]);
    }

    #[test]
    fn batch_exits_nonzero_if_any_prompt_fails() {
        let ok1 = Scratch::new("ok1");
        let ok2 = Scratch::new("ok2");
        let bad = Scratch::new("bad");
        let (s1, a1, b1) = write_prompt(&ok1, "[tired] a slow flat line", tired_utt(), 1);
        let (s2, a2, b2) = write_prompt(&ok2, "[tired] another slow flat line", tired_utt(), 2);
        let (s3, a3, b3) = write_prompt(&bad, "[shouts] this should fail", Utt::speech(2.0), 3);
        let results: Vec<bool> = [(s1, a1, b1), (s2, a2, b2), (s3, a3, b3)]
            .into_iter()
            .map(|(script, audio, voice_baseline)| run(&ConformArgs { script, audio, voice_baseline, word_timings: None, pack: None }).unwrap().1)
            .collect();
        let all_passed = results.iter().all(|&p| p);
        assert!(!all_passed, "the batch must report failure when any one prompt fails: {results:?}");
        assert!(results[0] && results[1], "the two tired prompts should each pass on their own: {results:?}");
    }
}
