
use crate::{frames::Frame, prosody};

#[derive(Clone, Debug, PartialEq)]
pub struct TaggedSpan {
    pub tag: String,
    pub text: String,
    pub char_start: usize,
    pub char_end: usize,
    pub word_start: usize,
    pub word_end: usize,
}

pub fn parse_script(script: &str) -> Vec<TaggedSpan> {
    let mut spans = Vec::new();
    let mut detagged = String::new();
    let mut word_count = 0usize;
    let mut rest = script;
    if let Some(bracket) = rest.find('[') {
        let lead = &rest[..bracket];
        word_count += lead.split_whitespace().count();
        detagged.push_str(lead);
        rest = &rest[bracket..];
    } else {
        return spans;
    }
    while let Some(close) = rest.find(']') {
        let tag = rest[1..close].to_string();
        let after = &rest[close + 1..];
        let next_bracket = after.find('[');
        let body = match next_bracket {
            Some(nb) => &after[..nb],
            None => after,
        };
        let char_start = detagged.chars().count();
        let word_start = word_count;
        detagged.push_str(body);
        word_count += body.split_whitespace().count();
        spans.push(TaggedSpan { tag, text: body.to_string(), char_start, char_end: detagged.chars().count(), word_start, word_end: word_count });
        rest = match next_bracket {
            Some(nb) => &after[nb..],
            None => "",
        };
        if rest.is_empty() {
            break;
        }
    }
    spans
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignMethod {
    WordTimings,
    Proportional,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AlignedSpan {
    pub span: TaggedSpan,
    pub t0: f64,
    pub t1: f64,
    pub method: AlignMethod,
}

pub fn align(spans: &[TaggedSpan], word_timings: Option<&[(f64, f64)]>, total_voiced_t0: f64, total_voiced_t1: f64, total_words: usize) -> Vec<AlignedSpan> {
    let dur = (total_voiced_t1 - total_voiced_t0).max(0.0);
    spans
        .iter()
        .map(|span| {
            if let Some(timings) = word_timings {
                if span.word_start < span.word_end && span.word_end <= timings.len() {
                    let t0 = timings[span.word_start].0;
                    let t1 = timings[span.word_end - 1].1;
                    return AlignedSpan { span: span.clone(), t0, t1, method: AlignMethod::WordTimings };
                }
            }
            let frac = |w: usize| if total_words == 0 { 0.0 } else { w as f64 / total_words as f64 };
            let t0 = (total_voiced_t0 + dur * frac(span.word_start)).clamp(total_voiced_t0, total_voiced_t1);
            let t1 = (total_voiced_t0 + dur * frac(span.word_end)).clamp(total_voiced_t0, total_voiced_t1);
            AlignedSpan { span: span.clone(), t0, t1, method: AlignMethod::Proportional }
        })
        .collect()
}

pub struct RenderMeasurements {
    frames: Vec<Frame>,
}

impl RenderMeasurements {
    pub fn from_samples(samples: &[f32], native_rate: u32) -> Self {
        let mut front = crate::frames::Front::new(native_rate);
        front.push(samples);
        front.finish_input();
        let mut frames = Vec::new();
        while let Some(f) = front.next(f32::NEG_INFINITY) {
            frames.push(f);
        }
        Self { frames }
    }

    fn hop_range(&self, t0: f64, t1: f64) -> (usize, usize) {
        let a = ((t0 / crate::frames::HOP_S).round() as usize).min(self.frames.len());
        let b = ((t1 / crate::frames::HOP_S).round() as usize).clamp(a, self.frames.len());
        (a, b)
    }

    pub fn whole(&self) -> prosody::RawTurn {
        let n = self.frames.len() as u64;
        prosody::raw(&self.frames, &[], &[(0, n)], n)
    }

    fn span_raw(&self, t0: f64, t1: f64) -> prosody::RawTurn {
        let (a, b) = self.hop_range(t0, t1);
        let slice = &self.frames[a..b];
        let n = slice.len() as u64;
        prosody::raw(slice, &[], &[(0, n)], n)
    }

    fn nonspeech_energy_ratio(&self, t0: f64, t1: f64) -> f64 {
        const NONSPEECH_BELOW_MEAN_DB: f32 = 15.0;
        let (a, b) = self.hop_range(t0, t1);
        let slice = &self.frames[a..b];
        if slice.is_empty() {
            return 0.0;
        }
        let mean_db = slice.iter().map(|f| f.db).sum::<f32>() / slice.len() as f32;
        let hits = slice.iter().filter(|f| f.voicing < prosody::PITCH_VOICING && f.db >= mean_db - NONSPEECH_BELOW_MEAN_DB).count();
        hits as f64 / slice.len() as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagVerdict {
    Pass,
    Fail,
    NotVerifiable,
}

#[derive(Clone, Debug)]
pub struct TagReport {
    pub tag: String,
    pub t0: f64,
    pub t1: f64,
    pub align: AlignMethod,
    pub verdict: TagVerdict,
    pub measured: Vec<(String, f64)>,
}

struct TagCtx {
    level_delta_db: f64,
    hnr_delta_db: Option<f64>,
    pace_delta_pct: Option<f64>,
    pitch_range_delta_pct: Option<f64>,
    end_slope_delta: Option<f64>,
    nonspeech_energy_ratio: f64,
}

impl tonefold_pack::expr::Context for TagCtx {
    fn number(&self, field: &str) -> Option<f64> {
        match field {
            "level_delta_db" => Some(self.level_delta_db),
            "hnr_delta_db" => self.hnr_delta_db,
            "pace_delta_pct" => self.pace_delta_pct,
            "pitch_range_delta_pct" => self.pitch_range_delta_pct,
            "end_slope_delta" => self.end_slope_delta,
            "nonspeech_energy_ratio" => Some(self.nonspeech_energy_ratio),
            _ => None,
        }
    }
    fn string(&self, _: &str) -> Option<&str> {
        None
    }
}

fn pct_delta(span: Option<f64>, base: Option<f64>) -> Option<f64> {
    let (s, b) = (span?, base?);
    if b.abs() < 1e-9 {
        return None;
    }
    Some((s - b) / b * 100.0)
}

pub fn check_spans(aligned: &[AlignedSpan], render: &RenderMeasurements, baseline: &prosody::RawTurn, pack: &tonefold_pack::Pack) -> Vec<TagReport> {
    aligned
        .iter()
        .map(|a| {
            let span_raw = render.span_raw(a.t0, a.t1);
            let ctx = TagCtx {
                level_delta_db: span_raw.level_lufs - baseline.level_lufs,
                hnr_delta_db: span_raw.hnr_db.zip(baseline.hnr_db).map(|(s, b)| s - b),
                pace_delta_pct: pct_delta(span_raw.syl_rate, baseline.syl_rate),
                pitch_range_delta_pct: pct_delta(span_raw.range_st, baseline.range_st),
                end_slope_delta: span_raw.end_slope_st_s.zip(baseline.end_slope_st_s).map(|(s, b)| s - b),
                nonspeech_energy_ratio: render.nonspeech_energy_ratio(a.t0, a.t1),
            };
            let rule = pack.tts_tags.iter().find(|r| r.tag == a.span.tag);
            let verdict = match rule {
                None => TagVerdict::NotVerifiable,
                Some(r) if !r.verifiable => TagVerdict::NotVerifiable,
                Some(r) => {
                    if r.when.eval(&ctx) {
                        TagVerdict::Pass
                    } else {
                        TagVerdict::Fail
                    }
                }
            };
            let measured: Vec<(String, f64)> = [
                ("level_delta_db", Some(ctx.level_delta_db)),
                ("hnr_delta_db", ctx.hnr_delta_db),
                ("pace_delta_pct", ctx.pace_delta_pct),
                ("pitch_range_delta_pct", ctx.pitch_range_delta_pct),
                ("end_slope_delta", ctx.end_slope_delta),
                ("nonspeech_energy_ratio", Some(ctx.nonspeech_energy_ratio)),
            ]
            .into_iter()
            .filter_map(|(k, v)| v.map(|v| (k.to_string(), v)))
            .collect();
            TagReport { tag: a.span.tag.clone(), t0: a.t0, t1: a.t1, align: a.method, verdict, measured }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_spec_example() {
        let s = "[whispers] Something's coming… [sighs] I can feel it.";
        let spans = parse_script(s);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].tag, "whispers");
        assert_eq!(spans[0].text.trim(), "Something's coming…");
        assert_eq!(spans[1].tag, "sighs");
        assert_eq!(spans[1].text.trim(), "I can feel it.");
        assert_eq!(spans[0].word_start, 0);
        assert_eq!(spans[0].word_end, 2);
        assert_eq!(spans[1].word_start, 2);
        assert_eq!(spans[1].word_end, 6);
    }

    #[test]
    fn untagged_leading_text_has_no_span() {
        let spans = parse_script("Hello there. [excited] Let's go!");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].tag, "excited");
        assert_eq!(spans[0].word_start, 2);
    }

    #[test]
    fn no_tags_at_all_gives_no_spans() {
        assert_eq!(parse_script("Just plain text, nothing bracketed."), vec![]);
    }

    #[test]
    fn adjacent_tags_with_no_text_between_them_give_an_empty_span() {
        let spans = parse_script("[whispers][sighs] I can feel it.");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].text, "");
        assert_eq!(spans[1].text.trim(), "I can feel it.");
    }

    #[test]
    fn word_timings_path_uses_exact_times() {
        let spans = parse_script("[whispers] a b [sighs] c d");
        let timings = vec![(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8)];
        let aligned = align(&spans, Some(&timings), 0.0, 0.8, 4);
        assert_eq!(aligned[0].t0, 0.0);
        assert_eq!(aligned[0].t1, 0.4);
        assert_eq!(aligned[1].t0, 0.4);
        assert_eq!(aligned[1].t1, 0.8);
        assert_eq!(aligned[0].method, AlignMethod::WordTimings);
    }

    #[test]
    fn proportional_fallback_covers_first_and_last_span_without_clipping() {
        let spans = parse_script("[whispers] a b [sighs] c d e f");
        let aligned = align(&spans, None, 1.0, 7.0, 6);
        assert_eq!(aligned[0].t0, 1.0, "first span starts exactly at voiced start, not before");
        assert!((aligned[0].t1 - (1.0 + 6.0 * 2.0 / 6.0)).abs() < 1e-9);
        assert_eq!(aligned[1].t1, 7.0, "last span ends exactly at voiced end, not past it");
        assert_eq!(aligned[0].method, AlignMethod::Proportional);
    }

    #[test]
    fn falls_back_to_proportional_when_word_timings_do_not_cover_the_span() {
        let spans = parse_script("[whispers] a b [sighs] c d");
        let short_timings = vec![(0.0, 0.2), (0.2, 0.4)];
        let aligned = align(&spans, Some(&short_timings), 0.0, 0.8, 4);
        assert_eq!(aligned[0].method, AlignMethod::WordTimings);
        assert_eq!(aligned[1].method, AlignMethod::Proportional);
    }

    use crate::synth::{render, Contour, Utt, Voice};

    fn test_pack_with_tag(tag: &str, when: &str) -> tonefold_pack::Pack {
        tonefold_pack::Pack::from_sources(
            "test",
            "reply_pause:\n  agreement: 0.3\n  commitment: 0.3\n  refusal: 0.45\n  other: 0.4\ntalk_share_range: [0.0, 1.0]\n",
            "{}",
            "x:\n  when: \"pause_s >= 0.0\"\n  confidence_floor: 0.1\n",
            "latency_p95_s:\n  max: 1.0\n",
            "corpus_hash: \"t\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"t\"\n",
        )
        .unwrap()
        .with_tts_tags(&format!("{tag}:\n  when: \"{when}\"\n"))
        .unwrap()
    }

    fn one_span(tag: &str, dur: f32) -> (AlignedSpan, RenderMeasurements) {
        let span = TaggedSpan { tag: tag.to_string(), text: "x".into(), char_start: 0, char_end: 1, word_start: 0, word_end: 1 };
        let aligned = AlignedSpan { span, t0: 0.0, t1: dur as f64, method: AlignMethod::Proportional };
        (aligned, RenderMeasurements::from_samples(&render(&Voice::high(), &Utt { dur, syl_rate: 4.5, contour: Contour::Wave(4.0, 0.6), level_db: -8.0 }, 16_000, 3), 16_000))
    }

    #[test]
    fn unknown_tag_is_not_verifiable() {
        let pack = test_pack_with_tag("whispers", "level_delta_db <= -4.0");
        let (aligned, render_m) = one_span("in a french accent", 2.0);
        let baseline = RenderMeasurements::from_samples(&render(&Voice::high(), &Utt::speech(2.0), 16_000, 1), 16_000).whole();
        let reports = check_spans(&[aligned], &render_m, &baseline, &pack);
        assert_eq!(reports[0].verdict, TagVerdict::NotVerifiable);
    }

    #[test]
    fn verdict_is_relative_to_the_given_baseline_not_an_absolute_level() {
        let pack = test_pack_with_tag("quiet", "level_delta_db <= -6.0");
        let (aligned, render_m) = one_span("quiet", 2.0);

        let loud_baseline = RenderMeasurements::from_samples(&render(&Voice::high(), &Utt::speech(2.0), 16_000, 1), 16_000).whole();
        let against_loud = check_spans(&[aligned.clone()], &render_m, &loud_baseline, &pack);
        assert_eq!(against_loud[0].verdict, TagVerdict::Pass, "{:?}", against_loud[0]);

        let quiet_baseline =
            RenderMeasurements::from_samples(&render(&Voice::high(), &Utt { dur: 2.0, syl_rate: 4.5, contour: Contour::Wave(4.0, 0.6), level_db: -14.0 }, 16_000, 1), 16_000).whole();
        let against_quiet = check_spans(&[aligned], &render_m, &quiet_baseline, &pack);
        assert_eq!(against_quiet[0].verdict, TagVerdict::Fail, "{:?}", against_quiet[0]);
    }
}
