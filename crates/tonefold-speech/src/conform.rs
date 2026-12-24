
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
