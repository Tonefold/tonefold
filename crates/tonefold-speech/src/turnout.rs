
use crate::{line::LineQuality, prosody::{median_of, RawTurn}, types::Metric};
use tonefold_core::{
    compliance::{Compliance, Role},
    reading::{Confidence, Reading},
};

pub const BASE_MIN: usize = 3;
pub const BASE_WINDOW: usize = 20;
pub const MIN_SNR_DB: f64 = 8.0;
pub const MIN_VOICED: usize = 25;
pub const CLEAN_BANDWIDTH_HZ: f64 = 6000.0;
pub const CLEAN_SNR_DB: f64 = 25.0;

#[derive(Clone, Debug, Default)]
pub struct Baseline {
    pub pause: Vec<f64>,
    pub pace: Vec<f64>,
    pub range: Vec<f64>,
    pub level: Vec<f64>,
}

impl Baseline {
    pub fn to_json(&self) -> tonefold_core::json::Json {
        use tonefold_core::json::Json;
        let tail = |v: &Vec<f64>| Json::Arr(v[v.len().saturating_sub(BASE_WINDOW)..].iter().map(|x| Json::Num((x * 1e4).round() / 1e4)).collect());
        Json::obj([("pause", tail(&self.pause)), ("pace", tail(&self.pace)), ("range", tail(&self.range)), ("level", tail(&self.level))])
    }

    pub fn from_json(j: &tonefold_core::json::Json) -> Baseline {
        let get = |k: &str| -> Vec<f64> { j.get(k).and_then(tonefold_core::json::Json::as_arr).map(|a| a.iter().filter_map(|x| x.as_f64()).filter(|x| x.is_finite()).collect()).unwrap_or_default() };
        Baseline { pause: get("pause"), pace: get("pace"), range: get("range"), level: get("level") }
    }

    pub fn ready(&self) -> bool {
        self.pace.len() >= BASE_MIN || self.pause.len() >= BASE_MIN
    }

    pub fn record(&mut self, metrics: &[Metric]) {
        for m in metrics {
            if let Some(v) = m.reading.value {
                match m.reading.id {
                    "pause" => self.pause.push(v),
                    "pace" => self.pace.push(v),
                    "pitch_range" => self.range.push(v),
                    "level" => self.level.push(v),
                    _ => {}
                }
            }
        }
    }
}

fn base(hist: &[f64]) -> Option<f64> {
    median_of(hist, BASE_WINDOW, BASE_MIN)
}

fn pct(v: f64, b: Option<f64>, floor: f64) -> Option<f64> {
    b.filter(|b| b.abs() >= floor).map(|b| (v - b) / b * 100.0)
}

#[allow(clippy::too_many_arguments)]
pub fn metrics(role: Role, comp: &Compliance, raw: &RawTurn, gap_s: Option<f64>, prev_end: Option<f64>, t0: f64, line: &LineQuality, b: &Baseline) -> Vec<Metric> {
    let mut out = Vec::new();
    let ready = b.ready();
    let cap = |c: Confidence| if ready { c } else { c.min(Confidence::Medium) };

    if let Some(g) = gap_s {
        let mut r = if g < 0.0 { Reading::na("pause", "s", "started while the other party was still speaking") } else { Reading::exact("pause", g, "s") };
        if let Some(pe) = prev_end {
            r = r.at(pe.min(t0), pe.max(t0));
        }
        let vs_base = r.value.and_then(|v| base(&b.pause).map(|m| v - m));
        out.push(Metric { reading: r, vs_base });
    }

    if !comp.prosody_allowed(role) {
        for id in ["pace", "pitch_range", "level", "end_slope", "hnr"] {
            out.push(Metric { reading: Reading::na(id, "", "withheld: human-agent channel (compliance setting)"), vs_base: None });
        }
        return out;
    }

    let noisy = raw.snr_db < MIN_SNR_DB;
    out.push(match raw.syl_rate {
        Some(rate) if !noisy => {
            let mut c = line.ceiling();
            if raw.nuclei < 6 {
                c = c.min(Confidence::Medium);
            }
            if raw.snr_db < 12.0 {
                c = c.min(Confidence::Low);
            }
            Metric { reading: Reading::estimate("pace", rate, "syl/s", cap(c)).because("syllable nuclei per second of speech"), vs_base: pct(rate, base(&b.pace), 0.5) }
        }
        _ if noisy && raw.syl_rate.is_some() => Metric { reading: Reading::na("pace", "syl/s", format!("noisy line (SNR {:.0} dB)", raw.snr_db)), vs_base: None },
        _ => Metric { reading: Reading::na("pace", "syl/s", "too little speech"), vs_base: None },
    });
    out.push(match raw.range_st {
        Some(r) if raw.voiced_frames >= MIN_VOICED && !noisy => {
            let mut c = line.ceiling();
            if raw.voiced_frames < 80 {
                c = c.min(Confidence::Medium);
            }
            if raw.snr_db < 12.0 {
                c = c.min(Confidence::Low);
            }
            Metric { reading: Reading::estimate("pitch_range", r, "st", cap(c)).because("p90-p10 of voiced pitch, semitones"), vs_base: pct(r, base(&b.range), 1.0) }
        }
        Some(_) if noisy => Metric { reading: Reading::na("pitch_range", "st", format!("noisy line (SNR {:.0} dB)", raw.snr_db)), vs_base: None },
        _ => Metric { reading: Reading::na("pitch_range", "st", format!("under {:.2} s voiced", MIN_VOICED as f64 * 0.01)), vs_base: None },
    });
    if raw.speech_s > 0.0 {
        out.push(Metric { reading: Reading::exact("level", raw.level_lufs, "LUFS").because("K-weighted, ungated, relative within the call"), vs_base: base(&b.level).map(|m| raw.level_lufs - m) });
    }
    if let Some(s) = raw.end_slope_st_s.filter(|_| !noisy) {
        out.push(Metric { reading: Reading::estimate("end_slope", s, "st/s", Confidence::Medium.min(line.ceiling())).because("pitch slope over the last 500 ms"), vs_base: None });
    }
    let clean = line.bandwidth_hz.is_some_and(|w| w >= CLEAN_BANDWIDTH_HZ) && line.snr_db.is_none_or(|s| s >= CLEAN_SNR_DB);
    out.push(match raw.hnr_db {
        Some(h) if clean => Metric { reading: Reading::estimate("hnr", h, "dB", Confidence::Medium).because("harmonics-to-noise proxy from pitch periodicity"), vs_base: None },
        _ => Metric { reading: Reading::na("hnr", "dB", "narrowband or noisy line"), vs_base: None },
    });
    out
}

pub fn overall(metrics: &[Metric]) -> Confidence {
    metrics
        .iter()
        .filter(|m| matches!(m.reading.id, "pace" | "pitch_range") && !m.reading.is_na())
        .map(|m| m.reading.confidence)
        .fold(None, |a: Option<Confidence>, c| Some(a.map_or(c, |a| a.min(c))))
        .unwrap_or(Confidence::NotAvailable)
}
