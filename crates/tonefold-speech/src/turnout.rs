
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::line::Verdict;

    fn line(v: Verdict, bw: f64, snr: f64) -> LineQuality {
        LineQuality { native_rate: 16000, speech_s: 30.0, bandwidth_hz: Some(bw), noise_dbfs: Some(-60.0), snr_db: Some(snr), clipped_share: 0.0, dropouts: 0, dropout_s: 0.0, verdict: v, stt_verdict: v, reasons: vec![] }
    }
    fn raw() -> RawTurn {
        RawTurn { speech_s: 3.0, nuclei: 14, syl_rate: Some(4.5), voiced_frames: 150, f0_median_hz: Some(120.0), range_st: Some(6.0), end_slope_st_s: Some(-5.0), level_lufs: -30.0, hnr_db: Some(18.0), snr_db: 30.0 }
    }
    fn get<'a>(m: &'a [Metric], id: &str) -> &'a Metric {
        m.iter().find(|x| x.reading.id == id).unwrap()
    }

    #[test]
    fn a_baseline_survives_a_round_trip_and_keeps_only_the_recent_window() {
        let b = Baseline { pause: (0..50).map(|x| x as f64).collect(), pace: vec![4.0, 4.5, 5.0], range: vec![], level: vec![-30.0] };
        let j = b.to_json();
        let back = Baseline::from_json(&tonefold_core::json::Json::parse(&j.to_string()).unwrap());
        assert_eq!(back.pause.len(), BASE_WINDOW);
        assert_eq!(back.pause[0], 30.0);
        assert!(back.ready() && back.pace == b.pace);
        assert!(!Baseline::from_json(&tonefold_core::json::Json::parse("{}").unwrap()).ready());
    }

    #[test]
    fn baseline_warms_then_measures_distance() {
        let comp = Compliance::default();
        let good = line(Verdict::Good, 7500.0, 35.0);
        let mut b = Baseline::default();
        let m = metrics(Role::Caller, &comp, &raw(), Some(0.8), Some(5.0), 5.8, &good, &b);
        assert!(get(&m, "pace").vs_base.is_none() && get(&m, "pace").reading.confidence == Confidence::Medium, "cold baseline caps confidence");
        for _ in 0..3 {
            b.record(&metrics(Role::Caller, &comp, &raw(), Some(0.8), Some(5.0), 5.8, &good, &b));
        }
        assert!(b.ready());
        let slow = RawTurn { syl_rate: Some(2.9), range_st: Some(2.0), level_lufs: -38.0, ..raw() };
        let m = metrics(Role::Caller, &comp, &slow, Some(2.0), Some(10.0), 12.0, &good, &b);
        assert!((get(&m, "pace").vs_base.unwrap() - (2.9 - 4.5) / 4.5 * 100.0).abs() < 1e-9);
        assert!((get(&m, "pitch_range").vs_base.unwrap() - (2.0 - 6.0) / 6.0 * 100.0).abs() < 1e-9);
        assert!((get(&m, "pause").vs_base.unwrap() - 1.2).abs() < 1e-9, "pause 2.0 s vs 0.8 s baseline");
        assert!((get(&m, "level").vs_base.unwrap() + 8.0).abs() < 1e-9);
        assert_eq!(get(&m, "pace").reading.confidence, Confidence::High);
        assert_eq!(overall(&m), Confidence::High);
    }

    #[test]
    fn human_agent_prosody_is_withheld_but_timing_is_not() {
        let comp = Compliance::default();
        let m = metrics(Role::HumanAgent, &comp, &raw(), Some(1.4), Some(1.0), 2.4, &line(Verdict::Good, 7500.0, 35.0), &Baseline::default());
        assert!(!get(&m, "pause").reading.is_na());
        for id in ["pace", "pitch_range", "level", "end_slope", "hnr"] {
            assert!(get(&m, id).reading.is_na() && get(&m, id).reading.note.contains("compliance"), "{id}");
        }
        let on = Compliance { human_agent_prosody: true, ..Compliance::default() };
        let m = metrics(Role::HumanAgent, &on, &raw(), Some(1.4), Some(1.0), 2.4, &line(Verdict::Good, 7500.0, 35.0), &Baseline::default());
        assert!(!get(&m, "pace").reading.is_na());
    }

    #[test]
    fn bad_audio_renders_na_with_a_reason_not_a_guess() {
        let comp = Compliance::default();
        let phone = line(Verdict::Fair, 3600.0, 22.0);
        let m = metrics(Role::Caller, &comp, &raw(), None, None, 0.0, &phone, &Baseline::default());
        assert!(get(&m, "hnr").reading.is_na(), "no voice quality on a phone line");
        assert!(m.iter().all(|x| x.reading.id != "pause"), "the first turn has no pause");
        assert!(get(&m, "pace").reading.confidence <= Confidence::Medium);
        let noisy = RawTurn { snr_db: 5.0, ..raw() };
        let m = metrics(Role::Caller, &comp, &noisy, Some(1.0), Some(0.0), 1.0, &line(Verdict::Poor, 7000.0, 5.0), &Baseline::default());
        assert!(get(&m, "pace").reading.note.contains("noisy") && get(&m, "pitch_range").reading.is_na());
        assert_eq!(overall(&m), Confidence::NotAvailable);
        let short = RawTurn { syl_rate: None, range_st: None, voiced_frames: 4, ..raw() };
        let m = metrics(Role::Caller, &comp, &short, Some(1.0), Some(0.0), 1.0, &phone, &Baseline::default());
        assert!(get(&m, "pace").reading.note.contains("too little") && get(&m, "pitch_range").reading.note.contains("voiced"));
    }

    #[test]
    fn started_over_the_other_party() {
        let m = metrics(Role::Caller, &Compliance::default(), &raw(), Some(-0.4), Some(5.0), 4.6, &line(Verdict::Good, 7500.0, 35.0), &Baseline::default());
        let p = get(&m, "pause");
        assert_eq!(p.reading.value, None, "no placeholder");
        assert_eq!((p.reading.evidence[0].t0, p.reading.evidence[0].t1), (4.6, 5.0), "evidence runs forwards");
        assert!(p.reading.note.contains("still speaking"));
    }
}
