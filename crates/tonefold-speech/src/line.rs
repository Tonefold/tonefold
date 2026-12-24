
use crate::frames::{Frame, BINS, BIN_HZ};
use tonefold_core::reading::Confidence;

const CLIP_LEVEL: f32 = 0.99;
const MIN_DROP_HOPS: u32 = 2;
const MAX_DROP_HOPS: u32 = 15;
const ENERGETIC_DB: f32 = 12.0;
const BW_BELOW_PEAK_DB: f64 = 55.0;
const BW_ABOVE_NOISE_DB: f64 = 5.0;
const MIN_SPEECH_HOPS: u64 = 100;
const NOISE_BAND_DB: f32 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Good,
    Fair,
    Poor,
}
impl Verdict {
    pub fn word(self) -> &'static str {
        match self {
            Verdict::Good => "good",
            Verdict::Fair => "fair",
            Verdict::Poor => "poor",
        }
    }
}

pub const NARROWBAND_HZ: f64 = 5000.0;

#[derive(Clone, Debug)]
pub struct LineQuality {
    pub native_rate: u32,
    pub speech_s: f64,
    pub bandwidth_hz: Option<f64>,
    pub noise_dbfs: Option<f64>,
    pub snr_db: Option<f64>,
    pub clipped_share: f64,
    pub dropouts: usize,
    pub dropout_s: f64,
    pub verdict: Verdict,
    pub stt_verdict: Verdict,
    pub reasons: Vec<String>,
}

impl LineQuality {
    pub fn ceiling(&self) -> Confidence {
        Self::confidence(self.verdict)
    }

    pub fn stt_ceiling(&self) -> Confidence {
        Self::confidence(self.stt_verdict)
    }

    fn confidence(v: Verdict) -> Confidence {
        match v {
            Verdict::Good => Confidence::High,
            Verdict::Fair => Confidence::Medium,
            Verdict::Poor => Confidence::Low,
        }
    }
}

pub struct LineAcc {
    native_rate: u32,
    speech: Vec<f64>,
    noise: Vec<f64>,
    n_speech: u64,
    n_noise: u64,
    speech_pow: f64,
    noise_pow: f64,
    clipped: u64,
    speech_samples: u64,
    zero_run: u32,
    prev_energetic: bool,
    drops: Vec<u32>,
}

impl LineAcc {
    pub fn new(native_rate: u32) -> Self {
        Self {
            native_rate,
            speech: vec![0.0; BINS],
            noise: vec![0.0; BINS],
            n_speech: 0,
            n_noise: 0,
            speech_pow: 0.0,
            noise_pow: 0.0,
            clipped: 0,
            speech_samples: 0,
            zero_run: 0,
            prev_energetic: false,
            drops: Vec::new(),
        }
    }

    pub fn step(&mut self, f: &Frame, power: &[f32], hop: &[f32], in_speech: bool, nf: f32) {
        if in_speech {
            self.n_speech += 1;
            self.speech_pow += libm::pow(10.0, f.db as f64 / 10.0);
            self.speech_samples += hop.len() as u64;
            self.clipped += hop.iter().filter(|s| s.abs() >= CLIP_LEVEL).count() as u64;
            for (a, p) in self.speech.iter_mut().zip(power) {
                *a += *p as f64;
            }
        } else if !f.zero && f.db <= nf + NOISE_BAND_DB {
            self.n_noise += 1;
            self.noise_pow += libm::pow(10.0, f.db as f64 / 10.0);
            for (a, p) in self.noise.iter_mut().zip(power) {
                *a += *p as f64;
            }
        }
        if f.zero {
            self.zero_run += 1;
        } else {
            let energetic = f.db > nf + ENERGETIC_DB;
            if (MIN_DROP_HOPS..=MAX_DROP_HOPS).contains(&self.zero_run) && self.prev_energetic && energetic {
                self.drops.push(self.zero_run);
            }
            self.zero_run = 0;
            self.prev_energetic = energetic;
        }
    }

    fn bandwidth(&self) -> Option<f64> {
        if self.n_speech < MIN_SPEECH_HOPS {
            return None;
        }
        let sp: Vec<f64> = self.speech.iter().map(|v| v / self.n_speech as f64).collect();
        let sm: Vec<f64> = (0..BINS).map(|k| sp[k.saturating_sub(2)..(k + 3).min(BINS)].iter().sum::<f64>() / (((k + 3).min(BINS)) - k.saturating_sub(2)) as f64).collect();
        let lo = (200.0 / BIN_HZ) as usize;
        let peak = sm[lo..].iter().copied().fold(0.0, f64::max);
        if peak <= 0.0 {
            return None;
        }
        let nz: Option<Vec<f64>> = (self.n_noise >= 20).then(|| self.noise.iter().map(|v| v / self.n_noise as f64).collect());
        let mut top = None;
        for k in lo..BINS - 1 {
            let above_peak = sm[k] >= peak * libm::pow(10.0, -BW_BELOW_PEAK_DB / 10.0);
            let above_noise = nz.as_ref().is_none_or(|n| sm[k] >= n[k] * libm::pow(10.0, BW_ABOVE_NOISE_DB / 10.0));
            if above_peak && above_noise {
                top = Some(k);
            }
        }
        top.map(|k| (k as f64 + 1.0) * BIN_HZ)
    }

    pub fn snapshot(&self) -> LineQuality {
        let speech_s = self.n_speech as f64 * crate::frames::HOP_S;
        let mean_speech = (self.n_speech > 0).then(|| 10.0 * libm::log10(self.speech_pow / self.n_speech as f64));
        let noise = (self.n_noise >= 20).then(|| 10.0 * libm::log10((self.noise_pow / self.n_noise as f64).max(1e-12)));
        let snr = match (mean_speech, noise) {
            (Some(s), Some(n)) => Some((s - n).min(90.0)),
            _ => None,
        };
        let clipped_share = if self.speech_samples > 0 { self.clipped as f64 / self.speech_samples as f64 } else { 0.0 };
        let bandwidth_hz = self.bandwidth();
        let dropouts = self.drops.len();
        let dropout_s = self.drops.iter().map(|&d| d as f64 * crate::frames::HOP_S).sum();

        let mut reasons = Vec::new();
        let (mut v, mut sv) = (Verdict::Good, Verdict::Good);
        let mut worsen = |to: Verdict, why: String, listener_only: bool, v: &mut Verdict, sv: &mut Verdict| {
            reasons.push(why);
            if to as u8 > *v as u8 {
                *v = to;
            }
            if !listener_only && to as u8 > *sv as u8 {
                *sv = to;
            }
        };
        if let Some(bw) = bandwidth_hz {
            if bw < NARROWBAND_HZ {
                worsen(Verdict::Fair, format!("narrowband (about {:.1} kHz)", bw / 1000.0), false, &mut v, &mut sv);
            }
        }
        if let Some(s) = snr {
            if s < 8.0 {
                worsen(Verdict::Poor, format!("noisy (SNR {s:.0} dB)"), false, &mut v, &mut sv);
            } else if s < 15.0 {
                worsen(Verdict::Fair, format!("noisy (SNR {s:.0} dB)"), false, &mut v, &mut sv);
            }
        }
        if clipped_share > 0.01 {
            worsen(Verdict::Poor, format!("clipping ({:.1}% of speech samples)", clipped_share * 100.0), true, &mut v, &mut sv);
        } else if clipped_share > 0.002 {
            worsen(Verdict::Fair, format!("clipping ({:.1}% of speech samples)", clipped_share * 100.0), true, &mut v, &mut sv);
        }
        if dropouts >= 5 {
            worsen(Verdict::Poor, format!("{dropouts} dropouts"), false, &mut v, &mut sv);
        } else if dropouts >= 1 {
            worsen(Verdict::Fair, format!("{dropouts} dropout{}", if dropouts == 1 { "" } else { "s" }), false, &mut v, &mut sv);
        }
        LineQuality { native_rate: self.native_rate, speech_s, bandwidth_hz, noise_dbfs: noise, snr_db: snr, clipped_share, dropouts, dropout_s, verdict: v, stt_verdict: sv, reasons }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Front;
    use crate::synth::*;
    use crate::vad::Vad;

    pub(crate) fn quality(x: &[f32], rate: u32) -> LineQuality {
        let mut fr = Front::new(rate);
        fr.push(x);
        fr.finish_input();
        let (mut vad, mut acc) = (Vad::new(), LineAcc::new(rate));
        let mut h = 0u64;
        while let Some(f) = fr.next(f32::NEG_INFINITY) {
            vad.step(h, &f, false);
            acc.step(&f, &fr.power, &fr.hop, vad.is_speech(), vad.noise_floor_db());
            h += 1;
        }
        acc.snapshot()
    }

    fn call(rate: u32, floor: Option<f32>) -> Vec<f32> {
        let says: Vec<Say> = (0..5).map(|k| Say { ch: 0, t0: 0.5 + k as f32 * 3.0, voice: Voice::low(), utt: Utt::speech(2.4) }).collect();
        build_call(rate, 16.0, 1, &says, floor, 21).planes.remove(0)
    }

    #[test]
    fn clean_wideband_line_is_good() {
        let q = quality(&call(16000, Some(-75.0)), 16000);
        assert_eq!(q.verdict, Verdict::Good, "{:?}", q.reasons);
        assert!(q.bandwidth_hz.unwrap() > 5500.0, "bandwidth {:?}", q.bandwidth_hz);
        assert!(q.snr_db.unwrap() > 30.0 && q.dropouts == 0);
    }

    #[test]
    fn phone_line_reads_narrowband_and_noise_is_measured() {
        let x = call(16000, Some(-60.0));
        let q = quality(&telephony(&x, 16000), 8000);
        let bw = q.bandwidth_hz.unwrap();
        assert!((2800.0..4100.0).contains(&bw), "phone bandwidth {bw}");
        assert!(q.reasons.iter().any(|r| r.contains("narrowband")) && q.verdict != Verdict::Good);
        let n = quality(&call(16000, Some(-50.0)), 16000);
        let s = n.snr_db.unwrap();
        assert!((15.0..32.0).contains(&s), "snr {s}");
        let very = quality(&call(16000, Some(-36.0)), 16000);
        assert!(very.snr_db.unwrap() < 14.0 && very.verdict != Verdict::Good, "{very:?}");
    }

    #[test]
    fn clipping_and_dropouts_are_counted() {
        let mut x = call(16000, Some(-70.0));
        let clipped: Vec<f32> = x.iter().map(|v| (v * 40.0).clamp(-0.995, 0.995)).collect();
        let q = quality(&clipped, 16000);
        assert!(q.clipped_share > 0.01 && q.verdict == Verdict::Poor, "{q:?}");
        assert_eq!(q.stt_verdict, Verdict::Good, "clipping must not lower speech-to-text trust: {q:?}");
        for i in (1.2 * 16000.0) as usize..(1.26 * 16000.0) as usize {
            x[i] = 0.0;
        }
        for i in (4.1 * 16000.0) as usize..(4.12 * 16000.0) as usize {
            x[i] = 0.0;
        }
        let d = quality(&x, 16000);
        assert_eq!(d.dropouts, 2, "{d:?}");
        assert!((d.dropout_s - 0.08).abs() < 0.021, "{}", d.dropout_s);
        assert!(d.verdict == Verdict::Fair);
    }

    #[test]
    fn digitally_clean_gaps_have_no_snr_to_report() {
        let q = quality(&call(16000, None), 16000);
        assert!(q.snr_db.is_none() || q.snr_db.unwrap() >= 60.0);
        assert!(q.bandwidth_hz.is_some());
    }
}
