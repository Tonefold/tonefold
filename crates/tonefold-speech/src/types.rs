
use crate::{answer::Evidence, convo::OverlapClass, line::LineQuality, tones::ToneSeg};
use tonefold_core::{
    compliance::{Compliance, Role},
    reading::{Confidence, Reading},
    signals::{ExternalSignals, Stage},
};

#[derive(Clone, Copy, Debug)]
pub struct ChannelSpec {
    pub role: Role,
    pub rate: u32,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub channels: Vec<ChannelSpec>,
    pub compliance: Compliance,
    pub signals: ExternalSignals,
    pub base_unix_ns: u64,
    pub tuning: crate::ownership::Tuning,
}

impl Config {
    pub fn call(rate: u32) -> Self {
        Self {
            channels: vec![ChannelSpec { role: Role::Caller, rate }, ChannelSpec { role: Role::AiAgent, rate }],
            compliance: Compliance::default(),
            signals: ExternalSignals::default(),
            base_unix_ns: 0,
            tuning: Default::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Metric {
    pub reading: Reading,
    pub vs_base: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Latency {
    pub gap_s: f64,
    pub parts: Vec<(Stage, f64)>,
    pub unexplained_s: f64,
}

#[derive(Clone, Debug)]
pub struct TurnOut {
    pub index: usize,
    pub ch: usize,
    pub role: Role,
    pub t0: f64,
    pub t1: f64,
    pub speech_s: f64,
    pub gap_s: Option<f64>,
    pub after: Option<usize>,
    pub metrics: Vec<Metric>,
    pub overlaps: usize,
    pub overlapped: usize,
    pub backchannels: usize,
    pub confidence: Confidence,
    pub lang: Option<String>,
    pub code_switch: bool,
    pub stt_trust: Confidence,
    pub baseline_ready: bool,
    pub latency: Option<Latency>,
    pub surprise: Option<crate::cues::Surprise>,
    pub repeat_of: Option<crate::repeat::RepeatFact>,
}

impl TurnOut {
    pub fn metric(&self, id: &str) -> Option<&Metric> {
        self.metrics.iter().find(|m| m.reading.id == id)
    }
}

#[derive(Clone, Debug)]
pub struct OverlapOut {
    pub turn: usize,
    pub by_turn: Option<usize>,
    pub holder_ch: usize,
    pub overlapper_ch: usize,
    pub holder_role: Role,
    pub overlapper_role: Role,
    pub class: OverlapClass,
    pub confidence: Confidence,
    pub t0: f64,
    pub t1: f64,
    pub spurt_s: f64,
    pub evidence: Vec<String>,
    pub words: Vec<String>,
    pub recent: Option<(usize, f64)>,
}

#[derive(Clone, Copy, Debug)]
pub struct DeadAir {
    pub t0: f64,
    pub t1: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SegOut {
    pub ch: usize,
    pub t0: f64,
    pub t1: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ToneOut {
    pub ch: usize,
    pub role: Role,
    pub seg: ToneSeg,
}

#[derive(Clone, Debug)]
pub enum Event {
    Turn(TurnOut),
    Overlap(OverlapOut),
    DeadAir(DeadAir),
    Tone(ToneOut),
}

impl Event {
    pub fn time(&self) -> f64 {
        match self {
            Event::Turn(t) => t.t0,
            Event::Overlap(o) => o.t0,
            Event::DeadAir(d) => d.t0,
            Event::Tone(t) => t.seg.t0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChannelSummary {
    pub ch: usize,
    pub role: Role,
    pub rate: u32,
    pub speech_s: f64,
    pub talk_share: f64,
    pub longest_turn_s: f64,
    pub line: LineQuality,
}

#[derive(Clone, Debug)]
pub struct CouplingOut {
    pub target_ch: usize,
    pub source_ch: usize,
    pub target_role: Role,
    pub source_role: Role,
    pub delay_s: f64,
    pub explained: f64,
    pub return_loss_db: f64,
    pub discarded_s: f64,
    pub discarded_runs: usize,
}

impl CouplingOut {
    pub fn is_echo(&self) -> bool {
        self.delay_s >= 0.03
    }
}

#[derive(Clone, Debug)]
pub struct CallAnalysis {
    pub schema: &'static str,
    pub duration_s: f64,
    pub channels: Vec<ChannelSummary>,
    pub segments: Vec<SegOut>,
    pub turns: Vec<TurnOut>,
    pub overlaps: Vec<OverlapOut>,
    pub dead_air: Vec<DeadAir>,
    pub tones: Vec<ToneOut>,
    pub answer: Vec<Evidence>,
    pub couplings: Vec<CouplingOut>,
    pub outcomes: Vec<crate::outcome::Outcome>,
    pub warnings: Vec<String>,
    pub unsupported: Option<&'static str>,
    pub reversed: bool,
    pub compliance: Compliance,
}
