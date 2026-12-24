
use crate::{drums::Drums, locate, Clock};

pub const RES_RATE_B_MS: f64 = 12.0;
pub const RES_NATIVE_MS: f64 = 1.5;
const MAX_DEV_STEPS: f64 = 0.3;

#[derive(Debug, Clone)]
pub struct Micro {
    pub rms_ms: f64,
    pub offset_ms: [Option<f64>; 3],
    pub vs_kick_ms: [Option<f64>; 3],
    pub rms_voice_ms: [Option<f64>; 3],
    pub n: [usize; 3],
    pub resolution_ms: f64,
    pub native: bool,
}

pub fn microtiming(d: &Drums, bt: &[f64], clock: &Clock) -> Micro {
    let ms_per_frame = 1000.0 / clock.fps;
    let mut devs: [Vec<f64>; 3] = Default::default();
    for h in &d.hits {
        let Some((i, ph)) = locate(bt, h.t) else { continue };
        let q = (i as f64 + ph) * 4.0;
        let dev_steps = q - libm::round(q);
        if dev_steps.abs() > MAX_DEV_STEPS {
            continue;
        }
        devs[h.voice as usize].push(dev_steps * (bt[i + 1] - bt[i]) / 4.0 * ms_per_frame);
    }
    let rms = |v: &[f64]| (!v.is_empty()).then(|| libm::sqrt(v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64));
    let median = |v: &[f64]| (!v.is_empty()).then(|| { let mut s = v.to_vec(); s.sort_by(|a, b| a.total_cmp(b)); s[s.len() / 2] });
    let all: Vec<f64> = devs.iter().flatten().copied().collect();
    let off = [0, 1, 2].map(|v| median(&devs[v]));
    Micro {
        rms_ms: rms(&all).unwrap_or(f64::NAN),
        offset_ms: off,
        vs_kick_ms: [0, 1, 2].map(|v| off[v].zip(off[0]).map(|(a, k)| a - k)),
        rms_voice_ms: [0, 1, 2].map(|v| rms(&devs[v])),
        n: [devs[0].len(), devs[1].len(), devs[2].len()],
        resolution_ms: if clock.native.is_some() { RES_NATIVE_MS } else { RES_RATE_B_MS },
        native: clock.native.is_some(),
    }
}
