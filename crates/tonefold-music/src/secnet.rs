
use std::sync::OnceLock;
use tonefold_beat::BeatNet;

pub const POOL: usize = 4;
pub const THR: f32 = 0.35;
pub const MIN_DIST_S: f64 = 8.0;
pub const SMOOTH: usize = 4;

pub fn get() -> Option<&'static BeatNet> {
    static NET: OnceLock<Option<BeatNet>> = OnceLock::new();
    NET.get_or_init(|| {
        let w = tonefold_dsp::weights("TONEFOLD_SECNET", "secnet.tfs1", include_bytes!("../../../data/secnet.tfs1"))?;
        BeatNet::from_bytes(&w).map_err(|e| eprintln!("tonefold: {e}")).ok()
    })
    .as_ref()
}

pub fn run(net: &BeatNet, lm: &tonefold_dsp::pyramid::LogMel) -> Option<Vec<(f64, f32)>> {
    let (frames, fps) = (lm.frames(), lm.fps);
    let bins = lm.data.len() / frames.max(1);
    let mel = &lm.data;
    let out_f = frames / POOL;
    if out_f < 2 * tonefold_beat::SECTION_BORDER {
        return None;
    }
    let mut pooled = vec![0f32; out_f * bins];
    for t in 0..out_f {
        for b in 0..bins {
            pooled[t * bins + b] = (0..POOL).map(|k| mel[(t * POOL + k) * bins + b]).fold(f32::NEG_INFINITY, f32::max);
        }
    }
    let logits = net.forward_track(&pooled, out_f);
    let p: Vec<f32> = logits.beat.iter().map(|&x| 1.0 / (1.0 + libm::expf(-x))).collect();
    let half = SMOOTH / 2;
    let sm: Vec<f32> = (0..p.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(half), (i + half + 1).min(p.len()));
            p[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect();
    let net_fps = fps / POOL as f64;
    let mut cand: Vec<(usize, f32)> = (1..sm.len().saturating_sub(1))
        .filter(|&i| sm[i] >= THR && sm[i] >= sm[i - 1] && sm[i] >= sm[i + 1])
        .map(|i| (i, sm[i]))
        .collect();
    cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let min_d = (MIN_DIST_S * net_fps) as usize;
    let mut kept: Vec<(usize, f32)> = Vec::new();
    for (i, v) in cand {
        if kept.iter().all(|&(j, _)| i.abs_diff(j) >= min_d) {
            kept.push((i, v));
        }
    }
    kept.sort_by_key(|&(i, _)| i);
    Some(kept.into_iter().map(|(i, v)| (i as f64 / net_fps, v)).collect())
}
