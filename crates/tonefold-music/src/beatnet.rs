
use std::sync::OnceLock;
use tonefold_beat::BeatNet;
use tonefold_dsp::pyramid;

pub fn get() -> Option<&'static BeatNet> {
    static NET: OnceLock<Option<BeatNet>> = OnceLock::new();
    NET.get_or_init(|| {
        let w = tonefold_dsp::weights("TONEFOLD_BEATNET", "beatnet_conv.tfw2", include_bytes!("../../../data/beatnet_conv.tfw2"))?;
        BeatNet::from_bytes(&w).map_err(|e| eprintln!("tonefold: {e}")).ok()
    })
    .as_ref()
}

pub struct Neural {
    pub beats_s: Vec<f64>,
    pub downbeat_beats: Vec<usize>,
    pub beats_per_bar: usize,
    pub bar_conf: f64,
    pub bpm: f64,
}

pub fn run(net: &BeatNet, mono_b: &[f32], fs_b: f64) -> Option<Neural> {
    run_on(net, &pyramid::log_mel_beat_this(mono_b, fs_b))
}

pub fn run_on(net: &BeatNet, mel: &tonefold_dsp::pyramid::LogMel) -> Option<Neural> {
    let mel = mel;
    let logits = net.forward_track(&mel.data, mel.frames());
    let (beats_s, downs) = tonefold_beat::pick(&logits, mel.fps);
    if beats_s.len() < 8 {
        return None;
    }
    let mut count = [0usize; 8];
    for g in downs.windows(2).map(|w| w[1] - w[0]).filter(|g| (2..=7).contains(g)) {
        count[g] += 1;
    }
    let beats_per_bar = (2..=7).max_by_key(|&g| (count[g], std::cmp::Reverse(g))).filter(|&g| count[g] > 0).unwrap_or(4);
    let sig = |x: f32| 1.0 / (1.0 + libm::exp(-x as f64));
    let asserted = if downs.is_empty() {
        0.0
    } else {
        downs.iter().map(|&i| sig(logits.downbeat[((beats_s[i] * mel.fps).round() as usize).min(logits.downbeat.len() - 1)])).sum::<f64>() / downs.len() as f64
    };
    let (downs, kept) = fill_downbeats(&downs, beats_per_bar, beats_s.len());
    let bar_conf = if downs.is_empty() { 0.0 } else { (asserted * kept as f64 / downs.len() as f64).min(1.0) };
    let mut ibis: Vec<f64> = beats_s.windows(2).map(|w| w[1] - w[0]).collect();
    ibis.sort_by(|a, b| a.total_cmp(b));
    let med = ibis[ibis.len() / 2];
    Some(Neural { beats_s, downbeat_beats: downs, beats_per_bar, bar_conf, bpm: 60.0 / med })
}

fn fill_downbeats(picked: &[usize], bpb: usize, n_beats: usize) -> (Vec<usize>, usize) {
    let min_gap = (bpb - 1).max(1);
    let mut kept: Vec<usize> = Vec::with_capacity(picked.len());
    for &d in picked {
        if kept.last().is_none_or(|&l| d - l >= min_gap) {
            kept.push(d);
        }
    }
    let n_kept = kept.len();
    let picked = &kept[..];
    let (Some(&first), Some(&last)) = (picked.first(), picked.last()) else { return (picked.to_vec(), n_kept) };
    let mut out = Vec::new();
    let mut k = first as isize - bpb as isize;
    while k >= 0 {
        out.push(k as usize);
        k -= bpb as isize;
    }
    out.reverse();
    for w in picked.windows(2) {
        out.push(w[0]);
        let mut k = w[0] + bpb;
        while k < w[1] && w[1] - k > bpb.div_ceil(2) {
            out.push(k);
            k += bpb;
        }
    }
    out.push(last);
    let mut k = last + bpb;
    while k < n_beats {
        out.push(k);
        k += bpb;
    }
    out.dedup();
    (out, n_kept)
}
