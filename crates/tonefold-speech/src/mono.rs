
use crate::frames::{Frame, Front, HOP_S};
use crate::prosody::{semitones, PITCH_VOICING};
use crate::vad::Vad;

pub const MIN_SEPARATION: f64 = 0.8;
const MIN_GAP: [f64; 3] = [3.0, 8.0, 400.0];
const MIN_VOICED: usize = 8;
const PAD_S: f64 = 0.05;

#[derive(Clone, Debug)]
pub struct Assigned {
    pub t0: f64,
    pub t1: f64,
    pub speaker: usize,
}

#[derive(Clone, Debug)]
pub struct Split {
    pub planes: Vec<Vec<f32>>,
    pub segments: Vec<Assigned>,
    pub separation: f64,
    pub gaps: [f64; 3],
    pub reliable: bool,
}

struct SegFeat {
    h0: u64,
    h1: u64,
    f: Option<[f64; 3]>,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn features(frames: &[Frame], h0: u64, h1: u64) -> Option<[f64; 3]> {
    let voiced: Vec<&Frame> = frames[h0 as usize..(h1 as usize).min(frames.len())].iter().filter(|f| f.f0 > 0.0 && f.voicing >= PITCH_VOICING).collect();
    if voiced.len() < MIN_VOICED {
        return None;
    }
    let mut st: Vec<f64> = voiced.iter().map(|f| semitones(f.f0 as f64)).collect();
    let mut db: Vec<f64> = voiced.iter().map(|f| f.db as f64).collect();
    let mut cen: Vec<f64> = voiced.iter().map(|f| f.centroid_hz as f64).collect();
    Some([median(&mut st), median(&mut db), median(&mut cen)])
}

fn bimodality(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len() as f64;
    let mean = s.iter().sum::<f64>() / n;
    let total: f64 = s.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    if total < 1e-12 {
        return 0.0;
    }
    let (mut best, mut left_sum) = (0.0f64, 0.0f64);
    for i in 1..s.len() {
        left_sum += s[i - 1];
        let (nl, nr) = (i as f64, n - i as f64);
        let (ml, mr) = (left_sum / nl, (s.iter().sum::<f64>() - left_sum) / nr);
        let between = (nl * (ml - mean).powi(2) + nr * (mr - mean).powi(2)) / n;
        best = best.max(between / total);
    }
    best
}

fn two_means(points: &[[f64; 3]]) -> (Vec<usize>, f64) {
    let n = points.len() as f64;
    let col = |d: usize| -> Vec<f64> { points.iter().map(|p| p[d]).collect() };
    let bim: [f64; 3] = std::array::from_fn(|d| bimodality(&col(d)));
    let best = bim.iter().copied().fold(0.0, f64::max);
    let mut use_dims: Vec<usize> = (0..3).filter(|&d| bim[d] >= 0.7).collect();
    if use_dims.is_empty() {
        use_dims = vec![0, 1, 2];
    }
    let mean: [f64; 3] = std::array::from_fn(|d| points.iter().map(|p| p[d]).sum::<f64>() / n);
    let sd: [f64; 3] = std::array::from_fn(|d| (points.iter().map(|p| (p[d] - mean[d]).powi(2)).sum::<f64>() / n).sqrt().max(1e-9));
    let z: Vec<Vec<f64>> = points.iter().map(|p| use_dims.iter().map(|&d| (p[d] - mean[d]) / sd[d]).collect()).collect();
    let dist = |a: &Vec<f64>, b: &Vec<f64>| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
    let first = (0..z.len()).min_by(|&a, &b| z[a][0].total_cmp(&z[b][0])).unwrap();
    let second = (0..z.len()).max_by(|&a, &b| dist(&z[a], &z[first]).total_cmp(&dist(&z[b], &z[first]))).unwrap();
    let mut c = [z[first].clone(), z[second].clone()];
    let mut label = vec![0usize; z.len()];
    for _ in 0..30 {
        for (i, p) in z.iter().enumerate() {
            label[i] = (dist(p, &c[1]) < dist(p, &c[0])) as usize;
        }
        for k in 0..2 {
            let m: Vec<&Vec<f64>> = z.iter().zip(&label).filter(|(_, &l)| l == k).map(|(p, _)| p).collect();
            if !m.is_empty() {
                c[k] = (0..use_dims.len()).map(|d| m.iter().map(|p| p[d]).sum::<f64>() / m.len() as f64).collect();
            }
        }
    }
    (label, best)
}

pub fn split(plane: &[f32], rate: u32) -> Option<Split> {
    let mut front = Front::new(rate);
    front.push(plane);
    front.finish_input();
    let (mut vad, mut frames, mut segs) = (Vad::new(), Vec::new(), Vec::new());
    let mut h = 0u64;
    while let Some(f) = front.next(f32::NEG_INFINITY) {
        if let Some(s) = vad.step(h, &f, false) {
            segs.push(s);
        }
        frames.push(f);
        h += 1;
    }
    segs.extend(vad.flush());
    let feats: Vec<SegFeat> = segs.iter().map(|&(h0, h1)| SegFeat { h0, h1, f: features(&frames, h0, h1) }).collect();
    let with: Vec<usize> = (0..feats.len()).filter(|&i| feats[i].f.is_some()).collect();
    if with.len() < 6 {
        return None;
    }
    let pts: Vec<[f64; 3]> = with.iter().map(|&i| feats[i].f.unwrap()).collect();
    let (labels, d) = two_means(&pts);
    let mut speaker = vec![usize::MAX; feats.len()];
    for (k, &i) in with.iter().enumerate() {
        speaker[i] = labels[k];
    }
    for i in 0..feats.len() {
        if speaker[i] == usize::MAX {
            speaker[i] = (0..i).rev().find(|&j| speaker[j] != usize::MAX && feats[i].h0 - feats[j].h1 <= 100).or_else(|| (i + 1..feats.len()).find(|&j| speaker[j] != usize::MAX && feats[j].h0 - feats[i].h1 <= 100)).map_or(0, |j| speaker[j]);
        }
    }
    let n = plane.len();
    let mut planes = vec![vec![0f32; n]; 2];
    let pad = (PAD_S * rate as f64) as usize;
    let mut out = Vec::new();
    for (i, s) in feats.iter().enumerate() {
        let (a, b) = (((s.h0 as f64 * HOP_S * rate as f64) as usize).saturating_sub(pad), (((s.h1 as f64 * HOP_S * rate as f64) as usize) + pad).min(n));
        planes[speaker[i]][a..b].copy_from_slice(&plane[a..b]);
        out.push(Assigned { t0: s.h0 as f64 * HOP_S, t1: s.h1 as f64 * HOP_S, speaker: speaker[i] });
    }
    let share = speaker.iter().filter(|&&s| s == 0).count() as f64 / speaker.len() as f64;
    let med = |k: usize, d: usize| {
        let mut v: Vec<f64> = with.iter().enumerate().filter(|(j, _)| labels[*j] == k).map(|(_, &i)| feats[i].f.unwrap()[d]).collect();
        if v.is_empty() { 0.0 } else { median(&mut v) }
    };
    let gaps: [f64; 3] = std::array::from_fn(|d| (med(0, d) - med(1, d)).abs());
    let apart = (0..3).any(|d| gaps[d] >= MIN_GAP[d]);
    Some(Split { planes, segments: out, separation: d, gaps, reliable: d >= MIN_SEPARATION && apart && (0.1..=0.9).contains(&share) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::*;

    fn mixed(a: Voice, b: Voice, b_gain_db: f32) -> (Vec<f32>, Vec<(f32, f32, usize)>) {
        let mut says = vec![];
        let mut truth = vec![];
        let mut t = 1.0f32;
        for k in 0..16 {
            let who = (k * 7 / 3) % 2;
            let d = 1.2 + (k % 3) as f32 * 0.5;
            says.push(Say { ch: 0, t0: t, voice: if who == 0 { a } else { b }, utt: Utt { level_db: if who == 0 { 0.0 } else { b_gain_db }, ..Utt::speech(d) } });
            truth.push((t, t + d, who));
            t += d + 0.7;
        }
        let c = build_call(16000, t + 1.0, 1, &says, Some(-64.0), 17);
        (c.planes.into_iter().next().unwrap(), truth)
    }

    fn accuracy(s: &Split, truth: &[(f32, f32, usize)]) -> f64 {
        let (mut agree, mut total) = (0.0f64, 0.0f64);
        for a in &s.segments {
            if let Some(t) = truth.iter().find(|t| (t.0 as f64) < a.t1 && (t.1 as f64) > a.t0) {
                total += 1.0;
                agree += (a.speaker == t.2) as u8 as f64;
            }
        }
        let acc = agree / total.max(1.0);
        acc.max(1.0 - acc)
    }

    #[test]
    fn a_low_voice_and_a_high_voice_are_told_apart() {
        let (x, truth) = mixed(Voice::low(), Voice::high(), 0.0);
        let s = split(&x, 16000).expect("enough speech");
        assert!(s.reliable && s.separation >= MIN_SEPARATION, "separation {}", s.separation);
        assert!(accuracy(&s, &truth) >= 0.95, "attribution {}", accuracy(&s, &truth));
        let a = crate::stream::analyze_planes(&s.planes, crate::types::Config::call(16000));
        let runs = 1 + truth.windows(2).filter(|w| w[0].2 != w[1].2).count();
        assert!(a.turns.len().abs_diff(runs) <= 2, "{} turns for {runs} runs of one speaker", a.turns.len());
        assert!(a.turns.windows(2).filter(|w| w[0].ch != w[1].ch).count() + 1 >= runs - 2, "the speakers alternate");
    }

    #[test]
    fn two_identical_voices_are_reported_unreliable_not_guessed() {
        let (x, _) = mixed(Voice::low(), Voice::low(), 0.0);
        let s = split(&x, 16000).expect("enough speech");
        assert!(!s.reliable, "two copies of one voice must not look separable (separation {})", s.separation);
    }

    #[test]
    fn too_little_speech_is_none() {
        assert!(split(&vec![0.0; 32000], 16000).is_none());
    }
}
