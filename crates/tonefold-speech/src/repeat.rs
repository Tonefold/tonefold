
use crate::frames::{Frame, HOP_S, MEL_BANDS};

pub const MIN_SPEECH_S: f64 = 0.4;
const MIN_HOPS: usize = (MIN_SPEECH_S / HOP_S) as usize;
const BAND_FRAC: f64 = 0.25;
pub const MIN_SIMILARITY: f64 = 0.15;

#[derive(Clone, Debug, PartialEq)]
pub struct RepeatFact {
    pub turn: usize,
    pub similarity: f64,
    pub method: &'static str,
}

fn level_normalised(frames: &[Frame]) -> Vec<[f32; MEL_BANDS]> {
    let n = frames.len() as f32;
    let mean: f32 = frames.iter().flat_map(|f| f.mel.iter()).sum::<f32>() / (n * MEL_BANDS as f32);
    frames
        .iter()
        .map(|f| {
            let mut m = f.mel;
            for v in m.iter_mut() {
                *v -= mean;
            }
            m
        })
        .collect()
}

fn dist(a: &[f32; MEL_BANDS], b: &[f32; MEL_BANDS]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt()
}

fn dtw_cost(a: &[[f32; MEL_BANDS]], b: &[[f32; MEL_BANDS]]) -> f64 {
    let (n, m) = (a.len(), b.len());
    let band = ((n.max(m) as f64) * BAND_FRAC).ceil() as isize + (n as isize - m as isize).abs();
    let width = (2 * band + 3).max(1) as usize;
    let (mut prev_cost, mut prev_steps) = (vec![f64::INFINITY; width], vec![0u32; width]);
    let (mut cur_cost, mut cur_steps) = (vec![f64::INFINITY; width], vec![0u32; width]);
    let mut prev_lo: isize = 0;
    prev_cost[0] = 0.0;
    let at = |row_cost: &[f64], row_steps: &[u32], row_lo: isize, j: isize| -> (f64, u32) {
        let off = j - row_lo;
        if off >= 0 && (off as usize) < row_cost.len() {
            (row_cost[off as usize], row_steps[off as usize])
        } else {
            (f64::INFINITY, 0)
        }
    };
    for i in 1..=n {
        let lo = (i as isize - band).max(1);
        let hi = ((i as isize + band).max(0) as usize).min(m) as isize;
        cur_cost.iter_mut().for_each(|v| *v = f64::INFINITY);
        for j in lo..=hi {
            let c = dist(&a[i - 1], &b[(j - 1) as usize]);
            let (best, steps_best) = [at(&prev_cost, &prev_steps, prev_lo, j), at(&cur_cost, &cur_steps, lo, j - 1), at(&prev_cost, &prev_steps, prev_lo, j - 1)]
                .into_iter()
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .unwrap();
            let off = (j - lo) as usize;
            cur_cost[off] = c + best;
            cur_steps[off] = steps_best + 1;
        }
        std::mem::swap(&mut prev_cost, &mut cur_cost);
        std::mem::swap(&mut prev_steps, &mut cur_steps);
        prev_lo = lo;
    }
    let (final_cost, final_steps) = at(&prev_cost, &prev_steps, prev_lo, m as isize);
    final_cost / final_steps.max(1) as f64
}

pub fn repeat_of(current: &[Frame], prior_turns: &[(usize, &[Frame])], n_back: usize) -> Option<RepeatFact> {
    if current.len() < MIN_HOPS {
        return None;
    }
    let cur_norm = level_normalised(current);
    prior_turns
        .iter()
        .rev()
        .take(n_back)
        .filter(|(_, f)| f.len() >= MIN_HOPS)
        .map(|(turn, f)| {
            let cost = dtw_cost(&cur_norm, &level_normalised(f));
            (*turn, (-cost).exp())
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(turn, similarity)| RepeatFact { turn, similarity, method: "mfcc-dtw" })
}
