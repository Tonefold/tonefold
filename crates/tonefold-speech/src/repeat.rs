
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mel_seq(n: usize, bands: impl Fn(usize) -> [f32; MEL_BANDS]) -> Vec<Frame> {
        (0..n)
            .map(|i| {
                let mut f = Frame::default();
                f.mel = bands(i);
                f
            })
            .collect()
    }

    fn fixed_pattern(i: usize) -> [f32; MEL_BANDS] {
        let mut m = [0.0f32; MEL_BANDS];
        m[(i / 3) % MEL_BANDS] = 1.0;
        m
    }

    fn other_pattern(i: usize) -> [f32; MEL_BANDS] {
        let mut m = [0.0f32; MEL_BANDS];
        m[(i / 7 + 5) % MEL_BANDS] = 1.0;
        m
    }

    #[test]
    fn too_short_turn_is_not_available() {
        let short = mel_seq(3, fixed_pattern);
        let prior = mel_seq(50, fixed_pattern);
        assert!(repeat_of(&short, &[(0, &prior)], 3).is_none());
    }

    #[test]
    fn same_shape_different_duration_still_matches() {
        let a = mel_seq(80, fixed_pattern);
        let b: Vec<Frame> = mel_seq(80, fixed_pattern).into_iter().enumerate().filter(|(i, _)| i % 5 != 0).map(|(_, f)| f).collect();
        let got = repeat_of(&b, &[(0, &a)], 3).unwrap();
        assert!(got.similarity > 0.8, "{got:?}");
    }

    #[test]
    fn same_shape_different_loudness_still_matches() {
        let a = mel_seq(80, fixed_pattern);
        let loud: Vec<Frame> = mel_seq(80, fixed_pattern)
            .into_iter()
            .map(|mut f| {
                for v in f.mel.iter_mut() {
                    *v += 2.0;
                }
                f
            })
            .collect();
        let got = repeat_of(&loud, &[(0, &a)], 3).unwrap();
        assert!(got.similarity > 0.8, "{got:?}");
    }

    #[test]
    fn picks_the_actual_best_match_among_several_priors() {
        let far_a = mel_seq(60, other_pattern);
        let far_b = mel_seq(60, other_pattern);
        let close = mel_seq(60, fixed_pattern);
        let current = mel_seq(60, fixed_pattern);
        let got = repeat_of(&current, &[(2, &far_a), (4, &far_b), (6, &close)], 3).unwrap();
        assert_eq!(got.turn, 6);
    }

    fn dtw_cost_dense_reference(a: &[[f32; MEL_BANDS]], b: &[[f32; MEL_BANDS]]) -> f64 {
        let (n, m) = (a.len(), b.len());
        let band = ((n.max(m) as f64) * BAND_FRAC).ceil() as isize + (n as isize - m as isize).abs();
        let idx = |i: usize, j: usize| i * (m + 1) + j;
        let mut cost = vec![f64::INFINITY; (n + 1) * (m + 1)];
        let mut steps = vec![0u32; (n + 1) * (m + 1)];
        cost[idx(0, 0)] = 0.0;
        for i in 1..=n {
            let jlo = (i as isize - band).max(1) as usize;
            let jhi = ((i as isize + band).max(0) as usize).min(m);
            for j in jlo..=jhi {
                let c = dist(&a[i - 1], &b[j - 1]);
                let (best, steps_best) = [(cost[idx(i - 1, j)], steps[idx(i - 1, j)]), (cost[idx(i, j - 1)], steps[idx(i, j - 1)]), (cost[idx(i - 1, j - 1)], steps[idx(i - 1, j - 1)])]
                    .into_iter()
                    .min_by(|x, y| x.0.total_cmp(&y.0))
                    .unwrap();
                cost[idx(i, j)] = c + best;
                steps[idx(i, j)] = steps_best + 1;
            }
        }
        let total_steps = steps[idx(n, m)].max(1) as f64;
        cost[idx(n, m)] / total_steps
    }

    #[test]
    fn banded_rolling_dtw_matches_the_dense_reference() {
        let cases: [(usize, usize, fn(usize) -> [f32; MEL_BANDS]); 4] =
            [(80, 80, fixed_pattern as fn(usize) -> _), (80, 64, fixed_pattern), (60, 60, other_pattern), (50, 90, fixed_pattern)];
        for (na, nb, pat) in cases {
            let a = level_normalised(&mel_seq(na, pat));
            let b = level_normalised(&mel_seq(nb, |i| if i % 2 == 0 { pat(i) } else { other_pattern(i) }));
            let want = dtw_cost_dense_reference(&a, &b);
            let got = dtw_cost(&a, &b);
            assert!((want - got).abs() < 1e-9, "na={na} nb={nb}: dense {want} vs banded {got}");
        }
    }

    #[test]
    fn different_content_similar_length_scores_lower_than_a_genuine_repeat() {
        let a = mel_seq(80, fixed_pattern);
        let different = mel_seq(80, other_pattern);
        let repeat = repeat_of(&mel_seq(80, fixed_pattern), &[(0, &a)], 3).unwrap();
        let not_repeat = repeat_of(&different, &[(0, &a)], 3).unwrap();
        assert!(repeat.similarity > not_repeat.similarity, "{repeat:?} vs {not_repeat:?}");
    }
}
