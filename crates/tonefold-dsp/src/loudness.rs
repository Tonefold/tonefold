
use crate::kweight::{chain, k_weighting};

pub const OFFSET: f64 = -0.691;

#[inline]
pub fn lufs(power: f64) -> f64 {
    if power > 0.0 {
        OFFSET + 10.0 * libm::log10(power)
    } else {
        f64::NEG_INFINITY
    }
}

pub const CHUNK_SUB: usize = 100;
const WARM_SUB: usize = 10;

pub fn sub_blocks(planes: &[Vec<f32>], fs: u32) -> Vec<[f64; 3]> {
    let n100 = (fs / 10) as usize;
    let total = planes.first().map_or(0, Vec::len) / n100;
    let chunks = total.div_ceil(CHUNK_SUB);
    let stereo = planes.len() >= 2;
    let inv = 1.0 / n100 as f64;
    crate::par::map_chunks(chunks, |c| {
        let (first, last) = (c * CHUNK_SUB, ((c + 1) * CHUNK_SUB).min(total));
        let warm_from = first.saturating_sub(WARM_SUB);
        let mut kl = k_weighting(fs as f64);
        let mut kr = k_weighting(fs as f64);
        let mut out = Vec::with_capacity(last - first);
        for sb in warm_from..last {
            let keep = sb >= first;
            let (mut el, mut er, mut cr) = (0.0, 0.0, 0.0);
            for i in sb * n100..(sb + 1) * n100 {
                let l = chain(&mut kl, planes[0][i] as f64);
                let r = if stereo { chain(&mut kr, planes[1][i] as f64) } else { 0.0 };
                el += l * l;
                er += r * r;
                cr += l * r;
            }
            if keep {
                out.push([el * inv, er * inv, cr * inv]);
            }
        }
        out
    })
    .concat()
}

fn moving_mean(p: &[f64], w: usize) -> Vec<f64> {
    if p.len() < w {
        return Vec::new();
    }
    let mut pre = Vec::with_capacity(p.len() + 1);
    pre.push(0.0);
    for v in p {
        pre.push(pre.last().unwrap() + v);
    }
    (0..=p.len() - w).map(|j| (pre[j + w] - pre[j]) / w as f64).collect()
}

pub fn momentary(p: &[f64]) -> Vec<f64> {
    moving_mean(p, 4)
}
pub fn short_term(p: &[f64]) -> Vec<f64> {
    moving_mean(p, 30)
}

pub fn integrated(blocks: &[f64]) -> f64 {
    let above = |t: f64| blocks.iter().copied().filter(move |&b| lufs(b) > t);
    let (n, sum) = above(-70.0).fold((0usize, 0.0), |(n, s), b| (n + 1, s + b));
    if n == 0 {
        return f64::NEG_INFINITY;
    }
    let rel = lufs(sum / n as f64) - 10.0;
    let (n, sum) = above(rel).fold((0usize, 0.0), |(n, s), b| (n + 1, s + b));
    if n == 0 { f64::NEG_INFINITY } else { lufs(sum / n as f64) }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let x = q * (sorted.len() - 1) as f64;
    let (i, f) = (x as usize, x - (x as usize) as f64);
    if i + 1 < sorted.len() { sorted[i] + f * (sorted[i + 1] - sorted[i]) } else { sorted[i] }
}

pub fn lra(short: &[f64]) -> f64 {
    let abs: Vec<f64> = short.iter().copied().filter(|&p| lufs(p) > -70.0).collect();
    if abs.is_empty() {
        return 0.0;
    }
    let rel = lufs(abs.iter().sum::<f64>() / abs.len() as f64) - 20.0;
    let mut l: Vec<f64> = abs.iter().map(|&p| lufs(p)).filter(|&v| v > rel).collect();
    if l.len() < 2 {
        return 0.0;
    }
    l.sort_by(|a, b| a.total_cmp(b));
    percentile(&l, 0.95) - percentile(&l, 0.10)
}
