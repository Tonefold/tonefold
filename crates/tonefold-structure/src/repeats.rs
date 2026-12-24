
use crate::grid::{mean, std};

pub const REPEAT_MIN_SIM: f32 = 0.6;
pub const SURPRISE_Z: f32 = 1.5;
pub const MAX_PER_SCALE: usize = 3;

#[derive(Clone, Debug)]
pub struct Repeat {
    pub beat: usize,
    pub partner: usize,
    pub len_beats: usize,
    pub similarity: f32,
}

#[derive(Clone, Debug)]
pub struct Surprise {
    pub beat: usize,
    pub len_beats: usize,
    pub z: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Repeats {
    pub repeats: Vec<Repeat>,
    pub surprises: Vec<Surprise>,
}

pub fn profile(d: &[f32], n: usize, m: usize) -> Vec<(f32, usize)> {
    if n < 2 * m + 1 {
        return Vec::new();
    }
    let w = n - m + 1;
    let mut p = vec![(f32::NEG_INFINITY, 0usize); w];
    for off in m..w {
        let mut s: f32 = (0..m).map(|k| d[k * n + k + off]).sum();
        for i in 0..w - off {
            if i > 0 {
                s += d[(i + m - 1) * n + i + m - 1 + off] - d[(i - 1) * n + i - 1 + off];
            }
            let v = s / m as f32;
            if v > p[i].0 {
                p[i] = (v, i + off);
            }
            if v > p[i + off].0 {
                p[i + off] = (v, i);
            }
        }
    }
    p
}

pub fn analyze(chroma: &[[f32; 12]], bpb: usize) -> Repeats {
    let n = chroma.len();
    let mut mu = [0f32; 12];
    chroma.iter().for_each(|c| (0..12).for_each(|k| mu[k] += c[k] / n.max(1) as f32));
    let u: Vec<[f32; 12]> = chroma
        .iter()
        .map(|c| {
            let mut v = [0f32; 12];
            (0..12).for_each(|k| v[k] = c[k] - mu[k]);
            let nr = libm::sqrtf(v.iter().map(|x| x * x).sum::<f32>());
            if nr > 1e-9 { v.iter_mut().for_each(|x| *x /= nr) } else { v = [0.0; 12] }
            v
        })
        .collect();
    let mut d = vec![0f32; n * n];
    for i in 0..n {
        for j in i..n {
            let v: f32 = (0..12).map(|k| u[i][k] * u[j][k]).sum();
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }
    let mut out = Repeats::default();
    for (si, m) in [4 * bpb, 8 * bpb].into_iter().enumerate() {
        let p = profile(&d, n, m);
        if p.is_empty() {
            continue;
        }
        let mut order: Vec<usize> = (0..p.len()).collect();
        order.sort_by(|&a, &b| p[b].0.total_cmp(&p[a].0).then(a.cmp(&b)));
        let mut taken: Vec<usize> = Vec::new();
        let near = |t: &[usize], x: usize| t.iter().any(|&y| x.abs_diff(y) < m);
        let mut found = 0;
        for &i in &order {
            if found == MAX_PER_SCALE || p[i].0 < REPEAT_MIN_SIM {
                break;
            }
            let j = p[i].1;
            if near(&taken, i) || near(&taken, j) {
                continue;
            }
            let (a, b) = (i.min(j), i.max(j));
            out.repeats.push(Repeat { beat: a, partner: b, len_beats: m, similarity: p[i].0 });
            taken.extend([a, b]);
            found += 1;
        }
        if si == 0 {
            let vals: Vec<f32> = p.iter().map(|x| x.0).collect();
            let (mu, sd) = (mean(&vals), std(&vals).max(1e-6));
            let mut taken: Vec<usize> = Vec::new();
            for &i in order.iter().rev() {
                let z = (mu - p[i].0) / sd;
                if taken.len() == MAX_PER_SCALE || z < SURPRISE_Z {
                    break;
                }
                if !taken.iter().any(|&y| i.abs_diff(y) < m) {
                    out.surprises.push(Surprise { beat: i, len_beats: m, z });
                    taken.push(i);
                }
            }
        }
    }
    out
}
