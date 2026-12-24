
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

#[cfg(test)]
mod tests {
    use super::*;

    fn chord(root: usize) -> [f32; 12] {
        let mut c = [0.02f32; 12];
        c[root % 12] = 1.0;
        c[(root + 4) % 12] = 0.7;
        c[(root + 7) % 12] = 0.8;
        c
    }

    #[test]
    fn finds_the_planted_repeat() {
        let mut x = 7u32;
        let mut rnd = || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 16) as usize
        };
        let phrase: Vec<usize> = (0..16).map(|_| rnd() % 12).collect();
        let mut seq: Vec<usize> = (0..96).map(|_| rnd() % 12).collect();
        for (k, &c) in phrase.iter().enumerate() {
            seq[8 + k] = c;
            seq[56 + k] = c;
        }
        let ch: Vec<[f32; 12]> = seq.iter().map(|&r| chord(r)).collect();
        let r = analyze(&ch, 4);
        let hit = r.repeats.iter().find(|r| r.len_beats == 16).expect("a 16-beat repeat");
        assert!(hit.beat.abs_diff(8) <= 2 && hit.partner.abs_diff(56) <= 2 && hit.similarity > 0.9, "{hit:?}");
    }

    #[test]
    fn discord_is_the_odd_stretch() {
        let base = [0usize, 5, 7, 5];
        let mut seq: Vec<usize> = (0..96).map(|i| base[i % 4]).collect();
        let mut x = 3u32;
        for s in seq.iter_mut().take(56).skip(40) {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = (x >> 16) as usize % 12;
        }
        let ch: Vec<[f32; 12]> = seq.iter().map(|&r| chord(r)).collect();
        let r = analyze(&ch, 4);
        assert!(r.surprises.iter().any(|s| s.beat + s.len_beats > 40 && s.beat < 56), "{:?}", r.surprises);
    }

    #[test]
    fn profile_is_exact_against_brute_force() {
        let n = 40;
        let mut x = 1u32;
        let u: Vec<f32> = (0..n * 3)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 16) as f32 / 65536.0 - 0.5
            })
            .collect();
        let mut d = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i * n + j] = (0..3).map(|k| u[i * 3 + k] * u[j * 3 + k]).sum();
            }
        }
        let m = 5;
        let p = profile(&d, n, m);
        for i in 0..n - m + 1 {
            let best = (0..n - m + 1).filter(|&j| i.abs_diff(j) >= m).map(|j| (0..m).map(|k| d[(i + k) * n + j + k]).sum::<f32>() / m as f32).fold(f32::NEG_INFINITY, f32::max);
            assert!((p[i].0 - best).abs() < 1e-4, "{i}: {} vs {best}", p[i].0);
        }
    }
}
