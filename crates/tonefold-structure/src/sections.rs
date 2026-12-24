
use crate::grid::{mean, median, std, Grid, Loud};
use tonefold_dsp::{par::map_chunks, pyramid::LogMel};

pub const MFCC_K: usize = 6;
pub const SMOOTH_BEATS: usize = 3;
pub const KERNEL_HALF: [usize; 3] = [8, 16, 32];
pub const PEAK_HALF: usize = 8;
pub const PEAK_SD: f32 = 1.1;
pub const MIN_GAP_BEATS: usize = 16;
pub const MAX_K: usize = 8;
pub const SAME_COS: f32 = 0.5;

#[derive(Clone, Debug)]
pub struct Boundary {
    pub beat: usize,
    pub unit: usize,
    pub t: f64,
    pub strength: f32,
}

#[derive(Clone, Debug)]
pub struct Section {
    pub start_beat: usize,
    pub end_beat: usize,
    pub start_unit: usize,
    pub end_unit: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub letter: char,
    pub label_guess: &'static str,
    pub rule: String,
    pub boundary_strength: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Sections {
    pub boundaries: Vec<Boundary>,
    pub sections: Vec<Section>,
    pub novelty: Vec<f32>,
}

pub struct Feat {
    pub n: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Feat {
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

fn unit_norm(v: &mut [f32]) {
    let n = libm::sqrtf(v.iter().map(|x| x * x).sum::<f32>());
    let s = if n > 1e-9 { core::f32::consts::FRAC_1_SQRT_2 / n } else { 0.0 };
    v.iter_mut().for_each(|x| *x *= s);
}

pub fn beat_mel(mel: &LogMel, beats: &[f64]) -> Vec<f32> {
    let n = beats.len();
    let ibi = if n > 1 { (beats[n - 1] - beats[0]) / (n - 1) as f64 } else { 0.5 };
    let frames = mel.frames();
    let fr = |t: f64| ((t * mel.fps).round().max(0.0) as usize).min(frames.saturating_sub(1));
    let mut out = vec![0f32; n * mel.n_mels];
    for i in 0..n {
        let a = fr(beats[i]);
        let b = fr(if i + 1 < n { beats[i + 1] } else { beats[i] + ibi }).max(a + 1).min(frames);
        let o = &mut out[i * mel.n_mels..(i + 1) * mel.n_mels];
        for t in a..b.max(a + 1).min(frames) {
            for (x, y) in o.iter_mut().zip(mel.row(t)) {
                *x += y;
            }
        }
        let c = (b.max(a + 1).min(frames) - a).max(1) as f32;
        o.iter_mut().for_each(|x| *x /= c);
    }
    out
}

pub fn features(mel: &LogMel, beats: &[f64], chroma: &[[f32; 12]]) -> Feat {
    let n = beats.len();
    let dim = 12 + MFCC_K;
    let bm = beat_mel(mel, beats);
    let m = mel.n_mels;
    let dct: Vec<f32> = (1..=MFCC_K)
        .flat_map(|k| (0..m).map(move |j| libm::cos(core::f64::consts::PI * k as f64 * (j as f64 + 0.5) / m as f64) as f32))
        .collect();
    let mut raw = vec![0f32; n * dim];
    for i in 0..n {
        if let Some(c) = chroma.get(i) {
            raw[i * dim..i * dim + 12].copy_from_slice(c);
        }
        for k in 0..MFCC_K {
            raw[i * dim + 12 + k] = dct[k * m..(k + 1) * m].iter().zip(&bm[i * m..(i + 1) * m]).map(|(a, b)| a * b).sum();
        }
    }
    for d in 0..dim {
        let col: Vec<f32> = (0..n).map(|i| raw[i * dim + d]).collect();
        let (mu, sd) = (mean(&col), if d >= 12 { std(&col).max(1e-6) } else { 1.0 });
        (0..n).for_each(|i| raw[i * dim + d] = (raw[i * dim + d] - mu) / sd);
    }
    let h = SMOOTH_BEATS / 2;
    let mut data = vec![0f32; n * dim];
    for i in 0..n {
        let (a, b) = (i.saturating_sub(h), (i + h + 1).min(n));
        for d in 0..dim {
            data[i * dim + d] = (a..b).map(|j| raw[j * dim + d]).sum::<f32>() / (b - a) as f32;
        }
        let r = &mut data[i * dim..(i + 1) * dim];
        unit_norm(&mut r[..12]);
        unit_norm(&mut r[12..]);
    }
    Feat { n, dim, data }
}

pub fn ssm(f: &Feat, invariant: bool) -> Vec<f32> {
    const ROWS: usize = 32;
    let n = f.n;
    map_chunks(n.div_ceil(ROWS), |c| {
        let mut out = Vec::with_capacity(ROWS * n);
        for i in c * ROWS..((c + 1) * ROWS).min(n) {
            let a = f.row(i);
            for j in 0..n {
                let b = f.row(j);
                let tim: f32 = a[12..].iter().zip(&b[12..]).map(|(x, y)| x * y).sum();
                let chr = if invariant {
                    (0..12).map(|s| (0..12).map(|k| a[(k + s) % 12] * b[k]).sum::<f32>()).fold(f32::NEG_INFINITY, f32::max)
                } else {
                    a[..12].iter().zip(&b[..12]).map(|(x, y)| x * y).sum()
                };
                out.push(tim + chr);
            }
        }
        out
    })
    .concat()
}

pub fn novelty(s: &[f32], n: usize) -> Vec<f32> {
    const CH: usize = 32;
    let scales: Vec<usize> = KERNEL_HALF.iter().copied().filter(|&l| 2 * l <= n).collect();
    if scales.is_empty() {
        return vec![0.0; n];
    }
    let mut acc = vec![0f32; n];
    for &l in &scales {
        let g: Vec<f32> = (0..2 * l)
            .map(|k| {
                let u = (k as f64 - l as f64 + 0.5) / (l as f64 / 2.0);
                let sgn = if k < l { -1.0 } else { 1.0 };
                (sgn * libm::exp(-0.5 * u * u)) as f32
            })
            .collect();
        let nv: Vec<f32> = map_chunks(n.div_ceil(CH), |c| {
            (c * CH..((c + 1) * CH).min(n))
                .map(|i| {
                    let (lo, hi) = (i.saturating_sub(l), (i + l).min(n));
                    let (mut sum, mut wsum) = (0f32, 0f32);
                    for p in lo..hi {
                        let gp = g[p + l - i];
                        let row = &s[p * n..(p + 1) * n];
                        let (mut r, mut w) = (0f32, 0f32);
                        for q in lo..hi {
                            let gq = g[q + l - i];
                            r += gq * row[q];
                            w += gq.abs();
                        }
                        sum += gp * r;
                        wsum += gp.abs() * w;
                    }
                    if wsum > 0.0 { sum / wsum } else { 0.0 }
                })
                .collect::<Vec<f32>>()
        })
        .concat();
        let mx = nv.iter().copied().fold(1e-9f32, f32::max);
        for (a, v) in acc.iter_mut().zip(&nv) {
            *a += v.max(0.0) / mx;
        }
    }
    let k = scales.len() as f32;
    acc.iter().map(|v| v / k).collect()
}

fn min_gap() -> usize {
    std::env::var("TONEFOLD_SECTION_GAP").ok().and_then(|v| v.parse().ok()).unwrap_or(MIN_GAP_BEATS)
}

fn peaks(nv: &[f32]) -> Vec<(usize, f32)> {
    let n = nv.len();
    let thr = mean(nv) + std::env::var("TONEFOLD_SECTION_SD").ok().and_then(|v| v.parse().ok()).unwrap_or(PEAK_SD) * std(nv);
    let gap = min_gap();
    (gap / 2..n.saturating_sub(gap / 2))
        .filter(|&i| {
            let (a, b) = (i.saturating_sub(PEAK_HALF), (i + PEAK_HALF + 1).min(n));
            nv[i] >= thr && nv[a..i].iter().all(|&v| v < nv[i]) && nv[i + 1..b].iter().all(|&v| v <= nv[i])
        })
        .map(|i| (i, nv[i]))
        .collect()
}

fn snap(p: &[(usize, f32)], g: &Grid, n: usize) -> Vec<(usize, f32)> {
    let mut s: Vec<(usize, f32)> = p
        .iter()
        .map(|&(i, v)| {
            let b = if g.unit == crate::grid::Unit::Bar {
                let k = g.beat_of.partition_point(|&x| x < i);
                [k.saturating_sub(1), k.min(g.len() - 1)].into_iter().map(|k| g.beat_of[k]).min_by_key(|&b| b.abs_diff(i)).unwrap()
            } else {
                (i + 2) / 4 * 4
            };
            (b, v)
        })
        .collect();
    s.sort_by_key(|x| x.0);
    let mut out: Vec<(usize, f32)> = Vec::new();
    for (b, v) in s {
        match out.last_mut() {
            Some(l) if b - l.0 < min_gap() => {
                if v > l.1 {
                    *l = (b, v);
                }
            }
            _ => out.push((b, v)),
        }
    }
    out.retain(|&(b, _)| b >= min_gap() && b + min_gap() <= n);
    out
}

fn jacobi(mut a: Vec<f64>, m: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0f64; m * m];
    (0..m).for_each(|i| v[i * m + i] = 1.0);
    for _ in 0..60 {
        let off: f64 = (0..m).flat_map(|i| (0..m).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * m + j] * a[i * m + j]).sum();
        if off < 1e-18 {
            break;
        }
        for p in 0..m {
            for q in p + 1..m {
                let apq = a[p * m + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let th = (a[q * m + q] - a[p * m + p]) / (2.0 * apq);
                let t = th.signum() / (th.abs() + libm::sqrt(th * th + 1.0));
                let c = 1.0 / libm::sqrt(t * t + 1.0);
                let s = t * c;
                for k in 0..m {
                    let (akp, akq) = (a[k * m + p], a[k * m + q]);
                    a[k * m + p] = c * akp - s * akq;
                    a[k * m + q] = s * akp + c * akq;
                }
                for k in 0..m {
                    let (apk, aqk) = (a[p * m + k], a[q * m + k]);
                    a[p * m + k] = c * apk - s * aqk;
                    a[q * m + k] = s * apk + c * aqk;
                }
                for k in 0..m {
                    let (vkp, vkq) = (v[k * m + p], v[k * m + q]);
                    v[k * m + p] = c * vkp - s * vkq;
                    v[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut ord: Vec<usize> = (0..m).collect();
    ord.sort_by(|&i, &j| a[i * m + i].total_cmp(&a[j * m + j]));
    (ord.iter().map(|&i| a[i * m + i]).collect(), ord.iter().map(|&i| (0..m).map(|k| v[k * m + i]).collect()).collect())
}

fn kmeans(x: &[Vec<f64>], k: usize) -> Vec<usize> {
    let d2 = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum::<f64>();
    let mut cen = vec![x[0].clone()];
    while cen.len() < k {
        let far = (0..x.len()).max_by(|&i, &j| {
            let (di, dj) = (cen.iter().map(|c| d2(&x[i], c)).fold(f64::INFINITY, f64::min), cen.iter().map(|c| d2(&x[j], c)).fold(f64::INFINITY, f64::min));
            di.total_cmp(&dj).then(j.cmp(&i))
        });
        cen.push(x[far.unwrap()].clone());
    }
    let mut lab = vec![0usize; x.len()];
    for _ in 0..30 {
        for (i, xi) in x.iter().enumerate() {
            lab[i] = (0..k).min_by(|&a, &b| d2(xi, &cen[a]).total_cmp(&d2(xi, &cen[b]))).unwrap();
        }
        for (c, cc) in cen.iter_mut().enumerate() {
            let mem: Vec<&Vec<f64>> = x.iter().zip(&lab).filter(|(_, &l)| l == c).map(|(v, _)| v).collect();
            if !mem.is_empty() {
                *cc = (0..cc.len()).map(|d| mem.iter().map(|v| v[d]).sum::<f64>() / mem.len() as f64).collect();
            }
        }
    }
    lab
}

pub fn cluster(seg: &[Vec<f32>]) -> Vec<usize> {
    let m = seg.len();
    let cosv = |a: &[f32], b: &[f32]| {
        let (d, na, nb) = a.iter().zip(b).fold((0f32, 0f32, 0f32), |(d, x, y), (p, q)| (d + p * q, x + p * p, y + q * q));
        d / libm::sqrtf(na * nb).max(1e-9)
    };
    if m < 3 {
        return if m == 2 && cosv(&seg[1], &seg[0]) < SAME_COS { vec![0, 1] } else { vec![0; m] };
    }
    let dist: Vec<f64> = (0..m * m).map(|ij| (1.0 - cosv(&seg[ij / m], &seg[ij % m]) as f64).max(0.0)).collect();
    let mut off: Vec<f64> = (0..m).flat_map(|i| (i + 1..m).map(move |j| (i, j))).map(|(i, j)| dist[i * m + j]).collect();
    off.sort_by(|a, b| a.total_cmp(b));
    let floor = (0.1 * off[off.len() / 2]).max(1e-3);
    let sig: Vec<f64> = (0..m)
        .map(|i| {
            let mut d: Vec<f64> = (0..m).filter(|&j| j != i).map(|j| dist[i * m + j]).collect();
            d.sort_by(|a, b| a.total_cmp(b));
            d[0].max(floor)
        })
        .collect();
    let aff: Vec<f64> = (0..m * m).map(|ij| libm::exp(-dist[ij] * dist[ij] / (sig[ij / m] * sig[ij % m]))).collect();
    let deg: Vec<f64> = (0..m).map(|i| (0..m).map(|j| aff[i * m + j]).sum::<f64>().max(1e-12)).collect();
    let lap: Vec<f64> = (0..m * m).map(|ij| (if ij / m == ij % m { 1.0 } else { 0.0 }) - aff[ij] / libm::sqrt(deg[ij / m] * deg[ij % m])).collect();
    let (ev, vec) = jacobi(lap, m);
    let kmax = MAX_K.min(m - 1);
    let k = (2..=kmax).max_by(|&a, &b| (ev[a] - ev[a - 1]).total_cmp(&(ev[b] - ev[b - 1])).then(b.cmp(&a))).unwrap();
    let emb: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            let r: Vec<f64> = (0..k).map(|c| vec[c][i]).collect();
            let n = libm::sqrt(r.iter().map(|x| x * x).sum::<f64>()).max(1e-12);
            r.iter().map(|x| x / n).collect()
        })
        .collect();
    let lab = kmeans(&emb, k);
    let mut map: Vec<usize> = Vec::new();
    lab.iter()
        .map(|l| match map.iter().position(|x| x == l) {
            Some(p) => p,
            None => {
                map.push(*l);
                map.len() - 1
            }
        })
        .collect()
}

pub const QUIET_LU: f32 = 1.0;
pub const BREAKDOWN_LU: f32 = 2.0;

fn label(cl: &[usize], lufs: &[f32]) -> Vec<(&'static str, String)> {
    let m = cl.len();
    let med = median(lufs);
    let k = cl.iter().max().map_or(0, |x| x + 1);
    let count: Vec<usize> = (0..k).map(|c| cl.iter().filter(|&&x| x == c).count()).collect();
    let cmean: Vec<f32> = (0..k).map(|c| mean(&(0..m).filter(|&i| cl[i] == c).map(|i| lufs[i]).collect::<Vec<_>>())).collect();
    let chorus = (0..k).filter(|&c| count[c] >= 2 && cmean[c] >= med - QUIET_LU).max_by(|&a, &b| {
        let s = |c: usize| cmean[c] - med + 0.5 * count[c] as f32;
        s(a).total_cmp(&s(b)).then(b.cmp(&a))
    });
    (0..m)
        .map(|i| {
            let (c, rel) = (cl[i], lufs[i] - med);
            let r = |s: &str| format!("{s} ({rel:+.1} LU vs median, cluster seen {}x)", count[c]);
            if Some(c) == chorus {
                ("chorus", r("most-repeated loud cluster"))
            } else if i == 0 {
                ("intro", r("first section"))
            } else if i == m - 1 {
                ("outro", r("last section"))
            } else if rel < -BREAKDOWN_LU {
                ("breakdown", r("interior and quiet"))
            } else if count[c] >= 2 {
                ("verse", r("repeated, not the loudest"))
            } else {
                ("bridge", r("one-off interior section"))
            }
        })
        .collect()
}

pub fn analyze(mel: &LogMel, beats: &[f64], chroma: &[[f32; 12]], g: &Grid, loud: &Loud, invariant: bool, net_bounds: Option<&[(f64, f32)]>) -> Sections {
    let n = beats.len();
    if n < 2 * MIN_GAP_BEATS || g.is_empty() {
        return Sections::default();
    }
    let f = features(mel, beats, chroma);
    let s = ssm(&f, invariant);
    let nv = novelty(&s, n);
    let pk = match net_bounds {
        Some(nb) if !nb.is_empty() => {
            let mut v: Vec<(usize, f32)> = nb
                .iter()
                .filter(|&&(t, _)| t.is_finite())
                .map(|&(t, s)| {
                    let b = beats.iter().enumerate().min_by(|a, c| (a.1 - t).abs().total_cmp(&(c.1 - t).abs())).map_or(0, |(i, _)| i);
                    (b, s.clamp(0.0, 1.0))
                })
                .filter(|&(b, _)| b >= min_gap() && b + min_gap() <= n)
                .collect();
            v.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
            v.dedup_by_key(|x| x.0);
            v
        }
        _ => snap(&peaks(&nv), g, n),
    };
    let top = pk.iter().map(|p| p.1).fold(1e-9f32, f32::max);
    let t_of = |b: usize| beats[b.min(n - 1)];
    let boundaries: Vec<Boundary> = pk.iter().map(|&(b, v)| Boundary { beat: b, unit: g.unit_at(t_of(b)), t: t_of(b), strength: (v / top).clamp(0.0, 1.0) }).collect();
    let mut starts = vec![0usize];
    starts.extend(boundaries.iter().map(|b| b.beat));
    let ends: Vec<usize> = starts.iter().skip(1).copied().chain([n]).collect();
    let t_end_all = *g.t.last().unwrap();
    let seg: Vec<Vec<f32>> = starts
        .iter()
        .zip(&ends)
        .map(|(&a, &b)| {
            let mut v = vec![0f32; f.dim];
            (a..b).for_each(|i| f.row(i).iter().zip(v.iter_mut()).for_each(|(x, y)| *y += x));
            v
        })
        .collect();
    let cl = cluster(&seg);
    let t_start: Vec<f64> = starts.iter().map(|&b| t_of(b)).collect();
    let lufs: Vec<f32> = (0..starts.len()).map(|i| loud.mean(t_start[i], t_start.get(i + 1).copied().unwrap_or(t_end_all))).collect();
    let labels = label(&cl, &lufs);
    let sections = (0..starts.len())
        .map(|i| {
            let te = t_start.get(i + 1).copied().unwrap_or(t_end_all);
            Section {
                start_beat: starts[i],
                end_beat: ends[i],
                start_unit: g.unit_at(t_start[i]),
                end_unit: if i + 1 < starts.len() { g.unit_at(te) } else { g.len() },
                t_start: t_start[i],
                t_end: te,
                letter: (b'A' + (cl[i] % 26) as u8) as char,
                label_guess: labels[i].0,
                rule: labels[i].1.clone(),
                boundary_strength: if i == 0 { 1.0 } else { boundaries[i - 1].strength },
            }
        })
        .collect();
    Sections { boundaries, sections, novelty: nv }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn synth(blocks: &[usize], per: usize) -> (LogMel, Vec<f64>, Vec<[f32; 12]>) {
        let fps = 50.0;
        let (n, spb) = (blocks.len() * per, 25usize);
        let beats: Vec<f64> = (0..n).map(|i| (i * spb) as f64 / fps).collect();
        let frames = n * spb;
        let mut data = vec![0f32; frames * 128];
        let mut chroma = Vec::new();
        for i in 0..n {
            let b = blocks[i / per];
            let mut c = [0.05f32; 12];
            c[(b * 3) % 12] = 1.0;
            c[(b * 3 + 4) % 12] = 0.7;
            chroma.push(c);
            for t in i * spb..(i + 1) * spb {
                for m in 0..128 {
                    data[t * 128 + m] = 2.0 + 3.0 * libm::sinf((m as f32 + 7.0 * b as f32) * 0.15 * (1.0 + b as f32 * 0.4)).abs();
                }
            }
        }
        (LogMel { fps, n_mels: 128, data }, beats, chroma)
    }

    #[test]
    fn finds_the_block_boundaries_and_letters() {
        let blocks = [0, 1, 0, 1, 2, 0];
        let (mel, beats, chroma) = synth(&blocks, 16);
        let g = Grid::new(&beats, &(0..beats.len()).step_by(4).collect::<Vec<_>>());
        let loud = Loud::new(&vec![1e-3; (beats.len() * 25 / 5).max(40)]);
        let s = analyze(&mel, &beats, &chroma, &g, &loud, false, None);
        let found: Vec<usize> = s.boundaries.iter().map(|b| b.beat).collect();
        for want in [16, 32, 48, 64, 80] {
            assert!(found.iter().any(|&b| b.abs_diff(want) <= 4), "boundary {want} missing in {found:?}");
        }
        assert!(found.iter().all(|b| b % 4 == 0), "snapped to bars: {found:?}");
        let letters: String = s.sections.iter().map(|x| x.letter).collect();
        assert_eq!(letters.len(), 6, "{letters} / {found:?}");
        let l: Vec<char> = letters.chars().collect();
        assert_eq!(l[0], l[2], "{letters}");
        assert_eq!(l[0], l[5], "{letters}");
        assert_eq!(l[1], l[3], "{letters}");
        assert_ne!(l[0], l[1], "{letters}");
        assert_ne!(l[4], l[0], "{letters}");
        assert_ne!(l[4], l[1], "{letters}");
    }

    #[test]
    fn transposition_invariant_ssm_matches_shifted_chroma() {
        let n = 12;
        let mut f = Feat { n, dim: 18, data: vec![0.0; n * 18] };
        for i in 0..n {
            let r = &mut f.data[i * 18..(i + 1) * 18];
            r[(i * 5) % 12] = 1.0;
            r[(i * 5 + 4) % 12] = 0.5;
            unit_norm(&mut r[..12]);
        }
        assert!(ssm(&f, true)[1] > 0.49 && ssm(&f, false)[1] < 0.2);
    }

    #[test]
    fn jacobi_recovers_known_eigenvalues() {
        let (ev, _) = jacobi(vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0], 3);
        assert!((ev[0] - 1.0).abs() < 1e-9 && (ev[1] - 3.0).abs() < 1e-9 && (ev[2] - 5.0).abs() < 1e-9);
    }

    #[test]
    fn chorus_is_the_repeated_loud_cluster() {
        let l = label(&[0, 1, 2, 1, 2, 3], &[-20.0, -14.0, -9.0, -14.0, -9.0, -22.0]);
        assert_eq!(l[0].0, "intro");
        assert_eq!(l[5].0, "outro");
        assert_eq!(l[2].0, "chorus");
        assert_eq!(l[1].0, "verse");
        assert_eq!(label(&[0, 1, 0, 1, 0], &[-20.0, -10.0, -23.0, -10.0, -21.0])[2].0, "breakdown");
    }
}
