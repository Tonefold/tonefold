
use crate::key::{KeyEstimate, TONICS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    Major,
    Minor,
    Dom7,
    Dim,
    None,
}

#[derive(Debug, Clone)]
pub struct ChordSeg {
    pub beat_start: usize,
    pub beat_end: usize,
    pub t0_s: f64,
    pub t1_s: f64,
    pub label: String,
    pub root: Option<u8>,
    pub quality: Quality,
    pub confidence: f32,
}

const NS: usize = 49;
const N_STATE: usize = 48;
const BETA: f64 = 10.0;
const LAMBDA: f64 = 3.5;
const BAR_RELIEF: f64 = 1.0;
const OFFBAR_EXTRA: f64 = 1.5;
const DIATONIC: f64 = 1.0;
const FIFTH: f64 = 0.5;
const N_BIAS: f64 = -0.5;
const N_FIT: f64 = 0.58;
const QUALITY_BIAS: [f64; 4] = [0.0, 0.0, -0.6, -0.8];

fn envf(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn nfit() -> f64 {
    envf("TONEFOLD_CHORD_NFIT", N_FIT)
}
fn q_bias(q: usize) -> f64 {
    if q == 2 { envf("TONEFOLD_CHORD_7BIAS", QUALITY_BIAS[2]) } else { QUALITY_BIAS[q] }
}
fn lambda() -> f64 {
    envf("TONEFOLD_CHORD_LAMBDA", LAMBDA)
}

fn pcs(q: usize) -> &'static [usize] {
    [&[0, 4, 7][..], &[0, 3, 7], &[0, 4, 7, 10], &[0, 3, 6]][q]
}

fn unit(v: [f32; 12]) -> [f32; 12] {
    let n = libm::sqrtf(v.iter().map(|x| x * x).sum());
    if n > 0.0 { v.map(|x| x / n) } else { v }
}

fn cos(a: &[f32; 12], b: &[f32; 12]) -> f64 {
    let (na, nb) = (a.iter().map(|x| x * x).sum::<f32>(), b.iter().map(|x| x * x).sum::<f32>());
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    (a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / libm::sqrtf(na * nb)) as f64
}

fn state(s: usize) -> (usize, usize) {
    (s / 12, s % 12)
}

fn diatonic_states(k: &KeyEstimate) -> [bool; NS] {
    let scale: &[usize] = if k.minor { &[0, 2, 3, 5, 7, 8, 11] } else { &[0, 2, 4, 5, 7, 9, 11] };
    let ins = |pc: usize| scale.contains(&((pc + 12 - k.tonic as usize) % 12));
    let mut d = [false; NS];
    for s in 0..N_STATE {
        let (q, r) = state(s);
        d[s] = match q {
            2 => (r + 12 - k.tonic as usize) % 12 == 7 && pcs(0).iter().all(|n| ins((r + n) % 12)),
            _ => pcs(q).iter().all(|n| ins((r + n) % 12)),
        };
    }
    d
}

pub fn chords(beat_chroma: &[([f32; 12], [f32; 12])], beats_s: &[f64], key: Option<&KeyEstimate>, bar_starts: &[usize]) -> Vec<ChordSeg> {
    let t_len = beat_chroma.len();
    if t_len == 0 || beats_s.len() < t_len + 1 {
        return Vec::new();
    }
    let (mut tt, mut bt) = (vec![[0f32; 12]; N_STATE], vec![[0f32; 12]; N_STATE]);
    for s in 0..N_STATE {
        let (q, r) = state(s);
        for &n in pcs(q) {
            tt[s][(r + n) % 12] = 1.0;
        }
        bt[s][r] = 1.0;
        bt[s][(r + 7) % 12] = 0.4;
    }
    let flat = [1f32; 12];
    let emit: Vec<[f64; NS]> = beat_chroma
        .iter()
        .map(|(tr, bs)| {
            let mut e = [0f64; NS];
            let (tr, bs) = (unit(*tr), unit(*bs));
            let tsum: f32 = tr.iter().sum();
            for s in 0..N_STATE {
                e[s] = BETA * (0.7 * cos(&tr, &tt[s]) + 0.3 * cos(&bs, &bt[s])) + q_bias(state(s).0);
            }
            e[N_STATE] = if tsum <= 1e-6 {
                BETA * 1.5
            } else {
                let f = cos(&tr, &flat);
                BETA * (0.7 * f * f * f * f + 0.3 * 0.5).max(nfit()) + N_BIAS
            };
            e
        })
        .collect();
    let dia = key.map(diatonic_states);
    let mut is_bar = vec![false; t_len];
    for &b in bar_starts {
        if b < t_len {
            is_bar[b] = true;
        }
    }
    let have_bars = !bar_starts.is_empty();
    let build = |lam: f64| -> Vec<f64> {
        let mut a = vec![0f64; NS * NS];
        for i in 0..NS {
            for j in 0..NS {
                a[i * NS + j] = if i == j {
                    0.0
                } else {
                    let mut c = -lam;
                    if dia.as_ref().is_some_and(|d| d[j]) {
                        c += DIATONIC;
                    }
                    if i < N_STATE && j < N_STATE && ((state(j).1 + 12 - state(i).1) % 12 == 7 || (state(i).1 + 12 - state(j).1) % 12 == 7) {
                        c += FIFTH;
                    }
                    c
                };
            }
        }
        a
    };
    let lam = lambda();
    let (a_plain, a_bar, a_off) = (build(lam), build(lam - BAR_RELIEF), build(lam + OFFBAR_EXTRA));
    let at = |t: usize| if !have_bars { &a_plain } else if is_bar[t] { &a_bar } else { &a_off };
    let mut delta = emit[0];
    let mut back = vec![[0u8; NS]; t_len];
    for t in 1..t_len {
        let a = at(t);
        let mut nd = [0f64; NS];
        for j in 0..NS {
            let (mut bi, mut bv) = (0usize, f64::NEG_INFINITY);
            for i in 0..NS {
                let v = delta[i] + a[i * NS + j];
                if v > bv {
                    (bi, bv) = (i, v);
                }
            }
            nd[j] = bv + emit[t][j];
            back[t][j] = bi as u8;
        }
        delta = nd;
    }
    let mut path = vec![0usize; t_len];
    path[t_len - 1] = (0..NS).max_by(|&a, &b| delta[a].total_cmp(&delta[b]).then(b.cmp(&a))).unwrap();
    for t in (1..t_len).rev() {
        path[t - 1] = back[t][path[t]] as usize;
    }
    let ex = |a: &Vec<f64>| a.iter().map(|v| libm::exp(*v)).collect::<Vec<f64>>();
    let (p_plain, p_bar, p_off) = (ex(&a_plain), ex(&a_bar), ex(&a_off));
    let pt = |t: usize| if !have_bars { &p_plain } else if is_bar[t] { &p_bar } else { &p_off };
    let like = |t: usize| {
        let m = emit[t].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        emit[t].map(|v| libm::exp(v - m))
    };
    let norm = |v: &mut [f64; NS]| {
        let s: f64 = v.iter().sum();
        v.iter_mut().for_each(|x| *x /= s);
    };
    let mut fwd = vec![[0f64; NS]; t_len];
    fwd[0] = like(0);
    norm(&mut fwd[0]);
    for t in 1..t_len {
        let (l, p) = (like(t), pt(t));
        let mut v = [0f64; NS];
        for j in 0..NS {
            v[j] = (0..NS).map(|i| fwd[t - 1][i] * p[i * NS + j]).sum::<f64>() * l[j];
        }
        norm(&mut v);
        fwd[t] = v;
    }
    let mut post = fwd;
    let mut b = [1.0 / NS as f64; NS];
    for t in (0..t_len).rev() {
        let mut v = [0f64; NS];
        for j in 0..NS {
            v[j] = post[t][j] * b[j];
        }
        norm(&mut v);
        post[t] = v;
        if t > 0 {
            let (l, p) = (like(t), pt(t));
            let mut nb = [0f64; NS];
            for i in 0..NS {
                nb[i] = (0..NS).map(|j| p[i * NS + j] * l[j] * b[j]).sum();
            }
            norm(&mut nb);
            b = nb;
        }
    }
    let mut segs = Vec::new();
    let mut a = 0;
    while a < t_len {
        let mut e = a + 1;
        while e < t_len && path[e] == path[a] {
            e += 1;
        }
        let s = path[a];
        let conf = (a..e)
            .map(|t| {
                let other = (0..NS).filter(|&j| j != s).map(|j| post[t][j]).fold(0f64, f64::max);
                (post[t][s] - other) as f32
            })
            .sum::<f32>()
            / (e - a) as f32;
        let (root, quality, label) = if s == N_STATE {
            (None, Quality::None, "N".to_string())
        } else {
            let (q, r) = state(s);
            let (qual, suf) = [(Quality::Major, ""), (Quality::Minor, "m"), (Quality::Dom7, "7"), (Quality::Dim, "dim")][q];
            (Some(r as u8), qual, format!("{}{}", TONICS[r], suf))
        };
        segs.push(ChordSeg { beat_start: a, beat_end: e, t0_s: beats_s[a], t1_s: beats_s[e], label, root, quality, confidence: conf });
        a = e;
    }
    segs
}

pub fn harmonic_rhythm(segs: &[ChordSeg], n_beats: usize, beats_per_bar: usize) -> f64 {
    if n_beats == 0 || beats_per_bar == 0 {
        return 0.0;
    }
    segs.len().saturating_sub(1) as f64 / (n_beats as f64 / beats_per_bar as f64)
}

pub fn roman(key: &KeyEstimate, seg: &ChordSeg) -> String {
    let Some(r) = seg.root else { return "N".into() };
    let d = (r as usize + 12 - key.tonic as usize) % 12;
    let (acc, deg) = if key.minor {
        [("", 0), ("b", 1), ("", 1), ("", 2), ("#", 2), ("", 3), ("b", 4), ("", 4), ("", 5), ("#", 5), ("", 6), ("#", 6)][d]
    } else {
        [("", 0), ("b", 1), ("", 1), ("b", 2), ("", 2), ("", 3), ("b", 4), ("", 4), ("b", 5), ("", 5), ("b", 6), ("", 6)][d]
    };
    let num = ["I", "II", "III", "IV", "V", "VI", "VII"][deg];
    let lower = matches!(seg.quality, Quality::Minor | Quality::Dim);
    let n = if lower { num.to_lowercase() } else { num.to_string() };
    let suf = match seg.quality {
        Quality::Dim => "°",
        Quality::Dom7 => "7",
        _ => "",
    };
    format!("{acc}{n}{suf}")
}

pub fn roman_progression(key: &KeyEstimate, segs: &[ChordSeg]) -> String {
    segs.iter().filter(|s| s.root.is_some()).map(|s| roman(key, s)).collect::<Vec<_>>().join(" ")
}
