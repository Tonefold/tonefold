
use tonefold_dsp::par::map_chunks;
use tonefold_fft::RealFft;

pub const FRAME: usize = 4096;
pub const HOP: usize = 2048;
const BINS: usize = 256;
const NOTES: usize = 84;
const PARTIALS: usize = 20;
const S: f64 = 0.6;
const CHUNK: usize = 32;
const PI: f64 = core::f64::consts::PI;

#[derive(Debug, Clone)]
pub struct Chroma {
    pub fps: f64,
    pub treble: Vec<[f32; 12]>,
    pub bass: Vec<[f32; 12]>,
}

impl Chroma {
    pub fn frames(&self) -> Vec<([f32; 12], [f32; 12])> {
        self.treble.iter().copied().zip(self.bass.iter().copied()).collect()
    }
}

struct Dict {
    dict: Vec<Vec<(usize, f64)>>,
    gram: Vec<f64>,
    wt: [f32; NOTES],
    wb: [f32; NOTES],
}

struct Tables {
    kernel: Vec<(usize, Vec<f32>)>,
    hamming: Vec<f32>,
}

fn bin_hz(b: usize) -> f64 {
    27.5 * libm::exp2((b as f64 - 1.0) / 36.0)
}

fn tables(fs: f64) -> Tables {
    let lin = fs / FRAME as f64;
    let kernel = (0..BINS)
        .map(|b| {
            let fc = bin_hz(b);
            let h = (fc * 0.0194).max(2.0 * lin);
            let lo = (((fc - h) / lin).ceil().max(0.0)) as usize;
            let hi = (((fc + h) / lin).floor() as usize).min(FRAME / 2);
            let w = (lo..=hi.max(lo)).map(|k| (0.5 + 0.5 * libm::cos(PI * (k as f64 * lin - fc) / h)).max(0.0) as f32).collect();
            (lo, w)
        })
        .collect();
    let hamming = (0..FRAME).map(|n| (0.54 - 0.46 * libm::cos(2.0 * PI * n as f64 / FRAME as f64)) as f32).collect();
    Tables { kernel, hamming }
}

fn dictionary() -> Dict {
    let dict: Vec<Vec<(usize, f64)>> = (0..NOTES)
        .map(|n| {
            let mut col = vec![0f64; BINS];
            for k in 1..=PARTIALS {
                let p = (3 * n + 1) as f64 + 36.0 * libm::log2(k as f64);
                let a = libm::pow(S, (k - 1) as f64);
                for b in (libm::floor(p) as isize - 3)..=(libm::ceil(p) as isize + 3) {
                    if (0..BINS as isize).contains(&b) {
                        let d = b as f64 - p;
                        col[b as usize] += a * libm::exp(-d * d / (2.0 * 0.8 * 0.8));
                    }
                }
            }
            let sum: f64 = col.iter().sum();
            col.iter().enumerate().filter(|(_, v)| **v > 1e-6 * sum).map(|(b, v)| (b, v / sum)).collect()
        })
        .collect();
    let dense = |n: usize| {
        let mut v = vec![0f64; BINS];
        for &(b, a) in &dict[n] {
            v[b] = a;
        }
        v
    };
    let cols: Vec<Vec<f64>> = (0..NOTES).map(dense).collect();
    let mut gram = vec![0f64; NOTES * NOTES];
    for i in 0..NOTES {
        for j in 0..NOTES {
            gram[i * NOTES + j] = cols[i].iter().zip(&cols[j]).map(|(a, b)| a * b).sum();
        }
    }
    let (mut wt, mut wb) = ([0f32; NOTES], [0f32; NOTES]);
    for n in 0..NOTES {
        let m = (n + 21) as f64;
        wt[n] = (0.5 - 0.5 * libm::cos(2.0 * PI * (m - 20.0) / 90.0)) as f32;
        if m <= 60.0 {
            wb[n] = (0.5 - 0.5 * libm::cos(2.0 * PI * (m - 20.0) / 40.0)) as f32;
        }
    }
    Dict { dict, gram, wt, wb }
}

fn tuning(rows: &[f32]) -> f64 {
    let mut s = [0f64; 3];
    for r in rows.chunks_exact(BINS) {
        for (b, v) in r.iter().enumerate().skip(36) {
            s[b % 3] += *v as f64;
        }
    }
    let (mut c, mut sn) = (0.0, 0.0);
    for (p, v) in s.iter().enumerate() {
        let a = 2.0 * PI * p as f64 / 3.0;
        c += v * libm::cos(a);
        sn += v * libm::sin(a);
    }
    let mean = (s[0] + s[1] + s[2]) / 3.0;
    if libm::hypot(c, sn) < 1e-3 * mean || mean <= 0.0 {
        return 0.0;
    }
    let p = libm::atan2(sn, c) * 3.0 / (2.0 * PI);
    let d = p - 1.0;
    if d < -1.5 { d + 3.0 } else if d >= 1.5 { d - 3.0 } else { d }
}

fn standardise(y: &mut [f32; BINS], win: &[f64; 37]) {
    let mut out = [0f32; BINS];
    let wsum: f64 = win.iter().sum();
    for k in 18..BINS - 18 {
        let seg = &y[k - 18..=k + 18];
        let mu = seg.iter().zip(win).map(|(v, w)| *v as f64 * w).sum::<f64>() / wsum;
        let var = seg.iter().zip(win).map(|(v, w)| (*v as f64 - mu) * (*v as f64 - mu) * w).sum::<f64>() / wsum;
        let d = y[k] as f64 - mu;
        out[k] = if d > 0.0 { (d / libm::sqrt(var).max(1e-6)) as f32 } else { 0.0 };
    }
    for k in 0..18 {
        out[k] = out[18];
        out[BINS - 1 - k] = out[BINS - 19];
    }
    *y = out;
}

const CAP: usize = 32;
static DICT: std::sync::OnceLock<Dict> = std::sync::OnceLock::new();

fn chol_row(g: &[f64], p: &[usize], i: usize, l: &mut [f64; CAP * CAP]) -> bool {
    for j in 0..=i {
        let mut s = g[p[i] * NOTES + p[j]] + if i == j { 1e-9 } else { 0.0 };
        for k in 0..j {
            s -= l[i * CAP + k] * l[j * CAP + k];
        }
        if i == j {
            if s < 1e-10 {
                return false;
            }
            l[i * CAP + i] = libm::sqrt(s);
        } else {
            l[i * CAP + j] = s / l[j * CAP + j];
        }
    }
    true
}

fn chol_solve(c: &[f64; NOTES], p: &[usize], l: &[f64; CAP * CAP]) -> [f64; CAP] {
    let n = p.len();
    let mut z = [0f64; CAP];
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i * CAP + k] * z[k]).sum();
        z[i] = (c[p[i]] - s) / l[i * CAP + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k * CAP + i] * z[k]).sum();
        z[i] = (z[i] - s) / l[i * CAP + i];
    }
    z
}

fn nnls(g: &[f64], c: &[f64; NOTES], x: &mut [f64; NOTES]) {
    x.fill(0.0);
    let (mut p, mut np, mut inp) = ([0usize; CAP], 0usize, [false; NOTES]);
    let mut l = [0f64; CAP * CAP];
    for _ in 0..3 * CAP {
        let (mut best, mut bw) = (usize::MAX, 1e-7);
        for j in (0..NOTES).filter(|j| !inp[*j]) {
            let w = c[j] - (0..np).map(|a| g[j * NOTES + p[a]] * x[p[a]]).sum::<f64>();
            if w > bw {
                (best, bw) = (j, w);
            }
        }
        if best == usize::MAX || np == CAP {
            break;
        }
        p[np] = best;
        if !chol_row(g, &p, np, &mut l) {
            break;
        }
        (np, inp[best]) = (np + 1, true);
        loop {
            let z = chol_solve(c, &p[..np], &l);
            if z[..np].iter().all(|v| *v > 1e-12) {
                for a in 0..np {
                    x[p[a]] = z[a];
                }
                break;
            }
            let (mut alpha, mut arg) = (1.0f64, usize::MAX);
            for a in 0..np {
                if z[a] <= 1e-12 {
                    let al = x[p[a]] / (x[p[a]] - z[a]).max(1e-300);
                    if al < alpha || arg == usize::MAX {
                        (alpha, arg) = (al, a);
                    }
                }
            }
            for a in 0..np {
                x[p[a]] += alpha * (z[a] - x[p[a]]);
            }
            x[p[arg]] = 0.0;
            let mut k = 0;
            for a in 0..np {
                if x[p[a]] > 1e-12 {
                    p[k] = p[a];
                    k += 1;
                } else {
                    (x[p[a]], inp[p[a]]) = (0.0, false);
                }
            }
            np = k;
            for i in 0..np {
                chol_row(g, &p, i, &mut l);
            }
            if np == 0 {
                break;
            }
        }
    }
}

pub fn nnls_chroma(mono_c: &[f32], fs_c: f64) -> Chroma {
    let fps = fs_c / HOP as f64;
    let frames = mono_c.len() / HOP + 1;
    let tb = tables(fs_c);
    let dc = DICT.get_or_init(dictionary);
    let plan = RealFft::new(FRAME);
    let nch = frames.div_ceil(CHUNK);
    let rows: Vec<f32> = map_chunks(nch, |c| {
        let (mut buf, mut scr, mut out) = (vec![0f32; FRAME], vec![0f32; plan.scratch_len()], vec![[0f32; 2]; plan.out_len()]);
        let mut mag = vec![0f32; plan.out_len()];
        let mut rows = vec![0f32; (CHUNK.min(frames - c * CHUNK)) * BINS];
        for (r, t) in (c * CHUNK..((c + 1) * CHUNK).min(frames)).enumerate() {
            let start = (t * HOP) as isize - (FRAME / 2) as isize;
            let mut e = 0f32;
            for i in 0..FRAME {
                let j = start + i as isize;
                let v = if j >= 0 && (j as usize) < mono_c.len() { mono_c[j as usize] } else { 0.0 };
                e += v * v;
                buf[i] = v * tb.hamming[i];
            }
            if e < 1e-8 * FRAME as f32 {
                continue;
            }
            plan.forward(&buf, &mut scr, &mut out);
            for (m, b) in mag.iter_mut().zip(&out) {
                *m = libm::sqrtf(b[0] * b[0] + b[1] * b[1]);
            }
            for (b, (first, w)) in tb.kernel.iter().enumerate() {
                rows[r * BINS + b] = w.iter().enumerate().map(|(j, wj)| wj * mag.get(first + j).copied().unwrap_or(0.0)).sum();
            }
        }
        rows
    })
    .concat();
    let delta = tuning(&rows);
    let mut win = [0f64; 37];
    for (i, w) in win.iter_mut().enumerate() {
        *w = 0.54 - 0.46 * libm::cos(2.0 * PI * i as f64 / 36.0);
    }
    let parts = map_chunks(nch, |c| {
        let mut out = Vec::new();
        let mut x = [0f64; NOTES];
        for t in c * CHUNK..((c + 1) * CHUNK).min(frames) {
            let src = &rows[t * BINS..(t + 1) * BINS];
            let mut y = [0f32; BINS];
            for (b, v) in y.iter_mut().enumerate() {
                let pos = b as f64 + delta;
                let i = libm::floor(pos);
                let f = (pos - i) as f32;
                let at = |k: f64| src[(k.max(0.0) as usize).min(BINS - 1)];
                *v = (1.0 - f) * at(i) + f * at(i + 1.0);
            }
            standardise(&mut y, &win);
            let mut cvec = [0f64; NOTES];
            for (n, col) in dc.dict.iter().enumerate() {
                cvec[n] = col.iter().map(|&(b, a)| a * y[b] as f64).sum();
            }
            nnls(&dc.gram, &cvec, &mut x);
            let (mut tr, mut bs) = ([0f32; 12], [0f32; 12]);
            for n in 0..NOTES {
                let pc = (n + 9) % 12;
                tr[pc] += dc.wt[n] * x[n] as f32;
                bs[pc] += dc.wb[n] * x[n] as f32;
            }
            out.push((tr, bs));
        }
        out
    });
    let (treble, bass) = parts.into_iter().flatten().unzip();
    Chroma { fps, treble, bass }
}

pub fn beat_sync(c: &Chroma, beats_s: &[f64]) -> Vec<([f32; 12], [f32; 12])> {
    let n = c.treble.len();
    let med = |src: &[[f32; 12]], a: usize, b: usize| {
        let mut o = [0f32; 12];
        let mut tmp = Vec::with_capacity(b - a);
        for k in 0..12 {
            tmp.clear();
            tmp.extend(src[a..b].iter().map(|r| r[k]));
            tmp.sort_by(|x, y| x.total_cmp(y));
            o[k] = if tmp.len() % 2 == 1 { tmp[tmp.len() / 2] } else { 0.5 * (tmp[tmp.len() / 2 - 1] + tmp[tmp.len() / 2]) };
        }
        let m = o.iter().cloned().fold(0f32, f32::max);
        if m > 0.0 {
            o.iter_mut().for_each(|v| *v /= m);
        }
        o
    };
    beats_s
        .windows(2)
        .map(|w| {
            let a = ((w[0] * c.fps).ceil().max(0.0) as usize).min(n.saturating_sub(1));
            let b = ((w[1] * c.fps).ceil().max(0.0) as usize).min(n);
            let (a, b) = if b > a { (a, b) } else { let m = (((w[0] + w[1]) * 0.5 * c.fps).round() as usize).min(n - 1); (m, m + 1) };
            (med(&c.treble, a, b), med(&c.bass, a, b))
        })
        .collect()
}
