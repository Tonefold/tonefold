
use tonefold_dsp::par::map_chunks;

fn fan<T: Send>(parallel: bool, n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if parallel { map_chunks(n, f) } else { (0..n).map(f).collect() }
}

const KERNEL: usize = 5;
const MEL: usize = 128;
const CHUNK: usize = 128;
const PW_BLOCK: usize = 64;

pub const TRACK_CHUNK: usize = 1500;
pub const TRACK_BORDER: usize = 6;
pub const SECTION_CHUNK: usize = 1536;
pub const SECTION_BORDER: usize = 64;

pub struct BeatNet {
    c: usize,
    front: Vec<Front>,
    proj_in: usize,
    bn_in: (f32, f32),
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    blocks: Vec<Block>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
    n_out: usize,
    chunk: usize,
    border: usize,
}

struct Front {
    cin: usize,
    cout: usize,
    pool: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Block {
    dilation: usize,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
}

#[derive(Debug)]
pub struct LoadError(pub &'static str);
impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bad .tfw: {}", self.0)
    }
}
impl std::error::Error for LoadError {}

pub struct Logits {
    pub beat: Vec<f32>,
    pub downbeat: Vec<f32>,
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = w[r * cols + c];
        }
    }
    t
}

#[inline]
pub fn elu(x: f32) -> f32 {
    if x > 0.0 {
        return x;
    }
    let x = x.max(-87.0);
    if x > -0.5 {
        return x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0 + x * (1.0 / 5040.0)))))));
    }
    let k = (x * core::f32::consts::LOG2_E).round();
    let r = (x - k * 0.693_145_75) - k * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(((k as i32 + 127) as u32) << 23) - 1.0
}

impl BeatNet {
    pub fn from_bytes(b: &[u8]) -> Result<Self, LoadError> {
        if b.len() < 16 {
            return Err(LoadError("too short"));
        }
        let (v2, n_out, chunk, border) = match &b[..4] {
            b"TFW1" => (false, 2, TRACK_CHUNK, TRACK_BORDER),
            b"TFW2" => (true, 2, TRACK_CHUNK, TRACK_BORDER),
            b"TFS1" => (true, 1, SECTION_CHUNK, SECTION_BORDER),
            _ => return Err(LoadError("magic")),
        };
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (n_front, c, nb, mut off) = if v2 { (u(4), u(8), u(12), 16) } else { (0, u(4), u(8), 12) };
        if c == 0 || c > 2048 || nb == 0 || nb > 32 || n_front > 8 {
            return Err(LoadError("shape"));
        }
        let mut shapes = Vec::new();
        for _ in 0..n_front {
            shapes.push((u(off), u(off + 4), u(off + 8)));
            off += 12;
        }
        let dil: Vec<usize> = (0..nb).map(|i| u(off + 4 * i)).collect();
        off += 4 * nb;
        let mut take = |n: usize| -> Result<Vec<f32>, LoadError> {
            let end = off + 4 * n;
            let s = b.get(off..end).ok_or(LoadError("truncated"))?;
            off = end;
            Ok(s.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect())
        };
        let bn = if v2 { let v = take(2)?; (v[0], v[1]) } else { (1.0, 0.0) };
        let mut front = Vec::new();
        for (cin, cout, pool) in shapes {
            if cin == 0 || cout == 0 || cout > 1024 || !(1..=MEL).contains(&pool) {
                return Err(LoadError("frontend shape"));
            }
            front.push(Front { cin, cout, pool, w: take(cout * cin * 9)?, b: take(cout)? });
        }
        let freq_left = front.iter().fold(MEL, |f, s| f / s.pool);
        if !front.is_empty() && freq_left != 1 {
            return Err(LoadError("frontend does not collapse frequency to 1 bin"));
        }
        let proj_in = front.last().map_or(MEL, |s| s.cout);
        let proj_w = transpose(&take(c * proj_in)?, c, proj_in);
        let proj_b = take(c)?;
        let mut blocks = Vec::new();
        for d in dil {
            blocks.push(Block { dilation: d, dw_w: transpose(&take(c * KERNEL)?, c, KERNEL), dw_b: take(c)?, pw_w: transpose(&take(c * c)?, c, c), pw_b: take(c)? });
        }
        let head_w = transpose(&take(n_out * c)?, n_out, c);
        let hb = take(n_out)?;
        if off != b.len() {
            return Err(LoadError("trailing bytes"));
        }
        Ok(Self { c, front, proj_in, bn_in: bn, proj_w, proj_b, blocks, head_w, head_b: hb.to_vec(), n_out, chunk, border })
    }

    pub fn params(&self) -> usize {
        self.front.iter().map(|f| f.w.len() + f.b.len()).sum::<usize>() + self.proj_w.len() + self.proj_b.len() + self.blocks.iter().map(|b| b.dw_w.len() + b.dw_b.len() + b.pw_w.len() + b.pw_b.len()).sum::<usize>() + self.head_w.len() + self.n_out
    }

    pub fn forward(&self, mel: &[f32], t: usize) -> Logits {
        self.run(mel, t, true)
    }

    fn frontend(&self, mel: &[f32], t: usize, parallel: bool) -> Vec<f32> {
        let (sc, off) = self.bn_in;
        let tp = t + 2;
        let pad = |fin: usize| fin + 2;
        let mut cur = vec![0f32; pad(MEL) * tp];
        for f in 0..MEL {
            let row = &mut cur[(f + 1) * tp + 1..(f + 1) * tp + 1 + t];
            for (ti, d) in row.iter_mut().enumerate() {
                *d = mel[ti * MEL + f] * sc + off;
            }
        }
        let mut fin = MEL;
        for st in &self.front {
            let fout = fin / st.pool;
            let (fp, cin) = (pad(fin), st.cin);
            let planes = fan(parallel, st.cout, |co| {
                let mut acc = vec![st.b[co]; fin * t];
                for ci in 0..cin {
                    let src = &cur[ci * fp * tp..(ci + 1) * fp * tp];
                    for fo in 0..fin {
                        let (r0, r1, r2) = (&src[fo * tp..(fo + 1) * tp], &src[(fo + 1) * tp..(fo + 2) * tp], &src[(fo + 2) * tp..(fo + 3) * tp]);
                        let w = &st.w[(co * cin + ci) * 9..(co * cin + ci) * 9 + 9];
                        let dst = &mut acc[fo * t..(fo + 1) * t];
                        for (i, d) in dst.iter_mut().enumerate() {
                            let mut v = *d;
                            v += w[0] * r0[i];
                            v += w[3] * r0[i + 1];
                            v += w[6] * r0[i + 2];
                            v += w[1] * r1[i];
                            v += w[4] * r1[i + 1];
                            v += w[7] * r1[i + 2];
                            v += w[2] * r2[i];
                            v += w[5] * r2[i + 1];
                            v += w[8] * r2[i + 2];
                            *d = v;
                        }
                    }
                }
                let fop = pad(fout);
                let mut out = vec![0f32; fop * tp];
                for fo in 0..fout {
                    let orow = &mut out[(fo + 1) * tp + 1..(fo + 1) * tp + 1 + t];
                    orow.copy_from_slice(&acc[fo * st.pool * t..(fo * st.pool + 1) * t]);
                    for k in 1..st.pool {
                        let srow = &acc[(fo * st.pool + k) * t..(fo * st.pool + k + 1) * t];
                        for (o, &a) in orow.iter_mut().zip(srow) {
                            *o = o.max(a);
                        }
                    }
                    for o in orow.iter_mut() {
                        *o = elu(*o);
                    }
                }
                out
            });
            cur = planes.concat();
            fin = fout;
        }
        debug_assert_eq!(fin, 1);
        let fp = pad(fin);
        let mut out = vec![0f32; t * self.proj_in];
        for ch in 0..self.proj_in {
            let row = &cur[ch * fp * tp + tp + 1..ch * fp * tp + tp + 1 + t];
            for (ti, v) in row.iter().enumerate() {
                out[ti * self.proj_in + ch] = *v;
            }
        }
        out
    }

    fn run(&self, mel: &[f32], t: usize, parallel: bool) -> Logits {
        assert_eq!(mel.len(), t * MEL);
        let c = self.c;
        let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
        let p0 = tonefold_dsp::sys::Instant::now();
        let feat = if self.front.is_empty() { std::borrow::Cow::Borrowed(mel) } else { std::borrow::Cow::Owned(self.frontend(mel, t, parallel)) };
        let p_front = p0.elapsed().as_secs_f64() * 1e3;
        let p1 = tonefold_dsp::sys::Instant::now();
        let (feat, fin) = (feat.as_ref(), self.proj_in);
        let mut x: Vec<f32> = fan(parallel, t.div_ceil(CHUNK), |k| {
            let (a, b) = (k * CHUNK, ((k + 1) * CHUNK).min(t));
            let mut out = Vec::with_capacity((b - a) * c);
            for f in a..b {
                let mut acc = self.proj_b.clone();
                for (i, m) in feat[f * fin..(f + 1) * fin].iter().enumerate() {
                    for (o, w) in acc.iter_mut().zip(&self.proj_w[i * c..(i + 1) * c]) {
                        *o += m * w;
                    }
                }
                out.extend_from_slice(&acc);
            }
            out
        })
        .concat();
        for blk in &self.blocks {
            let cur = &x;
            let next: Vec<f32> = fan(parallel, t.div_ceil(CHUNK), |k| {
                let (a, b) = (k * CHUNK, ((k + 1) * CHUNK).min(t));
                let mut out = Vec::with_capacity((b - a) * c);
                let mut dw = vec![0f32; PW_BLOCK * c];
                let mut z = vec![0f32; PW_BLOCK * c];
                let zero_row = vec![0f32; c];
                let mut f = a;
                while f < b {
                    let n = (b - f).min(PW_BLOCK);
                    for j in 0..n {
                        let d = &mut dw[j * c..(j + 1) * c];
                        let row = |tap: usize| -> &[f32] {
                            let src = (f + j) as isize + (tap as isize - (KERNEL / 2) as isize) * blk.dilation as isize;
                            if src < 0 || src >= t as isize { &zero_row } else { &cur[src as usize * c..(src as usize + 1) * c] }
                        };
                        let (x0, x1, x2, x3, x4) = (&row(0)[..c], &row(1)[..c], &row(2)[..c], &row(3)[..c], &row(4)[..c]);
                        let (w0, w1, w2, w3, w4) = (&blk.dw_w[..c], &blk.dw_w[c..2 * c], &blk.dw_w[2 * c..3 * c], &blk.dw_w[3 * c..4 * c], &blk.dw_w[4 * c..5 * c]);
                        let (b, d) = (&blk.dw_b[..c], &mut d[..c]);
                        for o in 0..c {
                            let mut v = b[o];
                            v += w0[o] * x0[o];
                            v += w1[o] * x1[o];
                            v += w2[o] * x2[o];
                            v += w3[o] * x3[o];
                            v += w4[o] * x4[o];
                            d[o] = v;
                        }
                        z[j * c..(j + 1) * c].copy_from_slice(&blk.pw_b);
                    }
                    const OB: usize = 16;
                    debug_assert_eq!(c % OB, 0);
                    debug_assert_eq!(PW_BLOCK % 4, 0);
                    let mut o0 = 0;
                    while o0 < c {
                        let mut j0 = 0;
                        while j0 < n {
                            let (d0, d1, d2, d3) = (&dw[j0 * c..], &dw[(j0 + 1) * c..], &dw[(j0 + 2) * c..], &dw[(j0 + 3) * c..]);
                            let mut a0 = [0f32; OB];
                            let mut a1 = [0f32; OB];
                            let mut a2 = [0f32; OB];
                            let mut a3 = [0f32; OB];
                            a0.copy_from_slice(&z[j0 * c + o0..j0 * c + o0 + OB]);
                            a1.copy_from_slice(&z[(j0 + 1) * c + o0..(j0 + 1) * c + o0 + OB]);
                            a2.copy_from_slice(&z[(j0 + 2) * c + o0..(j0 + 2) * c + o0 + OB]);
                            a3.copy_from_slice(&z[(j0 + 3) * c + o0..(j0 + 3) * c + o0 + OB]);
                            for i in 0..c {
                                let wr = &blk.pw_w[i * c + o0..i * c + o0 + OB];
                                let (v0, v1, v2, v3) = (d0[i], d1[i], d2[i], d3[i]);
                                for k in 0..OB {
                                    a0[k] += v0 * wr[k];
                                    a1[k] += v1 * wr[k];
                                    a2[k] += v2 * wr[k];
                                    a3[k] += v3 * wr[k];
                                }
                            }
                            for (jj, a) in [a0, a1, a2, a3].iter().enumerate() {
                                if j0 + jj < n {
                                    z[(j0 + jj) * c + o0..(j0 + jj) * c + o0 + OB].copy_from_slice(a);
                                }
                            }
                            j0 += 4;
                        }
                        o0 += OB;
                    }
                    for j in 0..n {
                        let xr = &cur[(f + j) * c..(f + j + 1) * c];
                        out.extend(z[j * c..(j + 1) * c].iter().zip(xr).map(|(z, r)| r + elu(*z)));
                    }
                    f += n;
                }
                out
            })
            .concat();
            x = next;
        }
        if prof { eprintln!("  net.run n_out {} t {t}: frontend {p_front:.1} ms, tcn {:.1} ms", self.n_out, p1.elapsed().as_secs_f64() * 1e3); }
        let n = self.n_out;
        let mut heads = vec![Vec::with_capacity(t); n];
        for f in 0..t {
            for (o, h) in heads.iter_mut().enumerate() {
                let mut acc = self.head_b[o];
                for (i, v) in x[f * c..(f + 1) * c].iter().enumerate() {
                    acc += v * self.head_w[i * n + o];
                }
                h.push(acc);
            }
        }
        let mut it = heads.into_iter();
        let beat = it.next().unwrap_or_default();
        Logits { beat, downbeat: it.next().unwrap_or_default() }
    }

    pub fn forward_track(&self, mel: &[f32], t: usize) -> Logits {
        assert_eq!(mel.len(), t * MEL);
        let (chunk, border) = (self.chunk as isize, self.border as isize);
        let step = chunk - 2 * border;
        let mut starts: Vec<isize> = Vec::new();
        let mut s = -border;
        while s < t as isize - border {
            starts.push(s);
            s += step;
        }
        if starts.is_empty() {
            starts.push(-border);
        }
        if t as isize > step {
            *starts.last_mut().unwrap() = t as isize - (chunk - border);
        }
        if std::env::var_os("TONEFOLD_PROFILE").is_some() { eprintln!("  net.chunks {} (n_out {}, t {t})", starts.len(), self.n_out); }
        let outs = fan(true, starts.len(), |i| {
            let start = starts[i];
            let lo = start.max(0) as usize;
            let hi = ((start + chunk) as usize).min(t);
            let left = (-start).max(0) as usize;
            let right = border.min(start + chunk - t as isize).max(0) as usize;
            let n = left + (hi - lo) + right;
            let mut buf = vec![0f32; n * MEL];
            buf[left * MEL..(left + hi - lo) * MEL].copy_from_slice(&mel[lo * MEL..hi * MEL]);
            (n, self.run(&buf, n, false))
        });
        let mut beat = vec![f32::MIN; t];
        let mut down = vec![f32::MIN; t];
        for (i, &start) in starts.iter().enumerate().rev() {
            let (n, out) = &outs[i];
            let n = *n;
            let dst = (start + border) as usize;
            let keep = (n - 2 * self.border).min(t - dst);
            beat[dst..dst + keep].copy_from_slice(&out.beat[self.border..self.border + keep]);
            if self.n_out > 1 {
                down[dst..dst + keep].copy_from_slice(&out.downbeat[self.border..self.border + keep]);
            }
        }
        Logits { beat, downbeat: down }
    }
}

pub fn pick(l: &Logits, fps: f64) -> (Vec<f64>, Vec<usize>) {
    fn peaks(x: &[f32]) -> Vec<usize> {
        let n = x.len();
        let mut p: Vec<usize> = (0..n)
            .filter(|&i| x[i] > 0.0 && x[i] >= x[i.saturating_sub(3)..(i + 4).min(n)].iter().cloned().fold(f32::MIN, f32::max))
            .collect();
        let mut out: Vec<usize> = Vec::new();
        for i in p.drain(..) {
            match out.last() {
                Some(&j) if i - j <= 1 => {
                    if x[i] > x[j] {
                        *out.last_mut().unwrap() = i;
                    }
                }
                _ => out.push(i),
            }
        }
        out
    }
    let beats = peaks(&l.beat);
    let downs = peaks(&l.downbeat);
    let mut idx: Vec<usize> = downs
        .iter()
        .filter_map(|&d| beats.iter().enumerate().min_by_key(|(_, &b)| (b as isize - d as isize).unsigned_abs()).map(|(i, _)| i))
        .collect();
    idx.dedup();
    (beats.iter().map(|&b| b as f64 / fps).collect(), idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elu_accuracy() {
        let mut worst = 0f64;
        let mut x = -20.0f32;
        while x < 5.0 {
            let exact = if x > 0.0 { x as f64 } else { libm::expm1(x as f64) };
            worst = worst.max((elu(x) as f64 - exact).abs() / exact.abs().max(1e-3));
            x += 0.00137;
        }
        assert!(worst < 2e-6, "worst relative error {worst}");
    }
}
