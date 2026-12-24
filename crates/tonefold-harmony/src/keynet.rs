
use std::sync::OnceLock;

const PITCH: usize = 12;
const KT: usize = 3;
const KP: usize = 3;

pub struct KeyNet {
    c: usize,
    trunk: Vec<(Vec<f32>, Vec<f32>, usize)>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

#[derive(Debug)]
pub struct LoadError(pub &'static str);
impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bad .tfk: {}", self.0)
    }
}
impl std::error::Error for LoadError {}

pub fn get() -> Option<&'static KeyNet> {
    static NET: OnceLock<Option<KeyNet>> = OnceLock::new();
    NET.get_or_init(|| {
        let w = tonefold_dsp::weights("TONEFOLD_KEYNET", "keynet.tfk", include_bytes!("../../../data/keynet.tfk"))?;
        KeyNet::from_bytes(&w).map_err(|e| eprintln!("tonefold: {e}")).ok()
    })
    .as_ref()
}

#[inline]
fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { libm::expm1f(x) }
}

impl KeyNet {
    pub fn from_bytes(b: &[u8]) -> Result<Self, LoadError> {
        if b.len() < 12 || &b[..4] != b"TFK1" {
            return Err(LoadError("magic"));
        }
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (n, c) = (u(4), u(8));
        if n == 0 || n > 16 || c == 0 || c > 512 {
            return Err(LoadError("shape"));
        }
        let mut off = 12;
        let mut take = |k: usize| -> Result<Vec<f32>, LoadError> {
            let end = off + 4 * k;
            let s = b.get(off..end).ok_or(LoadError("truncated"))?;
            off = end;
            Ok(s.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect())
        };
        let mut trunk = Vec::new();
        for i in 0..n {
            let cin = if i == 0 { 2 } else { c };
            trunk.push((take(c * cin * KT * KP)?, take(c)?, cin));
        }
        let head_w = take(2 * c * 1 * KP)?;
        let head_b = take(2)?;
        if off != b.len() {
            return Err(LoadError("trailing bytes"));
        }
        Ok(Self { c, trunk, head_w, head_b })
    }

    pub fn params(&self) -> usize {
        self.trunk.iter().map(|(w, b, _)| w.len() + b.len()).sum::<usize>() + self.head_w.len() + self.head_b.len()
    }

    pub fn forward(&self, chroma: &[([f32; 12], [f32; 12])]) -> [f32; 24] {
        let t = chroma.len();
        if t == 0 {
            return [0.0; 24];
        }
        let plane = PITCH * t;
        let mut cur = vec![0f32; 2 * plane];
        for (bi, (tr, ba)) in chroma.iter().enumerate() {
            for p in 0..PITCH {
                cur[p * t + bi] = tr[p];
                cur[plane + p * t + bi] = ba[p];
            }
        }
        let mut cin = 2;
        for (w, bias, _) in &self.trunk {
            let c = self.c;
            let cur_ref = &cur;
            let planes: Vec<Vec<f32>> = tonefold_dsp::par::map_chunks(c, |co| {
                let mut out = vec![bias[co]; plane];
                for ci in 0..cin {
                    let src = &cur_ref[ci * plane..(ci + 1) * plane];
                    for kt in 0..KT {
                        let d = kt as isize - 1;
                        let lo = (-d).max(0) as usize;
                        let hi = (t as isize - d).min(t as isize) as usize;
                        if lo >= hi {
                            continue;
                        }
                        for kp in 0..KP {
                            let wv = w[((co * cin + ci) * KT + kt) * KP + kp];
                            if wv == 0.0 {
                                continue;
                            }
                            let r = (kp + PITCH - 1) % PITCH;
                            for p in 0..PITCH {
                                let srow = &src[((p + r) % PITCH) * t..((p + r) % PITCH + 1) * t];
                                let drow = &mut out[p * t..(p + 1) * t];
                                let s_lo = (lo as isize + d) as usize;
                                for (o, v) in drow[lo..hi].iter_mut().zip(&srow[s_lo..s_lo + (hi - lo)]) {
                                    *o += wv * v;
                                }
                            }
                        }
                    }
                }
                for v in out.iter_mut() {
                    *v = elu(*v);
                }
                out
            });
            cur = planes.concat();
            cin = c;
        }
        let mut out = [0f32; 24];
        for m in 0..2 {
            for p in 0..PITCH {
                let mut acc = 0f64;
                for bi in 0..t {
                    let mut v = self.head_b[m];
                    for ci in 0..self.c {
                        for kp in 0..KP {
                            v += self.head_w[(m * self.c + ci) * KP + kp] * cur[ci * plane + ((p + kp + PITCH - 1) % PITCH) * t + bi];
                        }
                    }
                    acc += v as f64;
                }
                out[m * PITCH + p] = (acc / t as f64) as f32;
            }
        }
        out
    }

    pub fn predict(&self, chroma: &[([f32; 12], [f32; 12])]) -> (u8, bool, f32) {
        let l = self.forward(chroma);
        let mut idx: Vec<usize> = (0..24).collect();
        idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
        let max = l[idx[0]];
        let sum: f32 = l.iter().map(|v| libm::expf(v - max)).sum();
        let p0 = 1.0 / sum;
        let p1 = libm::expf(l[idx[1]] - max) / sum;
        ((idx[0] % PITCH) as u8, idx[0] >= PITCH, (p0 - p1).clamp(0.0, 1.0))
    }
}
