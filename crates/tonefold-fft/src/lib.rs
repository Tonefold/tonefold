
pub type C32 = [f32; 2];

pub struct RealFft {
    n: usize,
    m: usize,
    rev: Vec<u32>,
    stages: Vec<(Vec<f32>, Vec<f32>)>,
    rtw: Vec<C32>,
}

fn twiddle(k: usize, n: usize) -> C32 {
    let a = -2.0 * core::f64::consts::PI * (k as f64) / (n as f64);
    let snap = |v: f64| if v.abs() < 1e-12 { 0.0 } else { v as f32 };
    [snap(libm::cos(a)), snap(libm::sin(a))]
}

impl RealFft {
    pub fn new(n: usize) -> Self {
        assert!(n >= 8 && n.is_power_of_two(), "size must be a power of two >= 8");
        let m = n / 2;
        let bits = m.trailing_zeros();
        let rev = (0..m as u32).map(|i| i.reverse_bits() >> (32 - bits)).collect();
        let mut stages = Vec::new();
        let mut len = 8;
        while len <= m {
            let tw: Vec<C32> = (0..len / 2).map(|j| twiddle(j, len)).collect();
            stages.push((tw.iter().map(|t| t[0]).collect(), tw.iter().map(|t| t[1]).collect()));
            len *= 2;
        }
        let rtw = (0..=m).map(|k| twiddle(k, n)).collect();
        Self { n, m, rev, stages, rtw }
    }

    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn scratch_len(&self) -> usize {
        2 * self.m
    }
    pub fn out_len(&self) -> usize {
        self.m + 1
    }

    fn butterflies(&self, re: &mut [f32], im: &mut [f32]) {
        let m = self.m;
        for g in (0..m).step_by(4) {
            let (a0r, a0i, a1r, a1i) = (re[g] + re[g + 1], im[g] + im[g + 1], re[g] - re[g + 1], im[g] - im[g + 1]);
            let (a2r, a2i, a3r, a3i) = (re[g + 2] + re[g + 3], im[g + 2] + im[g + 3], re[g + 2] - re[g + 3], im[g + 2] - im[g + 3]);
            re[g] = a0r + a2r;
            im[g] = a0i + a2i;
            re[g + 2] = a0r - a2r;
            im[g + 2] = a0i - a2i;
            re[g + 1] = a1r + a3i;
            im[g + 1] = a1i - a3r;
            re[g + 3] = a1r - a3i;
            im[g + 3] = a1i + a3r;
        }
        let mut len = 8;
        for (wr, wi) in &self.stages {
            let half = len / 2;
            for i in (0..m).step_by(len) {
                let (ra, rb) = re[i..i + len].split_at_mut(half);
                let (ia, ib) = im[i..i + len].split_at_mut(half);
                for (((ra, ia), (rb, ib)), (wr, wi)) in ra.iter_mut().zip(ia.iter_mut()).zip(rb.iter_mut().zip(ib.iter_mut())).zip(wr.iter().zip(wi.iter())) {
                    let (br, bi) = (*rb, *ib);
                    let tr = br * wr - bi * wi;
                    let ti = br * wi + bi * wr;
                    *rb = *ra - tr;
                    *ib = *ia - ti;
                    *ra += tr;
                    *ia += ti;
                }
            }
            len *= 2;
        }
    }

    pub fn forward(&self, x: &[f32], scratch: &mut [f32], out: &mut [C32]) {
        let m = self.m;
        assert!(x.len() == self.n && scratch.len() == 2 * m && out.len() == m + 1);
        let (re, im) = scratch.split_at_mut(m);
        for k in 0..m {
            let j = self.rev[k] as usize;
            re[j] = x[2 * k];
            im[j] = x[2 * k + 1];
        }
        self.butterflies(re, im);
        for k in 0..=m {
            let (zk, zm) = ([re[k % m], im[k % m]], [re[(m - k) % m], im[(m - k) % m]]);
            let fe = [(zk[0] + zm[0]) * 0.5, (zk[1] - zm[1]) * 0.5];
            let fo = [(zk[1] + zm[1]) * 0.5, -(zk[0] - zm[0]) * 0.5];
            let w = self.rtw[k];
            out[k] = [fe[0] + (w[0] * fo[0] - w[1] * fo[1]), fe[1] + (w[0] * fo[1] + w[1] * fo[0])];
        }
    }

    pub fn inverse(&self, spec: &[C32], scratch: &mut [f32], out: &mut [f32]) {
        let m = self.m;
        assert!(spec.len() == m + 1 && scratch.len() == 2 * m && out.len() == self.n);
        let (zre, zim) = scratch.split_at_mut(m);
        zre[0] = (spec[0][0] + spec[m][0]) * 0.5;
        zim[0] = (spec[0][0] - spec[m][0]) * 0.5;
        let h = m / 2;
        zre[h] = spec[h][0];
        zim[h] = -spec[h][1];
        for k in 1..h {
            let xk = spec[k];
            let xmk = spec[m - k];
            let fe = [(xk[0] + xmk[0]) * 0.5, (xk[1] - xmk[1]) * 0.5];
            let d = [(xk[0] - xmk[0]) * 0.5, (xk[1] + xmk[1]) * 0.5];
            let w = self.rtw[k];
            let wn2 = w[0] * w[0] + w[1] * w[1];
            let fo = [(d[0] * w[0] + d[1] * w[1]) / wn2, (d[1] * w[0] - d[0] * w[1]) / wn2];
            zre[k] = fe[0] - fo[1];
            zim[k] = fe[1] + fo[0];
            zre[m - k] = fe[0] + fo[1];
            zim[m - k] = fo[0] - fe[1];
        }
        for v in zim.iter_mut() {
            *v = -*v;
        }
        for k in 0..m {
            let j = self.rev[k] as usize;
            if j > k {
                zre.swap(k, j);
                zim.swap(k, j);
            }
        }
        self.butterflies(zre, zim);
        for k in 0..m {
            out[2 * k] = zre[k] / m as f32;
            out[2 * k + 1] = -zim[k] / m as f32;
        }
    }
}
