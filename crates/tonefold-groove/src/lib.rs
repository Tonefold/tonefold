
pub mod attack;
pub mod bars;
pub mod drums;
pub mod hpss;
pub mod micro;
pub mod swing;
pub mod sync;

use tonefold_dsp::{pyramid::LogMel, rhythm::Rhythm};

#[derive(Clone, Copy)]
pub struct Native<'a> {
    pub mono: &'a [f32],
    pub rate: u32,
}

#[derive(Debug, Clone)]
pub struct Groove {
    pub grid: bars::Grid,
    pub hpss: hpss::Hpss,
    pub drums: drums::Drums,
    pub swing: swing::Swing,
    pub micro: micro::Micro,
    pub sync: sync::Syncopation,
    pub attack: attack::Attack,
}

pub struct Prep<'a> {
    clock: Clock<'a>,
    grid: bars::Grid,
    hp: hpss::Hpss,
    streams: drums::Streams,
}

pub fn prepare<'a>(m: &LogMel, r: &Rhythm, native: Option<Native<'a>>) -> Prep<'a> {
    let clock = Clock { fps: m.fps, native };
    let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
    let mut lap = tonefold_dsp::sys::Instant::now();
    let mut mark = |n: &str| { if prof { eprintln!("  groove.{n} {:.1} ms", lap.elapsed().as_secs_f64() * 1e3); } lap = tonefold_dsp::sys::Instant::now(); };
    let grid = bars::bars(m, r);
    mark("bars");
    let hp = hpss::hpss(m);
    mark("hpss");
    let streams = drums::streams(&hp, m.fps);
    mark("streams");
    Prep { clock, grid, hp, streams }
}

pub fn finish(p: Prep, m: &LogMel, r: &Rhythm, grid: Option<bars::Grid>) -> Groove {
    let Prep { clock, grid: dsp_grid, mut hp, streams } = p;
    let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
    let lap = tonefold_dsp::sys::Instant::now();
    let (grid, bt) = match grid {
        Some(g) => {
            let bt: Vec<f64> = g.beats_s.iter().map(|s| s * m.fps).collect();
            (g, bt)
        }
        None => {
            let bt = beat_frames(&r.beats, &streams, &clock);
            let mut g = dsp_grid;
            g.beats_s = bt.iter().map(|t| t / m.fps).collect();
            (g, bt)
        }
    };
    let dr = drums::drums(&streams, &grid, &bt, &clock);
    let sw = swing::swing(&streams, &bt);
    let mi = micro::microtiming(&dr, &bt, &clock);
    let sy = sync::syncopation(&dr);
    let at = attack::attack(&hp, &dr, &clock);
    hp.perc_spec = Vec::new();
    if prof { eprintln!("  groove.finish {:.1} ms", lap.elapsed().as_secs_f64() * 1e3); }
    Groove { grid, hpss: hp, drums: dr, swing: sw, micro: mi, sync: sy, attack: at }
}

pub fn analyze(m: &LogMel, r: &Rhythm, native: Option<Native>) -> Groove {
    finish(prepare(m, r, native), m, r, None)
}

const N_WIN: usize = 1024;
const HOP_SAMPLES: f64 = 441.0;
const REFINE_HALF_S: f64 = 0.030;

fn hann() -> &'static [f32] {
    static H: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    H.get_or_init(|| (0..N_WIN).map(|n| (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * n as f64 / N_WIN as f64)) as f32).collect())
}

pub(crate) fn onset_time(b: &[f32], i: usize) -> Option<f64> {
    let w = hann();
    let at = |u: isize| if u >= 0 && (u as usize) < N_WIN { w[u as usize] as f64 } else { 0.0 };
    let mut best: Option<(f64, f64)> = None;
    for j in i.saturating_sub(2).max(2)..=i {
        if j + 4 > b.len() {
            continue;
        }
        let base = b[j - 1].min(b[j - 2]) as f64;
        let y: [f64; 4] = core::array::from_fn(|k| (b[j + k] as f64 - base).max(0.0));
        let ny = libm::sqrt(y.iter().map(|v| v * v).sum::<f64>());
        if ny <= 0.0 {
            continue;
        }
        let sim = |u: isize| {
            let p: [f64; 4] = core::array::from_fn(|k| at(u - (HOP_SAMPLES as isize) * k as isize));
            let np = libm::sqrt(p.iter().map(|v| v * v).sum::<f64>());
            if np <= 0.0 { -1.0 } else { y.iter().zip(&p).map(|(a, c)| a * c).sum::<f64>() / (ny * np) }
        };
        let coarse = (1..N_WIN as isize).step_by(8).map(|u| (sim(u), u)).max_by(|a, c| a.0.total_cmp(&c.0)).unwrap();
        let (s, u) = (coarse.1 - 7..=coarse.1 + 7).filter(|u| *u >= 1).map(|u| (sim(u), u)).max_by(|a, c| a.0.total_cmp(&c.0)).unwrap();
        if best.is_none_or(|b| s > b.0) {
            best = Some((s, j as f64 + u as f64 / HOP_SAMPLES));
        }
    }
    best.filter(|b| b.0 >= 0.9).map(|b| b.1)
}

#[derive(Clone, Copy)]
pub struct Clock<'a> {
    pub fps: f64,
    pub native: Option<Native<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Band {
    Full,
    Low,
    Mid,
    High,
}

fn one_pole_lp(x: &[f32], fc: f64, sr: f64) -> Vec<f32> {
    let a = 1.0 - libm::exp(-2.0 * core::f64::consts::PI * fc / sr);
    let mut y = 0f64;
    x.iter().map(|v| { y += a * (*v as f64 - y); y as f32 }).collect()
}

impl Band {
    fn filter(self, x: &[f32], sr: f64) -> Vec<f32> {
        let lp2 = |x: &[f32], fc| one_pole_lp(&one_pole_lp(x, fc, sr), fc, sr);
        let hp2 = |x: &[f32], fc| x.iter().zip(lp2(x, fc)).map(|(a, b)| a - b).collect::<Vec<f32>>();
        match self {
            Band::Full => x.windows(2).map(|w| w[1] - w[0]).chain(Some(0.0)).collect(),
            Band::Low => lp2(x, 150.0),
            Band::Mid => hp2(&lp2(x, 1500.0), 150.0),
            Band::High => hp2(x, 6000.0),
        }
    }
}

impl Clock<'_> {
    pub fn event(&self, mag: &[f32], i: usize, band: Band) -> f64 {
        let t = onset_time(mag, i).unwrap_or(i as f64 + 2.0);
        self.refine_native(t, band)
    }

    pub fn refine_native(&self, t: f64, band: Band) -> f64 {
        let Some(n) = self.native else { return t };
        let sr = n.rate as f64;
        let c = t / self.fps * sr;
        let block = ((sr / 1000.0).round() as usize).max(1);
        let warm = (0.02 * sr) as usize;
        let a = (c - REFINE_HALF_S * sr).max(0.0) as usize;
        let b = ((c + REFINE_HALF_S * sr) as usize).min(n.mono.len());
        if b < a + 4 * block {
            return t;
        }
        let a0 = a.saturating_sub(warm);
        let f = band.filter(&n.mono[a0..b], sr);
        let nb = (b - a) / block;
        let e: Vec<f64> = (0..nb).map(|k| f[a - a0 + k * block..a - a0 + (k + 1) * block].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() + 1e-12).collect();
        let step = |k: usize| libm::log(e[k]) - libm::log(0.5 * (e[k - 1] + e[k - 2]));
        let Some((k, s)) = (2..nb).map(|k| (k, step(k))).max_by(|x, y| x.1.total_cmp(&y.1)) else { return t };
        let r = ((a + k * block) as f64 + 0.5 * block as f64) / sr * self.fps;
        if s < 0.7 || (r - t).abs() > 1.0 { t } else { r }
    }
}

pub(crate) fn mel_centres(nm: usize) -> Vec<f64> {
    let h2m = |f: f64| if f < 1000.0 { f / (200.0 / 3.0) } else { 15.0 + libm::log(f / 1000.0) / (libm::log(6.4) / 27.0) };
    let m2h = |m: f64| if m < 15.0 { m * (200.0 / 3.0) } else { 1000.0 * libm::exp((m - 15.0) * (libm::log(6.4) / 27.0)) };
    let (lo, hi) = (h2m(30.0), h2m(11_000.0));
    (0..nm).map(|i| m2h(lo + (hi - lo) * (i + 1) as f64 / (nm + 1) as f64)).collect()
}

pub(crate) fn band(c: &[f64], lo: f64, hi: f64) -> std::ops::Range<usize> {
    c.partition_point(|&f| f < lo)..c.partition_point(|&f| f < hi)
}

pub(crate) fn band_flux(m: &LogMel, r: std::ops::Range<usize>) -> Vec<f32> {
    let w = r.len().max(1) as f32;
    (0..m.frames()).map(|t| if t == 0 { 0.0 } else { m.row(t)[r.clone()].iter().zip(&m.row(t - 1)[r.clone()]).map(|(q, p)| (q - p).max(0.0)).sum::<f32>() / w }).collect()
}

pub fn beat_frames(beats: &[usize], st: &drums::Streams, clock: &Clock) -> Vec<f64> {
    const CHUNK: usize = 64;
    let raw: Vec<f64> = tonefold_dsp::par::map_chunks(beats.len().div_ceil(CHUNK), |c| {
        beats[c * CHUNK..((c + 1) * CHUNK).min(beats.len())]
            .iter()
            .map(|&b| {
                let (lo, hi) = (b.saturating_sub(2), (b + 3).min(st.all.len()));
                let i = (lo..hi).max_by(|&x, &y| st.all[x].total_cmp(&st.all[y])).unwrap_or(b);
                clock.event(&st.mag[0], i, Band::Full)
            })
            .collect::<Vec<_>>()
    })
    .concat();
    let n = raw.len();
    (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(4), (i + 5).min(n));
            let k = (b - a) as f64;
            let (mx, my) = ((a..b).map(|j| j as f64).sum::<f64>() / k, raw[a..b].iter().sum::<f64>() / k);
            let sxx: f64 = (a..b).map(|j| (j as f64 - mx).powi(2)).sum();
            let sxy: f64 = (a..b).map(|j| (j as f64 - mx) * (raw[j] - my)).sum();
            if sxx > 0.0 { my + sxy / sxx * (i as f64 - mx) } else { raw[i] }
        })
        .collect()
}

pub(crate) fn grid_bar_positions(g: &bars::Grid, nbeats: usize, bpb: usize) -> Vec<usize> {
    let all: Vec<usize> = if g.downbeat_beats.is_empty() { (0..nbeats).step_by(bpb).collect() } else { g.downbeat_beats.clone() };
    all.into_iter().filter(|s| s + bpb < nbeats).collect()
}

pub(crate) fn locate(bt: &[f64], t: f64) -> Option<(usize, f64)> {
    let i = bt.partition_point(|&b| b <= t);
    if i == 0 || i >= bt.len() {
        return None;
    }
    Some((i - 1, (t - bt[i - 1]) / (bt[i] - bt[i - 1])))
}

#[cfg(test)]
pub(crate) mod synth {
    use tonefold_dsp::{pyramid::{decimate2, log_mel, LogMel}, rhythm::{analyze, Rhythm}};
    pub const FS: f64 = 44100.0;
    pub struct Lcg(pub u32);
    impl Lcg {
        pub fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        }
    }
    pub fn add(x: &mut [f32], t_s: f64, kind: char, amp: f32, rng: &mut Lcg) {
        let s0 = (t_s * FS).round() as usize;
        let (len, _) = match kind { 'K' => (9000, 0), 'S' => (6000, 0), 'H' => (2500, 0), _ => (3000, 0) };
        let mut prev = 0f32;
        for k in 0..len {
            if s0 + k >= x.len() { break; }
            let t = k as f64 / FS;
            let v = match kind {
                'K' => (libm::sin(2.0 * core::f64::consts::PI * 50.0 * t) * libm::exp(-t * 18.0)) as f32 * 1.2,
                'S' => { let n = rng.next(); let d = n - prev; prev = n; (d * 0.5 + 0.5 * libm::sin(2.0 * core::f64::consts::PI * 200.0 * t) as f32) * libm::exp(-t * 30.0) as f32 }
                'H' => { let n = rng.next(); let d = n - prev; prev = n; d * 0.5 * libm::exp(-t * 120.0) as f32 }
                _ => { let a = if k < 400 { k as f32 / 400.0 } else { 1.0 }; a * libm::sin(2.0 * core::f64::consts::PI * 1000.0 * t) as f32 * libm::exp(-t * 60.0) as f32 }
            };
            x[s0 + k] += amp * v;
        }
    }
    pub fn pipeline(x: &[f32]) -> (LogMel, Rhythm) {
        let m = log_mel(&decimate2(x), FS / 2.0);
        let r = analyze(&m);
        (m, r)
    }
}
