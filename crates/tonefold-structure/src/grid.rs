
use tonefold_dsp::loudness;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Unit {
    #[default]
    Bar,
    Beat,
}

#[derive(Clone, Debug, Default)]
pub struct Grid {
    pub unit: Unit,
    pub ubar: usize,
    pub bpb: usize,
    pub beat_of: Vec<usize>,
    pub t: Vec<f64>,
}

pub const MIN_BARS: usize = 4;

impl Grid {
    pub fn new(beats: &[f64], bars: &[usize]) -> Self {
        let n = beats.len();
        if n < 2 {
            return Grid { ubar: 1, bpb: 4, ..Grid::default() };
        }
        let mut ibi: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        ibi.sort_by(|a, b| a.total_cmp(b));
        let ibi = ibi[ibi.len() / 2];
        let beat_t = |i: usize| if i < n { beats[i] } else { beats[n - 1] + (i - (n - 1)) as f64 * ibi };
        let ok = bars.windows(2).all(|w| w[1] > w[0]) && bars.last().is_none_or(|&b| b < n);
        if ok && bars.len() >= MIN_BARS {
            let mut d: Vec<usize> = bars.windows(2).map(|w| w[1] - w[0]).collect();
            d.sort_unstable();
            let bpb = d[d.len() / 2].max(1);
            let mut t: Vec<f64> = bars.iter().map(|&b| beat_t(b)).collect();
            t.push(beat_t(bars[bars.len() - 1] + bpb));
            Grid { unit: Unit::Bar, ubar: 1, bpb, beat_of: bars.to_vec(), t }
        } else {
            Grid { unit: Unit::Beat, ubar: 4, bpb: 4, beat_of: (0..n).collect(), t: (0..=n).map(beat_t).collect() }
        }
    }
    pub fn len(&self) -> usize {
        self.beat_of.len()
    }
    pub fn is_empty(&self) -> bool {
        self.beat_of.is_empty()
    }
    pub fn start(&self, k: usize) -> f64 {
        self.t[k]
    }
    pub fn end(&self, k: usize) -> f64 {
        self.t[k + 1]
    }
    pub fn unit_at(&self, t: f64) -> usize {
        self.t[..self.len()].partition_point(|&s| s <= t).saturating_sub(1).min(self.len().saturating_sub(1))
    }
}

pub struct Loud {
    pub lufs: Vec<f32>,
    off: f64,
}

impl Loud {
    pub fn new(sub_power: &[f64]) -> Self {
        let st = loudness::short_term(sub_power);
        if st.is_empty() {
            let m = sub_power.iter().sum::<f64>() / sub_power.len().max(1) as f64;
            return Loud { lufs: vec![loudness::lufs(m).max(-120.0) as f32], off: 0.0 };
        }
        Loud { lufs: st.iter().map(|&p| loudness::lufs(p).max(-120.0) as f32).collect(), off: 1.5 }
    }
    fn idx(&self, t: f64) -> usize {
        (((t - self.off) * 10.0).round().max(0.0) as usize).min(self.lufs.len() - 1)
    }
    pub fn range(&self, t0: f64, t1: f64) -> &[f32] {
        let a = self.idx(t0);
        let b = self.idx(t1).max(a) + 1;
        &self.lufs[a..b]
    }
    pub fn median(&self, t0: f64, t1: f64) -> f32 {
        median(self.range(t0, t1))
    }
    pub fn mean(&self, t0: f64, t1: f64) -> f32 {
        let r = self.range(t0, t1);
        r.iter().sum::<f32>() / r.len() as f32
    }
}

pub fn median(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

pub fn percentile(v: &[f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let x = q * (s.len() - 1) as f32;
    let (i, f) = (x as usize, x - (x as usize) as f32);
    if i + 1 < s.len() { s[i] + f * (s[i + 1] - s[i]) } else { s[i] }
}

pub fn mean(v: &[f32]) -> f32 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
}

pub fn std(v: &[f32]) -> f32 {
    let m = mean(v);
    libm::sqrtf(mean(&v.iter().map(|x| (x - m) * (x - m)).collect::<Vec<_>>()))
}

pub fn unit_mean(series: &[f32], fps: f64, g: &Grid) -> Vec<f32> {
    (0..g.len())
        .map(|k| {
            let a = ((g.start(k) * fps).round() as usize).min(series.len().saturating_sub(1));
            let b = ((g.end(k) * fps).round() as usize).clamp(a + 1, series.len().max(a + 1));
            mean(&series[a..b.min(series.len())])
        })
        .collect()
}

pub fn absorb_short_runs(st: &mut [bool], hold: usize) {
    loop {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for i in 0..st.len() {
            match runs.last_mut() {
                Some(r) if st[r.0] == st[i] => r.1 = i + 1,
                _ => runs.push((i, i + 1)),
            }
        }
        match runs.iter().filter(|r| r.1 - r.0 < hold).min_by_key(|r| r.1 - r.0) {
            Some(&(a, b)) if runs.len() > 1 => (a..b).for_each(|i| st[i] = !st[i]),
            _ => break,
        }
    }
}
