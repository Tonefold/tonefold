
use crate::{band, grid_bar_positions, Band, hpss::Hpss, locate, mel_centres, Clock};
use tonefold_dsp::par::map_chunks;

pub const DRUM_GATE: f64 = 0.5;
pub const PEAK_THR: f32 = 0.5;
pub const EXPERIMENTAL: bool = true;
const CH: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Voice {
    Kick = 0,
    Snare = 1,
    Hat = 2,
}
impl Voice {
    pub const ALL: [Voice; 3] = [Voice::Kick, Voice::Snare, Voice::Hat];
    pub fn letter(self) -> char {
        ['K', 'S', 'H'][self as usize]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub voice: Voice,
    pub t: f64,
}

#[derive(Debug, Clone)]
pub struct Drums {
    pub hits: Vec<Hit>,
    pub rows: Vec<String>,
    pub patterns: [Vec<bool>; 3],
    pub conf: [f64; 3],
    pub exact_freq: [f64; 3],
    pub steps: usize,
    pub bars_used: usize,
    pub phased: bool,
    pub experimental: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Streams {
    pub mag: Vec<Vec<f32>>,
    pub all: Vec<f32>,
    pub kick: Vec<f32>,
    pub snare: Vec<f32>,
    pub hat: Vec<f32>,
}

pub fn streams(h: &Hpss, fps: f64) -> Streams {
    let _ = fps;
    let (nm, t) = (h.n_mels, h.perc.len());
    let c = mel_centres(nm);
    let bands = [0..nm, band(&c, 40.0, 120.0), band(&c, 150.0, 300.0), band(&c, 2000.0, 8000.0), band(&c, 6000.0, 11_000.0)];
    let parts = map_chunks(t.div_ceil(CH), |ci| {
        (ci * CH..((ci + 1) * CH).min(t)).map(|tt| bands.clone().map(|r| h.perc_spec[tt * nm + r.start..tt * nm + r.end].iter().sum::<f32>() / r.len().max(1) as f32)).collect::<Vec<_>>()
    });
    let rows: Vec<[f32; 5]> = parts.concat();
    let mag: Vec<Vec<f32>> = (0..5).map(|k| rows.iter().map(|r| r[k]).collect()).collect();
    let flux: Vec<Vec<f32>> = (0..5)
        .map(|k| {
            let b: Vec<f32> = rows.iter().map(|r| r[k]).collect();
            let p = pct(&b, 0.99);
            if p < 1e-5 {
                return vec![0.0; t];
            }
            let cmp: Vec<f32> = b.iter().map(|v| libm::logf(1.0 + 10.0 * v / p)).collect();
            (0..t).map(|i| if i == 0 { 0.0 } else { (cmp[i] - cmp[i - 1]).max(0.0) }).collect()
        })
        .collect();
    let (pl, ph) = (pct(&flux[2], 0.99), pct(&flux[3], 0.99));
    let pk = pct(&flux[1], 0.99).max(1e-9);
    let snare = if pl < 0.05 || ph < 0.05 { vec![0.0; t] } else { (0..t).map(|i| { let s = libm::sqrtf((flux[2][i] / pl) * (flux[3][i] / ph)); let nk = flux[1][i.saturating_sub(1)..(i + 2).min(t)].iter().fold(0f32, |m, v| m.max(*v)) / pk; if s > nk { s } else { 0.0 } }).collect() };
    let mut it = flux.into_iter();
    let all = it.next().unwrap();
    let kick = it.next().unwrap();
    Streams { mag, all, kick, snare, hat: it.nth(1).unwrap() }
}

fn pct(x: &[f32], q: f64) -> f32 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s.get(((s.len() as f64 * q) as usize).min(s.len().saturating_sub(1))).copied().unwrap_or(0.0)
}

pub(crate) fn pick(s: &[f32], floor: f32) -> Vec<usize> {
    let p = pct(s, 0.99);
    if p < floor {
        return vec![];
    }
    let thr = std::env::var("TONEFOLD_DRUM_THR").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(PEAK_THR) * p;
    (2..s.len().saturating_sub(2)).filter(|&i| s[i] > thr && s[i] > s[i - 1] && s[i] > s[i - 2] && s[i] >= s[i + 1] && s[i] >= s[i + 2]).collect()
}

pub fn drums(st: &Streams, grid: &crate::bars::Grid, bt: &[f64], clock: &Clock) -> Drums {
    let mut cands = Vec::new();
    for (v, (s, mi, bd)) in Voice::ALL.iter().zip([(&st.kick, 1, Band::Low), (&st.snare, 3, Band::Mid), (&st.hat, 4, Band::High)]) {
        let floor = if *v == Voice::Snare { 0.5 } else { 0.05 };
        cands.extend(pick(s, floor).into_iter().map(|i| (*v, i, mi, bd)));
    }
    const CHUNK: usize = 128;
    let mut hits: Vec<Hit> = map_chunks(cands.len().div_ceil(CHUNK), |c| cands[c * CHUNK..((c + 1) * CHUNK).min(cands.len())].iter().map(|&(v, i, mi, bd)| Hit { voice: v, t: clock.event(&st.mag[mi], i, bd) }).collect::<Vec<_>>()).concat();
    hits.sort_by(|a, b| a.t.total_cmp(&b.t));
    pattern(hits, grid, bt)
}

fn pattern(hits: Vec<Hit>, grid: &crate::bars::Grid, bt: &[f64]) -> Drums {
    let phased = !grid.downbeat_beats.is_empty();
    let bpb = if phased { grid.beats_per_bar } else { 4 };
    let steps = bpb * 4;
    let starts = grid_bar_positions(grid, bt.len(), bpb);
    let nb = starts.len();
    let mut masks = vec![[vec![false; steps], vec![false; steps], vec![false; steps]]; nb];
    for hit in &hits {
        let Some((i, ph)) = locate(bt, hit.t) else { continue };
        let q = (i as f64 + ph) * 4.0;
        let g = libm::round(q) as usize;
        let beat_step = g;
        let k = starts.partition_point(|&s| s * 4 <= beat_step).saturating_sub(1);
        if starts.is_empty() || beat_step < starts[0] * 4 || beat_step - starts[k] * 4 >= steps {
            continue;
        }
        masks[k][hit.voice as usize][beat_step - starts[k] * 4] = true;
    }
    let mut out = Drums { hits, rows: vec![], patterns: Default::default(), conf: [0.0; 3], exact_freq: [0.0; 3], steps, bars_used: nb, phased, experimental: EXPERIMENTAL };
    if nb < 4 {
        return out;
    }
    for v in 0..3 {
        let win: Vec<bool> = (0..steps).map(|s| masks.iter().filter(|b| b[v][s]).count() * 2 >= nb).collect();
        let f1 = |b: &Vec<bool>| {
            let (tp, fp, fnn) = (0..steps).fold((0f64, 0f64, 0f64), |(a, p, n), s| match (b[s], win[s]) { (true, true) => (a + 1.0, p, n), (true, false) => (a, p + 1.0, n), (false, true) => (a, p, n + 1.0), _ => (a, p, n) });
            if tp + fp + fnn == 0.0 { 1.0 } else { 2.0 * tp / (2.0 * tp + fp + fnn) }
        };
        out.conf[v] = if win.iter().any(|&x| x) { masks.iter().map(|b| f1(&b[v])).sum::<f64>() / nb as f64 } else { 0.0 };
        out.exact_freq[v] = masks.iter().filter(|b| b[v] == win).count() as f64 / nb as f64;
        if out.conf[v] >= DRUM_GATE {
            out.rows.push(format!("{} {}", Voice::ALL[v].letter(), win.iter().map(|&x| if x { 'x' } else { '.' }).collect::<String>()));
        }
        out.patterns[v] = win;
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::{analyze, synth::*};

    pub(crate) fn groove_audio(bpm: f64, bars: usize, snare_shift_s: f64, swing: f64, extra_kick: bool) -> Vec<f32> {
        let spb = 60.0 / bpm;
        let mut x = vec![0f32; (FS * (spb * 4.0 * bars as f64 + 1.0)) as usize];
        let mut rng = Lcg(5);
        for v in x.iter_mut() { *v = rng.next() * 0.002; }
        for b in 0..bars {
            let t0 = 0.5 + b as f64 * 4.0 * spb;
            for beat in 0..4 {
                let tb = t0 + beat as f64 * spb;
                if beat == 0 || beat == 2 { add(&mut x, tb, 'K', 1.0, &mut rng); }
                if beat == 1 || beat == 3 { add(&mut x, tb + snare_shift_s, 'S', 0.8, &mut rng); }
                add(&mut x, tb, 'H', 0.5, &mut rng);
                add(&mut x, tb + spb * swing / (1.0 + swing), 'H', 0.35, &mut rng);
            }
            if extra_kick { add(&mut x, t0 + 2.5 * spb, 'K', 0.8, &mut rng); }
        }
        x
    }

    #[test]
    fn pattern_rows_recover_groove() {
        let x = groove_audio(120.0, 12, 0.0, 1.0, true);
        let (m, r) = pipeline(&x);
        let g = analyze(&m, &r, None);
        let rows = &g.drums.rows;
        println!("{rows:?} conf {:?} phased {}", g.drums.conf, g.drums.phased);
        fn w_rot(want: &str, got: &str) -> bool { want.chars().zip(got.chars()).all(|(a, b)| a != 'x' || b == 'x') && got.matches('x').count() <= want.matches('x').count() + 2 }
        let want = ["x.......x.x.....", "....x.......x...", "x...x...x...x..."];
        for (v, w) in want.iter().enumerate() {
            let p: String = g.drums.patterns[v].iter().map(|&b| if b { 'x' } else { '.' }).collect();
            let rot = |s: &str, k: usize| format!("{}{}", &s[k..], &s[..k]);
            let ok = |k: usize| if v == 0 { w_rot(&rot(w, k), &p) } else { rot(w, k) == p };
            assert!((0..16).step_by(4).any(ok), "voice {v}: got {p}");
        }
    }
}
