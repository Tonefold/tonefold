
use crate::curves::Curves;
use crate::grid::{absorb_short_runs, mean, median, percentile, Grid, Unit};

pub const DROP_LOW_DB: f32 = 4.0;
pub const DROP_MIN_RUN_BARS: usize = 2;
pub const DROP_MAX_RUN_BARS: usize = 8;
pub const DROP_JUMP_DB: f32 = 8.0;
pub const DROP_RECOVER_DB: f32 = 3.0;
pub const DROP_LU: f32 = 1.5;
pub const BU_WINDOWS_BARS: [usize; 2] = [4, 8];
pub const BU_CENT_RISE: f32 = 1.10;
pub const BU_DENSITY_RATIO: f32 = 1.8;
pub const BU_LOW_CUT_DB: f32 = 3.0;
pub const BU_DROP_BONUS: f32 = 0.2;
pub const ARC_MAX_SEG: usize = 6;
pub const ARC_MIN_SEG_BARS: usize = 4;
pub const ARC_SEG_COST: f64 = 0.25;
pub const ARC_DELTA: f32 = 0.12;
pub const LAYER_ON: f32 = 0.6;
pub const LAYER_OFF: f32 = 0.4;
pub const LAYER_HOLD_BARS: usize = 2;
pub const SILENCE_LUFS: f64 = -60.0;
pub const SILENCE_MIN_S: f64 = 0.5;
pub const TEMPO_REL: f64 = 0.04;
pub const TEMPO_OCTAVE_GUARD: f64 = 0.4;
pub const TEMPO_SETTLE: f64 = 0.02;

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Kind {
    Drop,
    Buildup,
    Breakdown,
    Peak,
    LayerIn,
    LayerOut,
    Silence,
    TempoChange,
    KeyChange,
    VocalIn,
    VocalOut,
    Repeat,
    Surprise,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Drop => "drop",
            Kind::Buildup => "buildup",
            Kind::Breakdown => "breakdown",
            Kind::Peak => "peak",
            Kind::LayerIn => "layer_in",
            Kind::LayerOut => "layer_out",
            Kind::Silence => "silence",
            Kind::TempoChange => "tempo_change",
            Kind::KeyChange => "key_change",
            Kind::VocalIn => "vocal_in",
            Kind::VocalOut => "vocal_out",
            Kind::Repeat => "repeat",
            Kind::Surprise => "surprise",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Event {
    pub index: usize,
    pub t: f64,
    pub kind: Kind,
    pub strength: f32,
    pub cues: Vec<(&'static str, f32)>,
}

fn ev(g: &Grid, index: usize, kind: Kind, strength: f32, cues: Vec<(&'static str, f32)>) -> Event {
    Event { index, t: g.start(index.min(g.len() - 1)), kind, strength: strength.clamp(0.0, 1.0), cues }
}

pub fn drops(c: &Curves, g: &Grid) -> Vec<Event> {
    let (n, ub) = (g.len(), g.ubar);
    let mut out = Vec::new();
    for k in 1..n {
        let mut r = 0;
        while r < DROP_MAX_RUN_BARS * ub && k > r && c.low[k - 1 - r] < -DROP_LOW_DB {
            r += 1;
        }
        if r < DROP_MIN_RUN_BARS * ub || c.low[k] < -DROP_LOW_DB {
            continue;
        }
        let post = ((k + 2 * ub).min(n)).max(k + 1);
        let jump = mean(&c.low[k..post]) - mean(&c.low[k - r..k]);
        let lu = mean(&c.loud[k..post]) - mean(&c.loud[k - r..k]);
        if jump >= DROP_JUMP_DB && mean(&c.low[k..post]) > -DROP_RECOVER_DB && lu >= DROP_LU {
            let at = (k..post).max_by(|&a, &b| (c.loud[a] - c.loud[a - 1]).total_cmp(&(c.loud[b] - c.loud[b - 1])).then(b.cmp(&a))).unwrap();
            out.push(ev(g, at, Kind::Drop, 0.5 * jump / (2.0 * DROP_JUMP_DB) + 0.5 * lu / (3.0 * DROP_LU), vec![("low_run_units", r as f32), ("low_jump_db", jump), ("loud_jump_lu", lu)]));
        }
    }
    out
}

fn quarter_ratio(v: &[f32], add: f32) -> f32 {
    let q = (v.len() / 4).max(1);
    (mean(&v[v.len() - q..]) + add) / (mean(&v[..q]) + add)
}

pub fn buildups(c: &Curves, g: &Grid, drops: &[Event]) -> Vec<Event> {
    let (n, ub) = (g.len(), g.ubar);
    let mut cand: Vec<(f32, usize, usize, Vec<(&'static str, f32)>)> = Vec::new();
    for w in BU_WINDOWS_BARS {
        let w = w * ub;
        for s in 0..n.saturating_sub(w) {
            let cent = quarter_ratio(&c.bright[s..s + w], 1.0);
            let dens = quarter_ratio(&c.density[s..s + w], 0.5);
            let low = mean(&c.low[s..s + w]);
            let (c_ok, d_ok, l_ok) = (cent >= BU_CENT_RISE, dens >= BU_DENSITY_RATIO, low <= -BU_LOW_CUT_DB);
            if c_ok && (d_ok || l_ok) {
                let at_drop = drops.iter().any(|d| d.index + ub >= s + w && d.index <= s + w + ub);
                let score = (1.0 + d_ok as u8 as f32 + l_ok as u8 as f32) / 3.0 + if at_drop { BU_DROP_BONUS } else { 0.0 };
                cand.push((score, s, w, vec![("len_units", w as f32), ("centroid_ratio", cent), ("density_ratio", dens), ("low_db", low)]));
            }
        }
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.2.cmp(&a.2)).then(a.1.cmp(&b.1)));
    let mut taken: Vec<(usize, usize)> = Vec::new();
    let mut out = Vec::new();
    for (score, s, w, cues) in cand {
        if taken.iter().all(|&(a, b)| s + w <= a || s >= b) {
            taken.push((s, s + w));
            out.push(ev(g, s, Kind::Buildup, score, cues));
        }
    }
    out.sort_by_key(|e| e.index);
    out
}

pub fn arc(y: &[f32], min_seg: usize) -> Vec<(usize, usize, f32)> {
    let n = y.len();
    if n < 2 * min_seg {
        return vec![];
    }
    let pre = |f: &dyn Fn(usize) -> f64| {
        let mut p = vec![0f64];
        (0..n).for_each(|i| p.push(p[i] + f(i)));
        p
    };
    let (st, stt) = (pre(&|i| i as f64), pre(&|i| (i * i) as f64));
    let (sy, syy, sty) = (pre(&|i| y[i] as f64), pre(&|i| (y[i] * y[i]) as f64), pre(&|i| i as f64 * y[i] as f64));
    let fit = |a: usize, b: usize| {
        let m = (b - a) as f64;
        let (mt, my) = ((st[b] - st[a]) / m, (sy[b] - sy[a]) / m);
        let (ctt, cty, cyy) = (stt[b] - stt[a] - m * mt * mt, sty[b] - sty[a] - m * mt * my, syy[b] - syy[a] - m * my * my);
        let slope = if ctt > 1e-9 { cty / ctt } else { 0.0 };
        ((cyy - slope * cty).max(0.0), my, slope, mt)
    };
    let mut dp = vec![vec![f64::INFINITY; n + 1]; ARC_MAX_SEG + 1];
    let mut bk = vec![vec![0usize; n + 1]; ARC_MAX_SEG + 1];
    for j in min_seg..=n {
        dp[1][j] = fit(0, j).0;
    }
    for k in 2..=ARC_MAX_SEG {
        for j in k * min_seg..=n {
            for i in (k - 1) * min_seg..=j - min_seg {
                let v = dp[k - 1][i] + fit(i, j).0;
                if v < dp[k][j] {
                    dp[k][j] = v;
                    bk[k][j] = i;
                }
            }
        }
    }
    let k = (1..=ARC_MAX_SEG).filter(|&k| dp[k][n].is_finite()).min_by(|&a, &b| (dp[a][n] + ARC_SEG_COST * a as f64).total_cmp(&(dp[b][n] + ARC_SEG_COST * b as f64))).unwrap();
    let mut cuts = vec![n];
    let (mut j, mut kk) = (n, k);
    while kk > 1 {
        j = bk[kk][j];
        cuts.push(j);
        kk -= 1;
    }
    cuts.push(0);
    cuts.reverse();
    cuts.windows(2).map(|w| (w[0], w[1], fit(w[0], w[1]).1 as f32)).collect()
}

pub fn arc_events(c: &Curves, g: &Grid) -> Vec<Event> {
    let seg = arc(&c.activity, ARC_MIN_SEG_BARS * g.ubar);
    let mut out = Vec::new();
    for i in 0..seg.len() {
        let m = seg[i].2;
        let (up, dn) = (if i > 0 { m - seg[i - 1].2 } else { f32::INFINITY }, if i + 1 < seg.len() { m - seg[i + 1].2 } else { f32::INFINITY });
        let cues = vec![("activity", m), ("rise_before", up.min(9.0)), ("fall_after", dn.min(9.0))];
        if up >= ARC_DELTA && dn >= ARC_DELTA && (i > 0 || i + 1 < seg.len()) {
            out.push(ev(g, seg[i].0, Kind::Peak, up.min(dn).min(0.5) / 0.5, cues));
        } else if i > 0 && i + 1 < seg.len() && up <= -ARC_DELTA && dn <= -ARC_DELTA {
            out.push(ev(g, seg[i].0, Kind::Breakdown, (-up).min(-dn).min(0.5) / 0.5, cues));
        }
    }
    out
}

pub fn layers(c: &Curves, g: &Grid) -> Vec<Event> {
    let (n, ub) = (g.len(), g.ubar);
    let hold = LAYER_HOLD_BARS * ub;
    let mut out = Vec::new();
    for (band, x) in [&c.low, &c.mid, &c.high].into_iter().enumerate() {
        let (lo, hi) = (percentile(x, 0.1), percentile(x, 0.9));
        if hi - lo < 1.0 {
            continue;
        }
        let o: Vec<f32> = (0..n)
            .map(|k| {
                let (a, b) = (k.saturating_sub(ub / 2), (k + ub / 2 + 1).min(n));
                ((mean(&x[a..b]) - lo) / (hi - lo)).clamp(0.0, 1.0)
            })
            .collect();
        let mut on = o[0] > 0.5;
        let mut st: Vec<bool> = o
            .iter()
            .map(|&v| {
                if on && v < LAYER_OFF {
                    on = false;
                } else if !on && v > LAYER_ON {
                    on = true;
                }
                on
            })
            .collect();
        absorb_short_runs(&mut st, hold);
        for k in 1..n {
            if st[k] != st[k - 1] {
                let (a, b) = (k.saturating_sub(2 * ub), (k + 2 * ub).min(n));
                let jump = mean(&o[k..b]) - mean(&o[a..k]);
                out.push(ev(g, k, if st[k] { Kind::LayerIn } else { Kind::LayerOut }, jump.abs(), vec![("band", band as f32), ("occupancy_jump", jump)]));
            }
        }
    }
    out
}

pub fn silences(sub_power: &[f64], g: &Grid) -> Vec<Event> {
    let quiet: Vec<bool> = sub_power.iter().map(|&p| tonefold_dsp::loudness::lufs(p) < SILENCE_LUFS).collect();
    let min = (SILENCE_MIN_S * 10.0) as usize;
    let mut out = Vec::new();
    let mut i = 0;
    while i < quiet.len() {
        if quiet[i] {
            let j = (i..quiet.len()).find(|&j| !quiet[j]).unwrap_or(quiet.len());
            if j - i >= min {
                let dur = (j - i) as f32 / 10.0;
                let mut e = ev(g, g.unit_at(i as f64 / 10.0), Kind::Silence, dur / 4.0, vec![("duration_s", dur)]);
                e.t = i as f64 / 10.0;
                out.push(e);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

pub fn tempo_changes(bpm: &[f64], beats: &[f64], g: &Grid) -> Vec<Event> {
    let mut out = Vec::new();
    for w in 2..bpm.len().saturating_sub(1) {
        let prev = 0.5 * (bpm[w - 2] + bpm[w - 1]);
        let rel = (bpm[w] - prev) / prev;
        if rel.abs() >= TEMPO_REL && rel.abs() < TEMPO_OCTAVE_GUARD && ((bpm[w + 1] - bpm[w]) / bpm[w]).abs() < TEMPO_SETTLE && ((bpm[w - 1] - bpm[w - 2]) / prev).abs() < TEMPO_SETTLE * 2.0 {
            let b = (8 * w).min(beats.len().saturating_sub(1));
            let mut e = ev(g, g.beat_of.partition_point(|&x| x <= b).saturating_sub(1), Kind::TempoChange, (rel.abs() / 0.2) as f32, vec![("from_bpm", prev as f32), ("to_bpm", bpm[w] as f32)]);
            e.t = beats[b];
            out.push(e);
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct KeySpan {
    pub t: f64,
    pub key: i16,
    pub conf: f32,
}

pub fn key_changes(keys: &[KeySpan], g: &Grid) -> Vec<Event> {
    keys.windows(2)
        .filter(|w| w[0].key != w[1].key)
        .map(|w| {
            let mut e = ev(g, g.unit_at(w[1].t), Kind::KeyChange, w[0].conf.min(w[1].conf), vec![("from", w[0].key as f32), ("to", w[1].key as f32)]);
            e.t = w[1].t;
            e
        })
        .collect()
}

pub fn vocal_events(v: &crate::vocal::Vocal, g: &Grid) -> Vec<Event> {
    let st = crate::vocal::states(&v.likelihood, g);
    let (ub, n) = (g.ubar, st.len());
    (0..n)
        .filter(|&k| k > 0 && st[k] != st[k - 1] || k == 0 && st[0])
        .map(|k| {
            let (a, b) = (k.saturating_sub(2 * ub), (k + 2 * ub).min(n));
            let jump = mean(&v.likelihood[k..b]) - if k > a { mean(&v.likelihood[a..k]) } else { 0.0 };
            Event { index: k, t: g.start(k), kind: if st[k] { Kind::VocalIn } else { Kind::VocalOut }, strength: jump.abs().clamp(0.0, 1.0), cues: vec![("likelihood", v.likelihood[k]), ("experimental", 1.0)] }
        })
        .collect()
}

pub fn sort(e: &mut [Event]) {
    e.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.kind.cmp(&b.kind)).then(b.strength.total_cmp(&a.strength)));
}

fn level(a: f32) -> &'static str {
    if a < 0.33 { "low" } else if a < 0.66 { "mid" } else { "high" }
}

pub fn story(events: &[Event], c: &Curves, g: &Grid) -> String {
    if g.is_empty() {
        return String::new();
    }
    let p = if g.unit == Unit::Bar { "bar " } else { "beat " };
    let ub = g.ubar;
    let head = (4 * ub).min(g.len());
    let mut parts = vec![format!("intro at {} energy", level(mean(&c.activity[..head])))];
    for e in events {
        let s = match e.kind {
            Kind::Buildup => {
                let len = e.cues.iter().find(|x| x.0 == "len_units").map_or(0.0, |x| x.1) as usize;
                format!("build {p}{}-{}", e.index + 1, e.index + len)
            }
            Kind::Drop => format!("drop {p}{}", e.index + 1),
            Kind::Breakdown => format!("breakdown {p}{}", e.index + 1),
            Kind::Peak => format!("peak {p}{}", e.index + 1),
            Kind::Silence => format!("silence {p}{}", e.index + 1),
            Kind::TempoChange => format!("tempo {p}{}", e.index + 1),
            Kind::KeyChange => format!("key {p}{}", e.index + 1),
            Kind::VocalIn => format!("vocal in {p}{}", e.index + 1),
            _ => continue,
        };
        parts.push(s);
    }
    parts.push(format!("outro at {} energy", level(mean(&c.activity[g.len() - head..]))));
    parts.join(" → ")
}

pub fn median_f(v: &[f32]) -> f32 {
    median(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth() -> (Curves, Grid) {
        let beats: Vec<f64> = (0..128).map(|i| i as f64 * 0.5).collect();
        let g = Grid::new(&beats, &(0..128).step_by(4).collect::<Vec<_>>());
        let n = 32;
        let f = |fun: &dyn Fn(usize) -> f32| (0..n).map(fun).collect::<Vec<f32>>();
        let c = Curves {
            unit: g.unit,
            t: g.t[..n].to_vec(),
            loud: f(&|k| if k < 8 { -24.0 } else if k < 16 { -20.0 } else if (24..28).contains(&k) { -22.0 } else { -12.0 }),
            low: f(&|k| if k < 16 { -15.0 } else if (24..28).contains(&k) { -12.0 } else { 3.0 }),
            mid: f(&|k| if k < 8 { -3.0 } else { 3.0 }),
            high: f(&|k| if k >= 8 { 4.0 } else { -4.0 }),
            bright: f(&|k| if k < 8 { 800.0 } else if k < 16 { 800.0 + 250.0 * (k - 8) as f32 } else { 2400.0 }),
            density: f(&|k| if k < 8 { 4.0 } else if k < 16 { 4.0 + 2.0 * (k - 8) as f32 } else { 16.0 }),
            activity: f(&|k| if k < 8 { 0.1 } else if k < 16 { 0.1 + 0.05 * (k - 8) as f32 } else if (24..28).contains(&k) { 0.2 } else { 0.95 }),
            novelty: vec![0.0; n],
        };
        (c, g)
    }

    #[test]
    fn finds_drop_buildup_arc_and_layers_in_a_synthetic_arc() {
        let (c, g) = synth();
        let d = drops(&c, &g);
        assert!(d.iter().any(|e| e.index == 16), "drops {:?}", d.iter().map(|e| e.index).collect::<Vec<_>>());
        let b = buildups(&c, &g, &d);
        let bu = b.iter().find(|e| (6..=12).contains(&e.index)).unwrap_or_else(|| panic!("buildups {:?}", b.iter().map(|e| (e.index, e.strength, e.cues.clone())).collect::<Vec<_>>()));
        assert!(bu.strength > 0.6, "{bu:?}");
        let a = arc_events(&c, &g);
        assert!(a.iter().any(|e| e.kind == Kind::Breakdown && (22..=28).contains(&e.index)), "{:?}", a.iter().map(|e| (e.kind, e.index)).collect::<Vec<_>>());
        let l = layers(&c, &g);
        assert!(l.iter().any(|e| e.kind == Kind::LayerIn && e.index.abs_diff(16) <= 1 && e.cues[0].1 == 0.0), "{:?}", l.iter().map(|e| (e.kind, e.index, e.cues[0].1)).collect::<Vec<_>>());
        let mut all = [d, b, a, l].concat();
        sort(&mut all);
        let s = story(&all, &c, &g);
        assert!(s.starts_with("intro at low energy") && s.contains("drop bar 17") && s.contains("build bar ") && s.ends_with("outro at high energy"), "{s}");
    }

    #[test]
    fn flat_track_has_no_events() {
        let (mut c, g) = synth();
        let n = g.len();
        c.low = vec![0.0; n];
        c.mid = vec![0.0; n];
        c.high = vec![0.0; n];
        c.loud = vec![-14.0; n];
        c.bright = vec![1500.0; n];
        c.density = vec![8.0; n];
        c.activity = vec![0.5; n];
        let all = [drops(&c, &g), buildups(&c, &g, &[]), arc_events(&c, &g), layers(&c, &g)].concat();
        assert!(all.is_empty(), "{all:?}");
    }

    #[test]
    fn silence_and_tempo_and_key() {
        let (_, g) = synth();
        let mut p = vec![1e-3f64; 300];
        p[100..130].iter_mut().for_each(|x| *x = 0.0);
        let s = silences(&p, &g);
        assert_eq!(s.len(), 1);
        assert!((s[0].t - 10.0).abs() < 1e-9 && s[0].cues[0].1 == 3.0);
        let beats: Vec<f64> = (0..128).map(|i| i as f64 * 0.5).collect();
        let t = tempo_changes(&[120.0, 120.0, 120.0, 132.0, 132.0, 132.0, 132.0], &beats, &g);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].index, 6, "beat 24 = bar 7 (0-based 6)");
        assert!(tempo_changes(&[120.0, 120.0, 120.0, 240.0, 240.0, 240.0], &beats, &g).is_empty(), "octave jumps are not changes");
        let k = key_changes(&[KeySpan { t: 0.0, key: 0, conf: 0.9 }, KeySpan { t: 20.0, key: 7, conf: 0.6 }], &g);
        assert_eq!(k.len(), 1);
        assert_eq!(k[0].index, 10);
    }

    #[test]
    fn arc_recovers_breakpoints() {
        let y: Vec<f32> = (0..60).map(|i| if i < 20 { 0.1 } else if i < 40 { 0.1 + 0.8 * (i - 20) as f32 / 20.0 } else { 0.9 }).collect();
        let seg = arc(&y, 4);
        let idx: Vec<usize> = seg.iter().map(|s| s.0).collect();
        assert!(idx.len() >= 3 && idx.len() <= ARC_MAX_SEG, "{seg:?}");
        assert!(idx.iter().any(|&i| i.abs_diff(20) <= 2) && idx.iter().any(|&i| i.abs_diff(40) <= 2), "{seg:?}");
    }
}
