
use crate::tones::{ToneKind, ToneSeg};

#[derive(Clone, Debug, PartialEq)]
pub struct Evidence {
    pub kind: &'static str,
    pub ch: usize,
    pub t0: f64,
    pub t1: f64,
    pub detail: String,
}

fn tonal_freq(k: ToneKind) -> Option<f32> {
    match k {
        ToneKind::Single(f) | ToneKind::Close(f) => Some(f),
        ToneKind::Pair(a, b) => Some(0.5 * (a + b)),
        ToneKind::Dtmf(_) => None,
    }
}

pub fn from_tones(tones: &[(usize, ToneSeg)], reveal_dtmf: bool) -> Vec<Evidence> {
    let mut out = Vec::new();

    for ch in tones.iter().map(|t| t.0).collect::<std::collections::BTreeSet<_>>() {
        let presses: Vec<&ToneSeg> = tones.iter().filter(|t| t.0 == ch).map(|t| &t.1).filter(|t| matches!(t.kind, ToneKind::Dtmf(_))).collect();
        let mut i = 0;
        while i < presses.len() {
            let mut j = i;
            while j + 1 < presses.len() && presses[j + 1].t0 - presses[j].t1 <= 1.5 {
                j += 1;
            }
            let digits: String = presses[i..=j].iter().filter_map(|t| if let ToneKind::Dtmf(c) = t.kind { Some(c) } else { None }).collect();
            let n = j - i + 1;
            let detail = if reveal_dtmf { format!("{n} key press{}: {digits}", if n == 1 { "" } else { "es" }) } else { format!("{n} key press{}", if n == 1 { "" } else { "es" }) };
            out.push(Evidence { kind: "dtmf", ch, t0: presses[i].t0, t1: presses[j].t1, detail });
            i = j + 1;
        }
    }

    for (ch, t) in tones {
        if let ToneKind::Single(f) = t.kind {
            let d = t.t1 - t.t0;
            if (0.12..=1.5).contains(&d) && (350.0..=2500.0).contains(&f) && t.t0 >= 2.0 {
                out.push(Evidence { kind: "beep", ch: *ch, t0: t.t0, t1: t.t1, detail: format!("{f:.0} Hz for {d:.2} s") });
            }
        }
    }

    for ch in tones.iter().map(|t| t.0).collect::<std::collections::BTreeSet<_>>() {
        let bursts: Vec<&ToneSeg> = tones.iter().filter(|t| t.0 == ch).map(|t| &t.1).filter(|t| tonal_freq(t.kind).is_some_and(|f| (350.0..=700.0).contains(&f))).collect();
        let long: Vec<&&ToneSeg> = bursts.iter().filter(|t| t.t1 - t.t0 >= 0.8).collect();
        if long.len() >= 2 && long.windows(2).all(|w| (0.5..=6.0).contains(&(w[1].t0 - w[0].t1))) {
            out.push(Evidence { kind: "ringback_like", ch, t0: long[0].t0, t1: long[long.len() - 1].t1, detail: format!("{} tone bursts of about {:.1} s, {:.0} Hz", long.len(), long[0].t1 - long[0].t0, tonal_freq(long[0].kind).unwrap_or(0.0)) });
        }
        let short: Vec<&&ToneSeg> = bursts.iter().filter(|t| (0.2..0.8).contains(&(t.t1 - t.t0))).collect();
        if short.len() >= 3 && short.windows(2).all(|w| (w[1].t0 - w[0].t1) <= 0.9 && (w[1].t0 - w[0].t1) >= 0.15) {
            out.push(Evidence { kind: "busy_like", ch, t0: short[0].t0, t1: short[short.len() - 1].t1, detail: format!("{} short tone bursts", short.len()) });
        }
    }
    out.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    out
}
