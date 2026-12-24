
use crate::Analysis;

pub fn parse_range(s: &str, len: usize) -> Option<(usize, usize)> {
    let t: String = s.chars().filter(|c| c.is_ascii_digit() || *c == '-').collect();
    let (a, b) = match t.split_once('-') {
        Some((a, b)) => (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?),
        None => {
            let a = t.parse::<usize>().ok()?;
            (a, a)
        }
    };
    (a >= 1 && b >= a && a <= len).then(|| (a - 1, b.min(len)))
}

fn mmss(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

pub fn stats(a: &Analysis, range: Option<&str>, fields: &[&str]) -> String {
    let n = a.index.len();
    let Some((lo, hi)) = range.map_or(Some((0, n)), |r| parse_range(r, n)) else { return format!("error: range outside 1-{n}") };
    let mut out = format!("stats {}-{} of {n}\n", lo + 1, hi);
    for f in fields {
        match (a.index.mean(f, lo, hi), a.index.std(f, lo, hi), a.index.argmax(f, lo, hi), a.index.argmin(f, lo, hi)) {
            (Some(m), Some(s), Some(mx), Some(mn)) => {
                let v = a.index.values(f).unwrap();
                out += &format!("{f}: mean {m:.1} std {s:.1} max {:.1}@{} min {:.1}@{}\n", v[mx], mx + 1, v[mn], mn + 1);
            }
            _ => out += &format!("{f}: unknown field (have: {})\n", a.index.names().collect::<Vec<_>>().join(",")),
        }
    }
    out.trim_end().to_string()
}

pub fn zoom(a: &Analysis, range: &str, fields: &[&str], max_rows: usize) -> String {
    let n = a.index.len();
    let Some((lo, hi)) = parse_range(range, n) else { return format!("error: range outside 1-{n}") };
    let hi = hi.min(lo + max_rows);
    let names: Vec<&str> = fields.iter().copied().filter(|f| a.index.values(f).is_some()).collect();
    let rows = a.index.zoom(&names, lo, hi);
    let mut out = format!("{},t,{},chord,event\n", if a.groove.grid.downbeat_beats.is_empty() { "beat" } else { "bar" }, names.join(","));
    for (i, r) in rows.iter().enumerate() {
        let u = lo + i;
        let ev: Vec<&str> = a.structure.events.iter().filter(|e| e.index == u).map(|e| e.kind.as_str()).collect();
        out += &format!("{},{},{},{},{}\n", u + 1, mmss(a.structure.grid.t.get(u).copied().unwrap_or(0.0)), r.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(","), a.chord_by_unit.get(u).map_or("", |s| s.as_str()), ev.join("+"));
    }
    out += &format!("({} of {} rows{})", rows.len(), hi.min(n) - lo, if lo + max_rows < parse_range(range, n).unwrap().1 { ", page next" } else { "" });
    out
}

pub fn events(a: &Analysis, range: Option<&str>, kinds: &[&str]) -> String {
    let n = a.index.len();
    let Some((lo, hi)) = range.map_or(Some((0, n)), |r| parse_range(r, n)) else { return format!("error: range outside 1-{n}") };
    let v: Vec<String> = a
        .structure
        .events
        .iter()
        .filter(|e| e.index >= lo && e.index < hi && (kinds.is_empty() || kinds.contains(&e.kind.as_str())))
        .map(|e| format!("{} @{} ({}) strength {:.2} {}", e.kind.as_str(), e.index + 1, mmss(e.t), e.strength, e.cues.iter().map(|(k, v)| format!("{k}={v:.1}")).collect::<Vec<_>>().join(" ")))
        .collect();
    if v.is_empty() { "no events".into() } else { v.join("\n") }
}

pub fn where_(a: &Analysis, expr: &str) -> String {
    let p: Vec<&str> = expr.split_whitespace().collect();
    let (Some(&f), Some(&op), Some(Ok(v))) = (p.first(), p.get(1), p.get(2).map(|x| x.parse::<f32>())) else { return "error: use '<field> <|>|<=|>= <number>'".into() };
    let Some(d) = a.index.values(f) else { return format!("error: unknown field {f}") };
    let hit = |x: f32| match op { "<" => x < v, ">" => x > v, "<=" => x <= v, ">=" => x >= v, _ => false };
    let (mut runs, mut start) = (Vec::new(), None);
    for (i, x) in d.iter().enumerate() {
        match (hit(*x), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                runs.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push((s, d.len()));
    }
    if runs.is_empty() { "no match".into() } else { runs.iter().map(|(s, e)| if e - s == 1 { format!("{}", s + 1) } else { format!("{}-{}", s + 1, e) }).collect::<Vec<_>>().join(", ") }
}

pub fn repeats(a: &Analysis) -> String {
    let r = &a.structure.repeats;
    let mut out = Vec::new();
    for e in a.structure.events.iter().filter(|e| matches!(e.kind.as_str(), "repeat" | "surprise")) {
        out.push(format!("{} @{} ({}) strength {:.2}", e.kind.as_str(), e.index + 1, mmss(e.t), e.strength));
    }
    let _ = r;
    if out.is_empty() { "none".into() } else { out.join("\n") }
}

fn metrics(a: &Analysis) -> Vec<(&'static str, &'static str, f64, f64)> {
    let b = a.tonal.bands_db;
    let st = a.m.stereo.as_ref();
    vec![
        ("sub", "dB", 3.0, b[0]),
        ("low", "dB", 3.0, b[1]),
        ("low-mid", "dB", 3.0, b[2]),
        ("presence", "dB", 3.0, b[3]),
        ("air", "dB", 3.0, b[4]),
        ("tilt", "dB/oct", 1.5, a.tonal.tilt_db_oct),
        ("plr", "dB", 3.0, a.m.plr_db),
        ("lra", "LU", 3.0, a.m.lra_lu),
        ("width", "dB", 3.0, st.map_or(f64::NAN, |s| s.side_mid_db)),
        ("correlation", "", 0.2, st.map_or(f64::NAN, |s| s.correlation)),
        ("sharpness", "", 0.15, a.tonal.sharpness),
        ("perc share", "", 0.1, a.groove.hpss.perc_share),
        ("vocal share", "", 0.2, a.structure.vocal.vocal_share as f64),
    ]
}

fn all_metrics(a: &Analysis) -> Vec<(&'static str, &'static str, f64, f64)> {
    let mut v = metrics(a);
    v.extend([
        ("lufs", "LUFS", 3.0, a.m.integrated_lufs),
        ("true_peak", "dBTP", 1.0, a.m.true_peak_dbtp),
        ("mono_loss", "LU", 1.0, a.m.mono_loss_lu),
        ("bpm", "BPM", 5.0, a.rhythm.tempo.bpm),
        ("brightness", "Hz", 300.0, a.tonal.brightness_hz),
    ]);
    v
}

pub fn target_names() -> Vec<&'static str> {
    ["sub", "low", "low-mid", "presence", "air", "tilt", "plr", "lra", "width", "correlation", "sharpness", "perc share", "vocal share", "lufs", "true_peak", "mono_loss", "bpm", "brightness"].to_vec()
}

pub fn compare_to_target(a: &Analysis, spec: &[(String, f64)]) -> String {
    let have = all_metrics(a);
    let mut rows: Vec<(f64, String)> = Vec::new();
    let mut unknown = Vec::new();
    for (name, want) in spec {
        let key = name.replace('_', " ");
        match have.iter().find(|m| m.0 == name || m.0 == key) {
            Some(m) if m.3.is_finite() => {
                let gap = m.3 - want;
                rows.push((gap.abs() / m.2, format!("{} {:.1}{} vs target {:.1} ({:+.1}, {})", m.0, m.3, if m.1.is_empty() { String::new() } else { format!(" {}", m.1) }, want, gap, size(gap.abs() / m.2))));
            }
            Some(_) => rows.push((0.0, format!("{name}: n/a for this track"))),
            None => unknown.push(name.as_str()),
        }
    }
    rows.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut out = format!("vs target (largest gap first):\n{}", rows.iter().map(|r| r.1.as_str()).collect::<Vec<_>>().join("\n"));
    if !unknown.is_empty() {
        out += &format!("\nunknown targets: {} (valid: {})", unknown.join(", "), target_names().join(", "));
    }
    out
}

fn size(effect: f64) -> &'static str {
    if effect < 0.5 { "small" } else if effect < 1.5 { "medium" } else { "large" }
}

pub fn compare(a: &Analysis, b: &Analysis, k: usize) -> String {
    let (ma, mb) = (metrics(a), metrics(b));
    let mut d: Vec<(String, f64)> = ma
        .iter()
        .zip(&mb)
        .filter(|(x, y)| x.3.is_finite() && y.3.is_finite())
        .map(|(x, y)| {
            let delta = x.3 - y.3;
            (format!("{} {:+.1}{}{} ({})", x.0, delta, if x.1.is_empty() { "" } else { " " }, x.1, size(delta.abs() / x.2)), delta.abs() / x.2)
        })
        .collect();
    d.sort_by(|p, q| q.1.total_cmp(&p.1));
    let gain = b.m.integrated_lufs - a.m.integrated_lufs;
    format!(
        "vs reference (top {k} by effect, loudness-matched by {:+.1} dB):\n{}\nsections: {} vs {} | tempo {:.1} vs {:.1} BPM | key {} vs {}",
        gain,
        d.iter().take(k).map(|x| x.0.as_str()).collect::<Vec<_>>().join(" | "),
        a.structure.sections.sections.len(),
        b.structure.sections.sections.len(),
        a.rhythm.tempo.bpm,
        b.rhythm.tempo.bpm,
        a.harmony.key.name,
        b.harmony.key.name
    )
}

pub fn rank(takes: &[&Analysis], reference: &Analysis) -> Vec<(usize, f64)> {
    let mr = metrics(reference);
    let mut v: Vec<(usize, f64)> = takes
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let d: f64 = metrics(t).iter().zip(&mr).filter(|(x, y)| x.3.is_finite() && y.3.is_finite()).map(|(x, y)| ((x.3 - y.3) / x.2).powi(2)).sum();
            (i, libm::sqrt(d))
        })
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bars 33-48", 100), Some((32, 48)));
        assert_eq!(parse_range("7", 100), Some((6, 7)));
        assert_eq!(parse_range("90-200", 100), Some((89, 100)));
        assert_eq!(parse_range("0-5", 100), None);
        assert_eq!(parse_range("120", 100), None);
    }
}
