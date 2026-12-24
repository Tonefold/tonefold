
use crate::percentiles::{BREAKS, COUNTS, NAMES};

pub fn corpus_size() -> u32 {
    COUNTS.iter().copied().max().unwrap_or(0)
}

pub fn percentile(name: &str, v: f64) -> Option<u8> {
    if !v.is_finite() {
        return None;
    }
    let i = NAMES.iter().position(|n| *n == name)?;
    let b = &BREAKS[i];
    if v <= b[0] as f64 {
        return Some(0);
    }
    if v >= b[100] as f64 {
        return Some(100);
    }
    let k = b.partition_point(|x| (*x as f64) <= v);
    let (lo, hi) = (b[k - 1] as f64, b[k] as f64);
    let frac = if hi > lo { (v - lo) / (hi - lo) } else { 0.0 };
    Some((((k - 1) as f64 + frac).round() as i64).clamp(0, 100) as u8)
}

pub fn word(p: u8, words: [&'static str; 5]) -> &'static str {
    words[match p {
        0..=19 => 0,
        20..=39 => 1,
        40..=59 => 2,
        60..=79 => 3,
        _ => 4,
    }]
}

pub fn phrase(name: &str, v: f64, words: [&'static str; 5]) -> Option<String> {
    let p = percentile(name, v)?;
    Some(format!("{} (p{p})", word(p, words)))
}
