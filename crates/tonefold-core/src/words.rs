
pub fn mmss(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

pub fn pick<'a>(v: f64, bands: &[(f64, &'a str)], last: &'a str) -> &'a str {
    bands.iter().find(|(lim, _)| v < *lim).map_or(last, |b| b.1)
}

pub fn confidence_word(p: f64) -> &'static str {
    if p >= 0.67 {
        "likely"
    } else if p >= 0.34 {
        "possible"
    } else {
        "unsure"
    }
}
