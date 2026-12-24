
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn words() {
        assert_eq!(mmss(75.4), "1:15");
        assert_eq!(mmss(-3.0), "0:00");
        assert_eq!(pick(5.0, &[(0.0, "a"), (10.0, "b")], "c"), "b");
        assert_eq!(pick(50.0, &[(0.0, "a"), (10.0, "b")], "c"), "c");
        assert_eq!((confidence_word(0.7), confidence_word(0.5), confidence_word(0.1)), ("likely", "possible", "unsure"));
    }
}
