
pub const BACKCHANNELS: &[&str] = &[
    "mhm", "mm", "mmm", "hmm", "hm", "uh-huh", "uhhuh", "uh", "um", "yeah", "yes", "yep", "yup", "ok", "okay", "right", "sure", "alright", "aha", "oh", "ah", "i", "see",
    "got", "it", "true", "exactly", "indeed", "cool", "fine", "good", "great", "wow",
    "haan", "han", "haa", "haanji", "ji", "jee", "achha", "accha", "acha", "achchha", "theek", "thik", "hai", "bilkul", "sahi", "samjha", "samjhi", "samajh", "ohh", "arre", "ho", "hmm",
    "हाँ", "हां", "जी", "अच्छा", "ठीक", "है", "हम्म", "ओके", "सही", "बिल्कुल", "समझ", "समझा", "ओह",
];

pub fn all_backchannel(words: &[String], max: usize) -> bool {
    !words.is_empty() && words.len() <= max && words.iter().all(|w| BACKCHANNELS.contains(&w.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn w(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }
    #[test]
    fn backchannels() {
        assert!(all_backchannel(&w("haan"), 3));
        assert!(all_backchannel(&w("ji haan"), 3));
        assert!(all_backchannel(&w("हाँ जी"), 3));
        assert!(all_backchannel(&w("theek hai"), 3));
        assert!(!all_backchannel(&w("haan lekin wait"), 3), "a content word makes it a turn");
        assert!(!all_backchannel(&w("okay right yeah sure"), 3), "too long to be a backchannel");
        assert!(!all_backchannel(&[], 3));
    }
}
