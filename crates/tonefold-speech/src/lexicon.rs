
pub const BACKCHANNELS: &[&str] = &[
    "mhm", "mm", "mmm", "hmm", "hm", "uh-huh", "uhhuh", "uh", "um", "yeah", "yes", "yep", "yup", "ok", "okay", "right", "sure", "alright", "aha", "oh", "ah", "i", "see",
    "got", "it", "true", "exactly", "indeed", "cool", "fine", "good", "great", "wow",
    "haan", "han", "haa", "haanji", "ji", "jee", "achha", "accha", "acha", "achchha", "theek", "thik", "hai", "bilkul", "sahi", "samjha", "samjhi", "samajh", "ohh", "arre", "ho", "hmm",
    "हाँ", "हां", "जी", "अच्छा", "ठीक", "है", "हम्म", "ओके", "सही", "बिल्कुल", "समझ", "समझा", "ओह",
];

pub fn all_backchannel(words: &[String], max: usize) -> bool {
    !words.is_empty() && words.len() <= max && words.iter().all(|w| BACKCHANNELS.contains(&w.as_str()))
}
