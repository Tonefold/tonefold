
pub const KINDS: [&str; 6] = ["agreement", "commitment", "refusal", "question", "hedge", "other"];
static MODEL: &[u8] = include_bytes!("../model/reply_model.bin");

const FNV_OFFSET: u64 = 0xCBF29CE484222325;
const FNV_PRIME: u64 = 0x100000001B3;

fn fnv(s: &str) -> u64 {
    s.bytes().fold(FNV_OFFSET, |h, b| (h ^ b as u64).wrapping_mul(FNV_PRIME))
}

fn norm_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.chars().filter(|c| c.is_alphanumeric() || *c == '\'' || ('\u{0900}'..='\u{097f}').contains(c)).flat_map(char::to_lowercase).collect::<String>())
        .filter(|w| !w.is_empty())
        .collect()
}

fn features(text: &str, buckets: usize) -> Vec<(usize, f32)> {
    let mut f: Vec<usize> = Vec::new();
    let words = norm_words(text);
    for w in &words {
        f.push(fnv(&format!("w:{w}")) as usize % buckets);
        let chars: Vec<char> = format!("^{w}$").chars().collect();
        for n in 2..=5 {
            for win in chars.windows(n) {
                let g: String = win.iter().collect();
                f.push(fnv(&format!("c:{g}")) as usize % buckets);
            }
        }
    }
    for pair in words.windows(2) {
        f.push(fnv(&format!("b:{}_{}", pair[0], pair[1])) as usize % buckets);
    }
    if text.trim_end().ends_with('?') {
        f.push(fnv("endq") as usize % buckets);
    }
    if let (Some(first), Some(last)) = (words.first(), words.last()) {
        f.push(fnv(&format!("len:{}", words.len().min(12))) as usize % buckets);
        f.push(fnv(&format!("first:{first}")) as usize % buckets);
        f.push(fnv(&format!("last:{last}")) as usize % buckets);
    }
    f.sort_unstable();
    let mut out: Vec<(usize, f32)> = Vec::new();
    for b in f {
        match out.last_mut() {
            Some(l) if l.0 == b => l.1 += 1.0,
            _ => out.push((b, 1.0)),
        }
    }
    out
}

fn u32_at(i: usize) -> usize {
    u32::from_le_bytes([MODEL[i], MODEL[i + 1], MODEL[i + 2], MODEL[i + 3]]) as usize
}
fn f32_at(i: usize) -> f32 {
    f32::from_le_bytes([MODEL[i], MODEL[i + 1], MODEL[i + 2], MODEL[i + 3]])
}

pub fn classify(text: &str) -> Option<(&'static str, f32)> {
    if MODEL.len() < 13 || &MODEL[..5] != b"TFRM1" {
        return None;
    }
    let (k, buckets) = (u32_at(5), u32_at(9));
    let (scale0, bias0, w0) = (13, 13 + 4 * k, 13 + 8 * k);
    let mut feats = features(text, buckets);
    if feats.is_empty() {
        return None;
    }
    let norm = feats.iter().map(|(_, v)| v * v).sum::<f32>().sqrt();
    feats.iter_mut().for_each(|(_, v)| *v /= norm);
    let logits: Vec<f32> = (0..k)
        .map(|c| {
            let dot: f32 = feats.iter().map(|&(b, v)| v * (MODEL[w0 + c * buckets + b] as i8) as f32).sum();
            dot * f32_at(scale0 + 4 * c) + f32_at(bias0 + 4 * c)
        })
        .collect();
    let max = logits.iter().cloned().fold(f32::MIN, f32::max);
    let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let (best, p) = exps.iter().enumerate().fold((0, 0.0f32), |a, (i, e)| if *e > a.1 { (i, *e) } else { a });
    Some((KINDS[best], p / sum))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_reads_the_same_features_as_the_trainer() {
        let probes: serde_like::Probes = serde_like::load(include_str!("../model/reply_model.probes.json"));
        for (text, kind) in probes.0 {
            assert_eq!(classify(&text).map(|c| c.0), Some(kind.as_str()), "{text}");
        }
    }

    mod serde_like {
        pub struct Probes(pub Vec<(String, String)>);
        pub fn load(s: &str) -> Probes {
            let j = tonefold_core::json::Json::parse(s).unwrap();
            Probes(j.get("probes").and_then(|p| p.as_arr()).unwrap().iter().map(|p| (p.get("text").unwrap().as_str().unwrap().to_string(), p.get("pred").unwrap().as_str().unwrap().to_string())).collect())
        }
    }
}
