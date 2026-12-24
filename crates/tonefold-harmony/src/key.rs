
pub const TONICS: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

pub struct Profile {
    pub name: &'static str,
    pub major: [f32; 12],
    pub minor: [f32; 12],
    pub verified: bool,
}

pub const PROFILES: [Profile; 3] = [
    Profile {
        name: "temperley",
        major: [0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400],
        minor: [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330],
        verified: true,
    },
    Profile {
        name: "krumhansl",
        major: [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        minor: [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        verified: true,
    },
    Profile {
        name: "edma",
        major: [1.0, 0.2875, 0.5020, 0.4048, 0.6050, 0.5614, 0.3205, 0.7966, 0.3159, 0.4506, 0.4202, 0.3889],
        minor: [1.0, 0.3096, 0.4415, 0.5827, 0.3262, 0.4948, 0.2889, 0.7804, 0.4328, 0.2903, 0.5331, 0.3217],
        verified: true,
    },
];

const CAMELOT_MAJOR: [u8; 12] = [8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1];

pub fn camelot_number(tonic: u8, minor: bool) -> u8 {
    CAMELOT_MAJOR[(tonic as usize + if minor { 3 } else { 0 }) % 12]
}

pub fn camelot(tonic: u8, minor: bool) -> String {
    format!("{}{}", camelot_number(tonic, minor), if minor { 'A' } else { 'B' })
}

pub fn open_key(tonic: u8, minor: bool) -> String {
    format!("{}{}", (camelot_number(tonic, minor) as usize + 4) % 12 + 1, if minor { 'm' } else { 'd' })
}

pub fn key_name(tonic: u8, minor: bool) -> String {
    format!("{} {}", TONICS[tonic as usize % 12], if minor { "minor" } else { "major" })
}

#[derive(Debug, Clone)]
pub struct KeyEstimate {
    pub tonic: u8,
    pub minor: bool,
    pub name: String,
    pub open_key: String,
    pub camelot: String,
    pub per_profile: Vec<(&'static str, u8, bool, f32)>,
    pub agree: f32,
    pub score: f32,
    pub margin: f32,
    pub clarity: f32,
    pub source: &'static str,
}

fn pearson(a: &[f64; 12], b: &[f32; 12], shift: usize) -> f64 {
    let rot = |i: usize| b[(i + 12 - shift) % 12] as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / 12.0, (0..12).map(rot).sum::<f64>() / 12.0);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        let (x, y) = (a[i] - ma, rot(i) - mb);
        c += x * y;
        va += x * x;
        vb += y * y;
    }
    if va * vb <= 0.0 { 0.0 } else { c / libm::sqrt(va * vb) }
}

pub fn estimate_key(beats: &[([f32; 12], [f32; 12])]) -> KeyEstimate {
    let mut est = estimate_key_profiles(beats);
    if let Some(net) = crate::keynet::get() {
        let (tonic, minor, conf) = net.predict(beats);
        est.agree = est.per_profile.iter().filter(|w| w.1 == tonic && w.2 == minor).count() as f32 / PROFILES.len() as f32;
        est.tonic = tonic;
        est.minor = minor;
        est.name = key_name(tonic, minor);
        est.open_key = open_key(tonic, minor);
        est.camelot = camelot(tonic, minor);
        est.source = "neural";
        est.clarity = 0.7 * conf + 0.3 * est.agree;
    }
    est
}

fn estimate_key_profiles(beats: &[([f32; 12], [f32; 12])]) -> KeyEstimate {
    let mut mean = [0f64; 12];
    for (t, b) in beats {
        let m = t.iter().chain(b).cloned().fold(0f32, f32::max);
        if m > 0.0 {
            for k in 0..12 {
                mean[k] += ((t[k] + b[k]) / (2.0 * m)) as f64;
            }
        }
    }
    const DECIDER: &str = "edma";
    let mut total = [0f64; 24];
    let mut decider = [0f64; 24];
    let mut per_profile = Vec::new();
    for p in &PROFILES {
        let mut best = (0usize, f64::NEG_INFINITY);
        for i in 0..24 {
            let r = pearson(&mean, if i < 12 { &p.major } else { &p.minor }, i % 12);
            total[i] += r / PROFILES.len() as f64;
            if p.name == DECIDER {
                decider[i] = r;
            }
            if r > best.1 {
                best = (i, r);
            }
        }
        per_profile.push((p.name, (best.0 % 12) as u8, best.0 >= 12, best.1 as f32));
    }
    let rank = if PROFILES.iter().any(|p| p.name == DECIDER) { &decider } else { &total };
    let mut order: Vec<usize> = (0..24).collect();
    order.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));
    let (best, second) = (order[0], order[1]);
    let (tonic, minor) = ((best % 12) as u8, best >= 12);
    let agree = per_profile.iter().filter(|w| w.1 == tonic && w.2 == minor).count() as f32 / PROFILES.len() as f32;
    let margin = (rank[best] - rank[second]) as f32;
    KeyEstimate {
        tonic,
        minor,
        name: key_name(tonic, minor),
        open_key: open_key(tonic, minor),
        camelot: camelot(tonic, minor),
        per_profile,
        agree,
        score: rank[best] as f32,
        margin,
        clarity: 0.5 * agree + 0.5 * (margin / 0.15).clamp(0.0, 1.0),
        source: "dsp",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camelot_and_open_key_known_values() {
        assert_eq!(camelot(0, false), "8B");
        assert_eq!(camelot(9, true), "8A");
        assert_eq!(camelot(7, false), "9B");
        assert_eq!(camelot(4, true), "9A");
        assert_eq!(camelot(6, false), "2B");
        assert_eq!(camelot(10, false), "6B");
        assert_eq!(open_key(0, false), "1d");
        assert_eq!(open_key(9, true), "1m");
        assert_eq!(open_key(7, false), "2d");
        assert_eq!(key_name(9, true), "A minor");
    }

    #[test]
    fn camelot_circle_of_fifths() {
        let mut seen = std::collections::HashSet::new();
        for t in 0..12u8 {
            let (n, up) = (camelot_number(t, false), camelot_number((t + 7) % 12, false));
            assert_eq!(up, n % 12 + 1, "tonic {t}");
            assert_eq!(camelot_number((t + 7) % 12, true), camelot_number(t, true) % 12 + 1);
            assert_eq!(camelot_number((t + 9) % 12, true), n);
            seen.insert(camelot(t, false));
            seen.insert(camelot(t, true));
        }
        assert_eq!(seen.len(), 24);
    }

    #[test]
    fn profiles_recover_every_key() {
        for p in &PROFILES {
            for minor in [false, true] {
                for t in 0..12usize {
                    let base = if minor { &p.minor } else { &p.major };
                    let mut c = [0f32; 12];
                    for i in 0..12 {
                        c[(i + t) % 12] = base[i];
                    }
                    let k = estimate_key(&[(c, [0.0; 12])]);
                    let w = k.per_profile.iter().find(|w| w.0 == p.name).unwrap();
                    assert_eq!((w.1 as usize, w.2), (t, minor), "{} {t} {minor}", p.name);
                    assert!(w.3 > 0.999);
                }
            }
        }
    }
}
