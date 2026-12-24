
use crate::drums::{Drums, DRUM_GATE};

#[derive(Debug, Clone)]
pub struct Syncopation {
    pub per_voice: [Option<f64>; 3],
    pub total: Option<f64>,
    pub conf: f64,
    pub experimental: bool,
}

pub fn weights(steps: usize) -> Vec<i32> {
    (0..steps).map(|s| if s == 0 { 0 } else if steps == 16 && s == 8 { -1 } else if s % 4 == 0 { if steps == 16 { -2 } else { -1 } } else if s % 2 == 0 { if steps == 16 { -3 } else { -2 } } else if steps == 16 { -4 } else { -3 }).collect()
}

pub fn lhl(p: &[bool], w: &[i32]) -> i32 {
    let n = p.len();
    let mut sum = 0;
    for i in (0..n).filter(|&i| p[i]) {
        let mut best = i32::MIN;
        for k in 1..n {
            let j = (i + k) % n;
            if p[j] {
                break;
            }
            best = best.max(w[j]);
        }
        if best > w[i] && best != i32::MIN {
            sum += best - w[i];
        }
    }
    sum
}

pub fn syncopation(d: &Drums) -> Syncopation {
    let w = weights(d.steps);
    let mut s = Syncopation { per_voice: [None; 3], total: None, conf: 0.0, experimental: true };
    let mut conf = 1f64;
    for v in 0..3 {
        if d.conf[v] >= DRUM_GATE && d.patterns[v].len() == d.steps && d.steps > 0 {
            s.per_voice[v] = Some(lhl(&d.patterns[v], &w) as f64);
            conf = conf.min(d.conf[v]);
        }
    }
    if s.per_voice.iter().any(Option::is_some) {
        s.total = Some(s.per_voice.iter().flatten().sum());
        s.conf = conf;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pat(s: &str) -> Vec<bool> { s.chars().map(|c| c == 'x').collect() }

    #[test]
    fn lhl_known_values() {
        let w = weights(16);
        assert_eq!(lhl(&pat("x...x...x...x..."), &w), 0, "four on the floor");
        assert_eq!(lhl(&pat("x.......x.x....."), &w), 1);
        assert_eq!(lhl(&pat("x...x.x.x...x..."), &w), 0);
        assert_eq!(lhl(&pat("..............x."), &w), 3);
        assert_eq!(lhl(&pat("x.....x........."), &w), 2);
    }
}
