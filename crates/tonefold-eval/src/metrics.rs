#![allow(dead_code)]

pub fn trim(beats: &[f64], min_t: f64) -> Vec<f64> {
    beats.iter().copied().filter(|b| *b >= min_t).collect()
}

pub fn matches(reference: &[f64], estimated: &[f64], tol: f64) -> usize {
    let (mut used, mut n) = (vec![false; estimated.len()], 0);
    for r in reference {
        let lo = estimated.partition_point(|e| *e < r - tol);
        let best = (lo..estimated.len()).take_while(|&i| estimated[i] <= r + tol).filter(|&i| !used[i]).min_by(|&a, &b| (estimated[a] - r).abs().total_cmp(&(estimated[b] - r).abs()));
        if let Some(i) = best {
            used[i] = true;
            n += 1;
        }
    }
    n
}

pub fn f_measure(reference: &[f64], estimated: &[f64], tol: f64) -> f64 {
    if reference.is_empty() || estimated.is_empty() {
        return if reference.is_empty() && estimated.is_empty() { 1.0 } else { 0.0 };
    }
    let m = matches(reference, estimated, tol) as f64;
    let (p, r) = (m / estimated.len() as f64, m / reference.len() as f64);
    if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }
}

pub fn tempo_acc(reference: f64, estimated: f64) -> (bool, bool) {
    let near = |x: f64| (x - reference).abs() <= 0.04 * reference;
    let acc1 = near(estimated);
    (acc1, acc1 || [2.0, 0.5, 3.0, 1.0 / 3.0].iter().any(|f| near(estimated * f)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_measure_known() {
        let r: Vec<f64> = (0..10).map(|i| i as f64 * 0.5).collect();
        assert!((f_measure(&r, &r, 0.07) - 1.0).abs() < 1e-12);
        let shifted: Vec<f64> = r.iter().map(|x| x + 0.06).collect();
        assert!((f_measure(&r, &shifted, 0.07) - 1.0).abs() < 1e-12);
        let late: Vec<f64> = r.iter().map(|x| x + 0.08).collect();
        assert_eq!(f_measure(&r, &late, 0.07), 0.0);
        let half: Vec<f64> = r.iter().step_by(2).copied().collect();
        assert!((f_measure(&r, &half, 0.07) - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn tempo_octaves() {
        assert_eq!(tempo_acc(120.0, 121.0), (true, true));
        assert_eq!(tempo_acc(120.0, 60.0), (false, true));
        assert_eq!(tempo_acc(120.0, 240.0), (false, true));
        assert_eq!(tempo_acc(120.0, 150.0), (false, false));
    }
}
