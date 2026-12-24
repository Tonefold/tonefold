
pub struct Column {
    pub name: String,
    pub data: Vec<f32>,
}

struct Sparse {
    levels: Vec<Vec<u32>>,
}

impl Sparse {
    fn new(x: &[f32], better: impl Fn(f32, f32) -> bool) -> Self {
        let n = x.len();
        let mut levels = vec![(0..n as u32).collect::<Vec<_>>()];
        let mut k = 1;
        while (1 << k) <= n {
            let prev = &levels[k - 1];
            let row = (0..=n - (1 << k))
                .map(|i| {
                    let (a, b) = (prev[i], prev[i + (1 << (k - 1))]);
                    if better(x[b as usize], x[a as usize]) { b } else { a }
                })
                .collect();
            levels.push(row);
            k += 1;
        }
        Self { levels }
    }
    fn query(&self, x: &[f32], a: usize, b: usize, better: impl Fn(f32, f32) -> bool) -> usize {
        let k = (usize::BITS - 1 - (b - a).leading_zeros()) as usize;
        let (i, j) = (self.levels[k][a], self.levels[k][b - (1 << k)]);
        (if better(x[j as usize], x[i as usize]) { j } else { i }) as usize
    }
}

struct Built {
    sum: Vec<f64>,
    sum2: Vec<f64>,
    max: Sparse,
    min: Sparse,
}

pub struct Index {
    cols: Vec<Column>,
    built: Vec<Built>,
}

impl Index {
    pub fn new(cols: Vec<Column>) -> Self {
        let built = cols
            .iter()
            .map(|c| {
                let (mut sum, mut sum2) = (vec![0.0; c.data.len() + 1], vec![0.0; c.data.len() + 1]);
                for (i, v) in c.data.iter().enumerate() {
                    sum[i + 1] = sum[i] + *v as f64;
                    sum2[i + 1] = sum2[i] + (*v as f64) * (*v as f64);
                }
                Built { sum, sum2, max: Sparse::new(&c.data, |a, b| a > b), min: Sparse::new(&c.data, |a, b| a < b) }
            })
            .collect();
        Self { cols, built }
    }

    pub fn len(&self) -> usize {
        self.cols.first().map_or(0, |c| c.data.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.cols.iter().map(|c| c.name.as_str())
    }
    fn col(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|c| c.name == name)
    }
    pub fn values(&self, name: &str) -> Option<&[f32]> {
        self.col(name).map(|i| self.cols[i].data.as_slice())
    }

    pub fn mean(&self, name: &str, a: usize, b: usize) -> Option<f64> {
        let (i, b) = (self.col(name)?, b.min(self.len()));
        (a < b).then(|| (self.built[i].sum[b] - self.built[i].sum[a]) / (b - a) as f64)
    }
    pub fn std(&self, name: &str, a: usize, b: usize) -> Option<f64> {
        let (i, b) = (self.col(name)?, b.min(self.len()));
        (a < b).then(|| {
            let n = (b - a) as f64;
            let m = (self.built[i].sum[b] - self.built[i].sum[a]) / n;
            libm::sqrt(((self.built[i].sum2[b] - self.built[i].sum2[a]) / n - m * m).max(0.0))
        })
    }
    pub fn argmax(&self, name: &str, a: usize, b: usize) -> Option<usize> {
        let (i, b) = (self.col(name)?, b.min(self.len()));
        (a < b).then(|| self.built[i].max.query(&self.cols[i].data, a, b, |x, y| x > y))
    }
    pub fn argmin(&self, name: &str, a: usize, b: usize) -> Option<usize> {
        let (i, b) = (self.col(name)?, b.min(self.len()));
        (a < b).then(|| self.built[i].min.query(&self.cols[i].data, a, b, |x, y| x < y))
    }
    pub fn cohen_d(&self, name: &str, a: (usize, usize), b: (usize, usize)) -> Option<f64> {
        let (ma, mb) = (self.mean(name, a.0, a.1)?, self.mean(name, b.0, b.1)?);
        let (sa, sb) = (self.std(name, a.0, a.1)?, self.std(name, b.0, b.1)?);
        let (na, nb) = ((a.1 - a.0) as f64, (b.1.min(self.len()) - b.0) as f64);
        let pooled = libm::sqrt(((na * sa * sa) + (nb * sb * sb)) / (na + nb));
        Some(if pooled > 0.0 { (ma - mb) / pooled } else { 0.0 })
    }
    pub fn zoom(&self, names: &[&str], a: usize, b: usize) -> Vec<Vec<f32>> {
        let cols: Vec<&[f32]> = names.iter().filter_map(|n| self.values(n)).collect();
        (a..b.min(self.len())).map(|r| cols.iter().map(|c| c[r]).collect()).collect()
    }
    pub fn pyramid(&self, name: &str, max_rows: usize) -> Vec<f32> {
        let Some(d) = self.values(name) else { return Vec::new() };
        if d.len() <= max_rows || max_rows == 0 {
            return d.to_vec();
        }
        (0..max_rows)
            .map(|r| {
                let (a, b) = (r * d.len() / max_rows, ((r + 1) * d.len() / max_rows).max(r * d.len() / max_rows + 1));
                d[a..b].iter().sum::<f32>() / (b - a) as f32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx() -> Index {
        let data: Vec<f32> = (0..200).map(|i| ((i * 37 + 11) % 101) as f32).collect();
        Index::new(vec![Column { name: "x".into(), data }])
    }

    #[test]
    fn range_queries_match_brute_force() {
        let ix = idx();
        let d = ix.values("x").unwrap().to_vec();
        for (a, b) in [(0, 200), (5, 6), (17, 130), (100, 101), (0, 1)] {
            let s = &d[a..b];
            let mean = s.iter().map(|v| *v as f64).sum::<f64>() / s.len() as f64;
            assert!((ix.mean("x", a, b).unwrap() - mean).abs() < 1e-9);
            let var = s.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / s.len() as f64;
            assert!((ix.std("x", a, b).unwrap() - var.sqrt()).abs() < 1e-6);
            let mx = (a..b).max_by(|&i, &j| d[i].total_cmp(&d[j]).then(j.cmp(&i))).unwrap();
            let mn = (a..b).min_by(|&i, &j| d[i].total_cmp(&d[j]).then(i.cmp(&j))).unwrap();
            assert_eq!(d[ix.argmax("x", a, b).unwrap()], d[mx]);
            assert_eq!(d[ix.argmin("x", a, b).unwrap()], d[mn]);
        }
    }

    #[test]
    fn zoom_and_pyramid_are_bounded() {
        let ix = idx();
        assert_eq!(ix.zoom(&["x"], 10, 18).len(), 8);
        assert_eq!(ix.pyramid("x", 64).len(), 64);
    }
}
