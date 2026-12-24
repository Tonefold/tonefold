
#[derive(Clone)]
pub struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    pub fn new(b: [f64; 3], a: [f64; 2]) -> Self {
        Self { b, a, z: [0.0; 2] }
    }
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
    pub fn coeffs(&self) -> ([f64; 3], [f64; 2]) {
        (self.b, self.a)
    }
}

#[inline]
pub fn chain(f: &mut [Biquad; 2], x: f64) -> f64 {
    let a = f[0].process(x);
    f[1].process(a)
}

pub fn k_weighting(fs: f64) -> [Biquad; 2] {
    let pi = core::f64::consts::PI;
    let (f0, g, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = libm::tan(pi * f0 / fs);
    let vh = libm::pow(10.0, g / 20.0);
    let vb = libm::pow(vh, 0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad::new(
        [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
    );
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = libm::tan(pi * f0 / fs);
    let a0 = 1.0 + k / q + k * k;
    let hp = Biquad::new([1.0, -2.0, 1.0], [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]);
    [shelf, hp]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_published_48k() {
        let [s, h] = k_weighting(48000.0);
        let (sb, sa) = s.coeffs();
        let (hb, ha) = h.coeffs();
        let want_sb = [1.53512485958697, -2.69169618940638, 1.19839281085285];
        let want_sa = [-1.69065929318241, 0.73248077421585];
        let want_ha = [-1.99004745483398, 0.99007225036621];
        for (g, w) in sb.iter().zip(want_sb).chain(sa.iter().zip(want_sa)).chain(ha.iter().zip(want_ha)) {
            assert!((g - w).abs() < 1e-9, "{g} vs {w}");
        }
        assert_eq!(hb, [1.0, -2.0, 1.0]);
    }
}
