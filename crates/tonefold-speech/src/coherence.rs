
use tonefold_fft::C32;

pub const K0: usize = 3;
pub const K1: usize = 128;
pub const NB: usize = K1 - K0;
pub const MAX_DELAY: usize = 40;
const RING: usize = MAX_DELAY + 1;
const A_SHORT: f32 = 1.0 / 24.0;
const A_LONG: f32 = 1.0 / 400.0;
const EPS: f32 = 1e-9;
pub const BLEED_MAX_DELAY_HOPS: usize = 3;
const RESELECT_EVERY: u64 = 10;

type Spec = [C32; NB];

#[derive(Clone)]
struct Acc {
    sxy: [C32; NB],
    sxx: [f32; NB],
    syy: [f32; NB],
}

impl Acc {
    fn new() -> Self {
        Self { sxy: [[0.0; 2]; NB], sxx: [0.0; NB], syy: [0.0; NB] }
    }
    fn update(&mut self, y: &Spec, x: &Spec, a: f32) {
        let b = 1.0 - a;
        for k in 0..NB {
            let (yr, yi, xr, xi) = (y[k][0], y[k][1], x[k][0], x[k][1]);
            self.sxy[k][0] = b * self.sxy[k][0] + a * (yr * xr + yi * xi);
            self.sxy[k][1] = b * self.sxy[k][1] + a * (yi * xr - yr * xi);
            self.sxx[k] = b * self.sxx[k] + a * (xr * xr + xi * xi);
            self.syy[k] = b * self.syy[k] + a * (yr * yr + yi * yi);
        }
    }
    fn powers(&self) -> (f32, f32, f32) {
        let (mut num, mut syy, mut sxx) = (0f32, 0f32, 0f32);
        for k in 0..NB {
            let p = self.sxy[k][0] * self.sxy[k][0] + self.sxy[k][1] * self.sxy[k][1];
            num += p / (self.sxx[k] + EPS);
            syy += self.syy[k];
            sxx += self.sxx[k];
        }
        (num, syy, sxx)
    }
    fn gain2(&self) -> f32 {
        let (num, _, sxx) = self.powers();
        num / (sxx + EPS)
    }
    fn er(&self) -> f32 {
        let (num, syy, _) = self.powers();
        if syy <= EPS {
            0.0
        } else {
            (num / syy).clamp(0.0, 1.0)
        }
    }
}

struct Pair {
    t: usize,
    s: usize,
    long: Vec<Acc>,
    short: Acc,
    best: usize,
    er_long: f32,
    updated: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Coupling {
    pub target: usize,
    pub source: usize,
    pub delay_s: f64,
    pub explained: f64,
    pub return_loss_db: f64,
    pub active_s: f64,
}

pub struct Bank {
    n: usize,
    ring: Vec<Vec<Spec>>,
    pairs: Vec<Pair>,
    hop: u64,
}

impl Bank {
    pub fn new(channels: usize) -> Self {
        let mut pairs = Vec::new();
        for t in 0..channels {
            for s in 0..channels {
                if s != t {
                    pairs.push(Pair { t, s, long: vec![Acc::new(); MAX_DELAY + 1], short: Acc::new(), best: 0, er_long: 0.0, updated: 0 });
                }
            }
        }
        Self { n: channels, ring: vec![vec![[[0.0; 2]; NB]; RING]; channels], pairs, hop: 0 }
    }

    pub fn push(&mut self, ch: usize, spectrum: &[C32]) {
        self.ring[ch][(self.hop as usize) % RING].copy_from_slice(&spectrum[K0..K1]);
    }

    pub fn step(&mut self, active: &[bool]) {
        let h = self.hop;
        let cur = (h as usize) % RING;
        for p in self.pairs.iter_mut() {
            if !active[p.s] {
                continue;
            }
            p.updated += 1;
            let y = self.ring[p.t][cur];
            let max_d = (MAX_DELAY as u64).min(h) as usize;
            for d in 0..=max_d {
                let x = &self.ring[p.s][((h - d as u64) as usize) % RING];
                p.long[d].update(&y, x, A_LONG);
            }
            let x = &self.ring[p.s][((h - (p.best as u64).min(h)) as usize) % RING];
            p.short.update(&y, x, A_SHORT);
            if p.updated % RESELECT_EVERY == 0 {
                let (mut best, mut er) = (p.best, p.long[p.best].er());
                for d in 0..=max_d {
                    let e = p.long[d].er();
                    if e > er + 0.02 {
                        (best, er) = (d, e);
                    }
                }
                p.er_long = er;
                if best != p.best {
                    p.best = best;
                    p.short = p.long[best].clone();
                }
            }
        }
        self.hop += 1;
    }

    fn pair(&self, t: usize, s: usize) -> &Pair {
        self.pairs.iter().find(|p| p.t == t && p.s == s).expect("pair")
    }

    pub fn er(&self, t: usize, s: usize) -> f32 {
        self.pair(t, s).short.er()
    }

    pub fn leaks(&self, active: &[bool], threshold: f32, min_loss_db: f32, normal_db: &[Option<f64>]) -> Vec<Option<usize>> {
        (0..self.n)
            .map(|t| {
                (0..self.n)
                    .filter(|&s| s != t && active[s])
                    .map(|s| (s, self.pair(t, s)))
                    .filter(|(s, p)| {
                        let mut loss = -10.0 * libm::log10f(p.short.gain2().max(1e-9));
                        if p.best < BLEED_MAX_DELAY_HOPS {
                            if let (Some(nt), Some(ns)) = (normal_db[t], normal_db[*s]) {
                                loss += (nt - ns) as f32;
                            }
                        }
                        p.short.er() >= threshold && loss >= min_loss_db
                    })
                    .max_by(|a, b| a.1.short.er().total_cmp(&b.1.short.er()))
                    .map(|(s, _)| s)
            })
            .collect()
    }

    pub fn couplings(&self, min_active_s: f64) -> Vec<Coupling> {
        self.pairs
            .iter()
            .filter(|p| p.updated as f64 * 0.01 >= min_active_s)
            .map(|p| {
                let acc = &p.long[p.best];
                let (num, syy, sxx) = acc.powers();
                let explained = if syy > EPS { (num / syy).clamp(0.0, 1.0) as f64 } else { 0.0 };
                let part = (num as f64).max(1e-30);
                Coupling {
                    target: p.t,
                    source: p.s,
                    delay_s: p.best as f64 * 0.01,
                    explained,
                    return_loss_db: 10.0 * (sxx as f64 / part).log10(),
                    active_s: p.updated as f64 * 0.01,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Front;
    use crate::synth::*;

    fn run(planes: &[Vec<f32>], rate: u32) -> (Bank, Vec<Vec<bool>>) {
        let mut fronts: Vec<Front> = planes.iter().map(|_| Front::new(rate)).collect();
        for (f, p) in fronts.iter_mut().zip(planes) {
            f.push(p);
            f.finish_input();
        }
        let mut bank = Bank::new(planes.len());
        let mut flags = Vec::new();
        while fronts.iter().all(|f| f.ready()) {
            let frames: Vec<_> = fronts.iter_mut().map(|f| f.next(f32::NEG_INFINITY).unwrap()).collect();
            for (c, f) in fronts.iter().enumerate() {
                bank.push(c, &f.cspec);
            }
            let active: Vec<bool> = frames.iter().map(|f| f.db > -60.0).collect();
            bank.step(&active);
            flags.push(bank.leaks(&active, 0.5, 6.0, &vec![None; planes.len()]).iter().map(|l| l.is_some()).collect());
        }
        (bank, flags)
    }

    fn delayed(x: &[f32], samples: usize, gain: f32) -> Vec<f32> {
        let mut y = vec![0f32; x.len()];
        for i in samples..x.len() {
            y[i] = gain * x[i - samples];
        }
        y
    }

    fn voice(seed: u64, voice: Voice, secs: f32) -> Vec<f32> {
        build_call(16000, secs, 1, &[Say { ch: 0, t0: 0.2, voice, utt: Utt { dur: secs - 0.4, syl_rate: 4.0, ..Utt::speech(secs - 0.4) } }], None, seed).planes.remove(0)
    }

    #[test]
    fn a_quiet_delayed_copy_is_found_in_the_right_direction() {
        let a = voice(1, Voice::low(), 12.0);
        let mut b = delayed(&a, 64, 0.05);
        for (x, n) in b.iter_mut().zip(white(a.len(), -75.0, 3)) {
            *x += n;
        }
        let (bank, flags) = run(&[a, b], 16000);
        let c = bank.couplings(1.0);
        let into_b = c.iter().find(|c| c.target == 1 && c.source == 0).unwrap();
        let into_a = c.iter().find(|c| c.target == 0 && c.source == 1).unwrap();
        assert!(into_b.explained > 0.8 && into_b.delay_s <= 0.01 + 1e-9, "{into_b:?}");
        assert!((into_b.return_loss_db - 26.0).abs() < 3.0, "return loss {}", into_b.return_loss_db);
        assert!(into_a.return_loss_db < -20.0, "the reverse reading is a louder 'copy', which is not a leak: {into_a:?}");
        let late = &flags[300..1000];
        assert!(late.iter().filter(|f| f[1]).count() as f64 / late.len() as f64 > 0.8, "channel 1 flagged as a leak");
        assert!(late.iter().filter(|f| f[0]).count() as f64 / late.len() as f64 <= 0.05, "the real source is never flagged");
    }

    #[test]
    fn independent_speakers_are_not_coupled_even_when_they_overlap() {
        let a = voice(2, Voice::low(), 12.0);
        let b = voice(9, Voice::high(), 12.0);
        let (bank, flags) = run(&[a, b], 16000);
        for c in bank.couplings(1.0) {
            assert!(c.explained < 0.45, "{c:?}");
        }
        let late = &flags[300..1000];
        assert!(late.iter().filter(|f| f[0] || f[1]).count() as f64 / late.len() as f64 <= 0.05, "talking over each other is not leakage");
    }

    #[test]
    fn an_echo_is_found_at_its_delay_and_double_talk_is_not_called_echo() {
        let agent = voice(4, Voice::high(), 14.0);
        let mut echo = vec![0f32; agent.len()];
        for (tap, g) in [(2880usize, 0.2f32), (2900, 0.08), (2960, 0.04)] {
            for i in tap..agent.len() {
                echo[i] += g * agent[i - tap];
            }
        }
        let (bank, flags) = run(&[echo.clone(), agent.clone()], 16000);
        let c = bank.couplings(1.0);
        let e = c.iter().find(|c| c.target == 0 && c.source == 1).unwrap();
        assert!((e.delay_s - 0.18).abs() <= 0.02, "{e:?}");
        assert!(e.explained > 0.6, "{e:?}");
        let echo_frac = flags[400..1300].iter().filter(|f| f[0]).count() as f64 / 900.0;
        assert!(echo_frac > 0.7, "echo flagged {echo_frac}");
        let caller = voice(7, Voice::low(), 14.0);
        let mixed: Vec<f32> = echo.iter().zip(&caller).map(|(e, c)| e + c * 2.0).collect();
        let (_, flags) = run(&[mixed, agent], 16000);
        let dt = flags[400..1300].iter().filter(|f| f[0]).count() as f64 / 900.0;
        assert!(dt < 0.15, "double talk flagged as echo {dt}");
    }

    #[test]
    fn identical_channels_are_not_both_discarded() {
        let a = voice(5, Voice::low(), 8.0);
        let (_, flags) = run(&[a.clone(), a], 16000);
        assert!(flags[300..700].iter().all(|f| !f[0] && !f[1]), "a duplicated mono file has no source to prefer");
    }
}
