
pub mod sys;
pub mod clip;
pub mod kweight;
pub mod loudness;
pub mod par;
pub mod platform;
pub mod pyramid;
pub mod resample;
pub mod rhythm;
pub mod tonal;
pub mod stereo;
pub mod truepeak;

#[derive(Debug, Clone)]
pub struct Measurements {
    pub seconds: f64,
    pub integrated_lufs: f64,
    pub lra_lu: f64,
    pub momentary_max_lufs: f64,
    pub short_term_max_lufs: f64,
    pub true_peak_dbtp: f64,
    pub plr_db: f64,
    pub psr_median_db: f64,
    pub psr_min_db: f64,
    pub mono_loss_lu: f64,
    pub clip: clip::Clip,
    pub stereo: Option<stereo::Stereo>,
    pub sub_power: Vec<f64>,
}

fn dbf(x: f64) -> f64 {
    if x > 0.0 { 20.0 * libm::log10(x) } else { f64::NEG_INFINITY }
}

pub fn measure(planes: &[Vec<f32>], fs: u32, exact_tp: bool) -> Measurements {
    let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
    let mut lap = crate::sys::Instant::now();
    let mut mark = |n: &str| { if prof { eprintln!("  measure.{n} {:.1} ms", lap.elapsed().as_secs_f64() * 1e3); } lap = crate::sys::Instant::now(); };
    let frames = planes.first().map_or(0, Vec::len);
    let n100 = (fs / 10) as usize;
    let subs = loudness::sub_blocks(planes, fs);
    mark("sub_blocks(K-weighting)");
    let power: Vec<f64> = subs.iter().map(|s| s[0] + s[1]).collect();
    let mom = loudness::momentary(&power);
    let st = loudness::short_term(&power);
    let integrated = loudness::integrated(&mom);
    mark("momentary+short_term+integrated");

    let tp = truepeak::TruePeak::new();
    let peaks: Vec<f32> = planes.iter().map(|p| clip::peak(std::slice::from_ref(p))).collect();
    let all_peak = peaks.iter().copied().fold(0f32, f32::max);
    let nsub = subs.len();
    let sub_peak: Vec<f32> = par::map_chunks(nsub.div_ceil(loudness::CHUNK_SUB), |c| {
        let (first, last) = (c * loudness::CHUNK_SUB, ((c + 1) * loudness::CHUNK_SUB).min(nsub));
        let mut v = vec![0f32; last - first];
        for (p, &sp) in planes.iter().zip(&peaks) {
            tp.plane_peaks(&p[..nsub * n100], n100, first, sp, exact_tp, &mut v);
        }
        v
    })
    .concat();
    mark("true_peak_8x");
    let global_tp = sub_peak.iter().fold(0f32, |m, v| m.max(*v)) as f64;

    let mut psr: Vec<f64> = (0..st.len())
        .filter(|&j| loudness::lufs(st[j]) > -70.0)
        .map(|j| dbf(sub_peak[j..j + 30].iter().fold(0f32, |m, v| m.max(*v)) as f64) - loudness::lufs(st[j]))
        .collect();
    psr.sort_by(|a, b| a.total_cmp(b));

    mark("psr");
    let stereo_on = planes.len() >= 2;
    let mono_loss = if stereo_on {
        let mono: Vec<f64> = subs.iter().map(|s| (s[0] + s[1] + 2.0 * s[2]) * 0.5).collect();
        loudness::integrated(&loudness::momentary(&mono)) - integrated
    } else {
        f64::NAN
    };
    let max_of = |v: &[f64]| v.iter().copied().map(loudness::lufs).fold(f64::NEG_INFINITY, f64::max);
    mark("lra+clipping+stereo+rest");
    Measurements {
        seconds: frames as f64 / fs as f64,
        integrated_lufs: integrated,
        lra_lu: loudness::lra(&st),
        momentary_max_lufs: max_of(&mom),
        short_term_max_lufs: max_of(&st),
        true_peak_dbtp: dbf(global_tp),
        plr_db: dbf(global_tp) - integrated,
        psr_median_db: psr.get(psr.len() / 2).copied().unwrap_or(f64::NAN),
        psr_min_db: psr.first().copied().unwrap_or(f64::NAN),
        mono_loss_lu: mono_loss,
        clip: clip::analyze(planes, all_peak),
        stereo: stereo_on.then(|| stereo::analyze(&planes[0], &planes[1], fs)),
        sub_power: power,
    }
}

pub fn weights(env: &str, name: &str, embedded: &'static [u8]) -> Option<std::borrow::Cow<'static, [u8]>> {
    match find_weights(env, name) {
        Some(p) => std::fs::read(&p).map_err(|e| eprintln!("tonefold: cannot read {p:?}: {e}")).ok().map(std::borrow::Cow::Owned),
        None => Some(std::borrow::Cow::Borrowed(embedded)),
    }
}

pub fn find_weights(env: &str, name: &str) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var(env) {
        return Some(p.into());
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    for c in [dir.join("models").join(name), dir.join(name)] {
        if c.is_file() {
            return Some(c);
        }
    }
    let mut d = dir;
    for _ in 0..4 {
        d = d.parent()?;
        let c = d.join("data").join(name);
        if c.is_file() {
            return Some(c);
        }
    }
    None
}
