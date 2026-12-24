
mod chords;
mod chroma;
mod key;
pub mod keynet;

pub use chords::{chords, harmonic_rhythm, roman, roman_progression, ChordSeg, Quality};
pub use chroma::{beat_sync, nnls_chroma, Chroma};
pub use key::{camelot, camelot_number, estimate_key, key_name, open_key, KeyEstimate, Profile, PROFILES, TONICS};

#[derive(Debug, Clone)]
pub struct Harmony {
    pub chroma: Chroma,
    pub beat_chroma: Vec<([f32; 12], [f32; 12])>,
    pub key: KeyEstimate,
    pub chords: Vec<ChordSeg>,
    pub beats_per_bar: usize,
    pub harmonic_rhythm: f64,
}

fn beats_per_bar(bar_starts: &[usize]) -> usize {
    let mut g: Vec<usize> = bar_starts.windows(2).map(|w| w[1] - w[0]).collect();
    g.sort_unstable();
    g.get(g.len() / 2).copied().filter(|&v| v > 0).unwrap_or(4)
}

pub fn analyze(mono_c: &[f32], fs_c: f64, beats_s: &[f64], bar_starts: &[usize]) -> Harmony {
    analyze_chroma(nnls_chroma(mono_c, fs_c), beats_s, bar_starts)
}

pub fn analyze_chroma(chroma: Chroma, beats_s: &[f64], bar_starts: &[usize]) -> Harmony {
    let prof = std::env::var_os("TONEFOLD_PROFILE").is_some();
    let mut lap = tonefold_dsp::sys::Instant::now();
    let mut mark = |n: &str| { if prof { eprintln!("  harmony.{n} {:.1} ms", lap.elapsed().as_secs_f64() * 1e3); } lap = tonefold_dsp::sys::Instant::now(); };
    let beat_chroma = beat_sync(&chroma, beats_s);
    mark("beat_sync");
    let key = estimate_key(&if beat_chroma.len() >= 8 { beat_chroma.clone() } else { chroma.frames() });
    mark("key");
    let chords = chords(&beat_chroma, beats_s, Some(&key), bar_starts);
    mark("chords");
    let bpb = beats_per_bar(bar_starts);
    let harmonic_rhythm = harmonic_rhythm(&chords, beat_chroma.len(), bpb);
    Harmony { chroma, beat_chroma, key, chords, beats_per_bar: bpb, harmonic_rhythm }
}

#[cfg(test)]
mod tests;
