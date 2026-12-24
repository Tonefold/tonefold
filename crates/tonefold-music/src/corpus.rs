
use crate::Analysis;

pub const COLUMNS: [&str; 14] = [
    "lufs", "lra", "plr", "true_peak", "sub", "low", "low_mid", "presence", "air", "tilt", "brightness", "sharpness", "perc_share", "side_mid",
];

pub fn values(a: &Analysis) -> [f64; 14] {
    let b = a.tonal.bands_db;
    [
        a.m.integrated_lufs,
        a.m.lra_lu,
        a.m.plr_db,
        a.m.true_peak_dbtp,
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        a.tonal.tilt_db_oct,
        a.tonal.brightness_hz,
        a.tonal.sharpness,
        a.groove.hpss.perc_share,
        a.m.stereo.as_ref().map_or(f64::NAN, |s| s.side_mid_db),
    ]
}
