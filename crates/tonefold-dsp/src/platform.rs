
pub const AS_OF: &str = "2026-10-03";

pub struct Platform {
    pub name: &'static str,
    pub target_lufs: f64,
    pub turns_up: bool,
    pub ceiling_dbtp: f64,
}

pub const PLATFORMS: [Platform; 8] = [
    Platform { name: "spotify", target_lufs: -14.0, turns_up: true, ceiling_dbtp: -1.0 },
    Platform { name: "spotify-loud", target_lufs: -11.0, turns_up: true, ceiling_dbtp: -1.0 },
    Platform { name: "spotify-quiet", target_lufs: -19.0, turns_up: true, ceiling_dbtp: -1.0 },
    Platform { name: "apple-music", target_lufs: -16.0, turns_up: false, ceiling_dbtp: -1.0 },
    Platform { name: "youtube", target_lufs: -14.0, turns_up: false, ceiling_dbtp: 0.0 },
    Platform { name: "tidal", target_lufs: -14.0, turns_up: false, ceiling_dbtp: 0.0 },
    Platform { name: "amazon-music", target_lufs: -14.0, turns_up: false, ceiling_dbtp: 0.0 },
    Platform { name: "deezer", target_lufs: -15.0, turns_up: false, ceiling_dbtp: 0.0 },
];

#[derive(Debug, PartialEq)]
pub struct Playback {
    pub gain_db: f64,
    pub headroom_limited: bool,
}

pub fn playback(p: &Platform, integrated_lufs: f64, true_peak_dbtp: f64) -> Playback {
    let want = p.target_lufs - integrated_lufs;
    if want <= 0.0 {
        return Playback { gain_db: want, headroom_limited: false };
    }
    if !p.turns_up {
        return Playback { gain_db: 0.0, headroom_limited: false };
    }
    let room = (p.ceiling_dbtp - true_peak_dbtp).max(0.0);
    Playback { gain_db: want.min(room), headroom_limited: room < want }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spotify_documented_example() {
        let p = playback(&PLATFORMS[0], -20.0, -5.0);
        assert_eq!(p, Playback { gain_db: 4.0, headroom_limited: true });
    }

    #[test]
    fn loud_master_is_turned_down() {
        let p = playback(&PLATFORMS[0], -8.2, -0.3);
        assert!((p.gain_db + 5.8).abs() < 1e-9);
    }
}
