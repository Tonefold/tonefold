
use crate::hear::{HearArgs, Heard, Hearing};
use std::path::{Path, PathBuf};
use tonefold_core::json::Json;
use tonefold_pack::model::{DeadAirLimit, DelayedReply, SlowAgentReply, TalkOverLimit};
use tonefold_speech::moments::{self, Turn, Verdict};

const MARGIN_S: f64 = 0.5;
const SAME_WORDS: f64 = 0.6;

#[derive(serde::Serialize, serde::Deserialize)]
struct Case {
    schema: String,
    moment: serde_json::Value,
    expectation: serde_json::Value,
    anchor: Anchor,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Anchor {
    agent_text: Option<String>,
    speakers: Vec<String>,
}

pub fn write_wav(path: &Path, planes: &[&[f32]], rate: u32) -> std::io::Result<()> {
    let (n, ch) = (planes.iter().map(|p| p.len()).max().unwrap_or(0), planes.len() as u32);
    let data = n as u32 * ch * 2;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend((36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend((ch as u16).to_le_bytes());
    b.extend(rate.to_le_bytes());
    b.extend((rate * ch * 2).to_le_bytes());
    b.extend((ch as u16 * 2).to_le_bytes());
    b.extend(16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend(data.to_le_bytes());
    for i in 0..n {
        for p in planes {
            b.extend(((p.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
    }
    std::fs::write(path, b)
}

fn anchor_of(turns: &[Turn], end: f64) -> Option<usize> {
    turns.iter().position(|t| (t.t0 - end).abs() < 0.05)
}

pub fn save(hearing: &Hearing, args: &HearArgs, out: &Path, only: Option<&str>) -> Result<Vec<PathBuf>, String> {
    let (h, _) = hearing.hear(args)?;
    let chosen: Vec<_> = h.moments.iter().filter(|m| only.is_none_or(|id| m.id == id)).collect();
    if let (Some(id), true) = (only, chosen.is_empty()) {
        return Err(format!("no moment '{id}' in this call; see `hear --json`"));
    }
    if chosen.is_empty() {
        return Ok(vec![]);
    }
    let d = tonefold_decode::decode_file(Path::new(&args.track)).map_err(|e| format!("cannot decode: {e}"))?;
    let expectation = crate::hear::resolve_pack(args.pack.as_deref(), args.pack_overlay.as_deref())?.expectations;
    let turns = moments::turns_of(&h.a);
    let mut saved = vec![];
    for m in chosen {
        // the turn the moment is about, and the turn before it that finds it again
        let i = match m.kind {
            "talk_over" => h.a.overlaps.iter().find(|o| (o.t0 - m.start).abs() < 0.05).and_then(|o| o.by_turn),
            "dead_air" => (0..turns.len()).rfind(|&k| turns[k].t1 <= m.start + 0.3),
            _ => anchor_of(&turns, m.end),
        }
        .ok_or_else(|| format!("{}: the moment has no turn", m.id))?;
        let asked = if m.kind == "dead_air" { Some(turns[i]) } else { turns[i].after.map(|j| turns[j]) };
        let from = asked.map_or(m.start, |t| t.t0) - MARGIN_S;
        let last = match m.kind {
            "delayed_reply" => moments::next_agent(&turns, i).copied(),
            "dead_air" => turns.get(i + 1).copied(),
            _ => None,
        };
        let to = last.map_or(m.end.max(turns[i].t1), |t| t.t1) + MARGIN_S;
        let sample = |s: f64| (s.max(0.0) * d.rate as f64) as usize;
        let clip: Vec<&[f32]> = d.planes.iter().map(|p| &p[sample(from).min(p.len())..sample(to).min(p.len())]).collect();
        let case = Case {
            schema: "tonefold.case/1".into(),
            moment: serde_json::from_str(&m.to_json().to_string()).map_err(|e| e.to_string())?,
            expectation: match m.kind {
                "slow_agent_reply" => serde_json::to_value(&expectation.slow_agent_reply),
                "dead_air" => serde_json::to_value(&expectation.dead_air),
                "talk_over" => serde_json::to_value(&expectation.talk_over),
                _ => serde_json::to_value(&expectation.delayed_reply),
            }
            .map_err(|e| e.to_string())?,
            anchor: Anchor { agent_text: asked.and_then(|t| moments::said(&h.signals, t.ch, t.t0, t.t1)), speakers: turns[..=i].iter().map(|t| t.role.name().to_string()).collect() },
        };
        let dir = out.join(format!("{}-{}", &h.id[..8.min(h.id.len())], m.id));
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        write_wav(&dir.join("clip.wav"), &clip, d.rate).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("case.json"), serde_json::to_string_pretty(&case).map_err(|e| e.to_string())? + "\n").map_err(|e| e.to_string())?;
        saved.push(dir);
    }
    Ok(saved)
}

#[derive(Debug)]
pub struct Outcome {
    pub verdict: Option<Verdict>,
    pub reason: String,
    pub gap_s: Option<f64>,
    pub at_s: Option<f64>,
}

impl Outcome {
    pub fn exit_code(&self) -> i32 {
        match self.verdict {
            Some(Verdict::Pass) => 0,
            Some(Verdict::Fail) => 1,
            _ => 2,
        }
    }
    pub fn line(&self) -> String {
        let v = self.verdict.map_or("NO MATCH".to_string(), |v| v.word().replace('_', " ").to_uppercase());
        match (self.at_s, self.gap_s) {
            (Some(at), Some(_)) => format!("{v}  turn at {at:.1}s: {}", self.reason),
            _ => format!("{v}  {}", self.reason),
        }
    }
    pub fn to_json(&self) -> Json {
        let num = |v: Option<f64>| v.map_or(Json::Null, |v| Json::Num((v * 100.0).round() / 100.0));
        Json::obj([("verdict", self.verdict.map_or(Json::str("no_match"), |v| Json::str(v.word()))), ("reason", Json::str(&self.reason)), ("at_s", num(self.at_s)), ("gap_s", num(self.gap_s))])
    }
}

fn alike(a: &str, b: &str) -> f64 {
    let words = |s: &str| s.split_whitespace().map(|w| w.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase()).filter(|w| !w.is_empty()).collect::<std::collections::BTreeSet<_>>();
    let (a, b) = (words(a), words(b));
    let all = a.union(&b).count();
    if all == 0 {
        0.0
    } else {
        a.intersection(&b).count() as f64 / all as f64
    }
}

/// The turn in the new call that stands where the saved one stood: `asked` is the turn whose words mark the place,
/// `fits` whether a turn can be the one the moment is about.
fn find(h: &Heard, anchor: &Anchor, asked: impl Fn(&[Turn], usize) -> Option<usize>, fits: impl Fn(&[Turn], usize) -> bool) -> Result<usize, String> {
    if let Some(why) = h.a.unsupported {
        return Err(format!("turn-taking cannot be measured: {why}"));
    }
    let turns = moments::turns_of(&h.a);
    let has_words = !h.signals.words.is_empty();
    if let (Some(want), true) = (&anchor.agent_text, has_words) {
        let want_at = anchor.speakers.len().saturating_sub(1);
        return (0..turns.len())
            .filter(|&i| fits(&turns, i))
            .filter_map(|i| {
                let asked = turns[asked(&turns, i)?];
                let score = alike(want, &moments::said(&h.signals, asked.ch, asked.t0, asked.t1)?);
                (score >= SAME_WORDS).then_some((i, score))
            })
            // the best wording; between equals, the one nearest its old place in the call
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.abs_diff(want_at).cmp(&a.0.abs_diff(want_at))))
            .map(|x| x.0)
            .ok_or_else(|| format!("nothing like \"{want}\" was said at a matching place"));
    }
    let n = anchor.speakers.len();
    let same = turns.len() >= n && turns[..n].iter().zip(&anchor.speakers).all(|(t, s)| t.role.name() == s);
    if same && n > 0 && fits(&turns, n - 1) {
        Ok(n - 1)
    } else {
        Err("the order of speakers differs up to this point; give --transcript (and save with one) to match by words".into())
    }
}

/// Judge the saved expectation on a new recording. Only `delayed_reply` needs words; the rest compare a number.
pub fn test(hearing: &Hearing, case: &Path, against: &HearArgs) -> Result<Outcome, String> {
    let file = if case.is_dir() { case.join("case.json") } else { case.to_path_buf() };
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let case: Case = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let (h, _) = hearing.hear(against)?;
    let kind = case.moment["type"].as_str().unwrap_or("delayed_reply").to_string();
    let asked = |turns: &[Turn], i: usize| if kind == "dead_air" { Some(i) } else { turns[i].after };
    let fits = |turns: &[Turn], i: usize| match kind.as_str() {
        "delayed_reply" => moments::reply_gap(turns, i).is_some(),
        "slow_agent_reply" => moments::agent_gap(&h.a, i).is_some(),
        _ => true,
    };
    let i = match find(&h, &case.anchor, asked, fits) {
        Ok(i) => i,
        Err(reason) => return Ok(Outcome { verdict: None, reason, gap_s: None, at_s: None }),
    };
    let turns = moments::turns_of(&h.a);
    let bad = |e: serde_json::Error| format!("{}: expectation: {e}", file.display());
    let e = case.expectation;
    let (gap_s, (verdict, reason)) = match kind.as_str() {
        "slow_agent_reply" => {
            let gap = moments::agent_gap(&h.a, i).ok_or("no gap")?;
            (Some(gap), moments::judge_limit("the agent took", gap, serde_json::from_value::<SlowAgentReply>(e).map_err(bad)?.max_gap_s))
        }
        "dead_air" => {
            let gap = moments::silence_after(&h.a, i).ok_or("no silence")?;
            (Some(gap), moments::judge_limit("nobody spoke for", gap, serde_json::from_value::<DeadAirLimit>(e).map_err(bad)?.max_s))
        }
        "talk_over" => {
            let len = moments::overlap_of(&h.a, i);
            (Some(len), moments::judge_limit("both spoke for", len, serde_json::from_value::<TalkOverLimit>(e).map_err(bad)?.max_overlap_s))
        }
        _ => {
            let c: DelayedReply = serde_json::from_value(e).map_err(bad)?;
            let next = moments::next_agent(&turns, i).and_then(|t| moments::said(&h.signals, t.ch, t.t0, t.t1));
            let (v, mut why) = moments::judge_reply(&c, next.as_deref());
            if h.signals.words.is_empty() && !c.agent_reply_contains.is_empty() {
                why += "; pass --transcript";
            }
            (moments::reply_gap(&turns, i), (v, why))
        }
    };
    Ok(Outcome { verdict: Some(verdict), reason, gap_s, at_s: Some(turns[i].t0) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonefold_speech::synth::*;

    #[test]
    fn save_then_test_pass_fail_and_no_match() {
        let dir = std::env::temp_dir().join(format!("tonefold-case-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let say = |ch: usize, t0: f32, dur: f32| Say { ch, t0, voice: if ch == 0 { Voice::low() } else { Voice::high() }, utt: Utt::speech(dur) };
        let write = |name: &str, says: &[Say]| {
            let p = build_call(16000, 17.0, 2, says, Some(-62.0), 9).planes;
            let path = dir.join(name);
            write_wav(&path, &[&p[0], &p[1]], 16000).unwrap();
            path.to_string_lossy().into_owned()
        };
        let call = write("call.wav", &[say(1, 0.5, 2.0), say(0, 3.0, 1.5), say(1, 5.0, 2.0), say(0, 10.0, 1.5), say(1, 12.0, 2.0)]);
        let other = write("other.wav", &[say(0, 0.5, 2.0), say(1, 3.0, 1.5)]);
        let words = |reply: &str| format!(r#"[{{"who":"agent","start":5.0,"end":7.0,"text":"Shall I book Friday?"}},{{"who":"caller","start":10.0,"end":11.5,"text":"Yes."}},{{"who":"agent","start":12.0,"end":14.0,"text":"{reply}"}}]"#);
        let args = |track: &str, signals: Option<String>| HearArgs { track: track.into(), signals, music: Some(false), ..Default::default() };
        let hearing = Hearing::new();

        let saved = save(&hearing, &args(&call, Some(words("Done."))), &dir.join("cases"), None).unwrap();
        assert_eq!(saved.len(), 1);
        let clip = tonefold_decode::decode_file(&saved[0].join("clip.wav")).unwrap();
        assert_eq!(clip.planes.len(), 2, "both sides are kept");

        let same = test(&hearing, &saved[0], &args(&call, Some(words("Done.")))).unwrap();
        assert_eq!(same.exit_code(), 2, "nothing to judge by yet: {same:?}");

        let file = saved[0].join("case.json");
        let edited = std::fs::read_to_string(&file).unwrap().replace("\"agent_reply_contains\": []", "\"agent_reply_contains\": [\"to confirm\"]");
        std::fs::write(&file, edited).unwrap();
        assert_eq!(test(&hearing, &saved[0], &args(&call, Some(words("Done.")))).unwrap().exit_code(), 1);
        assert_eq!(test(&hearing, &saved[0], &args(&call, Some(words("Just to confirm, Friday?")))).unwrap().exit_code(), 0);

        let none = test(&hearing, &saved[0], &args(&other, None)).unwrap();
        assert_eq!((none.verdict, none.exit_code()), (None, 2), "{none:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
