
use crate::json::Json;
use crate::signals::*;

fn word_from(j: &Json, channel: usize) -> Option<Word> {
    let text = j.get("punctuated_word").or_else(|| j.get("word")).or_else(|| j.get("text"))?.as_str()?.to_string();
    let t0 = j.get("start").or_else(|| j.get("t0"))?.as_f64()?;
    let t1 = j.get("end").or_else(|| j.get("t1"))?.as_f64()?;
    if !(t0.is_finite() && t1.is_finite()) || t1 < t0 {
        return None;
    }
    let channel = j.get("channel").and_then(Json::as_f64).map_or(channel, |c| c as usize);
    let confidence = j.get("confidence").and_then(Json::as_f64).unwrap_or(1.0) as f32;
    Some(Word { text, t0, t1, confidence, channel })
}

fn words_list(list: &Json, channel: usize, out: &mut Vec<Word>) {
    if let Some(a) = list.as_arr() {
        out.extend(a.iter().filter_map(|w| word_from(w, channel)));
    }
}

pub fn words_from_json(j: &Json) -> Vec<Word> {
    let mut out = Vec::new();
    if let Some(chs) = j.get("results").and_then(|r| r.get("channels")).and_then(Json::as_arr) {
        for (i, ch) in chs.iter().enumerate() {
            if let Some(w) = ch.get("alternatives").and_then(Json::as_arr).and_then(|a| a.first()).and_then(|a| a.get("words")) {
                words_list(w, i, &mut out);
            }
        }
    } else if let Some(alt) = j.get("channel").and_then(|c| c.get("alternatives")).and_then(Json::as_arr).and_then(|a| a.first()) {
        if let Some(w) = alt.get("words") {
            words_list(w, 0, &mut out);
        }
    } else if let Some(w) = j.get("words") {
        words_list(w, 0, &mut out);
    } else if let Some(segs) = j.get("segments").and_then(Json::as_arr) {
        for s in segs {
            if let Some(w) = s.get("words") {
                words_list(w, 0, &mut out);
            }
        }
    }
    if out.is_empty() {
        turn_words(j, &mut out);
    }
    out.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    out
}

fn turn_words(j: &Json, out: &mut Vec<Word>) {
    let Some(turns) = j.get("turns").unwrap_or(j).as_arr() else { return };
    for t in turns {
        let (Some(who), Some(t0), Some(t1), Some(text)) = (t.get("who").and_then(Json::as_str), t.get("start").and_then(Json::as_f64), t.get("end").and_then(Json::as_f64), t.get("text").and_then(Json::as_str)) else { continue };
        let toks: Vec<&str> = text.split_whitespace().collect();
        let step = (t1 - t0).max(0.0) / toks.len().max(1) as f64;
        let channel = usize::from(who != "caller");
        out.extend(toks.iter().enumerate().map(|(i, w)| Word { text: (*w).to_string(), t0: t0 + i as f64 * step, t1: t0 + (i + 1) as f64 * step, confidence: 0.5, channel }));
    }
}

fn probs(j: Option<&Json>) -> Vec<Prob> {
    let Some(a) = j.and_then(Json::as_arr) else { return vec![] };
    let mut v: Vec<Prob> = a
        .iter()
        .filter_map(|p| Some(Prob { t: p.get("t")?.as_f64()?, p: p.get("p")?.as_f64()? as f32 }))
        .filter(|p| p.t.is_finite() && p.p.is_finite())
        .collect();
    v.sort_by(|a, b| a.t.total_cmp(&b.t));
    v
}

pub fn from_json(j: &Json) -> ExternalSignals {
    let trace = j
        .get("trace")
        .and_then(Json::as_arr)
        .map(|a| {
            a.iter()
                .filter_map(|s| {
                    Some(TraceSpan {
                        stage: Stage::parse(s.get("stage")?.as_str()?),
                        t0: s.get("t0")?.as_f64()?,
                        t1: s.get("t1")?.as_f64()?,
                        turn: s.get("turn").and_then(Json::as_f64).map(|t| t as usize),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let language = j
        .get("language")
        .and_then(Json::as_arr)
        .map(|a| a.iter().filter_map(|l| Some(LangSpan { t0: l.get("t0")?.as_f64()?, t1: l.get("t1")?.as_f64()?, lang: l.get("lang")?.as_str()?.to_string() })).collect())
        .unwrap_or_default();
    let call_end = j.get("call_end").and_then(|c| {
        let by = match c.get("by").and_then(Json::as_str) {
            Some("caller") => EndedBy::Caller,
            Some("agent") => EndedBy::Agent,
            _ => EndedBy::Unknown,
        };
        Some(CallEnd { t: c.get("t")?.as_f64()?, by })
    });
    ExternalSignals {
        words: words_from_json(j),
        interrupt_prob: probs(j.get("interrupt_prob")),
        end_of_turn_prob: probs(j.get("end_of_turn_prob")),
        language,
        trace,
        call_end,
        transfer_at: j.get("transfer_at").and_then(Json::as_f64),
        replies: j
            .get("replies")
            .and_then(Json::as_arr)
            .map(|a| a.iter().filter_map(|r| Some(ReplySpan { t0: r.get("t0")?.as_f64()?, t1: r.get("t1")?.as_f64()?, channel: r.get("channel").and_then(Json::as_f64).unwrap_or(0.0) as usize, kind: r.get("kind")?.as_str()?.to_string() })).collect())
            .unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepgram_multichannel() {
        let j = Json::parse(
            r#"{"results":{"channels":[
              {"alternatives":[{"words":[{"word":"hello","start":0.5,"end":0.9,"confidence":0.98,"punctuated_word":"Hello."}]}]},
              {"alternatives":[{"words":[{"word":"haan","start":1.0,"end":1.25,"confidence":0.8}]}]}]}}"#,
        )
        .unwrap();
        let w = words_from_json(&j);
        assert_eq!(w.len(), 2);
        assert_eq!((w[0].text.as_str(), w[0].channel), ("Hello.", 0));
        assert_eq!((w[1].norm().as_str(), w[1].channel), ("haan", 1));
    }

    #[test]
    fn whisper_segments_and_generic() {
        let j = Json::parse(r#"{"segments":[{"words":[{"word":" ok","start":2,"end":2.2}]},{"words":[{"word":" right","start":1,"end":1.3}]}]}"#).unwrap();
        let w = words_from_json(&j);
        assert_eq!(w.iter().map(|w| w.norm()).collect::<Vec<_>>(), ["right", "ok"], "sorted by time");
        let g = from_json(
            &Json::parse(
                r#"{"words":[{"text":"ji","t0":3,"t1":3.2,"channel":1}],"interrupt_prob":[{"t":3.1,"p":0.9},{"t":1,"p":0.1}],
                    "trace":[{"stage":"LLM","t0":4.0,"t1":4.9,"turn":6}],"call_end":{"t":60,"by":"caller"},"transfer_at":50,
                    "language":[{"t0":0,"t1":5,"lang":"hi-en"}]}"#,
            )
            .unwrap(),
        );
        assert_eq!(g.words[0].channel, 1);
        assert_eq!(g.interrupt_prob[0].t, 1.0);
        assert_eq!(g.trace[0].stage, Stage::Llm);
        assert_eq!(g.call_end, Some(CallEnd { t: 60.0, by: EndedBy::Caller }));
        assert_eq!((g.transfer_at, g.lang_at(2.0)), (Some(50.0), Some("hi-en")));
    }

    #[test]
    fn unrecognised_is_empty_not_error() {
        assert!(words_from_json(&Json::parse(r#"{"hello":1}"#).unwrap()).is_empty());
        assert!(from_json(&Json::parse("[]").unwrap()).is_empty());
        assert!(words_from_json(&Json::parse(r#"{"words":[{"word":"x","start":2,"end":1}]}"#).unwrap()).is_empty());
    }
}
