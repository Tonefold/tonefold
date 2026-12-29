
use std::{cell::RefCell, collections::HashMap};
use tonefold_core::{adapters, compliance::Role, json::Json};
use tonefold_speech::{
    export, moments,
    render::{self, Lines},
    ChannelSpec, Config, Event, Stream,
};

struct Handle {
    stream: Stream,
    out: Vec<u8>,
    /// The audio pushed so far: `moments::find` replays it.
    planes: Vec<Vec<f32>>,
}

thread_local! {
    static HANDLES: RefCell<HashMap<u32, Handle>> = RefCell::new(HashMap::new());
    static NEXT: RefCell<u32> = const { RefCell::new(1) };
}

fn with<R>(h: u32, f: impl FnOnce(&mut Handle) -> R) -> Option<R> {
    HANDLES.with(|m| m.borrow_mut().get_mut(&h).map(f))
}

fn lines(ev: &[Event]) -> String {
    let pack = tonefold_speech::default_pack::get();
    ev.iter().flat_map(|e| render::event_lines(e, pack)).collect::<Vec<_>>().join("\n")
}

fn put(h: &mut Handle, s: String) -> u32 {
    h.out = s.into_bytes();
    h.out.len() as u32
}

#[no_mangle]
pub extern "C" fn tf_alloc(n: u32) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n as usize);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[no_mangle]
pub unsafe extern "C" fn tf_free(p: *mut u8, n: u32) {
    drop(Vec::from_raw_parts(p, 0, n as usize));
}

#[no_mangle]
pub extern "C" fn tf_new(caller_rate: u32, agent_rate: u32, human_agent: u32) -> u32 {
    let mut cfg = Config::call(caller_rate);
    cfg.channels = vec![ChannelSpec { role: Role::Caller, rate: caller_rate }, ChannelSpec { role: if human_agent != 0 { Role::HumanAgent } else { Role::AiAgent }, rate: agent_rate }];
    let h = NEXT.with(|n| {
        let mut n = n.borrow_mut();
        *n += 1;
        *n - 1
    });
    HANDLES.with(|m| m.borrow_mut().insert(h, Handle { stream: Stream::new(cfg), out: Vec::new(), planes: vec![Vec::new(); 2] }));
    h
}

#[no_mangle]
pub extern "C" fn tf_free_call(h: u32) {
    HANDLES.with(|m| m.borrow_mut().remove(&h));
}

#[no_mangle]
pub unsafe extern "C" fn tf_push_f32(h: u32, channel: u32, ptr: *const f32, n: u32) -> u32 {
    let x = std::slice::from_raw_parts(ptr, n as usize);
    with(h, |hd| {
        if channel as usize >= hd.stream.config().channels.len() {
            return 0;
        }
        hd.planes[channel as usize].extend_from_slice(x);
        let ev = hd.stream.push(channel as usize, x);
        let s = lines(&ev);
        put(hd, s)
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tf_peek(h: u32, channel: u32) -> u32 {
    with(h, |hd| {
        let s = if (channel as usize) < hd.stream.config().channels.len() { hd.stream.peek_turn(channel as usize).map(|t| render::turn_line(&t)).unwrap_or_default() } else { String::new() };
        put(hd, s)
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tf_finish(h: u32) -> u32 {
    with(h, |hd| {
        let ev = hd.stream.finish();
        let s = lines(&ev);
        put(hd, s)
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tf_transcript(h: u32, all: u32) -> u32 {
    with(h, |hd| {
        let s = render::transcript(&hd.stream.analysis(), if all != 0 { Lines::All } else { Lines::CallerOnly }, tonefold_speech::default_pack::get());
        put(hd, s)
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tf_json(h: u32) -> u32 {
    with(h, |hd| {
        let s = export::to_json(&hd.stream.analysis()).to_string();
        put(hd, s)
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tf_summary(h: u32) -> u32 {
    with(h, |hd| {
        let s = export::summary_json(&tonefold_speech::summary::summarize(&hd.stream.analysis(), 0.0)).to_string();
        put(hd, s)
    })
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn tf_signals(h: u32, ptr: *const u8, n: u32) -> u32 {
    let text = String::from_utf8_lossy(std::slice::from_raw_parts(ptr, n as usize)).into_owned();
    let Ok(j) = Json::parse(&text) else { return 0 };
    with(h, |hd| {
        hd.stream.add_signals(adapters::from_json(&j));
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tf_out_ptr(h: u32) -> *const u8 {
    with(h, |hd| hd.out.as_ptr()).unwrap_or(std::ptr::null())
}

#[no_mangle]
pub extern "C" fn tf_guardrail(h: u32) -> u32 {
    with(h, |hd| put(hd, tonefold_core::guardrail::SYSTEM_PROMPT.to_string())).unwrap_or(0)
}

/// The moments of the call and the text `tonefold hear` prints for them, as `{"moments": [...], "text": "..."}`.
/// Call after `tf_finish`. Host signals given to `tf_signals` are not used here.
#[no_mangle]
pub extern "C" fn tf_moments(h: u32) -> u32 {
    with(h, |hd| {
        let exp = &tonefold_speech::default_pack::get().expectations;
        let a = hd.stream.analysis();
        let found = moments::find(&a, &hd.planes, hd.stream.config().clone(), exp);
        let text = moments::render(&a, &found, &tonefold_speech::summary::summarize(&a, 0.0));
        let j = Json::obj([("moments", Json::Arr(found.iter().map(moments::Moment::to_json).collect())), ("text", Json::str(text))]);
        put(hd, j.to_string())
    })
    .unwrap_or(0)
}

/// The engine version, written to the handle's output (use any live handle).
#[no_mangle]
pub extern "C" fn tf_version(h: u32) -> u32 {
    with(h, |hd| put(hd, env!("CARGO_PKG_VERSION").to_string())).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_c_abi_drives_a_call() {
        let h = tf_new(16000, 16000, 0);
        assert!(h != 0);
        let x = vec![0f32; 1600];
        let n = unsafe { tf_push_f32(h, 0, x.as_ptr(), x.len() as u32) };
        assert_eq!(n, 0, "silence produces no lines");
        assert_eq!(tf_peek(h, 0), 0);
        assert_eq!(unsafe { tf_push_f32(h, 9, x.as_ptr(), 10) }, 0, "a bad channel is ignored, not a crash");
        tf_finish(h);
        let t = tf_transcript(h, 0);
        assert!(t > 0 && unsafe { std::str::from_utf8(std::slice::from_raw_parts(tf_out_ptr(h), t as usize)).unwrap() }.starts_with("call 0:00"));
        tf_free_call(h);
        assert_eq!(tf_finish(h), 0, "a freed handle is inert");
    }
}

use tonefold_music::{
    analysis::analyze_planes,
    render::{self as mrender, For, KeyNotation, Options, Tier},
    summary::summary_json,
    Analysis,
};

thread_local! {
    static MUSIC: RefCell<Option<Analysis>> = const { RefCell::new(None) };
    static MUSIC_OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn music_put(s: String) -> u32 {
    MUSIC_OUT.with(|o| {
        *o.borrow_mut() = s.into_bytes();
        o.borrow().len() as u32
    })
}

#[no_mangle]
pub unsafe extern "C" fn tf_music_analyze(rate: u32, channels: u32, frames: u32, ptr: *const f32, name: *const u8, name_len: u32) -> u32 {
    let all = std::slice::from_raw_parts(ptr, (channels * frames) as usize);
    let planes: Vec<Vec<f32>> = all.chunks(frames as usize).map(<[f32]>::to_vec).collect();
    let name = String::from_utf8_lossy(std::slice::from_raw_parts(name, name_len as usize)).into_owned();
    match analyze_planes(name, &planes, rate) {
        Ok(a) => {
            MUSIC.with(|m| *m.borrow_mut() = Some(a));
            0
        }
        Err(e) => {
            music_put(format!("{e}"));
            1
        }
    }
}

#[no_mangle]
pub extern "C" fn tf_music_card(tier: u32, audience: u32) -> u32 {
    let s = MUSIC.with(|m| {
        m.borrow().as_ref().map(|a| {
            let o = Options {
                tier: match tier { 0 => Tier::Brief, 2 => Tier::Full, _ => Tier::Standard },
                audience: match audience { 1 => For::Audio, 2 => For::Small, _ => For::Text },
                key_notation: KeyNotation::OpenKey,
                max_events: 12,
            };
            mrender::render(a, &o)
        })
    });
    music_put(s.unwrap_or_default())
}

#[no_mangle]
pub extern "C" fn tf_music_json() -> u32 {
    let s = MUSIC.with(|m| m.borrow().as_ref().map(|a| summary_json(a).to_string()));
    music_put(s.unwrap_or_default())
}

#[no_mangle]
pub extern "C" fn tf_music_out_ptr() -> *const u8 {
    MUSIC_OUT.with(|o| o.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn tf_music_free() {
    MUSIC.with(|m| *m.borrow_mut() = None);
}
