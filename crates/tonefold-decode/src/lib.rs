
use std::{fs::File, io::Cursor, path::Path, sync::atomic::{AtomicUsize, Ordering}};
use symphonia::core::{
    codecs::audio::{well_known::CODEC_ID_MP3, AudioDecoderOptions},
    errors::Error,
    formats::{probe::Hint, FormatOptions, TrackType},
    io::{MediaSource, MediaSourceStream},
    meta::MetadataOptions,
};

pub struct Decoded {
    pub rate: u32,
    pub planes: Vec<Vec<f32>>,
    pub skipped_packets: usize,
}

impl Decoded {
    pub fn frames(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }
    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / self.rate as f64
    }
}

struct Stream {
    rate: u32,
    channels: usize,
    delay: u32,
    padding: u32,
    is_mp3: bool,
    skipped: usize,
}

fn run(src: Box<dyn MediaSource>, ext: Option<&str>, decode: bool, silence_on_error: Option<usize>, sink: &mut dyn FnMut(&[Vec<f32>])) -> Result<Stream, Error> {
    let mut hint = Hint::new();
    if let Some(e) = ext {
        hint.with_extension(e);
    }
    let mss = MediaSourceStream::new(src, Default::default());
    let mut format = symphonia::default::get_probe().probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())?;
    let track = format.default_track(TrackType::Audio).ok_or(Error::Unsupported("no audio track"))?;
    let track_id = track.id;
    let (delay, padding) = (track.delay.unwrap_or(0), track.padding.unwrap_or(0));
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or(Error::Unsupported("no audio codec parameters"))?;
    let rate = params.sample_rate.ok_or(Error::Unsupported("unknown sample rate"))?;
    let channels = params.channels.as_ref().map_or(0, |c| c.count());
    let mut s = Stream { rate, channels, delay, padding, is_mp3: params.codec == CODEC_ID_MP3, skipped: 0 };
    if !decode {
        return Ok(s);
    }
    let mut decoder = symphonia::default::get_codecs().make_audio_decoder(params, &AudioDecoderOptions::default())?;
    let mut tmp: Vec<Vec<f32>> = Vec::new();
    while let Some(packet) = format.next_packet()? {
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                tmp.clear();
                buf.copy_to_vecs_planar::<f32>(&mut tmp);
                sink(&tmp);
            }
            Err(Error::DecodeError(_)) => {
                s.skipped += 1;
                if let (Some(n), true) = (silence_on_error, s.channels > 0) {
                    sink(&vec![vec![0.0; n]; s.channels]);
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(s)
}

fn ext_of(path: &Path) -> Option<&str> {
    path.extension().and_then(|e| e.to_str())
}

fn collect(planes: &mut Vec<Vec<f32>>, chunk: &[Vec<f32>]) {
    if planes.is_empty() {
        *planes = vec![Vec::new(); chunk.len()];
    }
    for (dst, src) in planes.iter_mut().zip(chunk) {
        dst.extend_from_slice(src);
    }
}

pub fn decode_file(path: &Path) -> Result<Decoded, Error> {
    let mut planes = Vec::new();
    let s = run(Box::new(File::open(path)?), ext_of(path), true, None, &mut |c| collect(&mut planes, c))?;
    Ok(Decoded { rate: s.rate, planes, skipped_packets: s.skipped })
}

struct Frame {
    off: usize,
    len: usize,
    samples: usize,
}

const BITRATES_V1_L3: [u32; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
const BITRATES_V2_L3: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
const RATES: [[u32; 3]; 3] = [[44100, 48000, 32000], [22050, 24000, 16000], [11025, 12000, 8000]];

fn header(b: &[u8]) -> Option<(usize, usize)> {
    if b.len() < 4 || b[0] != 0xFF || b[1] & 0xE0 != 0xE0 || (b[1] >> 1) & 3 != 1 {
        return None;
    }
    let ver = (b[1] >> 3) & 3;
    let (bi, si, pad) = ((b[2] >> 4) as usize, ((b[2] >> 2) & 3) as usize, ((b[2] >> 1) & 1) as u32);
    if ver == 1 || bi == 0 || bi == 15 || si == 3 {
        return None;
    }
    let v1 = ver == 3;
    let rate = RATES[if v1 { 0 } else if ver == 2 { 1 } else { 2 }][si];
    let kbps = if v1 { BITRATES_V1_L3[bi] } else { BITRATES_V2_L3[bi] };
    let len = if v1 { 144_000 * kbps / rate + pad } else { 72_000 * kbps / rate + pad } as usize;
    Some((len, if v1 { 1152 } else { 576 }))
}

fn id3_end(data: &[u8]) -> usize {
    if data.len() > 10 && &data[..3] == b"ID3" {
        10 + ((data[6] as usize & 0x7F) << 21 | (data[7] as usize & 0x7F) << 14 | (data[8] as usize & 0x7F) << 7 | (data[9] as usize & 0x7F))
    } else {
        0
    }
}

fn scan(data: &[u8]) -> Option<(Vec<Frame>, bool)> {
    let start = id3_end(data);
    let mut pos = start;
    let mut frames = Vec::new();
    while let Some((len, samples)) = data.get(pos..).and_then(header) {
        if pos + len > data.len() {
            break;
        }
        frames.push(Frame { off: pos, len, samples });
        pos += len;
    }
    if frames.is_empty() || (data.len() - pos) > 4096 || pos - start < 4 * 1152 / 8 {
        return None;
    }
    if frames.iter().any(|f| f.samples != 1152) {
        return None;
    }
    let f = &frames[0];
    let body = &data[f.off..f.off + f.len];
    let info = body.windows(4).take(48).any(|w| w == b"Xing" || w == b"Info" || w == b"VBRI");
    Some((frames, info))
}

const SEGMENT_FRAMES: usize = 256;
const PRIME_FRAMES: usize = 10;

pub fn decode_file_parallel(path: &Path) -> Result<Decoded, Error> {
    let data = std::fs::read(path)?;
    let head = run(Box::new(Cursor::new(data[..data.len().min(id3_end(&data) + (1 << 16))].to_vec())), ext_of(path), false, None, &mut |_| {})?;
    let Some((frames, info_first)) = head.is_mp3.then(|| scan(&data)).flatten().filter(|_| head.channels > 0) else {
        let mut planes = Vec::new();
        let s = run(Box::new(Cursor::new(data)), ext_of(path), true, None, &mut |c| collect(&mut planes, c))?;
        return Ok(Decoded { rate: s.rate, planes, skipped_packets: s.skipped });
    };
    let audio = &frames[info_first as usize..];
    let n_seg = audio.len().div_ceil(SEGMENT_FRAMES);
    let seg_range = |i: usize| (i * SEGMENT_FRAMES, ((i + 1) * SEGMENT_FRAMES).min(audio.len()));
    let keep_of = |i: usize| -> usize {
        let (a, b) = seg_range(i);
        audio[a..b].iter().map(|f| f.samples).sum()
    };
    let total: usize = (0..n_seg).map(keep_of).sum();

    let mut planes: Vec<Vec<f32>> = vec![vec![0.0; total]; head.channels];
    let mut jobs: Vec<Option<Vec<&mut [f32]>>> = (0..n_seg).map(|_| Some(Vec::new())).collect();
    for plane in &mut planes {
        let mut rest = plane.as_mut_slice();
        for (i, job) in jobs.iter_mut().enumerate() {
            let (mine, tail) = rest.split_at_mut(keep_of(i));
            job.as_mut().unwrap().push(mine);
            rest = tail;
        }
    }
    let jobs: Vec<std::sync::Mutex<Option<Vec<&mut [f32]>>>> = jobs.into_iter().map(std::sync::Mutex::new).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(n_seg).max(1);
    let data = &data;
    type Done = (usize, Result<(usize, usize), Error>);
    let done: Vec<Vec<Done>> = std::thread::scope(|sc| {
        let ws: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n_seg {
                            break mine;
                        }
                        let (a, b) = seg_range(i);
                        let from = a.saturating_sub(PRIME_FRAMES);
                        let end = if b < audio.len() { audio[b].off + audio[b].len } else { data.len() };
                        let bytes = data[audio[from].off..end].to_vec();
                        let mut skip: usize = audio[from..a].iter().map(|f| f.samples).sum();
                        let mut dst = jobs[i].lock().unwrap().take().unwrap();
                        let mut pos = 0usize;
                        let r = run(Box::new(Cursor::new(bytes)), Some("mp3"), true, Some(audio[a].samples), &mut |chunk| {
                            let n = chunk[0].len();
                            let drop = skip.min(n);
                            skip -= drop;
                            let take = (n - drop).min(dst[0].len() - pos);
                            for (d, c) in dst.iter_mut().zip(chunk) {
                                d[pos..pos + take].copy_from_slice(&c[drop..drop + take]);
                            }
                            pos += take;
                        })
                        .map(|s| (pos, s.skipped));
                        mine.push((i, r));
                    }
                })
            })
            .collect();
        ws.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut written = vec![0usize; n_seg];
    let mut skipped = 0;
    for (i, r) in done.into_iter().flatten() {
        let (w, sk) = r?;
        written[i] = w;
        skipped += sk;
    }
    if (0..n_seg - 1).any(|i| written[i] != keep_of(i)) {
        let mut planes = Vec::new();
        let s = run(Box::new(Cursor::new(std::fs::read(path)?)), ext_of(path), true, None, &mut |c| collect(&mut planes, c))?;
        return Ok(Decoded { rate: s.rate, planes, skipped_packets: s.skipped });
    }
    let len = total - (keep_of(n_seg - 1) - written[n_seg - 1]);
    for p in &mut planes {
        p.truncate(len);
        let end = p.len().saturating_sub(head.padding as usize);
        p.truncate(end);
        let d = (head.delay as usize).min(p.len());
        if d > 0 {
            p.drain(..d);
        }
    }
    Ok(Decoded { rate: head.rate, planes, skipped_packets: skipped })
}
