
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Server(Child, String);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
    }
}

fn start() -> Server {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let addr = format!("127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_tonefold")).args(["http", &addr]).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let t = Instant::now();
    while TcpStream::connect(&addr).is_err() {
        assert!(t.elapsed() < Duration::from_secs(20), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    Server(child, addr)
}

fn wav(seed: f32) -> Vec<u8> {
    let (rate, secs) = (22050u32, 3usize);
    let mut pcm = Vec::new();
    for i in 0..rate as usize * secs {
        let t = i as f32 / rate as f32;
        let env = (-(t % 0.5) * 9.0).exp();
        let v = ((t * (110.0 + seed) * std::f32::consts::TAU).sin() * env * 0.6 * 32767.0) as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    let mut w = b"RIFF".to_vec();
    w.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    for x in [16u32, 0x0002_0001, rate, rate * 4, 0x0010_0004, 0] {
        w.extend_from_slice(&x.to_le_bytes());
    }
    w.truncate(36);
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(&pcm);
    w
}

fn post(s: &Server, path: &str, extra_headers: &str, body: &[u8]) -> (u16, String, String) {
    let mut c = TcpStream::connect(&s.1).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    write!(c, "POST {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {}\r\n{extra_headers}\r\n", body.len()).unwrap();
    c.write_all(body).unwrap();
    let mut raw = Vec::new();
    c.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let ct = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-type:").map(|v| v.trim().to_string())).unwrap_or_default();
    (status, ct, body.to_string())
}

fn multipart(parts: &[(&str, &str, Vec<u8>)]) -> (String, Vec<u8>) {
    let b = "----tonefoldtestboundary";
    let mut out = Vec::new();
    for (field, name, bytes) in parts {
        out.extend_from_slice(format!("--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{name}\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{b}--\r\n").as_bytes());
    (format!("Content-Type: multipart/form-data; boundary={b}\r\n"), out)
}

#[test]
fn rest_contract() {
    let s = start();
    let a = wav(0.0);

    let (st, ct, body) = post(&s, "/analyze?format=card&tier=brief", "x-filename: a.wav\r\n", &a);
    assert_eq!(st, 200, "{body}");
    assert!(ct.starts_with("text/plain"), "{ct}");
    assert!(body.starts_with("## "), "{body}");
    assert!(body.starts_with("## a |"), "header should carry the uploaded name: {}", body.lines().next().unwrap_or(""));
    assert!(!body.contains("tonefold-"), "stored name leaked: {}", body.lines().next().unwrap_or(""));

    let (st, ct, body) = post(&s, "/analyze?format=json", "x-filename: a.wav\r\n", &a);
    assert_eq!(st, 200, "{body}");
    assert_eq!(ct, "application/json");
    let v: serde_json::Value = serde_json::from_str(&body).expect("valid json");
    assert!(v["grid"]["beats_s"].is_array() && v["grid"]["downbeats_s"].is_array());
    assert!(v["loudness"]["lufs"].is_number());
    assert_eq!(v["name"], "a");

    for (path, body) in [("/analyze", Vec::new()), ("/analyze?format=json", vec![7u8; 4000])] {
        let (st, ct, text) = post(&s, path, "x-filename: j.mp3\r\n", &body);
        assert_eq!(st, 422);
        assert_eq!(ct, "application/json");
        assert!(serde_json::from_str::<serde_json::Value>(&text).unwrap()["detail"].is_string(), "{text}");
    }
}

#[test]
fn compare_and_rank() {
    let s = start();
    let (a, b, c) = (wav(0.0), wav(40.0), wav(90.0));

    let (h, body) = multipart(&[("file_a", "a.wav", a.clone()), ("file_b", "b.wav", b.clone())]);
    let (st, ct, text) = post(&s, "/compare", &h, &body);
    assert_eq!(st, 200, "{text}");
    assert!(ct.starts_with("text/plain") && text.contains("vs reference"), "{ct} {text}");

    let (h, body) = multipart(&[("file_a", "a.wav", a.clone())]);
    let (st, ct, text) = post(&s, "/compare", &h, &body);
    assert_eq!((st, ct.as_str()), (422, "application/json"));
    assert!(text.contains("file_b"), "{text}");

    let (h, body) = multipart(&[("reference", "r.wav", a.clone()), ("files", "near.wav", b), ("files", "far.wav", c)]);
    let (st, ct, text) = post(&s, "/rank", &h, &body);
    assert_eq!(st, 200, "{text}");
    assert_eq!(ct, "application/json");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let r = v["ranking"].as_array().unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(r[0]["rank"], 1);
    assert!(r[0]["distance"].as_f64().unwrap() <= r[1]["distance"].as_f64().unwrap(), "closest first: {text}");

    let (h, body) = multipart(&[("reference", "r.wav", a)]);
    let (st, _, text) = post(&s, "/rank", &h, &body);
    assert_eq!(st, 422, "{text}");
}
