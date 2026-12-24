use tonefold_beat::BeatNet;

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
}

#[test]
fn matches_pytorch() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let net = BeatNet::from_bytes(&std::fs::read(format!("{dir}random.tfw")).unwrap()).unwrap();
    assert_eq!(net.params(), 111_458);
    let raw = std::fs::read(format!("{dir}mel.f32")).unwrap();
    let t = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let mel = f32s(&raw[4..]);
    let want = f32s(&std::fs::read(format!("{dir}ref_logits.f32")).unwrap());
    let got = net.forward(&mel, t);
    let (mut worst, mut peak) = (0f32, 0f32);
    for i in 0..t {
        worst = worst.max((got.beat[i] - want[i * 2]).abs()).max((got.downbeat[i] - want[i * 2 + 1]).abs());
        peak = peak.max(want[i * 2].abs()).max(want[i * 2 + 1].abs());
    }
    println!("max |rust - pytorch| = {worst:.3e} (logit peak {peak:.2})");
    assert!(worst < 1e-4, "parity {worst}");
}

#[test]
fn same_bits_every_run() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let net = BeatNet::from_bytes(&std::fs::read(format!("{dir}random.tfw")).unwrap()).unwrap();
    let raw = std::fs::read(format!("{dir}mel.f32")).unwrap();
    let t = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let mel = f32s(&raw[4..]);
    let (a, b) = (net.forward(&mel, t), net.forward(&mel, t));
    assert!(a.beat.iter().zip(&b.beat).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn track_inference_is_chunked_and_position_stable() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let net = BeatNet::from_bytes(&std::fs::read(format!("{dir}random.tfw")).unwrap()).unwrap();
    let raw = std::fs::read(format!("{dir}mel.f32")).unwrap();
    let base = f32s(&raw[4..]);
    let tile = |t: usize| -> Vec<f32> { (0..t * 128).map(|i| base[i % base.len()]).collect() };
    let (short, long) = (tile(4000), tile(6000));
    let a = net.forward_track(&short, 4000);
    let b = net.forward_track(&long, 6000);
    assert!(a.beat.iter().all(|v| *v > f32::MIN), "some frames were never written");
    assert_eq!(a.beat.len(), 4000);
    assert_eq!(b.beat.len(), 6000);
    let n = tonefold_beat::TRACK_CHUNK - 2 * tonefold_beat::TRACK_BORDER;
    assert!(a.beat[..n].iter().zip(&b.beat[..n]).all(|(x, y)| x.to_bits() == y.to_bits()), "first chunk differs between track lengths");
    let one = net.forward(&short, 4000);
    let diff = one.beat.iter().zip(&a.beat).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(diff > 1e-6, "chunked and one-pass agree: chunking is not being applied");
}

#[test]
fn short_track_is_handled() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let net = BeatNet::from_bytes(&std::fs::read(format!("{dir}random.tfw")).unwrap()).unwrap();
    let raw = std::fs::read(format!("{dir}mel.f32")).unwrap();
    let t = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let l = net.forward_track(&f32s(&raw[4..]), t);
    assert_eq!(l.beat.len(), t);
    assert!(l.beat.iter().all(|v| *v > f32::MIN));
}

#[test]
fn convtcn_matches_pytorch() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures2/");
    let w = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/beatnet_conv.tfw2"));
    if !w.exists() {
        return eprintln!("trained weights absent, skipped");
    }
    let net = BeatNet::from_bytes(&std::fs::read(w).unwrap()).unwrap();
    let raw = std::fs::read(format!("{dir}mel.f32")).unwrap();
    let t = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let mel = f32s(&raw[4..]);
    let want = f32s(&std::fs::read(format!("{dir}ref_logits.f32")).unwrap());
    let got = net.forward(&mel, t);
    let worst = (0..t).map(|i| (got.beat[i] - want[2 * i]).abs().max((got.downbeat[i] - want[2 * i + 1]).abs())).fold(0f32, f32::max);
    println!("convtcn max |rust - pytorch| = {worst:.3e}");
    assert!(worst < 1e-4, "parity {worst}");
    assert!(net.params() > 400_000, "params {}", net.params());
}
