use tonefold_harmony::keynet::KeyNet;

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
}

fn load() -> Option<(KeyNet, Vec<([f32; 12], [f32; 12])>, Vec<f32>)> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let w = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/keynet.tfk"));
    if !w.exists() || !std::path::Path::new(&format!("{dir}chroma.f32")).exists() {
        return None;
    }
    let net = KeyNet::from_bytes(&std::fs::read(w).unwrap()).unwrap();
    let raw = std::fs::read(format!("{dir}chroma.f32")).unwrap();
    let n = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    let v = f32s(&raw[4..]);
    let chroma: Vec<([f32; 12], [f32; 12])> = (0..n)
        .map(|i| {
            let mut t = [0f32; 12];
            let mut b = [0f32; 12];
            t.copy_from_slice(&v[i * 12..(i + 1) * 12]);
            b.copy_from_slice(&v[(n + i) * 12..(n + i + 1) * 12]);
            (t, b)
        })
        .collect();
    let want = f32s(&std::fs::read(format!("{dir}ref_key.f32")).unwrap());
    Some((net, chroma, want))
}

#[test]
fn matches_pytorch() {
    let Some((net, chroma, want)) = load() else { return eprintln!("fixtures absent, skipped") };
    let got = net.forward(&chroma);
    let worst = (0..24).map(|i| (got[i] - want[i]).abs()).fold(0f32, f32::max);
    println!("keynet max |rust - pytorch| = {worst:.3e} over {} beats, {} params", chroma.len(), net.params());
    assert!(worst < 1e-3, "parity {worst}");
    let am = |v: &[f32]| (0..24).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    assert_eq!(am(&got), am(&want), "predicted key differs");
}

#[test]
fn transposition_equivariance_holds_in_rust() {
    let Some((net, chroma, _)) = load() else { return eprintln!("fixtures absent, skipped") };
    let base = net.forward(&chroma);
    for k in [1usize, 5, 7, 11] {
        let rot: Vec<([f32; 12], [f32; 12])> = chroma
            .iter()
            .map(|(t, b)| {
                let mut rt = [0f32; 12];
                let mut rb = [0f32; 12];
                for p in 0..12 {
                    rt[(p + k) % 12] = t[p];
                    rb[(p + k) % 12] = b[p];
                }
                (rt, rb)
            })
            .collect();
        let got = net.forward(&rot);
        let worst = (0..2)
            .flat_map(|m| (0..12).map(move |p| (m, p)))
            .map(|(m, p)| (got[m * 12 + (p + k) % 12] - base[m * 12 + p]).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-3, "rotation by {k} broke equivariance: {worst}");
    }
}
