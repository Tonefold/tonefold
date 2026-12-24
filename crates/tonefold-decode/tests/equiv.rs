use std::path::Path;

#[test]
fn parallel_equals_serial() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
    let Ok(rd) = std::fs::read_dir(&dir) else { return eprintln!("samples missing, skipped") };
    for f in rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "mp3")) {
        let a = tonefold_decode::decode_file(&f).unwrap();
        let b = tonefold_decode::decode_file_parallel(&f).unwrap();
        assert_eq!((a.rate, a.planes.len()), (b.rate, b.planes.len()), "{f:?}");
        assert!(a.frames().abs_diff(b.frames()) <= 1152, "{f:?}: {} vs {}", a.frames(), b.frames());
        let n = a.frames().min(b.frames());
        for (x, y) in a.planes.iter().zip(&b.planes) {
            assert!(x[..n].iter().zip(&y[..n]).all(|(p, q)| p.to_bits() == q.to_bits()), "{f:?} differs");
        }
    }
}
