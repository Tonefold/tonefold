use tonefold_pack::{bundle::verify_and_parse_bundle, sign::sign};

fn test_keypair() -> ([u8; 32], [u8; 32]) {
    let seed = [11u8; 32];
    let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
    (signing.to_bytes(), signing.verifying_key().to_bytes())
}

fn sample_bundle_json() -> Vec<u8> {
    serde_json::json!({
        "name": "collections",
        "norms": "reply_pause:\n  agreement: 0.3\n  commitment: 0.3\n  refusal: 0.45\n  other: 0.4\ntalk_share_range: [0.3, 0.7]\n",
        "percentiles": "{}",
        "situations": "weak_agreement:\n  when: \"pause_z >= 2.0\"\n  confidence_floor: 0.7\n",
        "assertions": "latency_p95_s:\n  max: 1.5\n",
        "meta": "corpus_hash: \"abc\"\ndate: \"2026-11-01\"\nlanguage_mix: [\"en\"]\nversion: \"2026-11\"\n",
    })
    .to_string()
    .into_bytes()
}

#[test]
fn verifies_and_parses_a_correctly_signed_bundle() {
    let (sk, pk) = test_keypair();
    let body = sample_bundle_json();
    let sig = sign(&body, &sk);
    let pack = verify_and_parse_bundle(&body, &sig, &pk).unwrap();
    assert_eq!(pack.name, "collections");
    assert_eq!(pack.meta.corpus_hash, "abc");
}

#[test]
fn refuses_an_unsigned_bundle() {
    let (_, pk) = test_keypair();
    let body = sample_bundle_json();
    let bad_sig = vec![0u8; 64];
    assert!(verify_and_parse_bundle(&body, &bad_sig, &pk).is_err());
}

#[test]
fn refuses_a_tampered_bundle_even_with_a_correct_signature_for_the_original() {
    let (sk, pk) = test_keypair();
    let body = sample_bundle_json();
    let sig = sign(&body, &sk);
    let mut tampered = body.clone();
    tampered[10] ^= 1;
    assert!(verify_and_parse_bundle(&tampered, &sig, &pk).is_err());
}
