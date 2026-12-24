use tonefold_pack::sign::{sign, verify, SignError};

fn test_keypair() -> ([u8; 32], [u8; 32]) {
    let seed = [7u8; 32];
    let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
    let verifying = signing.verifying_key();
    (signing.to_bytes(), verifying.to_bytes())
}

#[test]
fn verify_accepts_correctly_signed_bytes() {
    let (sk, pk) = test_keypair();
    let tarball = b"fake pack bytes";
    let sig = sign(tarball, &sk);
    assert!(verify(tarball, &sig, &pk).is_ok());
}

#[test]
fn verify_rejects_tampered_bytes() {
    let (sk, pk) = test_keypair();
    let sig = sign(b"original", &sk);
    assert!(matches!(verify(b"tampered", &sig, &pk), Err(SignError::BadSignature)));
}

#[test]
fn verify_rejects_a_malformed_signature() {
    let (_, pk) = test_keypair();
    assert!(matches!(verify(b"anything", &[0u8; 3], &pk), Err(SignError::MalformedSignature)));
}

#[test]
fn verify_rejects_the_wrong_key() {
    let (sk, _) = test_keypair();
    let (_, other_pk) = {
        let seed = [9u8; 32];
        let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
        (signing.to_bytes(), signing.verifying_key().to_bytes())
    };
    let sig = sign(b"pack bytes", &sk);
    assert!(matches!(verify(b"pack bytes", &sig, &other_pk), Err(SignError::BadSignature)));
}
