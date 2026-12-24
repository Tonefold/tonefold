
use ed25519_dalek::{Signature, Signer, Verifier, VerifyingKey};

#[derive(Debug, PartialEq, Eq)]
pub enum SignError {
    MalformedSignature,
    MalformedKey,
    BadSignature,
}

pub fn verify(bytes: &[u8], signature: &[u8], public_key: &[u8; 32]) -> Result<(), SignError> {
    let sig_bytes: &[u8; 64] = signature.try_into().map_err(|_| SignError::MalformedSignature)?;
    let sig = Signature::from_bytes(sig_bytes);
    let key = VerifyingKey::from_bytes(public_key).map_err(|_| SignError::MalformedKey)?;
    key.verify(bytes, &sig).map_err(|_| SignError::BadSignature)
}

pub fn sign(bytes: &[u8], secret_key: &[u8; 32]) -> Vec<u8> {
    let signing = ed25519_dalek::SigningKey::from_bytes(secret_key);
    signing.sign(bytes).to_bytes().to_vec()
}
