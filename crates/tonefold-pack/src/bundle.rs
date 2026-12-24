
use crate::{Pack, PackError};
use serde::Deserialize;

#[derive(Debug)]
pub enum BundleError {
    Sign(crate::sign::SignError),
    NotJson(String),
    Pack(PackError),
}

#[derive(Deserialize)]
struct Bundle {
    name: String,
    norms: String,
    percentiles: String,
    situations: String,
    assertions: String,
    meta: String,
}

pub fn verify_and_parse_bundle(bundle_json: &[u8], signature: &[u8], public_key: &[u8; 32]) -> Result<Pack, BundleError> {
    crate::sign::verify(bundle_json, signature, public_key).map_err(BundleError::Sign)?;
    let b: Bundle = serde_json::from_slice(bundle_json).map_err(|e| BundleError::NotJson(e.to_string()))?;
    Pack::from_sources(&b.name, &b.norms, &b.percentiles, &b.situations, &b.assertions, &b.meta).map_err(BundleError::Pack)
}
