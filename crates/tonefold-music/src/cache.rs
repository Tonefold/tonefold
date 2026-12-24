
use crate::{analysis::analyze_file, Analysis, Error};
use std::{path::Path, sync::Arc};
use tonefold_core::cache::Cache;

pub use tonefold_core::hash::hash_bytes;

pub struct Engine(Cache<Analysis>);

impl Engine {
    pub fn new(cap: usize) -> Self {
        Self(Cache::new(cap))
    }

    pub fn analyze(&self, path: &Path) -> Result<(Arc<Analysis>, bool), Error> {
        let bytes = std::fs::read(path).map_err(|e| Error::Decode(format!("{}: {e}", path.display())))?;
        let key = hash_bytes(&bytes);
        drop(bytes);
        self.0.get_or_try_insert(key, || analyze_file(path))
    }
}
