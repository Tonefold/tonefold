
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

type Slots<V> = (HashMap<u64, Arc<V>>, VecDeque<u64>);

pub struct Cache<V> {
    cap: usize,
    inner: Mutex<Slots<V>>,
}

impl<V> Cache<V> {
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), inner: Mutex::new((HashMap::new(), VecDeque::new())) }
    }

    pub fn get(&self, key: u64) -> Option<Arc<V>> {
        self.inner.lock().unwrap().0.get(&key).cloned()
    }

    pub fn get_or_try_insert<E>(&self, key: u64, make: impl FnOnce() -> Result<V, E>) -> Result<(Arc<V>, bool), E> {
        if let Some(v) = self.get(key) {
            return Ok((v, true));
        }
        let v = Arc::new(make()?);
        let mut g = self.inner.lock().unwrap();
        if g.0.insert(key, v.clone()).is_none() {
            g.1.push_back(key);
            while g.1.len() > self.cap {
                if let Some(old) = g.1.pop_front() {
                    g.0.remove(&old);
                }
            }
        }
        Ok((v, false))
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
