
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hit_miss_and_eviction() {
        let c: Cache<u32> = Cache::new(2);
        assert!(!c.get_or_try_insert::<()>(1, || Ok(10)).unwrap().1);
        assert_eq!(c.get_or_try_insert::<()>(1, || Ok(99)).unwrap(), (Arc::new(10), true));
        c.get_or_try_insert::<()>(2, || Ok(20)).unwrap();
        c.get_or_try_insert::<()>(3, || Ok(30)).unwrap();
        assert!(c.get(1).is_none(), "oldest evicted");
        assert_eq!(c.len(), 2);
        assert!(c.get_or_try_insert(4, || Err("boom")).is_err());
        assert_eq!(c.len(), 2, "a failed make stores nothing");
    }
}
