
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn map_chunks<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let cap = std::env::var("TONEFOLD_THREADS").ok().and_then(|v| v.parse::<usize>().ok());
    let threads = cap.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |t| t.get())).min(n).max(1);
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, T)>> = crate::sys::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut all: Vec<(usize, T)> = parts.drain(..).flatten().collect();
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, v)| v).collect()
}
