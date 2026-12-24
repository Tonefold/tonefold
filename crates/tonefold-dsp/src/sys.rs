
#[cfg(not(target_arch = "wasm32"))]
pub use std::{thread::scope, time::Instant};

#[cfg(target_arch = "wasm32")]
pub use wasm::{scope, Instant};

#[cfg(target_arch = "wasm32")]
mod wasm {
    use std::time::Duration;

    #[derive(Clone, Copy)]
    pub struct Instant;
    impl Instant {
        pub fn now() -> Self {
            Instant
        }
        pub fn elapsed(&self) -> Duration {
            Duration::ZERO
        }
    }

    pub struct Scope;
    pub struct Handle<T>(T);
    impl Scope {
        pub fn spawn<T>(&self, f: impl FnOnce() -> T) -> Handle<T> {
            Handle(f())
        }
    }
    impl<T> Handle<T> {
        pub fn join(self) -> Result<T, ()> {
            Ok(self.0)
        }
    }
    pub fn scope<R>(f: impl FnOnce(&Scope) -> R) -> R {
        f(&Scope)
    }
}
