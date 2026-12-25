//! Deterministic, order-preserving parallel execution backend (Pillar #4).
//!
//! Zero external dependencies: uses `std::thread::scope` + an atomic work queue.
//! Single-core remains the default (`workers == 1`); `--workers N` (or `auto`)
//! fans independent benchmark tasks / world rollouts across OS threads while
//! preserving exact result order and bit-identical per-task output.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Logical CPU parallelism reported by the OS (always >= 1).
pub fn available_workers() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// Resolve a requested worker count: `0` means `auto` (all logical cores);
/// explicit requests are capped at 256 threads to bound resource use.
pub fn resolve_workers(requested: usize) -> usize {
    if requested == 0 {
        available_workers()
    } else {
        requested.min(256)
    }
}

/// Run `f(i)` for every `i in 0..n` using up to `workers` scoped threads
/// (`0` = auto) and return results in exact index order, identical to the
/// sequential `(0..n).map(f).collect()` for any pure `f`.
pub fn map_ordered<T, F>(n: usize, workers: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let w = resolve_workers(workers).min(n);
    if w <= 1 {
        return (0..n).map(f).collect();
    }

    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, T)>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..w)
            .map(|_| {
                scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= n {
                            break;
                        }
                        local.push((idx, f(idx)));
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(v) => v,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });

    let mut slots: Vec<Option<T>> = Vec::with_capacity(n);
    slots.resize_with(n, || None);
    for part in parts.drain(..) {
        for (idx, value) in part {
            slots[idx] = Some(value);
        }
    }
    slots
        .into_iter()
        .map(|v| v.expect("map_ordered: missing task result"))
        .collect()
}
