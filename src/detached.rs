//! Possibly-blocking work moved off the caller's thread.
//!
//! Cleanup — a stream's `Drop`, a child's `wait` — can block on host
//! resources; running it inside `poll_next` or teardown would stall
//! the executor. [`run_detached`] hands such jobs to a worker thread
//! instead. When a worker cannot be spawned the job waits parked in
//! the backlog for the worker that can: the fallback is never to run
//! the job — or the blocking destructor it captured — in place.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// A unit of cleanup work: run once, on a worker thread.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// The process-wide backlog and its worker bookkeeping.
struct Detached {
    jobs: Mutex<VecDeque<Job>>,
    /// Whether a worker thread is believed to be draining `jobs`.
    worker: AtomicBool,
}

fn state() -> &'static Detached {
    static STATE: OnceLock<Detached> = OnceLock::new();
    STATE.get_or_init(|| Detached {
        jobs: Mutex::new(VecDeque::new()),
        worker: AtomicBool::new(false),
    })
}

/// Run `job` on a detached worker thread.
///
/// The job is parked in the backlog before a worker is requested, so
/// a thread-creation failure leaves it waiting for the next worker
/// rather than dropping its captures in place — a blocking destructor
/// must never run inside `poll_next`.
pub(crate) fn run_detached(job: impl FnOnce() + Send + 'static) {
    let state = state();
    state
        .jobs
        .lock()
        .expect("detached queue poisoned")
        .push_back(Box::new(job));
    if state.worker.swap(true, Ordering::SeqCst) {
        return;
    }
    spawn_worker(state);
}

/// Spawn the drainer; on failure mark it absent so the next job
/// retries. Parked jobs are picked up by whichever worker starts
/// first.
fn spawn_worker(state: &'static Detached) {
    #[cfg(test)]
    if tests::WORKER_SPAWN_DISABLED.swap(false, Ordering::SeqCst) {
        state.worker.store(false, Ordering::SeqCst);
        return;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached".into())
        .spawn(move || drain(state))
        .is_err()
    {
        state.worker.store(false, Ordering::SeqCst);
    }
}

/// Pop jobs until the backlog is empty, then retire — closing the
/// race where a job arrives between the last pop and clearing the
/// flag by re-checking the queue before leaving.
fn drain(state: &'static Detached) {
    loop {
        let job = state
            .jobs
            .lock()
            .expect("detached queue poisoned")
            .pop_front();
        match job {
            Some(job) => {
                // A panicking job must not kill the worker and strand
                // the backlog behind a permanently-set flag.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            }
            None => {
                state.worker.store(false, Ordering::SeqCst);
                if state
                    .jobs
                    .lock()
                    .expect("detached queue poisoned")
                    .is_empty()
                {
                    return;
                }
                // A job arrived between the empty check and clearing
                // the flag: keep draining unless another worker
                // already claimed it.
                if state.worker.swap(true, Ordering::SeqCst) {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::AtomicBool;

    /// One-shot refusal of the next worker spawn: the first attempt
    /// reports failure, then the flag clears so the suite is
    /// undisturbed.
    pub(crate) static WORKER_SPAWN_DISABLED: AtomicBool = AtomicBool::new(false);
}
