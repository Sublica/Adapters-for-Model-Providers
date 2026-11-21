//! Possibly-blocking work moved off the caller's thread.
//!
//! Cleanup — a stream's `Drop`, a child's `wait` — can block on host
//! resources; running it inside `poll_next` or teardown would stall
//! the executor. [`run_detached`] hands such jobs to a worker thread
//! instead. When a worker cannot be spawned the job waits parked in
//! the backlog for the worker that can — and a detached retry keeps
//! re-arming the spawn, so a transient refusal (a momentary thread or
//! file-descriptor shortage) does not leave the backlog waiting for
//! the next caller. The fallback is never to run the job — or the
//! blocking destructor it captured — in place.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// How long the detached retry backs off between worker-spawn attempts
/// after a refusal. Thread creation fails transiently (EMFILE, EAGAIN,
/// memory pressure), so the retry paces itself instead of spinning.
const SPAWN_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(50);

/// A unit of cleanup work: run once, on a worker thread.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// One detached backlog and its worker bookkeeping. Tests can run an
/// isolated instance so a spawn-refusal seam never starves jobs from
/// tests running in parallel on the process-wide queue.
struct Detached {
    jobs: Mutex<VecDeque<Job>>,
    /// Whether a worker thread is believed to be draining `jobs` — a
    /// running drainer or a spawn attempt claimed but not yet resolved.
    worker: AtomicBool,
    /// Whether a detached retry is already pacing spawn attempts, so a
    /// run of refusals cannot stack up competing retry threads.
    retry_scheduled: AtomicBool,
    /// Test seam: refuse the next worker spawn for this backlog only.
    #[cfg(test)]
    refuse_spawn: AtomicBool,
}

impl Detached {
    const fn new() -> Self {
        Self {
            jobs: Mutex::new(VecDeque::new()),
            worker: AtomicBool::new(false),
            retry_scheduled: AtomicBool::new(false),
            #[cfg(test)]
            refuse_spawn: AtomicBool::new(false),
        }
    }
}

fn state() -> &'static Detached {
    static STATE: Detached = Detached::new();
    &STATE
}

/// Run `job` on a detached worker thread.
///
/// The job is parked in the backlog before a worker is requested, so
/// a thread-creation failure leaves it waiting for the retry rather
/// than dropping its captures in place — a blocking destructor must
/// never run inside `poll_next`.
pub(crate) fn run_detached(job: impl FnOnce() + Send + 'static) {
    run_detached_in(selected_state(), job);
}

fn run_detached_in(state: &'static Detached, job: impl FnOnce() + Send + 'static) {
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

/// The backlog this thread's jobs drain through: a test's isolated
/// queue while `tests::isolate` is held, the process-wide queue
/// otherwise.
#[cfg(test)]
fn selected_state() -> &'static Detached {
    tests::isolated_state().unwrap_or_else(state)
}

#[cfg(not(test))]
fn selected_state() -> &'static Detached {
    state()
}

/// Spawn the drainer; on failure mark it absent and schedule the
/// detached retry. Parked jobs are picked up by whichever worker
/// starts first.
fn spawn_worker(state: &'static Detached) {
    if !try_spawn_drainer(state) {
        state.worker.store(false, Ordering::SeqCst);
        schedule_retry(state);
    }
}

/// One drainer-spawn attempt; `false` leaves the caller to release
/// the worker claim.
fn try_spawn_drainer(state: &'static Detached) -> bool {
    #[cfg(test)]
    if state.refuse_spawn.swap(false, Ordering::SeqCst) {
        return false;
    }
    std::thread::Builder::new()
        .name("a4mp-detached".into())
        .spawn(move || drain(state))
        .is_ok()
}

/// Keep the spawn attempts coming on a detached retry so a parked
/// backlog does not stall behind the next cleanup request. At most
/// one retry paces itself at a time; if even it cannot start, the
/// backlog still waits for a later caller — nothing else in-process
/// can re-arm it.
fn schedule_retry(state: &'static Detached) {
    if state.retry_scheduled.swap(true, Ordering::SeqCst) {
        return;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached-retry".into())
        .spawn(move || retry_worker(state))
        .is_err()
    {
        state.retry_scheduled.store(false, Ordering::SeqCst);
    }
}

/// Back off, then claim the worker slot and try the spawn again —
/// while jobs remain parked and no drainer or competing claim owns
/// the slot. Exiting without a worker re-arms the retry so a refusal
/// that raced the exit check cannot strand the backlog.
fn retry_worker(state: &'static Detached) {
    loop {
        std::thread::sleep(SPAWN_RETRY_DELAY);
        if state
            .jobs
            .lock()
            .expect("detached queue poisoned")
            .is_empty()
        {
            break;
        }
        // A drainer already running — or a job's own spawn attempt in
        // flight — owns the slot; its failure schedules a fresh retry.
        if state.worker.swap(true, Ordering::SeqCst) {
            break;
        }
        if try_spawn_drainer(state) {
            // `worker` stays set: the drainer clears it on retirement.
            break;
        }
        state.worker.store(false, Ordering::SeqCst);
    }
    state.retry_scheduled.store(false, Ordering::SeqCst);
    // A spawn that failed while the flag was still set declined to
    // schedule; re-check so its parked jobs are not stranded.
    if !state.worker.load(Ordering::SeqCst)
        && !state
            .jobs
            .lock()
            .expect("detached queue poisoned")
            .is_empty()
    {
        schedule_retry(state);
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
    use std::cell::Cell;
    use std::sync::atomic::Ordering;

    use super::{Detached, run_detached};

    thread_local! {
        /// While set, this thread's `run_detached` jobs enqueue on an
        /// isolated backlog: a spawn refusal exercised by one test
        /// cannot park jobs from tests running in parallel on the
        /// process-wide queue, and foreign workers cannot drain this
        /// backlog's parked jobs early.
        static ISOLATED: Cell<Option<&'static Detached>> = const { Cell::new(None) };
    }

    /// Routes `run_detached` on the current thread to a fresh backlog
    /// until the guard is dropped.
    pub(crate) struct Isolated(&'static Detached);

    impl Isolated {
        /// Refuse the next worker spawn on this backlog only; the
        /// following spawn proceeds, so parked jobs drain once a
        /// worker is allowed again.
        pub(crate) fn refuse_next_spawn(&self) {
            self.0.refuse_spawn.store(true, Ordering::SeqCst);
        }
    }

    impl Drop for Isolated {
        fn drop(&mut self) {
            ISOLATED.with(|slot| slot.set(None));
        }
    }

    /// Install a fresh backlog for this thread's `run_detached` calls.
    pub(crate) fn isolate() -> Isolated {
        let state = Box::leak(Box::new(Detached::new()));
        ISOLATED.with(|slot| slot.set(Some(state)));
        Isolated(state)
    }

    /// The backlog `isolate` installed on this thread, if any.
    pub(super) fn isolated_state() -> Option<&'static Detached> {
        ISOLATED.with(|slot| slot.get())
    }

    #[test]
    fn a_refused_spawn_retries_until_the_backlog_drains() {
        // One queued job and a refused worker spawn: the parked job
        // must drain once the retry can start a worker — without a
        // second `run_detached` call arriving to re-arm it. An idle
        // service cannot strand a completed stream's cleanup behind
        // the next request.
        let isolated = isolate();
        isolated.refuse_next_spawn();
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ran.clone();
        run_detached(move || flag.store(true, Ordering::SeqCst));
        assert!(
            !ran.load(Ordering::SeqCst),
            "the job ran in place when no worker could start"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ran.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the parked job never ran once a worker could start"
            );
            std::thread::yield_now();
        }
    }
}
