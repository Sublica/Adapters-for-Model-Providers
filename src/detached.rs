//! Possibly-blocking work moved off the caller's thread.
//!
//! Cleanup — a stream's `Drop`, a child's `wait` — can block on host
//! resources; running it inside `poll_next` or teardown would stall
//! the executor. [`run_detached`] hands such jobs to a worker thread
//! instead. When a worker cannot be spawned the job waits parked in
//! the backlog for the worker that can — and a scheduler thread keeps
//! pacing spawn attempts, so a transient refusal (a momentary thread
//! or file-descriptor shortage) does not leave the backlog waiting for
//! the next caller. [`warm`] awaits that scheduler's live report
//! before a resource that will need cleanup is created — while thread
//! capacity is still healthy — so a shortage at cleanup time finds the
//! pacer already running. The fallback is never to run the job — or
//! the blocking destructor it captured — in place.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::task::Waker;

use tokio_util::sync::CancellationToken;

use crate::api::Error;

/// How long the scheduler backs off between worker-spawn attempts
/// after a refusal. Thread creation fails transiently (EMFILE, EAGAIN,
/// memory pressure), so the scheduler paces itself instead of
/// spinning.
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
    /// Retry request for the persistent scheduler: a refused drainer
    /// spawn sets it and signals `retry_wake`.
    retry: Mutex<bool>,
    retry_wake: Condvar,
    /// Whether the persistent scheduler thread is believed to be
    /// running — a live scheduler or a spawn attempt claimed but not
    /// yet resolved.
    scheduler: AtomicBool,
    /// Set by the scheduler thread itself once it is running. `warm`
    /// waits on this rather than `scheduler` alone: a claim still
    /// resolving — or about to fail and release — is not yet a retry
    /// owner. The store is published before `waiters` is drained, so a
    /// waker registered under that lock either sees `live` or is
    /// woken — never both missed.
    live: AtomicBool,
    /// Async `warm` waiters, drained by the scheduler thread once it
    /// reports `live`. Registration re-checks `live` under this lock,
    /// which is what closes the check-then-park wake loss.
    waiters: Mutex<Vec<Waker>>,
    /// Whether the scheduler-spawn pacer thread is believed to be
    /// running — a live pacer or a spawn attempt claimed but not yet
    /// resolving. The pacer owns the scheduler-spawn retry cadence
    /// that a blocking `warm` used to run on its caller's thread.
    pacer: AtomicBool,
    /// Test seam: refuse the next N drainer spawns on this backlog.
    #[cfg(test)]
    refuse_spawns: std::sync::atomic::AtomicU32,
    /// Test seam: refuse the next N scheduler spawns on this backlog.
    #[cfg(test)]
    refuse_scheduler_spawns: std::sync::atomic::AtomicU32,
}

impl Detached {
    const fn new() -> Self {
        Self {
            jobs: Mutex::new(VecDeque::new()),
            worker: AtomicBool::new(false),
            retry: Mutex::new(false),
            retry_wake: Condvar::new(),
            scheduler: AtomicBool::new(false),
            live: AtomicBool::new(false),
            waiters: Mutex::new(Vec::new()),
            pacer: AtomicBool::new(false),
            #[cfg(test)]
            refuse_spawns: std::sync::atomic::AtomicU32::new(0),
            #[cfg(test)]
            refuse_scheduler_spawns: std::sync::atomic::AtomicU32::new(0),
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
/// a thread-creation failure leaves it waiting for the scheduler's
/// next attempt rather than dropping its captures in place — a
/// blocking destructor must never run inside `poll_next`.
pub(crate) fn run_detached(job: impl FnOnce() + Send + 'static) {
    run_detached_in(selected_state(), job);
}

/// Start the backlog's scheduler *before* the resource it cleans up
/// exists — and do not accept the resource until the scheduler is
/// live. Called from an adapter entry point ahead of the resource
/// that will park a detached job later (a normalized stream's upstream
/// body, a client process): thread capacity is normally healthy at
/// that point, so by the time a shortage refuses the drainer spawn the
/// scheduler is already running and observing the recovery on its own.
///
/// While the scheduler spawn itself keeps refusing, a dedicated pacer
/// thread paces the attempts off the executor — the wait must not hold
/// the caller's thread, because the request would then hold its
/// already-open resources without observing cancellation, and a
/// single-threaded runtime would stall. The wait parks on a waker the
/// scheduler thread raises when it reports `live`; accepting the
/// resource earlier could park its later cleanup with nobody left to
/// observe recovered capacity, so only `live` — or cancellation —
/// ends it.
pub(crate) async fn warm(cancel: &CancellationToken) -> Result<(), Error> {
    let state = selected_state();
    while !state.live.load(Ordering::SeqCst) {
        ensure_scheduler(state);
        ensure_pacer(state);
        let mut cancelled = Box::pin(cancel.cancelled());
        let ready = std::future::poll_fn(|cx| {
            if cancelled.as_mut().poll(cx).is_ready() {
                return std::task::Poll::Ready(false);
            }
            let mut waiters = state.waiters.lock().expect("detached waiters poisoned");
            if state.live.load(Ordering::SeqCst) {
                return std::task::Poll::Ready(true);
            }
            waiters.push(cx.waker().clone());
            std::task::Poll::Pending
        })
        .await;
        if !ready {
            return Err(Error::Cancelled);
        }
    }
    Ok(())
}

/// One non-blocking scheduler start, for constructors that will park a
/// detached job later. Adapter entry points await [`warm`] before the
/// resource exists; this only gives direct users of a detached-backed
/// value the same head start — it never waits, so a refused spawn is
/// left to the enqueue path's pacer.
pub(crate) fn prewarm() {
    ensure_scheduler(selected_state());
}

fn run_detached_in(state: &'static Detached, job: impl FnOnce() + Send + 'static) {
    // The scheduler must exist before the first refusal: a recovery
    // mechanism that itself needs a fresh thread at refusal time
    // shares the shortage it is meant to outlast.
    ensure_scheduler(state);
    ensure_pacer(state);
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

/// Start the persistent scheduler thread if it is not running. Called
/// by [`warm`] at resource creation — while capacity is normally
/// plentiful — and re-attempted on every enqueue and every refusal
/// until one lands; only a process that can never make another thread
/// stays unscheduled. Returns whether the scheduler is running or a
/// spawn attempt is still resolving.
fn ensure_scheduler(state: &'static Detached) -> bool {
    if state.scheduler.swap(true, Ordering::SeqCst) {
        return true;
    }
    #[cfg(test)]
    if state
        .refuse_scheduler_spawns
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
    {
        state.scheduler.store(false, Ordering::SeqCst);
        return false;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached-scheduler".into())
        .spawn(move || scheduler(state))
        .is_err()
    {
        state.scheduler.store(false, Ordering::SeqCst);
        return false;
    }
    true
}

/// Start the scheduler-spawn pacer while the scheduler is not yet
/// `live`. `warm` must not pace that spawn on its caller's thread —
/// the request has to yield to the executor and stay cancellable — so
/// the cadence lives on a thread of its own. Once `live` lands the
/// scheduler never retires, so the pacer exits and is never needed
/// again.
fn ensure_pacer(state: &'static Detached) {
    if state.live.load(Ordering::SeqCst) || state.pacer.swap(true, Ordering::SeqCst) {
        return;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached-pacer".into())
        .spawn(move || pacer(state))
        .is_err()
    {
        state.pacer.store(false, Ordering::SeqCst);
    }
}

/// The cold-start pacer: retry the scheduler spawn on the usual
/// cadence until a scheduler thread reports `live`, then retire.
/// Parked `warm` waiters are woken by the scheduler itself; the pacer
/// only owes them the spawn attempts.
fn pacer(state: &'static Detached) {
    while !state.live.load(Ordering::SeqCst) {
        ensure_scheduler(state);
        std::thread::sleep(SPAWN_RETRY_DELAY);
    }
    state.pacer.store(false, Ordering::SeqCst);
}

/// Wake every parked `warm` waiter. Called by the scheduler thread
/// right after it stores `live` — the store precedes the drain under
/// the `waiters` lock, so a waker pushed after the store is either in
/// this drain or sees `live` when it registers.
fn wake_waiters(state: &Detached) {
    let waiters = std::mem::take(&mut *state.waiters.lock().expect("detached waiters poisoned"));
    for waker in waiters {
        waker.wake();
    }
}

/// Spawn the drainer; on failure mark it absent and signal the
/// scheduler. Parked jobs are picked up by whichever worker starts
/// first.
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
    if state
        .refuse_spawns
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
    {
        return false;
    }
    std::thread::Builder::new()
        .name("a4mp-detached".into())
        .spawn(move || drain(state))
        .is_ok()
}

/// Ask the persistent scheduler — already running before the refusal —
/// to pace drainer spawns until the backlog drains. A refusal that
/// rejected the drainer cannot take the scheduler down with it. If the
/// scheduler itself never started, this signal retries its spawn too.
fn schedule_retry(state: &'static Detached) {
    *state.retry.lock().expect("retry lock poisoned") = true;
    state.retry_wake.notify_one();
    ensure_scheduler(state);
    ensure_pacer(state);
}

/// The persistent retry scheduler. Signalled on each drainer refusal,
/// it paces spawn attempts until the backlog drains or a drainer owns
/// the slot — transient refusals reject each attempt, never the loop.
/// The thread parks on the condvar between requests and never retires,
/// so recovering thread capacity alone wakes it: no new spawn is
/// needed after the refusal that queued work.
fn scheduler(state: &'static Detached) {
    state.live.store(true, Ordering::SeqCst);
    wake_waiters(state);
    let mut requested = state.retry.lock().expect("retry lock poisoned");
    loop {
        while !*requested {
            requested = state
                .retry_wake
                .wait(requested)
                .expect("retry lock poisoned");
        }
        *requested = false;
        drop(requested);
        // Pace spawn attempts until the backlog drains or a drainer —
        // or a job's own in-flight spawn claim — owns the slot.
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
            if state.worker.swap(true, Ordering::SeqCst) {
                break;
            }
            if try_spawn_drainer(state) {
                // `worker` stays set: the drainer clears it on
                // retirement.
                break;
            }
            state.worker.store(false, Ordering::SeqCst);
        }
        requested = state.retry.lock().expect("retry lock poisoned");
        // A refusal or enqueue that raced the last pass leaves work
        // parked without an owner: take another pass instead of
        // waiting for a signal that may already have been consumed.
        if !state.worker.load(Ordering::SeqCst)
            && !state
                .jobs
                .lock()
                .expect("detached queue poisoned")
                .is_empty()
        {
            *requested = true;
        }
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

    use super::{Detached, run_detached, warm};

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
            self.refuse_next_spawns(1);
        }

        /// Refuse the next `count` worker spawns on this backlog only,
        /// so the scheduler's own recovery attempts are exercised too.
        pub(crate) fn refuse_next_spawns(&self, count: u32) {
            self.0.refuse_spawns.store(count, Ordering::SeqCst);
        }

        /// Refuse the next `count` scheduler spawns on this backlog
        /// only, so a refused cold start is exercised too.
        pub(crate) fn refuse_scheduler_spawns(&self, count: u32) {
            self.0
                .refuse_scheduler_spawns
                .store(count, Ordering::SeqCst);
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

    #[test]
    fn repeated_spawn_refusals_still_drain_through_the_scheduler() {
        // Transient thread exhaustion rejects the drainer spawn and the
        // scheduler's first retry alike. The scheduler was started with
        // the backlog — before any refusal — so its pacing loop is
        // already running when capacity returns: the parked job drains
        // without a later `run_detached` ever arriving.
        let isolated = isolate();
        isolated.refuse_next_spawns(2);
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
                "the parked job never ran after repeated refusals"
            );
            std::thread::yield_now();
        }
    }

    #[tokio::test]
    async fn cold_start_refusals_recover_through_the_warm_pace() {
        // Cold-start exhaustion refuses every early scheduler start —
        // `warm` must not accept the resource while the pacer owns no
        // live thread, so its wait stays parked while the pacer thread
        // retries the spawn until one lands. A drainer refusal
        // afterwards still drains on its own: the retry owner already
        // exists and no later enqueue is needed.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(3);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("the pacer retries the scheduler spawn until one lands");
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
                "the parked job never ran after cold-start refusals"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_refused_scheduler_start_recovers_via_the_enqueue_retry() {
        // Cold-start exhaustion can refuse the scheduler's own spawn
        // alongside the drainer's. The enqueue path re-attempts the
        // scheduler spawn on the refusal signal, so once transient
        // capacity returns the pacer exists and the parked job drains —
        // no unrelated later enqueue required.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(1);
        isolated.refuse_next_spawns(2);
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
                "the parked job never ran after a refused scheduler start"
            );
            std::thread::yield_now();
        }
    }
}
