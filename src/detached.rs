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
//! the blocking destructor it captured — on the caller's thread; when
//! no drainer thread can start at all, the scheduler drains the
//! backlog itself — a background thread is the requirement, not a
//! dedicated one.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::task::Waker;
use std::time::Instant;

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
    /// Async `warm` waiters keyed by wait id, drained by the scheduler
    /// thread once it reports `live`. Registration re-checks `live`
    /// under this lock, which is what closes the check-then-park wake
    /// loss. The key keeps one entry per parked wait: a re-poll
    /// replaces the waker in place and the wait's `Drop` withdraws the
    /// registration, so a cancelled wait never leaves a stale waker
    /// behind.
    waiters: Mutex<Vec<(u64, Waker)>>,
    /// Next `waiters` key.
    next_waiter: AtomicU64,
    /// Whether a pacer — or an in-flight pacer claim — owns the
    /// cold-start retry. The shared pacer owns it for callers that
    /// park no async wait; a parked `warm` wait claims the slot for
    /// its own pacer when it is free, and a claim that fails to start
    /// releases and wakes the parked waits so the next attempt — not
    /// a stall — follows. A pacer that started never retires before
    /// `live`: it is the only confirmed retry owner, so an enqueue
    /// racing its exit could strand cleanup with nobody to retry.
    pacer: AtomicBool,
    /// Deferred arm retries for parked `warm` waits: (deadline, wait
    /// id), at most one entry per wait. A wait whose pacer arm failed
    /// parks its next attempt here instead of waking straight into
    /// another refused spawn; the timer thread pops each deadline as
    /// it passes and wakes that wait, so the retry cadence costs no
    /// thread of its own. `Drop` withdraws the wait's entry, so a
    /// cancelled wait leaves no registration behind.
    timers: Mutex<BinaryHeap<Reverse<(Instant, u64)>>>,
    /// Signals `timers` changes to the timer thread.
    timer_wake: Condvar,
    /// Whether the arm-retry timer is believed running — a live timer
    /// or a spawn attempt claimed but not yet resolved. A wait only
    /// defers its next arm behind `timers` while this holds: with no
    /// timer there is no wake at the deadline, so the wait keeps its
    /// arm on the same deadline cadence in place and each poll
    /// re-attempts the timer claim — its refusal is what re-wakes the
    /// next poll, the only way a freed slot is ever observed while
    /// every retry thread is still refused.
    timer: AtomicBool,
    /// Test seam: refuse the next N drainer spawns on this backlog.
    #[cfg(test)]
    refuse_spawns: std::sync::atomic::AtomicU32,
    /// Test seam: refuse the next N scheduler spawns on this backlog.
    #[cfg(test)]
    refuse_scheduler_spawns: std::sync::atomic::AtomicU32,
    /// Test seam: refuse the next N pacer spawns on this backlog.
    #[cfg(test)]
    refuse_pacer_spawns: std::sync::atomic::AtomicU32,
    /// Test seam: refuse the next N timer spawns on this backlog.
    #[cfg(test)]
    refuse_timer_spawns: std::sync::atomic::AtomicU32,
    /// Test seam: count pacer spawn attempts — shared and wait-owned —
    /// so a paced retry cadence can be asserted under refusal.
    #[cfg(test)]
    pacer_attempts: std::sync::atomic::AtomicU32,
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
            next_waiter: AtomicU64::new(0),
            pacer: AtomicBool::new(false),
            timers: Mutex::new(BinaryHeap::new()),
            timer_wake: Condvar::new(),
            timer: AtomicBool::new(false),
            #[cfg(test)]
            refuse_spawns: std::sync::atomic::AtomicU32::new(0),
            #[cfg(test)]
            refuse_scheduler_spawns: std::sync::atomic::AtomicU32::new(0),
            #[cfg(test)]
            refuse_pacer_spawns: std::sync::atomic::AtomicU32::new(0),
            #[cfg(test)]
            refuse_timer_spawns: std::sync::atomic::AtomicU32::new(0),
            #[cfg(test)]
            pacer_attempts: std::sync::atomic::AtomicU32::new(0),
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
/// thread owns the cold-start retry off the executor — the wait must
/// not hold the caller's thread, because the request would then hold
/// its already-open resources without observing cancellation, and a
/// single-threaded runtime would stall. The wait parks on a waker the
/// scheduler thread raises when it reports `live`; accepting the
/// resource earlier could park its later cleanup with nobody left to
/// observe recovered capacity, so only `live` — or cancellation —
/// ends it.
pub(crate) async fn warm(cancel: &CancellationToken) -> Result<(), Error> {
    let state = selected_state();
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    while !state.live.load(Ordering::SeqCst) {
        ensure_scheduler(state);
        ensure_pacer(state);
        if !WarmWait::new(state, cancel).await {
            return Err(Error::Cancelled);
        }
    }
    // A scheduler already live skips the wait entirely, so the token
    // is re-checked here: a request cancelled before — or during —
    // the wait must never reach the resource that follows.
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// One parked `warm` wait: a keyed waker registration plus the wait's
/// own retry owner. The shared pacer owns cold-start retry whenever it
/// could start; when its spawn was refused alongside the scheduler's,
/// this wait claims the `pacer` slot for a pacer of its own so the
/// retry still has a live owner — one that never retires before
/// `live`, and never competes for the scheduler's thread slot (it
/// claims the slot in place instead of spending it on retries).
/// `Drop` withdraws the waker and the deferred retry, so a cancelled
/// or abandoned wait leaves neither a stale waker nor a parked
/// deadline behind.
struct WarmWait {
    state: &'static Detached,
    /// `waiters` key: a re-poll replaces the waker under this id
    /// instead of appending one entry per poll.
    id: u64,
    /// This wait's cancellation, polled for `Error::Cancelled`.
    cancelled: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>,
    /// Set once this wait's pacer claim holds a spawned thread; until
    /// then every due poll retries the arm — a claim that failed to
    /// start owns nobody's retry.
    armed: bool,
    /// Deadline of this wait's deferred arm retry, parked in `timers`
    /// alongside its wait id — at most one entry per wait, replaced
    /// each time the retry is re-scheduled. While the deadline has not
    /// passed — and a timer exists to wake it — the poll skips the
    /// spawn attempt, so a sustained refusal costs one attempt per
    /// interval instead of one per wake.
    retry_at: Option<Instant>,
}

impl WarmWait {
    fn new(state: &'static Detached, cancel: &CancellationToken) -> Self {
        Self {
            state,
            id: state.next_waiter.fetch_add(1, Ordering::SeqCst),
            cancelled: Box::pin(cancel.clone().cancelled_owned()),
            armed: false,
            retry_at: None,
        }
    }
}

impl std::future::Future for WarmWait {
    /// `true` once the scheduler reports `live`, `false` on cancel.
    type Output = bool;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        if self.cancelled.as_mut().poll(cx).is_ready() {
            return std::task::Poll::Ready(false);
        }
        // Register before the arm attempt: a claim that fails to start
        // wakes the parked waits, and this wait's own retry is driven
        // by those wakes — the registration must be visible first.
        {
            let mut waiters = self
                .state
                .waiters
                .lock()
                .expect("detached waiters poisoned");
            if self.state.live.load(Ordering::SeqCst) {
                waiters.retain(|entry| entry.0 != self.id);
                return std::task::Poll::Ready(true);
            }
            match waiters.iter_mut().find(|entry| entry.0 == self.id) {
                Some((_, waker)) if waker.will_wake(cx.waker()) => {}
                Some((_, waker)) => *waker = cx.waker().clone(),
                None => waiters.push((self.id, cx.waker().clone())),
            }
        }
        // Until a retry owner is confirmed, keep a paced, cancellable
        // retry scheduled: claim the `pacer` slot for this wait's own
        // pacer — `pace_until_live` paces itself and takes the
        // scheduler claim in place — and fall back to the shared pacer
        // when the wait-owned spawn cannot start. A failed arm defers
        // the next attempt behind a `timers` deadline — at most one
        // registration per wait — that the timer thread turns back
        // into a wake, so a sustained refusal costs one attempt per
        // interval rather than spinning the executor. While no timer
        // can run there is nobody to deliver that wake: the arm stays
        // gated on the same deadline, and each not-due poll re-attacks
        // the timer claim instead — its refusal releases and re-wakes
        // this registration, the only way a freed slot is ever
        // observed while every retry thread is still refused.
        if !self.armed && !self.state.live.load(Ordering::SeqCst) {
            if self.retry_at.is_none_or(|at| Instant::now() >= at) {
                if !self.state.pacer.swap(true, Ordering::SeqCst) {
                    let state = self.state;
                    if !refuse_pacer_spawn(state)
                        && std::thread::Builder::new()
                            .name("a4mp-detached-warm-pacer".into())
                            .spawn(move || {
                                // A panicking pacer must not wedge the
                                // claim: parked waits re-arm once it is
                                // released.
                                let held =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        pace_until_live(state)
                                    }))
                                    .unwrap_or(true);
                                // The claim is released exactly once:
                                // the takeover path already released
                                // it inside `pace_until_live`.
                                if held {
                                    release_pacer_claim(state);
                                }
                            })
                            .is_ok()
                    {
                        self.armed = true;
                    }
                    if !self.armed {
                        release_pacer_claim(state);
                        ensure_pacer(state);
                    }
                }
                if !self.armed && !self.state.live.load(Ordering::SeqCst) {
                    // The arm left this wait without a confirmed owner:
                    // schedule the delayed retry — replacing this
                    // wait's one `timers` entry rather than stacking
                    // another — and start the timer that will wake it.
                    let retry_at = Instant::now() + SPAWN_RETRY_DELAY;
                    self.retry_at = Some(retry_at);
                    {
                        let mut timers =
                            self.state.timers.lock().expect("detached timers poisoned");
                        timers.retain(|entry| entry.0.1 != self.id);
                        timers.push(Reverse((retry_at, self.id)));
                    }
                    self.state.timer_wake.notify_one();
                    ensure_timer(self.state);
                }
            } else if !self.state.timer.load(Ordering::SeqCst) {
                // The deadline is still ahead but no timer can deliver
                // its wake: keep the cadence by re-attempting the
                // timer claim. Its refusal releases and re-wakes this
                // registration — the wake that drives the next poll —
                // so the wait keeps observing freed slots without
                // stacking retries or spinning a fresh arm per wake.
                ensure_timer(self.state);
            }
        }
        // A failed arm may have drained this registration through the
        // failure wake — keep exactly one entry parked, and re-check
        // `live` under the lock so a landing scheduler cannot pass.
        let mut waiters = self
            .state
            .waiters
            .lock()
            .expect("detached waiters poisoned");
        if self.state.live.load(Ordering::SeqCst) {
            waiters.retain(|entry| entry.0 != self.id);
            return std::task::Poll::Ready(true);
        }
        match waiters.iter_mut().find(|entry| entry.0 == self.id) {
            Some((_, waker)) if waker.will_wake(cx.waker()) => {}
            Some((_, waker)) => *waker = cx.waker().clone(),
            None => waiters.push((self.id, cx.waker().clone())),
        }
        std::task::Poll::Pending
    }
}

impl Drop for WarmWait {
    fn drop(&mut self) {
        self.state
            .waiters
            .lock()
            .expect("detached waiters poisoned")
            .retain(|entry| entry.0 != self.id);
        // Withdraw the deferred retry too: a dropped wait leaves no
        // `timers` registration behind for the timer to service.
        self.state
            .timers
            .lock()
            .expect("detached timers poisoned")
            .retain(|entry| entry.0.1 != self.id);
        self.state.timer_wake.notify_one();
    }
}

/// Test seam: count one pacer spawn attempt — shared or wait-owned —
/// and refuse it while refusals remain on this backlog.
#[cfg(test)]
fn refuse_pacer_spawn(state: &Detached) -> bool {
    state.pacer_attempts.fetch_add(1, Ordering::SeqCst);
    state
        .refuse_pacer_spawns
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
}

#[cfg(not(test))]
fn refuse_pacer_spawn(_state: &Detached) -> bool {
    false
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
        release_scheduler_claim(state);
        return false;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached-scheduler".into())
        .spawn(move || scheduler(state))
        .is_err()
    {
        release_scheduler_claim(state);
        return false;
    }
    true
}

/// Start the shared scheduler pacer while the scheduler is not yet
/// `live`. `warm` must not own cold-start retry on its caller's thread
/// — the request has to yield to the executor and stay cancellable —
/// so the cadence lives on a thread of its own. Once `live` lands the
/// scheduler never retires, so the pacer exits and is never needed
/// again. A claim whose spawn fails releases the slot and wakes the
/// parked waits, so another attempt — a wait's own arm or the next
/// caller — follows instead of a stall.
fn ensure_pacer(state: &'static Detached) {
    if state.live.load(Ordering::SeqCst) || state.pacer.swap(true, Ordering::SeqCst) {
        return;
    }
    #[cfg(test)]
    if refuse_pacer_spawn(state) {
        release_pacer_claim(state);
        return;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached-pacer".into())
        .spawn(move || {
            // A panicking pacer must not wedge the claim: parked
            // waits re-arm once it is released.
            let held =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pace_until_live(state)))
                    .unwrap_or(true);
            // The claim is released exactly once: the takeover path
            // already released it inside `pace_until_live`.
            if held {
                release_pacer_claim(state);
            }
        })
        .is_err()
    {
        release_pacer_claim(state);
    }
}

/// Release a pacer claim whose thread never started — or that just
/// retired — and wake the parked `warm` waits: the claim's failure is
/// the only event that can re-arm their retry while no owner lives.
fn release_pacer_claim(state: &Detached) {
    state.pacer.store(false, Ordering::SeqCst);
    wake_waiters(state);
}

/// Release a scheduler claim whose thread never started and wake the
/// parked `warm` waits — a freed claim lets a wait's own pacer take
/// the slot in place.
fn release_scheduler_claim(state: &Detached) {
    state.scheduler.store(false, Ordering::SeqCst);
    wake_waiters(state);
}

/// Start the arm-retry timer if it is not running. A parked `warm`
/// wait whose arm failed defers the next attempt behind a `timers`
/// deadline; the timer turns that deadline back into a wake without
/// spending a thread per retry. A claim whose spawn fails releases
/// the slot and wakes the parked waits — until a timer exists their
/// deferred deadlines cannot fire, so they keep retrying in place.
fn ensure_timer(state: &'static Detached) {
    if state.timer.swap(true, Ordering::SeqCst) {
        return;
    }
    #[cfg(test)]
    if refuse_timer_spawn(state) {
        release_timer_claim(state);
        return;
    }
    if std::thread::Builder::new()
        .name("a4mp-detached-timer".into())
        .spawn(move || {
            // A panicking timer must not wedge the claim: parked
            // waits retry in place once it is released.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                timer(state);
            }));
            release_timer_claim(state);
        })
        .is_err()
    {
        release_timer_claim(state);
    }
}

/// Release a timer claim whose thread never started — or that just
/// died — and wake the parked `warm` waits: their deferred deadlines
/// cannot fire without a timer, so the next poll retries the arm in
/// place and re-attempts the timer.
fn release_timer_claim(state: &Detached) {
    state.timer.store(false, Ordering::SeqCst);
    wake_waiters(state);
}

/// Test seam: refuse one timer spawn on this backlog.
#[cfg(test)]
fn refuse_timer_spawn(state: &Detached) -> bool {
    state
        .refuse_timer_spawns
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
}

/// The arm-retry timer. Started the first time a parked `warm` wait
/// defers a failed arm, then never retires: it parks on `timer_wake`
/// until the earliest deadline in `timers`, wakes that wait — the
/// delayed, cancellable retry — and waits for the next one. One
/// thread services every deferred arm on the backlog, so the paced
/// retry itself spawns nothing.
fn timer(state: &'static Detached) {
    let mut timers = state.timers.lock().expect("detached timers poisoned");
    loop {
        // A running timer may be holding the last thread slot while
        // the scheduler still has no owner — then every deadline it
        // services wakes a wait toward a pacer spawn that can never
        // land. It is already a background thread: claim the
        // scheduler slot in place and become the retry owner instead
        // of pacing wakes the capacity it occupies makes impossible.
        if !state.scheduler.swap(true, Ordering::SeqCst) {
            drop(timers);
            release_timer_claim(state);
            scheduler(state);
            return;
        }
        let now = Instant::now();
        let mut due = Vec::new();
        while let Some(&Reverse((at, id))) = timers.peek() {
            if at > now {
                break;
            }
            due.push(id);
            timers.pop();
        }
        // A popped deadline whose wait already left — cancelled,
        // resolved, or superseded by a newer arm — finds no waker
        // registered and is skipped.
        if !due.is_empty() {
            let wakers: Vec<Waker> = {
                let waiters = state.waiters.lock().expect("detached waiters poisoned");
                due.iter()
                    .filter_map(|id| {
                        waiters
                            .iter()
                            .find(|entry| entry.0 == *id)
                            .map(|entry| entry.1.clone())
                    })
                    .collect()
            };
            // Wake without the `timers` lock held: an executor that
            // polls a due wait inline reenters this mutex to register
            // the next deadline — waking under the lock would
            // deadlock the timer thread.
            drop(timers);
            for waker in wakers {
                waker.wake();
            }
            timers = state.timers.lock().expect("detached timers poisoned");
        }
        timers = match timers.peek() {
            Some(&Reverse((at, _))) => {
                let (guard, _) = state
                    .timer_wake
                    .wait_timeout(timers, at.saturating_duration_since(Instant::now()))
                    .expect("detached timers poisoned");
                guard
            }
            None => state
                .timer_wake
                .wait(timers)
                .expect("detached timers poisoned"),
        };
    }
}

/// The cold-start retry driver: claim the scheduler claim itself
/// instead of retrying the spawn — a pacer that kept a thread slot
/// while retrying would starve the scheduler it exists to start when
/// only one slot is free, so this thread runs the scheduler in place
/// the moment the claim is open. The pacer never retires while the
/// scheduler is not yet `live`: it is the only confirmed retry owner
/// alive, so a cleanup enqueue racing an early exit could strand the
/// backlog with nobody to retry — retirement is `live` itself, or the
/// in-place takeover that hands this thread to the scheduler role.
/// Returns whether the caller still holds the `pacer` claim: the
/// takeover path releases it inside, so the claim is released exactly
/// once either way — and a successor that claimed it in between is
/// never cleared by a retiring thread's second store.
fn pace_until_live(state: &'static Detached) -> bool {
    while !state.live.load(Ordering::SeqCst) {
        if !state.scheduler.swap(true, Ordering::SeqCst) {
            // The claim is open: release the pacer claim — this
            // thread owns the scheduler now — and run the scheduler
            // in place.
            state.pacer.store(false, Ordering::SeqCst);
            scheduler(state);
            return false;
        }
        std::thread::sleep(SPAWN_RETRY_DELAY);
    }
    true
}

/// Wake every parked `warm` waiter. Called by the scheduler thread
/// right after it stores `live` — the store precedes the drain under
/// the `waiters` lock, so a waker pushed after the store is either in
/// this drain or sees `live` when it registers.
fn wake_waiters(state: &Detached) {
    let waiters = std::mem::take(&mut *state.waiters.lock().expect("detached waiters poisoned"));
    for (_, waker) in waiters {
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
/// When the drainer spawn itself cannot land, this thread drains the
/// backlog in place: it is already a background thread, and may be the
/// only one the process can afford. The thread parks on the condvar
/// between requests and never retires, so recovering thread capacity
/// alone wakes it: no new spawn is needed after the refusal that
/// queued work.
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
        // Pace one more spawn attempt — a refusal rejects the attempt,
        // never the loop — then let the outcome pick the drainer: a
        // spawned worker, a job's own in-flight spawn claim, or this
        // thread in place.
        std::thread::sleep(SPAWN_RETRY_DELAY);
        if !state
            .jobs
            .lock()
            .expect("detached queue poisoned")
            .is_empty()
            && !state.worker.swap(true, Ordering::SeqCst)
            && !try_spawn_drainer(state)
        {
            // No separate drainer could start — and none may ever be
            // able to while this thread holds the last slot. The
            // scheduler is already a background thread: it drains the
            // queued work in place rather than pacing a spawn that can
            // only keep failing, so an upstream parked behind the
            // one-slot constraint is still released.
            drain(state);
        }
        // `worker` stays claimed whichever way the attempt went: a
        // spawned drainer clears it on retirement, `drain` cleared it
        // once the backlog ran empty.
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

    use super::{Detached, release_scheduler_claim, run_detached, warm};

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

        /// Refuse the next `count` pacer spawns on this backlog only —
        /// shared or wait-owned — so a cold start with no retry thread
        /// available is exercised too.
        pub(crate) fn refuse_pacer_spawns(&self, count: u32) {
            self.0.refuse_pacer_spawns.store(count, Ordering::SeqCst);
        }

        /// Refuse the next `count` timer spawns on this backlog only,
        /// so an arm retry with no wake source is exercised too.
        pub(crate) fn refuse_timer_spawns(&self, count: u32) {
            self.0.refuse_timer_spawns.store(count, Ordering::SeqCst);
        }

        /// How many pacer spawn attempts — shared and wait-owned —
        /// this backlog has made, so a paced retry cadence can be
        /// asserted under sustained refusal.
        pub(crate) fn pacer_attempts(&self) -> u32 {
            self.0.pacer_attempts.load(Ordering::SeqCst)
        }

        /// How many deferred arm retries are parked on this backlog.
        pub(crate) fn parked_timers(&self) -> usize {
            self.0
                .timers
                .lock()
                .expect("detached timers poisoned")
                .len()
        }

        /// How many `warm` waiters are parked on this backlog.
        pub(crate) fn parked_waiters(&self) -> usize {
            self.0
                .waiters
                .lock()
                .expect("detached waiters poisoned")
                .len()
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
        // `warm` must not accept the resource while no retry owner is
        // live, so its wait stays parked while the shared pacer thread
        // claims the scheduler slot in place. A drainer refusal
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

    #[tokio::test]
    async fn cold_start_recovers_through_the_waits_own_pacer() {
        // Both the scheduler start and the shared pacer start are
        // refused: the parked wait arms its own pacer, which claims
        // the scheduler slot in place — one available thread is
        // enough, and no second request has to arrive.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(1);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("the wait's own pacer claims the scheduler slot in place");
    }

    #[tokio::test]
    async fn warm_keeps_a_retry_scheduled_until_an_owner_is_confirmed() {
        // One scheduler refusal and two pacer refusals exhaust the
        // cold start's first round of attempts: the shared pacer
        // claim fails, then the wait's own arm fails too. The wait
        // still keeps a paced, cancellable retry scheduled — each
        // failed claim wakes the parked wait so the next poll tries
        // the spawn again — and recovery needs no second request.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(1);
        isolated.refuse_pacer_spawns(2);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("the wait re-arms the pacer until a retry owner lands");

        // Every poll re-attempts the arm until a claim holds a spawned
        // thread: a third pacer refusal only costs another wake cycle.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(1);
        isolated.refuse_pacer_spawns(3);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("later polls retry the spawn instead of skipping it");
    }

    #[tokio::test]
    async fn the_scheduler_drains_the_backlog_when_no_drainer_can_start() {
        // Only one thread slot exists: the cold start promotes a
        // pacer into the scheduler in place and it occupies that slot
        // while reporting live. A stream can then open — but its
        // parked release job can never spawn a separate drainer. The
        // scheduler drains the queued work itself, so the upstream is
        // still released under the one-slot constraint.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(1);
        isolated.refuse_pacer_spawns(2);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("a pacer claims the scheduler slot in place");
        isolated.refuse_next_spawns(u32::MAX);
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ran.clone();
        run_detached(move || flag.store(true, Ordering::SeqCst));
        assert!(
            !ran.load(Ordering::SeqCst),
            "the job ran in place on the enqueueing thread"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ran.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the scheduler never drained the backlog it could not spawn a drainer for"
            );
            std::thread::yield_now();
        }
    }

    #[tokio::test]
    async fn sustained_pacer_refusals_retry_on_a_paced_cadence() {
        // Every scheduler, pacer, and timer spawn is refused for as
        // long as the outage lasts. The parked wait must not spin the
        // executor with immediate retries: each failed arm defers the
        // next attempt behind a deadline, so spawn attempts stay
        // bounded while the refusal persists — and once spawns are
        // allowed again the wait recovers with no second request.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let warmed = warm(&cancel);
        tokio::pin!(warmed);
        let driver = async {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            let before = isolated.pacer_attempts();
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            let attempts = isolated.pacer_attempts() - before;
            assert!(
                attempts <= 25,
                "ungated pacer retries: {attempts} attempts in 300ms"
            );
            assert_eq!(
                isolated.parked_timers(),
                1,
                "a refused timer stacked retry registrations"
            );
            isolated.refuse_scheduler_spawns(0);
            isolated.refuse_pacer_spawns(0);
            isolated.refuse_timer_spawns(0);
        };
        let (warmed, _) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(warmed, driver)
        })
        .await
        .expect("warm-up never recovered once spawns were allowed");
        warmed.expect("warm-up failed once spawns were allowed");
    }

    #[tokio::test]
    async fn a_refused_timer_keeps_the_wait_retrying_in_place() {
        // With no timer running a deferred deadline cannot fire, so
        // the wait keeps retrying its arm in place: recovery still
        // only needs thread capacity, not another request.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(2);
        isolated.refuse_timer_spawns(u32::MAX);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("the wait retries its arm in place until a pacer lands");
    }

    #[tokio::test]
    async fn a_cancelled_warmup_keeps_an_owner_for_queued_cleanup() {
        // The wait-owned pacer holds the shared retry slot while a
        // scheduler spawn is still resolving. A cleanup enqueue that
        // finds every spawn refused is queued behind that slot —
        // cancelling the owning warm-up must not strand it: the pacer
        // keeps its claim while work is pending and drains the backlog
        // once the scheduler slot frees, with no second request.
        let isolated = isolate();
        let state = isolated.0;
        // A scheduler spawn claimed but not yet resolved keeps the
        // wait's pacer pacing the claim instead of resolving.
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_pacer_spawns(1);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // Cleanup enqueue: every spawn refused while the wait-owned
        // pacer holds the retry slot.
        isolated.refuse_next_spawns(u32::MAX);
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ran.clone();
        run_detached(move || flag.store(true, Ordering::SeqCst));
        assert!(
            !ran.load(Ordering::SeqCst),
            "the job ran in place when no worker could start"
        );
        // Cancel the owning warm-up: the wait resolves and drops — and
        // no waiters remain — but its pacer never retires before
        // `live`, so the queued cleanup keeps a runnable owner.
        cancel.cancel();
        match wait.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(Err(crate::api::Error::Cancelled)) => {}
            other => panic!("expected cancellation, got {other:?}"),
        }
        // The resolving scheduler spawn fails: the pacer — still owned
        // by the pending cleanup — takes the released claim in place
        // and drains the backlog.
        release_scheduler_claim(state);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ran.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the queued cleanup was stranded by the cancelled warm-up"
            );
            std::thread::yield_now();
        }
    }

    #[tokio::test]
    async fn a_cancelled_warmup_leaves_no_wakers() {
        // A parked wait keeps exactly one waiter registration across
        // re-polls, and cancellation or dropping the future withdraws
        // it — sustained refusal must not grow a stale-waker backlog.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        {
            let mut wait = Box::pin(warm(&cancel));
            for _ in 0..4 {
                assert!(wait.as_mut().poll(&mut cx).is_pending());
            }
            assert_eq!(
                isolated.parked_waiters(),
                1,
                "re-polls stacked waker registrations"
            );
            cancel.cancel();
            match wait.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(Err(crate::api::Error::Cancelled)) => {}
                other => panic!("expected cancellation, got {other:?}"),
            }
            assert_eq!(
                isolated.parked_waiters(),
                0,
                "a cancelled wait left its waker registered"
            );
        }
        {
            let cancel = tokio_util::sync::CancellationToken::new();
            let mut wait = Box::pin(warm(&cancel));
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            assert_eq!(isolated.parked_waiters(), 1);
            drop(wait);
            assert_eq!(
                isolated.parked_waiters(),
                0,
                "a dropped wait left its waker registered"
            );
        }
    }

    #[test]
    fn a_refused_scheduler_start_recovers_via_the_enqueue_retry() {
        // Cold-start exhaustion can refuse the scheduler's own spawn
        // alongside the drainer's. The enqueue path re-attempts the
        // scheduler spawn on the refusal signal and arms the shared
        // pacer, which claims the scheduler slot in place — so once
        // transient capacity returns the parked job drains with no
        // unrelated later enqueue required.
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

    #[tokio::test]
    async fn a_timer_that_lands_first_takes_the_scheduler_claim_in_place() {
        // The scheduler and every pacer spawn are refused; the timer
        // is the only thread that starts. Left as a timer it would
        // hold the last slot forever, pacing wakes toward pacer spawns
        // that can never land — so it claims the scheduler claim in
        // place and the warm-up resolves on the scheduler it became.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        warm(&tokio_util::sync::CancellationToken::new())
            .await
            .expect("the timer takes the scheduler claim in place");
    }

    #[tokio::test]
    async fn a_cancelled_warmup_keeps_its_pacer_until_the_scheduler_is_live() {
        // The wait-owned pacer holds the shared retry slot while a
        // scheduler spawn is still resolving. Cancelling the owning
        // warm-up must not retire it: an enqueue landing in the gap
        // — every spawn refused — keeps a runnable owner, and the
        // pacer takes the scheduler claim in place once it frees.
        let isolated = isolate();
        let state = isolated.0;
        state.scheduler.store(true, Ordering::SeqCst);
        // Refuse the shared arm so the parked wait arms its own pacer.
        isolated.refuse_pacer_spawns(1);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        cancel.cancel();
        match wait.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(Err(crate::api::Error::Cancelled)) => {}
            other => panic!("expected cancellation, got {other:?}"),
        }
        drop(wait);
        // No early retirement: the pacer claim is still held — its
        // release must not race ahead of the retry it owns.
        assert!(
            state.pacer.load(Ordering::SeqCst),
            "the cancelled wait's pacer retired while still the only owner"
        );
        // A cleanup enqueue landing in the gap: every spawn refused.
        isolated.refuse_next_spawns(u32::MAX);
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ran.clone();
        run_detached(move || flag.store(true, Ordering::SeqCst));
        // The resolving scheduler spawn fails: the surviving pacer
        // takes the released claim in place, reports live, and drains
        // the backlog — its claim released exactly once, inside.
        release_scheduler_claim(state);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ran.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the queued cleanup was stranded by the cancelled warm-up"
            );
            std::thread::yield_now();
        }
        assert!(state.live.load(Ordering::SeqCst));
        assert!(
            !state.pacer.load(Ordering::SeqCst),
            "the pacer claim was never released"
        );
    }

    #[tokio::test]
    async fn a_refused_timer_keeps_one_paced_retry_registration() {
        // Timer creation refused forever: the deferred retry must not
        // stack a `timers` entry per poll, the in-place arm stays on
        // the paced deadline cadence, and dropping the wait withdraws
        // the registration.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // Rapid re-polls stack nothing and spend no arm attempts: the
        // deferral is one registration gated by its deadline.
        let before = isolated.pacer_attempts();
        for _ in 0..8 {
            assert!(wait.as_mut().poll(&mut cx).is_pending());
        }
        assert_eq!(
            isolated.parked_timers(),
            1,
            "re-polls stacked retry registrations"
        );
        assert_eq!(
            isolated.pacer_attempts(),
            before,
            "a not-due poll re-armed instead of holding the deadline"
        );
        // Once the deadline passes, one more paced attempt round.
        std::thread::sleep(super::SPAWN_RETRY_DELAY + std::time::Duration::from_millis(10));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        assert!(
            isolated.pacer_attempts() - before <= 2,
            "a due poll spent more than one arm round"
        );
        // Dropping the wait withdraws the registration it left behind.
        drop(wait);
        assert_eq!(
            isolated.parked_timers(),
            0,
            "a dropped wait left its deferred retry registered"
        );
    }

    #[test]
    fn a_due_timer_wake_does_not_deadlock_an_inline_executor() {
        // The timer pops a deadline and wakes the wait; an executor
        // that repolls the future inside `wake` reenters the `timers`
        // mutex to register the next deadline — the wake must not
        // hold that lock. The waker below repolls inline, on the
        // timer thread itself.
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Wake, Waker};

        let isolated = isolate();
        let state = isolated.0;
        // Keep the scheduler claim unresolved so the timer cannot
        // take it over and must keep servicing deadlines.
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_pacer_spawns(u32::MAX);
        let repolled = Arc::new(std::sync::atomic::AtomicBool::new(false));

        type WarmFuture = std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<(), crate::api::Error>> + Send>,
        >;

        struct Inline {
            slot: Mutex<Option<WarmFuture>>,
            repolled: Arc<std::sync::atomic::AtomicBool>,
        }

        impl Wake for Inline {
            fn wake(self: Arc<Self>) {
                // Take the future out before polling: the poll's own
                // claim-release wakes reenter this waker, and the
                // empty slot turns that nested wake into a no-op
                // instead of a deadlock on the slot lock.
                let taken = self.slot.lock().expect("inline slot poisoned").take();
                if let Some(mut fut) = taken {
                    let waker = Waker::from(self.clone());
                    let mut cx = Context::from_waker(&waker);
                    let _ = fut.as_mut().poll(&mut cx);
                    self.repolled.store(true, Ordering::SeqCst);
                    let mut slot = self.slot.lock().expect("inline slot poisoned");
                    if slot.is_none() {
                        *slot = Some(fut);
                    }
                }
            }
        }

        let inline = Arc::new(Inline {
            slot: Mutex::new(None),
            repolled: repolled.clone(),
        });
        // Leak the token: the future stored in the inline executor's
        // slot must be `'static`.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let mut wait = Box::pin(warm(cancel));
        let waker = Waker::from(inline.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        *inline.slot.lock().expect("inline slot poisoned") = Some(wait);
        // At the deadline the timer wakes — the inline repoll either
        // completes or deadlocks the timer thread under the `timers`
        // lock it used to hold.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !repolled.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the timer wake deadlocked the inline repoll"
            );
            std::thread::yield_now();
        }
        cancel.cancel();
    }
}
