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
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::Waker;
use std::time::Instant;

use tokio_util::sync::CancellationToken;

use crate::api::Error;

/// How long the scheduler backs off between worker-spawn attempts
/// after a refusal. Thread creation fails transiently (EMFILE, EAGAIN,
/// memory pressure), so the scheduler paces itself instead of
/// spinning.
const SPAWN_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(50);

/// The longest single block the runtime delay task may hold an
/// executor worker at once: the paced interval is slept in slices no
/// longer than this, separated by a yield, so the wake source a wait
/// relies on during a total helper-thread outage never starves a
/// single-threaded runtime's other work for more than a few
/// milliseconds at a time.
const RETRY_DELAY_SLICE: std::time::Duration = std::time::Duration::from_millis(5);

/// A unit of cleanup work: run once, on a worker thread.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// Deferred arm retries: one deadline per parked `warm` wait —
/// (deadline, wait id), at most one entry per wait. The retry cadence
/// the timer thread and the shared fallback deliver.
type Deferred = BinaryHeap<Reverse<(Instant, u64)>>;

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
    /// it passes and wakes that wait — and the shared fallback delay
    /// task delivers due entries the same way while no timer can run
    /// — so the retry cadence costs no thread of its own. `Drop`
    /// withdraws the wait's entry, so a cancelled wait leaves no
    /// registration behind.
    timers: Mutex<Deferred>,
    /// Signals `timers` changes to the timer thread.
    timer_wake: Condvar,
    /// Whether the arm-retry timer is believed running — a live timer
    /// or a spawn attempt claimed but not yet resolved. The timer is
    /// optional: a wait defers its next arm behind `timers` for it to
    /// deliver and attempts this claim on that same deadline cadence —
    /// never between deadlines — so a sustained spawn refusal cannot
    /// loop the executor on refused thread creations. While no timer
    /// can run the deferred wait simply stays parked: the next wake
    /// any backlog activity produces re-polls it, and a due deadline
    /// retries the round in place.
    timer: AtomicBool,
    /// The runtime-resident fallback wake for deferred arm retries:
    /// at most one task per backlog, shared by every parked `warm`
    /// wait, and armed only while no native timer can deliver the
    /// parked deadlines — the total helper-thread outage it exists
    /// for. Its task sleeps on the system clock until the absolute
    /// deadline it was armed with, so a late start shortens the wait
    /// instead of restarting the interval, and it is aborted and
    /// replaced the moment an earlier deadline — or a native path —
    /// makes it obsolete. A delay per parked wait would instead let
    /// N tasks each hold an executor worker for consecutive slices
    /// and starve unrelated work and cancellation between them. The
    /// task belongs to a runtime that is driving a pending wait — a
    /// spawned task suspends with its runtime, so a wait's own poll
    /// hands the arm to the runtime driving it. A reconcile no live
    /// wait is driving chooses nobody itself: only a poll proves its
    /// runtime still drives, so a drop wakes the parked waits — the
    /// next poll on a live runtime takes the arm — while a poll
    /// outside tokio can neither host the arm nor judge it and must
    /// not wake the wait still registering itself.
    runtime_delay: Mutex<Option<RuntimeDelay>>,
    /// Drop-triggered handoff state: `REARM_IDLE` while no round is
    /// delivering, `REARM_ACTIVE` while one is, plus `REARM_PENDING`
    /// when a drop asked for a handoff mid-round — a re-poll nested
    /// inside `wake` must not open a second overlapping round over
    /// the registrations the first one is rebuilding, and a handoff
    /// requested mid-round must not be lost.
    rearm: AtomicU8,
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
    /// Test seam: count timer spawn attempts so a paced claim cadence
    /// can be asserted under refusal.
    #[cfg(test)]
    timer_attempts: std::sync::atomic::AtomicU32,
    /// Test seam: count shared runtime-delay arms, so the fallback
    /// can be asserted shared across waits and gated on the native
    /// wake path.
    #[cfg(test)]
    delay_attempts: std::sync::atomic::AtomicU32,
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
            #[cfg(test)]
            timer_attempts: std::sync::atomic::AtomicU32::new(0),
            runtime_delay: Mutex::new(None),
            rearm: AtomicU8::new(REARM_IDLE),
            #[cfg(test)]
            delay_attempts: std::sync::atomic::AtomicU32::new(0),
        }
    }
}

/// One armed [`Detached::runtime_delay`]: the absolute deadline its
/// task sleeps toward — fixed at arm time so a queued or late start
/// cannot restart the interval — and the task itself, aborted on
/// every replacement or retirement so an obsolete delay can never
/// fire a stale wake after the wait it served already left.
struct RuntimeDelay {
    deadline: Instant,
    /// Set by the task itself once its deadline passes, before it
    /// delivers the wake round: a wait re-polled by those wakes on
    /// another executor worker must already see this arm as spent —
    /// the `JoinHandle` can still report unfinished while the task
    /// runs its last steps — so the round it re-drives arms a
    /// successor instead of parking behind a wake that already
    /// fired.
    spent: Arc<AtomicBool>,
    /// The runtime that drives the task. A spawned task suspends
    /// with its runtime: an arm owned by a runtime that stopped
    /// being driven can never fire, so a reconcile running on a
    /// different runtime treats it as replaceable and hands the
    /// fallback to a task its own runtime can drive.
    runtime: tokio::runtime::Id,
    task: tokio::task::JoinHandle<()>,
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
    /// each time the retry is re-scheduled. The whole round — pacer
    /// arm and timer claim alike — stays gated on this deadline: a
    /// poll before it spends nothing, so a sustained refusal costs one
    /// attempt round per interval instead of one per wake. The same
    /// deadline feeds the backlog's shared runtime fallback delay,
    /// which needs no per-wait state: its completion wakes every
    /// parked wait and this gate decides who spends a round.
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
        // into a wake, so a sustained refusal costs one attempt round
        // per interval rather than spinning the executor. The timer
        // claim is attempted inside that same round and stays gated
        // on the deadline too: while no timer can run there is nobody
        // to deliver the wake natively — the shared runtime delay
        // reconciled below covers that case — and re-attempting the
        // spawn on every poll would loop the executor on refused
        // thread creations. A wait parked behind a deadline with no
        // timer simply stays parked — the next wake any backlog
        // activity produces, an enqueue or a freed claim's release,
        // re-polls the round in place.
        if !self.armed
            && !self.state.live.load(Ordering::SeqCst)
            && self.retry_at.is_none_or(|at| Instant::now() >= at)
        {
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
                    self.retry_at = None;
                    // The wait's own pacer owns the retry now, so a
                    // deferred registration behind it is obsolete:
                    // withdraw it rather than let the timer deliver a
                    // wake that spends a poll for nothing.
                    {
                        let mut timers =
                            self.state.timers.lock().expect("detached timers poisoned");
                        timers.retain(|entry| entry.0.1 != self.id);
                    }
                    self.state.timer_wake.notify_one();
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
                // another — and attempt the timer that will wake
                // it, on this same deadline cadence.
                let retry_at = Instant::now() + SPAWN_RETRY_DELAY;
                self.retry_at = Some(retry_at);
                {
                    let mut timers = self.state.timers.lock().expect("detached timers poisoned");
                    timers.retain(|entry| entry.0.1 != self.id);
                    timers.push(Reverse((retry_at, self.id)));
                }
                self.state.timer_wake.notify_one();
                ensure_timer(self.state);
            }
        }
        // Parked until `live` or cancellation: keep the backlog's one
        // shared fallback delay reconciled with the parked deadlines
        // — armed on the earliest while no native timer can deliver
        // them, retired the moment one can. The wait registers nothing
        // on the task itself: the task's completion wakes every parked
        // wait and each wait's own deadline gate decides whether it
        // spends a round. Only the runtime driving this very poll can
        // own the arm — the one ownership a reconcile can verify — so
        // a poll outside tokio hands it nothing.
        reconcile_runtime_delay(
            self.state,
            match tokio::runtime::Handle::try_current() {
                Ok(handle) => Reconcile::Driving(handle),
                Err(_) => Reconcile::OutsideRuntime,
            },
        );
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
        {
            let mut timers = self.state.timers.lock().expect("detached timers poisoned");
            timers.retain(|entry| entry.0.1 != self.id);
        }
        self.state.timer_wake.notify_one();
        // Withdraw the wait's share of the fallback wake too: with no
        // parked deadline left — or a native timer back in charge —
        // the shared task is aborted rather than left to fire a stale
        // wake after its waiters already finished. A drop is also the
        // one event that can strand the arm — the runtime driving the
        // dropped wait may have stopped with it — so the parked waits
        // re-decide ownership on a context that can be verified:
        // their own polls.
        reconcile_runtime_delay(self.state, Reconcile::Dropped);
    }
}

/// The shared fallback delay task: sleep — on the system clock, in
/// slices bounded by `RETRY_DELAY_SLICE` and separated by a yield —
/// until the absolute deadline it was armed with, deliver every
/// deadline already due, and wake every parked `warm` wait so each
/// re-polls its own deadline gate. A
/// spawned task is the one delayed wake a total helper-thread outage
/// cannot take away: it needs neither a fresh thread of ours nor the
/// timer driver, so it runs on every runtime configuration, including
/// one built without `enable_time` and a downstream `panic = "abort"`
/// build. `tokio::time::Sleep` cannot serve: its constructor panics
/// when the runtime has no time driver, the driver has no public
/// non-panicking probe, and `catch_unwind` cannot recover a panic
/// under abort. The deadline is measured on the system clock — a
/// virtual clock cannot be trusted while a paused runtime may hold it
/// — and is absolute, so a queued or late start shortens the first
/// slice instead of restarting the interval; `abort` on replacement
/// or retirement ends the task without a stale wake.
async fn run_retry_delay(state: &'static Detached, deadline: Instant, spent: Arc<AtomicBool>) {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(remaining.min(RETRY_DELAY_SLICE));
        tokio::task::yield_now().await;
    }
    // Publish spent before the wake round: a wait re-polled by it on
    // another executor worker can find this `JoinHandle` still
    // unfinished — the task is still running its last steps — and
    // must already be free to arm a successor for the deadline it
    // re-parks, or that round waits on a wake that was already
    // consumed.
    spent.store(true, Ordering::SeqCst);
    // Deliver the deadlines this wake covers the way the native
    // timer does: pop every entry already due, so a deadline whose
    // owner can no longer re-poll — one parked on a runtime that
    // stopped being driven — is retired here instead of making
    // every later reconcile re-arm an already-due fallback.
    {
        let mut timers = state.timers.lock().expect("detached timers poisoned");
        let now = Instant::now();
        while let Some(&Reverse((at, _))) = timers.peek() {
            if at > now {
                break;
            }
            timers.pop();
        }
    }
    wake_waiters(state);
}

/// Keep exactly the runtime-resident fallback wake the parked
/// deadlines need — and no more. While the native timer can run it
/// delivers every deadline itself, so the fallback task is aborted
/// and retired: it exists for the total helper-thread outage, the one
/// case where a spawned task is the only delayed wake that needs no
/// thread of ours and no timer driver. Outside an outage it would
/// only be an extra task blocking a worker in slices. At most one
/// task is ever armed per backlog, shared by every wait — a delay per
/// parked wait would let N tasks each hold a worker for consecutive
/// slices on a current-thread runtime and starve unrelated work and
/// cancellation between them. The armed deadline is the earliest
/// parked `timers` deadline: every wait's wake therefore lands no
/// later than its own deadline, and a replacement toward an earlier
/// deadline aborts the obsolete task first. A task that already
/// fired — its wake round spent — or one owned by a different
/// runtime, which suspends when that runtime stops being driven, is
/// replaced on the next reconcile: the arm must stay usable by the
/// waits that can still poll. Ownership follows the waits, not the
/// reconciling context: only a poll proves the runtime driving it is
/// still alive — a past-poll record says where a wait was driven, not
/// whether that runtime still runs — so a driving poll keeps or takes
/// the arm, a drop hands the decision back to the parked waits with a
/// wake round that lets a live poll re-take it, and a poll outside
/// tokio can neither host the arm nor judge it. The deadline a new
/// owner arms toward stays the earliest parked one whichever driver
/// lands. An empty deadline queue — or `live` — retires the task
/// outright. Outside a tokio runtime there is no task queue to arm:
/// the `timers` delivery path stands alone there.
fn reconcile_runtime_delay(state: &'static Detached, cause: Reconcile) {
    // The deadline check and the slot update hold one lock: a wait
    // dropping out withdraws its `timers` entry and reconciles, and
    // a peek taken ahead of this critical section could otherwise
    // retire — on a stale empty snapshot — the task a newly parked
    // wait just armed.
    let mut slot = state
        .runtime_delay
        .lock()
        .expect("detached runtime delay poisoned");
    let native_path = state.timer.load(Ordering::SeqCst) || state.live.load(Ordering::SeqCst);
    let timers = state.timers.lock().expect("detached timers poisoned");
    let earliest = if native_path {
        None
    } else {
        timers.peek().map(|&Reverse((at, id))| (at, id))
    };
    let Some((deadline, _)) = earliest else {
        if let Some(delay) = slot.take() {
            delay.task.abort();
        }
        return;
    };
    let handle = match cause {
        Reconcile::Driving(handle) => handle,
        Reconcile::OutsideRuntime => {
            // A poll outside tokio can neither host the arm nor prove
            // another runtime's liveness — and it must never deliver
            // a wake round: the round would wake this wait's own
            // just-registered waker, looping an executor that queues
            // wakes into immediate re-polls even before the parked
            // deadline.
            return;
        }
        Reconcile::Dropped => {
            // A wait leaving can strand the arm — the runtime that
            // drove it may have stopped with it — and no context left
            // behind can prove the owner still runs. The parked waits
            // re-decide: a handoff round wakes them so a poll on a
            // live runtime takes the arm — the deadline it arms
            // toward stays the earliest parked one whichever driver
            // lands, so the choice never follows whose deadline it is.
            if !claim_rearm(state) {
                return;
            }
            // Deliver outside the locks: an inline executor re-polls
            // inside `wake`, and a nested reconcile must not find
            // these mutexes held.
            drop(timers);
            drop(slot);
            deliver_rearm(state);
            return;
        }
    };
    // A poll is only ever run by an executor that is driving the
    // wait, so this runtime is the ownership the parked waits can
    // rely on: an arm owned elsewhere suspends the moment its own
    // runtime stops being driven.
    let usable = |delay: &RuntimeDelay| {
        !delay.task.is_finished()
            && !delay.spent.load(Ordering::SeqCst)
            && delay.deadline <= deadline
    };
    if slot
        .as_ref()
        .is_some_and(|delay| usable(delay) && delay.runtime == handle.id())
    {
        return;
    }
    arm_runtime_delay(state, &mut slot, handle, deadline);
}

/// Which context ran a [`reconcile_runtime_delay`]. Only a poll
/// driving on a runtime can own the shared fallback arm — a spawned
/// task suspends with the runtime that owns it, so the arm must live
/// where a pending wait is being polled. Every other context either
/// hands ownership back to the parked waits or must not wake at all.
enum Reconcile {
    /// A wait's own poll: the runtime driving it can host the arm.
    Driving(tokio::runtime::Handle),
    /// A wait's poll outside tokio: there is no runtime to arm on,
    /// and a wake round delivered here would only re-drive the wait
    /// still registering itself.
    OutsideRuntime,
    /// A wait's drop: its removal can strand the arm's owner, so the
    /// parked waits re-decide ownership on their next polls.
    Dropped,
}

/// No handoff round is being delivered.
const REARM_IDLE: u8 = 0;
/// A handoff wake round is delivering its wakes.
const REARM_ACTIVE: u8 = 1;
/// A drop asked for a handoff while a round was delivering: the
/// driver delivers one more round after the current one finishes.
const REARM_PENDING: u8 = 2;

/// Try to claim the handoff round's driving. `false` when a round is
/// already delivering — the request is then recorded as pending for
/// that driver to re-check, never dropped: a wait that took the arm
/// and dropped mid-round must still cause the handoff its removal
/// requires, or a wait that already handled its notification can stay
/// parked behind a stopped owner.
fn claim_rearm(state: &Detached) -> bool {
    let mut current = state.rearm.load(Ordering::SeqCst);
    loop {
        if current & REARM_ACTIVE == REARM_IDLE {
            match state.rearm.compare_exchange_weak(
                current,
                current | REARM_ACTIVE,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        } else if current & REARM_PENDING != REARM_IDLE {
            return false;
        } else {
            match state.rearm.compare_exchange_weak(
                current,
                current | REARM_PENDING,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return false,
                Err(actual) => current = actual,
            }
        }
    }
}

/// Deliver the claimed handoff round, then keep delivering while
/// drops recorded a missed handoff during delivery — their wake must
/// still reach waits that re-parked behind the round they overlapped.
fn deliver_rearm(state: &Detached) {
    loop {
        wake_waiters(state);
        let mut current = state.rearm.load(Ordering::SeqCst);
        loop {
            let next = if current & REARM_PENDING != REARM_IDLE {
                REARM_ACTIVE
            } else {
                REARM_IDLE
            };
            match state.rearm.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) if next == REARM_IDLE => return,
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }
}

/// Abort whatever is armed and spawn the shared fallback delay on
/// `handle` — the runtime that must be able to drive it. Spawning on
/// a runtime that stopped between the poll and this call panics:
/// that failure leaves the slot empty rather than propagating a
/// panic out of a `Drop` or a poll.
fn arm_runtime_delay(
    state: &'static Detached,
    slot: &mut Option<RuntimeDelay>,
    handle: tokio::runtime::Handle,
    deadline: Instant,
) {
    if let Some(delay) = slot.take() {
        delay.task.abort();
    }
    #[cfg(test)]
    state.delay_attempts.fetch_add(1, Ordering::SeqCst);
    let spent = Arc::new(AtomicBool::new(false));
    let task = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle.spawn(run_retry_delay(state, deadline, spent.clone()))
    }));
    *slot = task.ok().map(|task| RuntimeDelay {
        deadline,
        spent,
        runtime: handle.id(),
        task,
    });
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

/// Release a scheduler claim whose thread never started. Parked `warm`
/// waits are woken — a freed claim lets a wait's own pacer take the
/// slot in place — and the arm-retry timer is signalled under the
/// `timers` lock: its takeover predicate is this same claim, checked
/// while holding that lock, so a notify serialized behind it reaches a
/// timer that already parked on an empty deadline queue instead of
/// being missed. Queued cleanup relies on that takeover — with every
/// spawn refused, the sleeping timer is the only thread left to run
/// the scheduler in place.
fn release_scheduler_claim(state: &Detached) {
    state.scheduler.store(false, Ordering::SeqCst);
    {
        let _timers = state.timers.lock().expect("detached timers poisoned");
        state.timer_wake.notify_one();
    }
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
/// retired or died — and wake the parked `warm` waits: their deferred
/// deadlines cannot fire without a timer, so the next poll retries
/// the arm in place on the deadline cadence.
fn release_timer_claim(state: &Detached) {
    state.timer.store(false, Ordering::SeqCst);
    wake_waiters(state);
}

/// Test seam: refuse one timer spawn on this backlog, counting the
/// attempt so a paced acquisition cadence can be asserted.
#[cfg(test)]
fn refuse_timer_spawn(state: &Detached) -> bool {
    state.timer_attempts.fetch_add(1, Ordering::SeqCst);
    state
        .refuse_timer_spawns
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
}

/// The arm-retry timer. Started the first time a parked `warm` wait
/// defers a failed arm, it parks on `timer_wake` until the earliest
/// deadline in `timers`, wakes that wait — the delayed, cancellable
/// retry — and waits for the next one. One thread services every
/// deferred arm on the backlog, so the paced retry itself spawns
/// nothing. The timer is retired by `live` — every deferred arm
/// resolves on the scheduler's wake — or claimed in place for the
/// scheduler when that claim is free, so a timer holding the last
/// slot never paces wakes toward spawns that cannot land.
fn timer(state: &'static Detached) {
    let mut timers = state.timers.lock().expect("detached timers poisoned");
    loop {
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
        // Recheck both scheduler transitions while holding the lock,
        // immediately before waiting: `live` and a freed claim are
        // both published ahead of a notify that must take this same
        // lock, so a transition that landed while the lock was
        // dropped for wake delivery is still observed — and one that
        // lands after this check has to acquire the lock first, which
        // the wait below releases atomically as it parks.
        //
        // Once the scheduler reports `live` every deferred arm is
        // moot: the waits it would wake resolve on the live wake
        // instead. Retire — the spawn wrapper releases this claim
        // exactly once — rather than hold a thread slot parked on an
        // empty queue.
        if state.live.load(Ordering::SeqCst) {
            return;
        }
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
    // Retire the arm-retry timer: it checks `live` while holding the
    // `timers` lock, so a notify serialized behind that lock either
    // lands in its wait or precedes a check that sees the store —
    // the signal cannot be missed.
    {
        let _timers = state.timers.lock().expect("detached timers poisoned");
        state.timer_wake.notify_one();
    }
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

        /// How many timer spawn attempts this backlog has made, so a
        /// paced claim cadence can be asserted under sustained refusal.
        pub(crate) fn timer_attempts(&self) -> u32 {
            self.0.timer_attempts.load(Ordering::SeqCst)
        }

        /// How many shared runtime-delay tasks this backlog has armed,
        /// so one fallback shared across parked waits — and only while
        /// the native wake path is unavailable — can be asserted.
        pub(crate) fn delay_attempts(&self) -> u32 {
            self.0.delay_attempts.load(Ordering::SeqCst)
        }

        /// Whether an unfinished shared runtime-delay task is armed on
        /// this backlog, so retirement on cancellation and on native
        /// delivery can be asserted.
        pub(crate) fn delay_armed(&self) -> bool {
            self.0
                .runtime_delay
                .lock()
                .expect("detached runtime delay poisoned")
                .as_ref()
                .is_some_and(|delay| {
                    !delay.task.is_finished() && !delay.spent.load(Ordering::SeqCst)
                })
        }

        /// How many deferred arm retries are parked on this backlog.
        pub(crate) fn parked_timers(&self) -> usize {
            self.0
                .timers
                .lock()
                .expect("detached timers poisoned")
                .len()
        }

        /// The runtime owning the armed shared fallback, so the arm
        /// following a re-poll — or a drop-triggered handoff — to the
        /// runtime actually driving a wait can be asserted.
        pub(crate) fn armed_driver(&self) -> Option<tokio::runtime::Id> {
            self.0
                .runtime_delay
                .lock()
                .expect("detached runtime delay poisoned")
                .as_ref()
                .filter(|delay| !delay.task.is_finished() && !delay.spent.load(Ordering::SeqCst))
                .map(|delay| delay.runtime)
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
        // next attempt behind a deadline, and a re-poll before that
        // deadline spends nothing — wakes can only ever turn into one
        // attempt round per interval, not one per poll. Once spawns
        // are allowed again the next activity on the backlog re-drives
        // the wait: an enqueue's own scheduler start reports `live`
        // and wakes it.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let warmed = warm(&cancel);
        tokio::pin!(warmed);
        let driver = async {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            let pacers_before = isolated.pacer_attempts();
            let timers_before = isolated.timer_attempts();
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            let pacers = isolated.pacer_attempts() - pacers_before;
            let timers = isolated.timer_attempts() - timers_before;
            assert!(
                pacers <= 25,
                "ungated pacer retries: {pacers} attempts in 300ms"
            );
            // One timer claim attempt per interval is the ceiling —
            // the deadline cadence itself.
            assert!(
                timers <= 7,
                "ungated timer retries: {timers} attempts in 300ms"
            );
            assert_eq!(
                isolated.parked_timers(),
                1,
                "a refused timer stacked retry registrations"
            );
            isolated.refuse_scheduler_spawns(0);
            isolated.refuse_pacer_spawns(0);
            isolated.refuse_timer_spawns(0);
            // Recovery is driven by the next backlog activity: this
            // enqueue starts the scheduler, whose `live` report wakes
            // the parked wait.
            let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = ran.clone();
            run_detached(move || flag.store(true, Ordering::SeqCst));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !ran.load(Ordering::SeqCst) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the recovery enqueue never drained"
                );
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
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
        // The timer is refused too: left free it could take the
        // scheduler claim in place and resolve the wait mid-test.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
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

    #[tokio::test]
    async fn a_released_scheduler_claim_wakes_the_sleeping_timer_to_take_over() {
        // A scheduler spawn claimed but not yet resolved keeps the
        // timer from taking its claim over. Once the last warm-up
        // waiter leaves, the timer falls asleep on an empty deadline
        // queue — and the resolving scheduler spawn's failure must
        // still reach it: with every other spawn refused, the sleeping
        // timer is the only thread left to claim the freed slot in
        // place and drain queued cleanup.
        let isolated = isolate();
        let state = isolated.0;
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_pacer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        {
            let mut wait = Box::pin(warm(&cancel));
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            // The failed arm deferred behind a deadline and started
            // the timer — the only thread this outage allows.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !state.timer.load(Ordering::SeqCst) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the timer never started"
                );
                std::thread::yield_now();
            }
            // Cancelling the last waiter empties the deadline queue:
            // the timer re-parks on `timer_wake` with nothing left to
            // service.
            cancel.cancel();
            match wait.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(Err(crate::api::Error::Cancelled)) => {}
                other => panic!("expected cancellation, got {other:?}"),
            }
        }
        assert_eq!(
            isolated.parked_timers(),
            0,
            "the cancelled wait left a deferred retry behind"
        );
        // Cleanup lands while the scheduler spawn is still in flight
        // and every other spawn is refused.
        isolated.refuse_next_spawns(u32::MAX);
        isolated.refuse_scheduler_spawns(u32::MAX);
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ran.clone();
        run_detached(move || flag.store(true, Ordering::SeqCst));
        assert!(
            !ran.load(Ordering::SeqCst),
            "the job ran in place when no worker could start"
        );
        // The in-flight scheduler spawn now fails: its release must
        // wake the sleeping timer, which takes the freed claim in
        // place and drains the backlog.
        release_scheduler_claim(state);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ran.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the queued cleanup was stranded with a sleeping timer"
            );
            std::thread::yield_now();
        }
        assert!(state.live.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn the_timer_retires_once_the_scheduler_reports_live() {
        // A scheduler spawn claimed but not yet resolved keeps the
        // timer from taking its claim over — it stays a timer until
        // `live`. Once the scheduler reports in, every deferred arm is
        // moot: the timer must retire and release its claim exactly
        // once instead of parking on an empty queue with a slot held.
        let isolated = isolate();
        let state = isolated.0;
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_pacer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // The failed arm deferred behind a deadline and started the
        // timer.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !state.timer.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the timer never started"
            );
            std::thread::yield_now();
        }
        // The in-flight scheduler spawn resolves: the scheduler
        // reports `live`, which must reach the timer even while it is
        // parked in its condvar wait.
        std::thread::spawn(move || super::scheduler(state));
        while !state.live.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the scheduler never reported live"
            );
            std::thread::yield_now();
        }
        match wait.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(Ok(())) => {}
            other => panic!("expected warm-up to resolve on live, got {other:?}"),
        }
        while state.timer.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the timer kept its claim after the scheduler went live"
            );
            std::thread::yield_now();
        }
    }

    #[tokio::test]
    async fn sustained_timer_refusals_stay_on_the_paced_cadence() {
        // Every spawn is refused for the whole outage. The parked wait
        // defers its arm behind one deadline and attempts the timer
        // claim inside the same round — then spends nothing: re-polls
        // before the deadline issue no spawn attempt at all, so a
        // sustained refusal cannot loop the executor on refused
        // thread creations. The next due poll spends exactly one more
        // paced round, and cancellation during the outage resolves
        // the wait and withdraws its registration.
        let isolated = isolate();
        let state = isolated.0;
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // The first arm round already spent its paced attempts.
        let timers_before = isolated.timer_attempts();
        let pacers_before = isolated.pacer_attempts();
        for _ in 0..16 {
            assert!(wait.as_mut().poll(&mut cx).is_pending());
        }
        assert_eq!(
            isolated.timer_attempts(),
            timers_before,
            "a not-due poll spent a timer spawn attempt"
        );
        assert_eq!(
            isolated.pacer_attempts(),
            pacers_before,
            "a not-due poll spent a pacer spawn attempt"
        );
        // Past the deadline, one poll spends exactly one more paced
        // round — one timer claim attempt alongside the arm.
        std::thread::sleep(super::SPAWN_RETRY_DELAY + std::time::Duration::from_millis(10));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            isolated.timer_attempts() - timers_before,
            1,
            "a due poll did not spend exactly one timer claim attempt"
        );
        // Cancellation during the outage resolves the wait — and
        // drops its deferred registration without leaking the claim.
        cancel.cancel();
        match wait.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(Err(crate::api::Error::Cancelled)) => {}
            other => panic!("expected cancellation, got {other:?}"),
        }
        drop(wait);
        assert_eq!(
            isolated.parked_timers(),
            0,
            "a cancelled wait left its deferred retry registered"
        );
        assert!(
            !state.timer.load(Ordering::SeqCst),
            "a refused timer attempt left the claim held"
        );
    }

    #[tokio::test]
    async fn the_runtime_deadline_wakes_the_wait_once_capacity_recovers() {
        // The cold start exhausts every helper-thread path — the
        // scheduler, all three pacer attempts, and the timer. Their
        // claim-release wakes are consumed by not-due re-polls before
        // the retry deadline, leaving no thread of ours to deliver
        // it. The runtime's own timer spawns no thread: it fires at
        // the deadline anyway, the arm it re-drives lands a pacer,
        // and that pacer takes the freed scheduler claim in place —
        // recovery needs no second request or enqueue.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(1);
        isolated.refuse_pacer_spawns(3);
        isolated.refuse_timer_spawns(1);
        let cancel = tokio_util::sync::CancellationToken::new();
        tokio::time::timeout(std::time::Duration::from_secs(10), warm(&cancel))
            .await
            .expect("the wait stayed parked after capacity returned")
            .expect("warm-up failed after capacity returned");
    }

    #[test]
    fn a_live_report_during_wake_delivery_retires_the_timer() {
        // The timer drops the `timers` lock to deliver a due wake; a
        // scheduler that reports `live` inside that gap notifies a
        // condvar nobody is waiting on yet. The transition must still
        // be observed when the lock is reacquired: rechecking under
        // the lock before waiting retires the timer instead of
        // parking it on an empty queue with its thread slot held.
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Wake, Waker};

        let isolated = isolate();
        let state = isolated.0;
        // A scheduler spawn claimed but not yet resolved keeps the
        // timer from taking its claim over — it stays a timer.
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_pacer_spawns(u32::MAX);

        type WarmFuture = std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<(), crate::api::Error>> + Send>,
        >;

        // Repolls the parked warm-up inside `wake`, so the claim
        // releases that drain its registration before delivery cannot
        // empty it — and once, on the timer thread's delivery wake,
        // reports `live` exactly as the scheduler does, so the
        // transition lands inside the lock-free gap.
        struct Deliver {
            state: &'static Detached,
            slot: Mutex<Option<WarmFuture>>,
            fired: std::sync::atomic::AtomicBool,
            resolved: std::sync::atomic::AtomicBool,
        }

        impl Wake for Deliver {
            fn wake(self: Arc<Self>) {
                if std::thread::current().name() == Some("a4mp-detached-timer")
                    && !self.fired.swap(true, Ordering::SeqCst)
                {
                    self.state.live.store(true, Ordering::SeqCst);
                    {
                        let _timers = self.state.timers.lock().expect("detached timers poisoned");
                        self.state.timer_wake.notify_one();
                    }
                    super::wake_waiters(self.state);
                }
                let taken = self.slot.lock().expect("deliver slot poisoned").take();
                if let Some(mut fut) = taken {
                    let waker = Waker::from(self.clone());
                    let mut cx = Context::from_waker(&waker);
                    if fut.as_mut().poll(&mut cx).is_pending() {
                        let mut slot = self.slot.lock().expect("deliver slot poisoned");
                        if slot.is_none() {
                            *slot = Some(fut);
                        }
                    } else {
                        self.resolved.store(true, Ordering::SeqCst);
                    }
                }
            }
        }

        let deliver = Arc::new(Deliver {
            state,
            slot: Mutex::new(None),
            fired: std::sync::atomic::AtomicBool::new(false),
            resolved: std::sync::atomic::AtomicBool::new(false),
        });
        // Leak the token: the future stored in the inline executor's
        // slot must be `'static`.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let mut wait = Box::pin(warm(cancel));
        let waker = Waker::from(deliver.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        *deliver.slot.lock().expect("deliver slot poisoned") = Some(wait);
        // The failed arm deferred behind a deadline and started the
        // timer; its first delivery wake lands `live` mid-delivery,
        // and the claim must be released when the timer retires.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while state.timer.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "a live report during wake delivery was missed and the timer stayed parked"
            );
            std::thread::yield_now();
        }
        assert!(
            deliver.fired.load(Ordering::SeqCst),
            "the transition never landed during wake delivery"
        );
        assert!(
            deliver.resolved.load(Ordering::SeqCst),
            "the parked wait never resolved on the live report"
        );
    }

    #[test]
    fn a_freed_scheduler_claim_during_wake_delivery_is_taken_over() {
        // Same delivery gap, other transition: the in-flight
        // scheduler spawn resolves to a refusal and frees its claim
        // while the timer holds no `timers` lock, and its notify
        // misses the not-yet-waiting timer. The freed claim must be
        // observed when the lock is reacquired: the timer takes it in
        // place and drains queued cleanup instead of waiting on an
        // empty queue while the backlog has no scheduler.
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Wake, Waker};

        let isolated = isolate();
        let state = isolated.0;
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_next_spawns(u32::MAX);

        type WarmFuture = std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<(), crate::api::Error>> + Send>,
        >;

        // Repolls the parked warm-up inside `wake`, and once — on the
        // timer thread's delivery wake — cancels the wait and frees
        // the scheduler claim exactly as a refused spawn resolves it,
        // so both land inside the lock-free gap and the deadline
        // queue is empty when the timer reacquires the lock.
        struct Deliver {
            state: &'static Detached,
            cancel: tokio_util::sync::CancellationToken,
            slot: Mutex<Option<WarmFuture>>,
            fired: std::sync::atomic::AtomicBool,
        }

        impl Wake for Deliver {
            fn wake(self: Arc<Self>) {
                if std::thread::current().name() == Some("a4mp-detached-timer")
                    && !self.fired.swap(true, Ordering::SeqCst)
                {
                    self.cancel.cancel();
                    super::release_scheduler_claim(self.state);
                }
                let taken = self.slot.lock().expect("deliver slot poisoned").take();
                if let Some(mut fut) = taken {
                    let waker = Waker::from(self.clone());
                    let mut cx = Context::from_waker(&waker);
                    if fut.as_mut().poll(&mut cx).is_pending() {
                        let mut slot = self.slot.lock().expect("deliver slot poisoned");
                        if slot.is_none() {
                            *slot = Some(fut);
                        }
                    }
                }
            }
        }

        // Leak the token: the future stored in the inline executor's
        // slot must be `'static`.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let deliver = Arc::new(Deliver {
            state,
            cancel: cancel.clone(),
            slot: Mutex::new(None),
            fired: std::sync::atomic::AtomicBool::new(false),
        });
        let mut wait = Box::pin(warm(cancel));
        let waker = Waker::from(deliver.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        *deliver.slot.lock().expect("deliver slot poisoned") = Some(wait);
        // Cleanup enqueue while the scheduler spawn is still in
        // flight and every spawn is refused.
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ran.clone();
        run_detached(move || flag.store(true, Ordering::SeqCst));
        assert!(
            !ran.load(Ordering::SeqCst),
            "the job ran in place when no worker could start"
        );
        // The deadline's delivery wake frees the scheduler claim
        // mid-delivery; the timer must take it in place and drain.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ran.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the queued cleanup was stranded behind a timer that missed the freed claim"
            );
            std::thread::yield_now();
        }
        assert!(
            deliver.fired.load(Ordering::SeqCst),
            "the transition never landed during wake delivery"
        );
        assert!(state.live.load(Ordering::SeqCst));
        assert!(
            !state.timer.load(Ordering::SeqCst),
            "the timer kept its claim after taking the scheduler slot"
        );
    }

    #[test]
    fn a_runtime_without_time_still_recovers_on_the_native_timer() {
        // A runtime built without `enable_time` has no timer driver:
        // arming the runtime delay there must not panic the request —
        // the wake is a spawned task, which needs no driver at all —
        // and recovery still lands through the retry it re-drives.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        runtime.block_on(async {
            let isolated = isolate();
            isolated.refuse_scheduler_spawns(1);
            isolated.refuse_pacer_spawns(3);
            warm(&tokio_util::sync::CancellationToken::new())
                .await
                .expect("warm-up panicked or stranded without a runtime time driver");
        });
    }

    #[test]
    fn a_runtime_without_time_recovers_when_thread_capacity_returns() {
        // No timer driver, and every helper-thread path refused for
        // the whole outage: the claim releases' wakes are consumed
        // before the retry deadline, leaving the spawned delay task
        // as the only wake source — and the outage cannot take it,
        // since it needs no thread of ours. When capacity returns
        // mid-wait the delay-driven round lands the pacer, which
        // claims the scheduler slot in place; recovery needs no
        // second request or enqueue.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        runtime.block_on(async {
            let isolated = isolate();
            let state = isolated.0;
            isolated.refuse_scheduler_spawns(u32::MAX);
            isolated.refuse_pacer_spawns(u32::MAX);
            isolated.refuse_timer_spawns(u32::MAX);
            // Thread capacity returning mid-wait is the passage of
            // the outage, not a second request: a runtime task lifts
            // the refusal counters while the wait stays parked.
            tokio::spawn(async move {
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
                while std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    tokio::task::yield_now().await;
                }
                state.refuse_scheduler_spawns.store(0, Ordering::SeqCst);
                state.refuse_pacer_spawns.store(0, Ordering::SeqCst);
                state.refuse_timer_spawns.store(0, Ordering::SeqCst);
            });
            // A real-time watchdog bounds the wait: a stall must fail
            // the test, not hang it.
            let cancel = tokio_util::sync::CancellationToken::new();
            let watchdog = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(15));
                watchdog.cancel();
            });
            warm(&cancel)
                .await
                .expect("the wait stayed parked after thread capacity returned");
        });
    }

    #[tokio::test(start_paused = true)]
    async fn a_paused_runtime_clock_still_drives_the_deferred_retry() {
        // Under a paused runtime clock nothing in the deferred retry
        // may lean on the timer wheel — and it does not: the spawned
        // delay task paces the deadline on the system clock, so the
        // round it re-drives lands a pacer once refusals are spent and
        // that pacer takes the freed scheduler claim in place. The
        // bound is a real-time watchdog cancellation, not a virtual
        // timeout: the scheduler's startup is a real OS thread, and a
        // virtual timeout can auto-advance to its deadline before that
        // thread ever runs. Synchronizing startup on the wait's own
        // wake keeps the two clocks out of each other's race.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(1);
        isolated.refuse_pacer_spawns(3);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let watchdog = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(10));
            watchdog.cancel();
        });
        warm(&cancel)
            .await
            .expect("warm-up never recovered under a paused runtime clock");
    }

    #[test]
    fn concurrent_retry_waits_share_one_fallback_delay() {
        // A total outage parks many warm-ups at once — on a
        // single-threaded runtime with no timer driver, the worst case
        // for an executor-blocking wake. One shared delay task must
        // carry every parked wait: a delay per wait would let N tasks
        // each hold the worker for consecutive sleep slices and starve
        // unrelated work and cancellation between them. Unrelated work
        // keeps completing while the outage lasts, and the shared task
        // is retired with the last wait instead of detaching past it.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        runtime.block_on(async {
            let isolated = isolate();
            isolated.refuse_scheduler_spawns(u32::MAX);
            isolated.refuse_pacer_spawns(u32::MAX);
            isolated.refuse_timer_spawns(u32::MAX);
            let cancel = tokio_util::sync::CancellationToken::new();
            let mut waits = Vec::new();
            for _ in 0..8 {
                let cancel = cancel.clone();
                waits.push(tokio::spawn(async move { warm(&cancel).await }));
            }
            // Let every wait park and defer — their first polls all
            // register a waker. Once all eight are parked the one
            // armed fallback is the earliest deadline's and covers
            // every later one: a delay per wait would show eight
            // arms here.
            let parked_deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while isolated.parked_waiters() < 8 {
                assert!(
                    std::time::Instant::now() < parked_deadline,
                    "a warm wait never parked"
                );
                tokio::task::yield_now().await;
            }
            assert_eq!(
                isolated.delay_attempts(),
                1,
                "each parked wait armed a fallback delay of its own"
            );
            // Unrelated work must keep progressing while every wait
            // is parked: the single shared delay yields between
            // slices instead of N tasks chaining worker blocks.
            let progress = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let counting = progress.clone();
            let unrelated = tokio::spawn(async move {
                for _ in 0..500 {
                    counting.fetch_add(1, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                }
            });
            // A real-time watchdog bounds the wait: a stalled executor
            // fails the test through cancellation instead of hanging.
            let watchdog = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(15));
                watchdog.cancel();
            });
            unrelated
                .await
                .expect("unrelated work stalled behind parked retry waits");
            assert_eq!(progress.load(Ordering::SeqCst), 500);
            // Cancellation resolves every parked wait — and the last
            // one out retires the shared delay rather than letting it
            // fire a stale wake after its waiters already finished.
            cancel.cancel();
            for wait in waits {
                assert!(matches!(wait.await, Ok(Err(crate::api::Error::Cancelled))));
            }
            assert!(
                !isolated.delay_armed(),
                "the shared delay outlived the waits it served"
            );
        });
    }

    #[tokio::test]
    async fn the_fallback_delay_retires_once_the_native_timer_can_run() {
        // The native timer owns deferred-deadline delivery whenever it
        // can run — the runtime-resident delay exists only for the
        // outage that takes the timer down. Refuse the timer's first
        // spawn so the fallback arms, hold the scheduler claim so the
        // timer stays a timer when it lands, then let a due round
        // start it: the shared delay must be aborted out from under
        // its wait, not left to fire a stale wake beside the timer.
        let isolated = isolate();
        let state = isolated.0;
        state.scheduler.store(true, Ordering::SeqCst);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(1);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // The refused timer left the fallback as the only wake
        // source: one shared delay is armed on the parked deadline.
        assert_eq!(isolated.delay_attempts(), 1);
        assert!(isolated.delay_armed());
        // Let the deadline pass; the next poll's due round starts the
        // timer, and native delivery retires the runtime task.
        std::thread::sleep(super::SPAWN_RETRY_DELAY + std::time::Duration::from_millis(10));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !state.timer.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the timer never started"
            );
            std::thread::yield_now();
        }
        assert!(
            !isolated.delay_armed(),
            "the fallback delay stayed armed beside the native timer"
        );
        drop(wait);
        assert_eq!(
            isolated.parked_timers(),
            0,
            "a dropped wait left its deferred retry registered"
        );
        assert_eq!(
            isolated.delay_attempts(),
            1,
            "the fallback re-armed after the native timer took over"
        );
    }

    #[tokio::test]
    async fn a_dropped_wait_keeps_the_fallback_for_the_waits_that_remain() {
        // A dropping wait withdraws its deadline and reconciles: the
        // deadline check and the slot update are one critical
        // section, so a wait still parked keeps the fallback its
        // deadline relies on — an older reconcile can never retire
        // the arm a newer park just made on a stale empty snapshot.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut first = Box::pin(warm(&cancel));
        assert!(first.as_mut().poll(&mut cx).is_pending());
        let mut second = Box::pin(warm(&cancel));
        assert!(second.as_mut().poll(&mut cx).is_pending());
        assert_eq!(isolated.delay_attempts(), 1);
        assert!(isolated.delay_armed());
        // The first wait drops out: its deadline is withdrawn but the
        // second wait still parks behind the shared task.
        drop(first);
        assert_eq!(isolated.parked_timers(), 1);
        assert!(
            isolated.delay_armed(),
            "a dropped wait retired the fallback a parked wait still needs"
        );
        // The last wait out retires it.
        drop(second);
        assert_eq!(isolated.parked_timers(), 0);
        assert!(
            !isolated.delay_armed(),
            "the shared delay outlived the waits it served"
        );
    }

    #[tokio::test]
    async fn a_fired_fallback_marks_itself_spent_for_the_next_round() {
        // The shared task wakes its waiters before its `JoinHandle`
        // can report completion: a wait re-driven on that same wake
        // round must see the arm as spent or the deadline it re-parks
        // would wait on a fallback that already fired. Once the task
        // fires, the next due poll arms the successor the spent arm
        // left free.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let cancel = tokio_util::sync::CancellationToken::new();
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(&cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        assert_eq!(isolated.delay_attempts(), 1);
        assert!(isolated.delay_armed());
        // Drive the runtime until the armed task fires: its wake is
        // the only delivery the outage allows.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while isolated.delay_armed() {
            assert!(
                std::time::Instant::now() < deadline,
                "the armed fallback never fired"
            );
            tokio::task::yield_now().await;
        }
        // The deferred deadline has passed — the fired task delivered
        // the entry — and the next poll's due round arms the
        // successor the spent arm left free.
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            isolated.delay_attempts(),
            2,
            "a re-parked round did not arm a successor to the spent fallback"
        );
        assert!(isolated.delay_armed());
        drop(wait);
        assert!(!isolated.delay_armed());
    }

    #[test]
    fn a_stopped_runtime_hands_the_fallback_to_the_driving_runtime() {
        // The shared delay is one task per backlog, but a spawned
        // task suspends with the runtime that owns it: when the
        // runtime that armed the fallback returns from `block_on`,
        // its task can never fire again while its `JoinHandle` still
        // reports unfinished. A wait driven by another runtime must
        // hand the arm to a task its own runtime can drive — parking
        // behind the stalled task would strand it — and the stale
        // deadline the suspended wait left parked must not re-arm an
        // already-due fallback on every reconcile.
        let runtime_a = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        let isolated = isolate();
        let state = isolated.0;
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        // Leak the token: the parked wait outlives the block_on.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        // Park a wait on runtime A: its refused arm defers behind a
        // deadline and the shared fallback arms on A. Keep the wait
        // parked — and its deadline registered — after A suspends.
        let wait = {
            // Enter A's context for the park: the fallback arm
            // captures the runtime driving the wait.
            let _guard = runtime_a.enter();
            let mut wait = Box::pin(warm(cancel));
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            wait
        };
        assert_eq!(isolated.delay_attempts(), 1);
        assert!(isolated.delay_armed());
        let runtime_b = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        runtime_b.block_on(async {
            // Thread capacity returning mid-wait is the passage of
            // the outage, not a second request: a runtime task lifts
            // the pacer refusals so the round the handed-off fallback
            // re-drives can land the retry owner.
            tokio::spawn(async move {
                std::thread::sleep(std::time::Duration::from_millis(200));
                state.refuse_pacer_spawns.store(0, Ordering::SeqCst);
            });
            // A real-time watchdog bounds the wait: a stall fails
            // the test through cancellation instead of hanging.
            let cancel = tokio_util::sync::CancellationToken::new();
            let watchdog = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(15));
                watchdog.cancel();
            });
            warm(&cancel)
                .await
                .expect("the wait stayed parked behind a stopped runtime's fallback");
            assert!(
                isolated.delay_attempts() >= 2,
                "the fallback was never handed to the driving runtime"
            );
        });
        // The suspended wait drops after live: its reconcile sees the
        // native path and retires whatever arm remains.
        drop(wait);
    }

    #[test]
    fn a_drop_on_a_stopped_runtime_keeps_the_fallback_with_the_driver() {
        // The shared delay is armed on the runtime that drives a
        // pending wait — never on the context a reconcile happens to
        // run in. A wait dropped inside a runtime that already stopped
        // being driven must leave the arm with the parked wait's
        // driver: moving it would park that wait behind a task that
        // can never fire, and no deadline wake would resume its
        // retries when thread capacity returns.
        let isolated = isolate();
        let state = isolated.0;
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let runtime_a = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        // Leak the token: the parked wait outlives A's driving.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        // Park a wait inside A's context: the arm lands on A, which
        // is never driven again — no `block_on` ever runs it.
        let wait = {
            let _guard = runtime_a.enter();
            let mut wait = Box::pin(warm(cancel));
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            wait
        };
        assert_eq!(isolated.delay_attempts(), 1);
        assert!(isolated.delay_armed());
        let runtime_b = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        runtime_b.block_on(async {
            let cancel_b = tokio_util::sync::CancellationToken::new();
            let watchdog = cancel_b.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(15));
                watchdog.cancel();
            });
            let parked = tokio::spawn(async move { warm(&cancel_b).await });
            // B's wait must already own an active fallback before the
            // drop: the drop wakes it, so observing the owner only
            // after yielding could mistake B's re-poll reclaiming the
            // arm for the drop never having moved it.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while isolated.armed_driver() != Some(runtime_b.handle().id()) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the arm was never handed to the driving runtime"
                );
                tokio::task::yield_now().await;
            }
            // A's wait drops inside A's context — A still not driven
            // — while B's wait stays parked behind the shared task.
            {
                let _guard = runtime_a.enter();
                drop(wait);
            }
            // Check before yielding: B's woken task cannot re-poll
            // until this drive suspends, so the observed owner is the
            // one the drop left, not one a reclaim restored.
            assert_eq!(
                isolated.armed_driver(),
                Some(runtime_b.handle().id()),
                "a drop on a stopped runtime moved the fallback to a runtime that can never fire it"
            );
            assert!(
                isolated.delay_armed(),
                "a drop on a stopped runtime retired the fallback a parked wait needs"
            );
            // Thread capacity returning mid-wait is the passage of
            // the outage, not a second request: the fallback on B
            // fires the deadline, the round it re-drives lands a
            // pacer, and the pacer claims the scheduler slot in
            // place.
            tokio::spawn(async move {
                std::thread::sleep(std::time::Duration::from_millis(200));
                state.refuse_pacer_spawns.store(0, Ordering::SeqCst);
            });
            parked
                .await
                .expect("the parked wait's task never completed")
                .expect("the wait stayed parked behind a stranded fallback");
        });
    }

    #[test]
    fn a_wait_repolled_on_a_new_runtime_moves_the_fallback() {
        // The arm tracks the poll, not the round that parked the
        // deadline: a wait first polled on runtime A and re-driven on
        // runtime B while its deadline is still outstanding moves the
        // shared fallback to B — left armed on the runtime that
        // stopped, its deadline wake would never fire again.
        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let runtime_a = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        let runtime_b = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        // Leak the token: the parked wait outlives the drive rounds.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wait = Box::pin(warm(cancel));
        {
            let _guard = runtime_a.enter();
            assert!(wait.as_mut().poll(&mut cx).is_pending());
        }
        assert_eq!(
            isolated.armed_driver(),
            Some(runtime_a.handle().id()),
            "the first poll did not arm the fallback on its driving runtime"
        );
        // Re-driven on B before its deadline passes: the arm follows
        // the poll, not the round that parked the deadline.
        {
            let _guard = runtime_b.enter();
            assert!(wait.as_mut().poll(&mut cx).is_pending());
        }
        assert_eq!(
            isolated.armed_driver(),
            Some(runtime_b.handle().id()),
            "a re-poll on a new runtime left the fallback with the stopped one"
        );
        drop(wait);
        assert!(
            !isolated.delay_armed(),
            "a dropped wait left the shared delay armed"
        );
    }

    #[test]
    fn a_dropped_delay_owner_wakes_a_driven_wait_to_take_the_fallback() {
        // Deadline order is not runtime order: the earliest parked
        // deadline can belong to a wait on a runtime that already
        // stopped, while another wait sits parked on a live one and
        // the shared delay is armed on a third. Dropping the wait
        // that owned the armed runtime must not hand the fallback to
        // the earliest deadline's stopped driver — the wake lets the
        // driven wait take the arm instead, so its retry wake still
        // lands once thread capacity returns.
        let isolated = isolate();
        let state = isolated.0;
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let runtime_a = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        let runtime_c = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        // Leak the token: the parked waits outlive their contexts.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        // The earliest deadline parks on A — a runtime that is never
        // driven again, so a task armed on it can never fire.
        let _wait_a = {
            let _guard = runtime_a.enter();
            let mut wait = Box::pin(warm(cancel));
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            wait
        };
        let runtime_b = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        runtime_b.block_on(async {
            let cancel_b = tokio_util::sync::CancellationToken::new();
            let watchdog = cancel_b.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(15));
                watchdog.cancel();
            });
            let parked = tokio::spawn(async move { warm(&cancel_b).await });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            // B's wait parks and takes the arm to the runtime driving
            // it.
            while isolated.delay_attempts() < 2 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the arm was never handed to the driving runtime"
                );
                tokio::task::yield_now().await;
            }
            // A third wait parks on C — the arm follows the driver
            // that ran its poll.
            let wait_c = {
                let _guard = runtime_c.enter();
                let mut wait = Box::pin(warm(cancel));
                assert!(wait.as_mut().poll(&mut cx).is_pending());
                wait
            };
            assert_eq!(
                isolated.armed_driver(),
                Some(runtime_c.handle().id()),
                "the fallback did not follow the last driving poll"
            );
            // Dropping C's last wait must not send the arm to the
            // earliest deadline's stopped driver on A: the wake lets
            // B's parked wait re-take it.
            drop(wait_c);
            while isolated.armed_driver() != Some(runtime_b.handle().id()) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the fallback never reached the driven runtime"
                );
                tokio::task::yield_now().await;
            }
            assert!(isolated.delay_armed());
            // Thread capacity returning mid-wait is the passage of
            // the outage, not a second request: the fallback on B
            // fires the deadline, the round it re-drives lands a
            // pacer, and the pacer claims the scheduler slot in
            // place.
            tokio::spawn(async move {
                std::thread::sleep(std::time::Duration::from_millis(200));
                state.refuse_pacer_spawns.store(0, Ordering::SeqCst);
            });
            parked
                .await
                .expect("the parked wait's task never completed")
                .expect("the wait stayed parked behind a stranded fallback");
        });
    }

    #[test]
    fn a_dropped_fallback_owner_hands_off_past_a_stale_driver_record() {
        // A parked wait's record says where it last polled, not that
        // its runtime still runs: two waits park on the runtime that
        // owns the fallback, that runtime is never driven again, and
        // dropping one wait must not let the other's stale record
        // stand in for a live owner — the drop hands ownership off so
        // the wait parked on a live runtime takes the arm.
        let isolated = isolate();
        let state = isolated.0;
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);
        let runtime_a = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        let runtime_b = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        // Leak the token: the parked waits outlive their contexts.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        runtime_b.block_on(async {
            let cancel_b = tokio_util::sync::CancellationToken::new();
            let watchdog = cancel_b.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(15));
                watchdog.cancel();
            });
            let parked = tokio::spawn(async move { warm(&cancel_b).await });
            // B's wait parks first and arms the fallback on B.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while isolated.delay_attempts() < 1 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the live runtime's wait never armed the fallback"
                );
                tokio::task::yield_now().await;
            }
            // Two waits park on A — the arm follows the last driver —
            // and A is never driven again.
            let wait_a1 = {
                let _guard = runtime_a.enter();
                let mut wait = Box::pin(warm(cancel));
                assert!(wait.as_mut().poll(&mut cx).is_pending());
                wait
            };
            let _wait_a2 = {
                let _guard = runtime_a.enter();
                let mut wait = Box::pin(warm(cancel));
                assert!(wait.as_mut().poll(&mut cx).is_pending());
                wait
            };
            assert_eq!(isolated.delay_attempts(), 2);
            assert_eq!(
                isolated.armed_driver(),
                Some(runtime_a.handle().id()),
                "the fallback did not follow the last driving poll"
            );
            // Dropping one of A's waits leaves the other parked on the
            // stopped runtime: its stale record must not block the
            // handoff — the wake lets B's wait re-take the arm.
            {
                let _guard = runtime_a.enter();
                drop(wait_a1);
            }
            while isolated.delay_attempts() < 3 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the fallback never reached the driven runtime"
                );
                tokio::task::yield_now().await;
            }
            assert_eq!(
                isolated.armed_driver(),
                Some(runtime_b.handle().id()),
                "the drop-triggered handoff did not move the fallback"
            );
            // Thread capacity returning mid-wait is the passage of
            // the outage, not a second request: the fallback on B
            // fires the deadline, the round it re-drives lands a
            // pacer, and the pacer claims the scheduler slot in
            // place.
            tokio::spawn(async move {
                std::thread::sleep(std::time::Duration::from_millis(200));
                state.refuse_pacer_spawns.store(0, Ordering::SeqCst);
            });
            parked
                .await
                .expect("the parked wait's task never completed")
                .expect("the wait stayed parked behind a stranded fallback");
        });
    }

    #[test]
    fn a_handoff_requested_mid_round_still_delivers() {
        // A drop that lands while a handoff round is still notifying
        // waiters must not be swallowed by the in-flight round: the
        // wait that already handled its notification re-parks, and
        // without the recorded request it would stay parked behind an
        // arm whose owner just left. The dropped wait's handoff is
        // delivered in another round once the active one finishes.
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Wake, Waker};

        let isolated = isolate();
        let state = isolated.0;
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);

        type WarmFuture = std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<(), crate::api::Error>> + Send>,
        >;

        // Re-polls its own wait inside `wake` like an inline executor
        // — and once drops a victim wait mid-round: the nested
        // reconcile must record the handoff it cannot deliver itself.
        struct Round {
            own: Mutex<Option<WarmFuture>>,
            victim: Mutex<Option<WarmFuture>>,
            wakes: std::sync::atomic::AtomicU32,
        }

        impl Wake for Round {
            fn wake(self: Arc<Self>) {
                self.wakes.fetch_add(1, Ordering::SeqCst);
                let victim = self.victim.lock().expect("round victim poisoned").take();
                drop(victim);
                let taken = self.own.lock().expect("round slot poisoned").take();
                if let Some(mut fut) = taken {
                    let waker = Waker::from(self.clone());
                    let mut cx = Context::from_waker(&waker);
                    if fut.as_mut().poll(&mut cx).is_pending() {
                        let mut slot = self.own.lock().expect("round slot poisoned");
                        if slot.is_none() {
                            *slot = Some(fut);
                        }
                    }
                }
            }
        }

        // Leak the token: the futures stored in the wakers must be
        // `'static`.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let noop = futures_util::task::noop_waker();
        let mut noop_cx = std::task::Context::from_waker(&noop);
        // The victim parks on a runtime so the fallback arm exists;
        // its driver is never driven again.
        let runtime_a = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime without time failed to build");
        let victim = {
            let _guard = runtime_a.enter();
            let mut wait = Box::pin(warm(cancel));
            assert!(wait.as_mut().poll(&mut noop_cx).is_pending());
            wait
        };
        let first = Arc::new(Round {
            own: Mutex::new(None),
            victim: Mutex::new(None),
            wakes: std::sync::atomic::AtomicU32::new(0),
        });
        let second = Arc::new(Round {
            own: Mutex::new(None),
            victim: Mutex::new(None),
            wakes: std::sync::atomic::AtomicU32::new(0),
        });
        let mut wait_first = Box::pin(warm(cancel));
        let waker_first = Waker::from(first.clone());
        let mut cx_first = Context::from_waker(&waker_first);
        assert!(wait_first.as_mut().poll(&mut cx_first).is_pending());
        *first.own.lock().expect("round slot poisoned") = Some(wait_first);
        let mut wait_second = Box::pin(warm(cancel));
        let waker_second = Waker::from(second.clone());
        let mut cx_second = Context::from_waker(&waker_second);
        assert!(wait_second.as_mut().poll(&mut cx_second).is_pending());
        *second.own.lock().expect("round slot poisoned") = Some(wait_second);
        // The trigger's drop drives a round that wakes `first` before
        // `second`: the nested victim drop requests a handoff the
        // active round cannot deliver, so the driver must run another
        // round that reaches `second` even though it already re-parked.
        let mut trigger = Box::pin(warm(cancel));
        assert!(trigger.as_mut().poll(&mut noop_cx).is_pending());
        // Arm the mid-round drop only now: the setup polls' own
        // claim-release wakes already fired `first`'s waker, and an
        // earlier victim would have dropped outside any round.
        *first.victim.lock().expect("round victim poisoned") = Some(victim);
        let first_before = first.wakes.load(Ordering::SeqCst);
        let second_before = second.wakes.load(Ordering::SeqCst);
        drop(trigger);
        assert_eq!(
            first.wakes.load(Ordering::SeqCst) - first_before,
            2,
            "the mid-round handoff request never delivered a second round"
        );
        assert_eq!(
            second.wakes.load(Ordering::SeqCst) - second_before,
            2,
            "a wait that already handled its notification was left parked"
        );
        assert_eq!(
            state.rearm.load(Ordering::SeqCst),
            super::REARM_IDLE,
            "a handoff request was left recorded with no driver"
        );
    }

    #[test]
    fn a_poll_outside_a_runtime_never_wakes_the_polling_wait() {
        // A wait polled outside tokio passes no runtime to the
        // reconcile — it can neither host the arm nor prove another
        // runtime's liveness — and it must not get a wake round: the
        // round would wake this wait's own waker while it is still
        // registering, and an executor that queues those wakes would
        // re-poll it immediately, spinning the wait against its own
        // retry deadline.
        use std::sync::Arc;
        use std::task::{Context, Wake, Waker};

        let isolated = isolate();
        isolated.refuse_scheduler_spawns(u32::MAX);
        isolated.refuse_pacer_spawns(u32::MAX);
        isolated.refuse_timer_spawns(u32::MAX);

        struct Counting(std::sync::atomic::AtomicU32);

        impl Wake for Counting {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let counting = Arc::new(Counting(std::sync::atomic::AtomicU32::new(0)));
        let waker = Waker::from(counting.clone());
        let mut cx = Context::from_waker(&waker);
        // Leak the token: the parked wait outlives the checks.
        let cancel = Box::leak(Box::new(tokio_util::sync::CancellationToken::new()));
        let mut wait = Box::pin(warm(cancel));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // The first poll's own claim releases may wake the parked set;
        // every later pre-deadline poll must add no wake at all.
        let base = counting.0.load(Ordering::SeqCst);
        for _ in 0..4 {
            assert!(wait.as_mut().poll(&mut cx).is_pending());
            assert_eq!(
                counting.0.load(Ordering::SeqCst),
                base,
                "a non-tokio poll woke the wait it was still parking"
            );
        }
    }
}
