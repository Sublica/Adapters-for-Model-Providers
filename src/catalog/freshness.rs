//! Cached model-directory snapshots with explicit freshness.
//!
//! [`Catalog`](super::Catalog) is static provider data. A *model*
//! directory is different: it is live account state discovered through
//! [`Adapter::models`](crate::api::Adapter::models), and a host often
//! wants to cache it so startup does not wait on a provider. This module
//! owns that cache and the expiry decision. It performs no I/O and holds
//! no runtime: reading a snapshot is a local lookup, so a cold start
//! returns [`CatalogFreshness::Empty`] immediately. The host decides
//! whether and when to start discovery.
//!
//! Refresh is caller-driven and single-flight. A caller that sees an
//! empty or stale snapshot calls [`ModelCatalogCache::try_claim_refresh`];
//! exactly one caller receives a [`RefreshClaim`], performs the discovery
//! outside this cache, and reports the result with
//! [`RefreshClaim::complete`]. Readers keep receiving the previous
//! snapshot (marked stale) for the whole refresh, so latency at the
//! provider never becomes read latency. A dropped claim releases the slot
//! and leaves the previous snapshot intact.

use std::fmt;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, SystemTime};

use crate::api::ModelInfo;

/// Freshness of the cached model directory at a point in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CatalogFreshness {
    /// Nothing has been discovered yet (cold start), or the cache was
    /// created without a successful discovery.
    Empty,
    /// A successful discovery is cached and is younger than the TTL.
    Fresh,
    /// A successful discovery is cached but has reached or passed the
    /// TTL. Its contents remain readable while a refresh is in flight.
    Stale,
}

impl CatalogFreshness {
    /// Whether a snapshot is within its TTL.
    pub fn is_fresh(self) -> bool {
        matches!(self, Self::Fresh)
    }

    /// Whether a snapshot exists but has outlived its TTL. `Empty` is not
    /// stale; it has never been fetched. Use [`Self::needs_refresh`] for
    /// the condition that starts discovery.
    pub fn is_stale(self) -> bool {
        matches!(self, Self::Stale)
    }

    /// Whether discovery should run: `Empty` and `Stale` both do.
    pub fn needs_refresh(self) -> bool {
        !self.is_fresh()
    }
}

/// An immutable view of the cached model directory.
///
/// Snapshots clone the model list handle, not the model entries, and stay
/// valid after the cache moves on. `fetched_at`/`age` are `None` exactly
/// when the cache is [`CatalogFreshness::Empty`].
#[derive(Clone, Debug)]
pub struct ModelCatalogSnapshot {
    models: Arc<[ModelInfo]>,
    fetched_at: Option<SystemTime>,
    age: Option<Duration>,
    freshness: CatalogFreshness,
}

impl ModelCatalogSnapshot {
    /// Models in the snapshot, in discovery order.
    pub fn models(&self) -> &[ModelInfo] {
        &self.models
    }

    /// Number of cached models.
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Whether the snapshot contains no models. A successful discovery
    /// that returned no models is still a snapshot (fresh with
    /// `fetched_at` set), not a cold cache.
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// When the cached discovery completed, or `None` while cold.
    pub fn fetched_at(&self) -> Option<SystemTime> {
        self.fetched_at
    }

    /// Wall-clock age of the snapshot, clamped to zero if the clock moved
    /// backwards. `None` while cold.
    pub fn age(&self) -> Option<Duration> {
        self.age
    }

    /// Freshness at the time this snapshot was read.
    pub fn freshness(&self) -> CatalogFreshness {
        self.freshness
    }

    /// Whether the snapshot is within its TTL.
    pub fn is_fresh(&self) -> bool {
        self.freshness.is_fresh()
    }

    /// Whether the snapshot exists but has outlived its TTL.
    pub fn is_stale(&self) -> bool {
        self.freshness.is_stale()
    }

    /// Whether discovery should run for this snapshot.
    pub fn needs_refresh(&self) -> bool {
        self.freshness.needs_refresh()
    }
}

#[derive(Debug)]
struct Stored {
    models: Arc<[ModelInfo]>,
    fetched_at: SystemTime,
}

#[derive(Default)]
struct CacheState {
    stored: Option<Stored>,
    /// Monotonic id handed to the one in-flight refresh, if any.
    next_claim: u64,
    in_flight: Option<u64>,
}

struct CacheInner {
    ttl: Duration,
    state: RwLock<CacheState>,
}

/// A cached model directory with TTL-based expiry and single-flight,
/// caller-driven refresh.
///
/// The handle is cheap to clone (an `Arc` internally), so every task that
/// serves reads can hold one. No method on this type performs network
/// I/O, awaits, or holds a lock across an `.await`.
///
/// TTL semantics: a snapshot read at exactly `fetched_at + ttl` is
/// [`CatalogFreshness::Stale`], and a zero TTL makes every stored
/// snapshot immediately stale. A clock that jumps backwards yields an age
/// of zero instead of panicking.
#[derive(Clone)]
pub struct ModelCatalogCache {
    inner: Arc<CacheInner>,
}

impl fmt::Debug for ModelCatalogCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.read_state();
        f.debug_struct("ModelCatalogCache")
            .field("ttl", &self.inner.ttl)
            .field(
                "models",
                &state.stored.as_ref().map_or(0, |s| s.models.len()),
            )
            .field("fetched_at", &state.stored.as_ref().map(|s| s.fetched_at))
            .field("refresh_in_flight", &state.in_flight.is_some())
            .finish()
    }
}

impl ModelCatalogCache {
    /// Create an empty cache whose snapshots expire after `ttl`.
    pub fn new(ttl: Duration) -> Self {
        Self {
            inner: Arc::new(CacheInner {
                ttl,
                state: RwLock::new(CacheState::default()),
            }),
        }
    }

    /// The configured time-to-live, measured from `fetched_at`.
    pub fn ttl(&self) -> Duration {
        self.inner.ttl
    }

    /// Read the cache without waiting for discovery.
    ///
    /// This is a local read: it never starts a request and never blocks
    /// on one. On cold start it returns an empty snapshot with
    /// [`CatalogFreshness::Empty`].
    pub fn snapshot(&self, now: SystemTime) -> ModelCatalogSnapshot {
        let state = self.read_state();
        snapshot_of(&state, self.inner.ttl, now)
    }

    /// Freshness of the cache at `now`, without materializing a snapshot.
    pub fn freshness(&self, now: SystemTime) -> CatalogFreshness {
        let state = self.read_state();
        freshness_of(&state, self.inner.ttl, now)
    }

    /// Whether the cache holds a snapshot that has outlived its TTL.
    pub fn is_stale(&self, now: SystemTime) -> bool {
        self.freshness(now).is_stale()
    }

    /// Whether discovery should run: the cache is empty or stale.
    pub fn needs_refresh(&self, now: SystemTime) -> bool {
        self.freshness(now).needs_refresh()
    }

    /// Try to become the one caller responsible for discovery.
    ///
    /// Returns `None` when the snapshot is fresh or another refresh is
    /// already in flight. A returned [`RefreshClaim`] must be completed
    /// with the discovery result or dropped/abandoned; dropping releases
    /// the slot and keeps the previous snapshot (stale-while-error).
    ///
    /// This call only reserves the slot. It does not perform discovery, so
    /// it is safe to call on a latency-sensitive path.
    pub fn try_claim_refresh(&self, now: SystemTime) -> Option<RefreshClaim> {
        let mut state = self.write_state();
        if state.in_flight.is_some() {
            return None;
        }
        if !freshness_of(&state, self.inner.ttl, now).needs_refresh() {
            return None;
        }
        state.next_claim = state.next_claim.wrapping_add(1);
        let id = state.next_claim;
        state.in_flight = Some(id);
        Some(RefreshClaim {
            cache: self.clone(),
            id,
        })
    }

    fn complete(&self, id: u64, models: Vec<ModelInfo>, fetched_at: SystemTime) -> bool {
        let mut state = self.write_state();
        if state.in_flight != Some(id) {
            return false;
        }
        state.stored = Some(Stored {
            models: Arc::from(models),
            fetched_at,
        });
        state.in_flight = None;
        true
    }

    fn release(&self, id: u64) {
        let mut state = self.write_state();
        if state.in_flight == Some(id) {
            state.in_flight = None;
        }
    }

    fn read_state(&self) -> RwLockReadGuard<'_, CacheState> {
        self.inner
            .state
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write_state(&self) -> RwLockWriteGuard<'_, CacheState> {
        self.inner
            .state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Exclusive permission to refresh one [`ModelCatalogCache`].
///
/// The claim carries the cache handle, so it can be moved into the task
/// that performs discovery. Exactly one claim exists per cache at a time.
/// Finishing the refresh stores the new snapshot; abandoning it (explicitly
/// or by dropping) leaves the old snapshot readable and frees the slot.
pub struct RefreshClaim {
    cache: ModelCatalogCache,
    id: u64,
}

impl RefreshClaim {
    /// Store a successful discovery and make it the current snapshot.
    ///
    /// Returns `false` only if the claim was already released; conflicts
    /// are impossible while the claim is alive because the cache allows a
    /// single in-flight refresh.
    pub fn complete(self, models: Vec<ModelInfo>, fetched_at: SystemTime) -> bool {
        self.cache.complete(self.id, models, fetched_at)
    }

    /// Give up the refresh without replacing the current snapshot.
    ///
    /// The previous snapshot (possibly stale) stays readable and the next
    /// caller may claim a new refresh.
    pub fn abandon(self) {
        self.cache.release(self.id);
    }
}

impl fmt::Debug for RefreshClaim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefreshClaim")
            .field("id", &self.id)
            .field("ttl", &self.cache.inner.ttl)
            .finish()
    }
}

impl Drop for RefreshClaim {
    fn drop(&mut self) {
        // Completing a claim clears the slot first, so this is a no-op
        // after a successful `complete`; it only matters when the discovery
        // future is dropped or panics.
        self.cache.release(self.id);
    }
}

fn freshness_of(state: &CacheState, ttl: Duration, now: SystemTime) -> CatalogFreshness {
    match &state.stored {
        None => CatalogFreshness::Empty,
        Some(stored) => {
            let age = now
                .duration_since(stored.fetched_at)
                .unwrap_or(Duration::ZERO);
            if age < ttl {
                CatalogFreshness::Fresh
            } else {
                CatalogFreshness::Stale
            }
        }
    }
}

fn snapshot_of(state: &CacheState, ttl: Duration, now: SystemTime) -> ModelCatalogSnapshot {
    match &state.stored {
        None => ModelCatalogSnapshot {
            models: Arc::from(Vec::<ModelInfo>::new()),
            fetched_at: None,
            age: None,
            freshness: CatalogFreshness::Empty,
        },
        Some(stored) => {
            let age = now
                .duration_since(stored.fetched_at)
                .unwrap_or(Duration::ZERO);
            ModelCatalogSnapshot {
                models: Arc::clone(&stored.models),
                fetched_at: Some(stored.fetched_at),
                age: Some(age),
                freshness: if age < ttl {
                    CatalogFreshness::Fresh
                } else {
                    CatalogFreshness::Stale
                },
            }
        }
    }
}
