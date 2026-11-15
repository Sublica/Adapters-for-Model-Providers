//! Model-directory freshness regressions: TTL expiry, cold-start reads
//! that never touch the network, and caller-driven single-flight refresh
//! that keeps serving the previous snapshot while discovery is pending.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use a4mp::catalog::{CatalogFreshness, ModelCatalogCache};
use a4mp::*;
use common::{MockTransport, Response};

fn model(id: &str) -> ModelInfo {
    ModelInfo {
        id: id.to_owned(),
        ..Default::default()
    }
}

fn client() -> (Client, MockTransport) {
    let transport = MockTransport::new();
    let client = Client::new(
        Catalog::default(),
        Arc::new(transport.clone()),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(
            common::run_token("api-key"),
        )))),
    );
    (client, transport)
}

fn seed(cache: &ModelCatalogCache, t0: SystemTime, ids: &[&str]) {
    let claim = cache.try_claim_refresh(t0).expect("empty cache claimable");
    assert!(claim.complete(ids.iter().map(|id| model(id)).collect(), t0));
}

#[test]
fn ttl_boundary_marks_a_snapshot_stale() {
    let cache = ModelCatalogCache::new(Duration::from_secs(10));
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    seed(&cache, t0, &["alpha"]);

    let young = cache.snapshot(t0 + Duration::from_secs(9));
    assert_eq!(young.freshness(), CatalogFreshness::Fresh);
    assert_eq!(young.age(), Some(Duration::from_secs(9)));
    assert!(young.is_fresh());
    assert!(!young.is_stale());
    assert!(!young.needs_refresh());
    assert!(!cache.is_stale(t0 + Duration::from_secs(9)));

    // At the TTL boundary the snapshot has expired, but its contents are
    // still readable: expiry decides refresh, not read availability.
    let expired = cache.snapshot(t0 + Duration::from_secs(10));
    assert_eq!(expired.freshness(), CatalogFreshness::Stale);
    assert_eq!(expired.age(), Some(Duration::from_secs(10)));
    assert!(expired.is_stale());
    assert!(expired.needs_refresh());
    assert_eq!(expired.models()[0].id, "alpha");
    assert!(cache.is_stale(t0 + Duration::from_secs(10)));

    // A backwards wall-clock jump must not panic or turn the snapshot
    // stale; age is clamped to zero.
    let backwards = cache.snapshot(t0 - Duration::from_secs(60));
    assert_eq!(backwards.freshness(), CatalogFreshness::Fresh);
    assert_eq!(backwards.age(), Some(Duration::ZERO));
}

#[test]
fn zero_ttl_expires_immediately() {
    let cache = ModelCatalogCache::new(Duration::ZERO);
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(42);
    seed(&cache, t0, &["alpha"]);

    assert_eq!(
        cache.snapshot(t0).freshness(),
        CatalogFreshness::Stale,
        "a zero TTL must not keep a snapshot fresh at its own timestamp"
    );
    assert!(cache.needs_refresh(t0));
}

#[test]
fn cold_start_is_empty_and_needs_refresh_without_expiring() {
    let cache = ModelCatalogCache::new(Duration::from_secs(60));
    let now = SystemTime::now();
    let snapshot = cache.snapshot(now);

    assert_eq!(snapshot.freshness(), CatalogFreshness::Empty);
    assert!(snapshot.is_empty());
    assert!(snapshot.models().is_empty());
    assert_eq!(snapshot.len(), 0);
    assert_eq!(snapshot.fetched_at(), None);
    assert_eq!(snapshot.age(), None);
    assert!(
        !snapshot.is_stale(),
        "nothing was fetched, so nothing expired"
    );
    assert!(snapshot.needs_refresh());
    assert!(cache.needs_refresh(now));
}

#[test]
fn a_successful_empty_listing_is_a_fresh_snapshot_not_a_cold_cache() {
    let cache = ModelCatalogCache::new(Duration::from_secs(60));
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(7);
    let claim = cache.try_claim_refresh(t0).unwrap();
    assert!(claim.complete(Vec::new(), t0));

    let snapshot = cache.snapshot(t0);
    assert_eq!(snapshot.freshness(), CatalogFreshness::Fresh);
    assert!(snapshot.is_empty());
    assert_eq!(snapshot.fetched_at(), Some(t0));
    assert!(!snapshot.needs_refresh());
}

#[test]
fn a_fresh_snapshot_is_not_refreshable() {
    let cache = ModelCatalogCache::new(Duration::from_secs(60));
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
    seed(&cache, t0, &["alpha"]);

    assert!(
        cache
            .try_claim_refresh(t0 + Duration::from_secs(59))
            .is_none()
    );
    assert!(
        cache
            .try_claim_refresh(t0 + Duration::from_secs(60))
            .is_some()
    );
}

#[test]
fn readers_keep_the_stale_snapshot_while_a_refresh_is_in_flight() {
    let cache = ModelCatalogCache::new(Duration::from_secs(30));
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(500);
    seed(&cache, t0, &["old-model"]);

    let now = t0 + Duration::from_secs(31);
    let claim = cache.try_claim_refresh(now).expect("stale cache claimable");

    // Discovery is still pending: reads must not wait and must not lose
    // the previous directory.
    let during = cache.snapshot(now);
    assert_eq!(during.freshness(), CatalogFreshness::Stale);
    assert_eq!(during.models().len(), 1);
    assert_eq!(during.models()[0].id, "old-model");

    // One in-flight refresh is enough for every concurrent reader.
    assert!(cache.try_claim_refresh(now).is_none());

    assert!(claim.complete(vec![model("new-model")], now));
    let after = cache.snapshot(now);
    assert_eq!(after.freshness(), CatalogFreshness::Fresh);
    assert_eq!(after.models()[0].id, "new-model");
    assert_eq!(after.age(), Some(Duration::ZERO));
    assert_eq!(
        cache.try_claim_refresh(now).map(|_| ()),
        None,
        "the completed snapshot is fresh"
    );
}

#[test]
fn dropping_or_abandoning_a_claim_keeps_the_old_snapshot_and_frees_the_slot() {
    let cache = ModelCatalogCache::new(Duration::from_secs(30));
    let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(900);
    seed(&cache, t0, &["old-model"]);

    let now = t0 + Duration::from_secs(31);
    let claim = cache.try_claim_refresh(now).unwrap();
    drop(claim);
    assert!(cache.try_claim_refresh(now).is_some());

    let claim = cache.try_claim_refresh(now).unwrap();
    claim.abandon();
    let snapshot = cache.snapshot(now);
    assert_eq!(snapshot.freshness(), CatalogFreshness::Stale);
    assert_eq!(snapshot.models()[0].id, "old-model");
    assert!(cache.try_claim_refresh(now).is_some());
}

#[tokio::test]
async fn an_in_flight_discovery_never_blocks_a_cold_read() {
    /// A transport whose request never settles: if a snapshot read touched
    /// the network it would hang this test.
    #[derive(Clone, Default)]
    struct PendingTransport {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Transport for PendingTransport {
        async fn send(
            &self,
            _req: HttpRequest,
            _ctrl: &RequestControl,
        ) -> Result<HttpResponse, TransportError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending().await
        }

        async fn send_stream(
            &self,
            _req: HttpRequest,
            _ctrl: &RequestControl,
        ) -> Result<StreamingResponse, TransportError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending().await
        }
    }

    let transport = PendingTransport::default();
    let calls = Arc::clone(&transport.calls);
    let client = Client::new(
        Catalog::default(),
        Arc::new(transport),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(
            common::run_token("api-key"),
        )))),
    );
    let adapter = client
        .bind_provider("deepseek", None, None, AuthKind::ApiKey)
        .unwrap();

    let cache = ModelCatalogCache::new(Duration::from_secs(60));
    let discovery = tokio::spawn(async move { adapter.models(&RequestControl::default()).await });
    tokio::task::yield_now().await;
    assert!(
        !discovery.is_finished(),
        "discovery should still be pending"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // This is a synchronous local read. It completes while discovery is
    // blocked in its provider request and starts no request of its own.
    let snapshot = cache.snapshot(SystemTime::now());
    assert_eq!(snapshot.freshness(), CatalogFreshness::Empty);
    assert!(snapshot.models().is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    discovery.abort();
}

#[tokio::test]
async fn real_discovery_populates_the_cache_only_after_a_claim() {
    let (client, transport) = client();
    transport.push(Response::Json(
        200,
        serde_json::json!({"object": "list", "data": [
            {"id": "deepseek-chat", "object": "model", "owned_by": "deepseek"},
            {"id": "deepseek-reasoner", "object": "model", "owned_by": "deepseek"},
        ]}),
    ));

    let adapter = client
        .bind_provider("deepseek", None, None, AuthKind::ApiKey)
        .unwrap();
    let cache = ModelCatalogCache::new(Duration::from_secs(300));

    let cold = cache.snapshot(SystemTime::now());
    assert!(cold.is_empty());
    assert!(transport.recorded().is_empty(), "cold read made a request");

    let claim = cache
        .try_claim_refresh(SystemTime::now())
        .expect("cold cache claimable");
    let models = adapter.models(&RequestControl::default()).await.unwrap();
    assert_eq!(models.len(), 2);
    assert!(claim.complete(models, SystemTime::now()));

    let warm = cache.snapshot(SystemTime::now());
    assert!(warm.is_fresh());
    assert_eq!(warm.len(), 2);
    assert_eq!(warm.models()[0].id, "deepseek-chat");
    assert_eq!(transport.recorded().len(), 1);
}

#[test]
fn cache_handles_and_snapshots_are_shareable_across_tasks() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ModelCatalogCache>();
    assert_send_sync::<ModelCatalogSnapshot>();
}
