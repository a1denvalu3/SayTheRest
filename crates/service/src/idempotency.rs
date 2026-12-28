use axum::{
    body::{Body, to_bytes},
    extract::State,
    http::{HeaderName, HeaderValue, Method, Request, StatusCode, header},
    middleware::Next,
    response::Response,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const MAX_KEY_LEN: usize = 128;
const MAX_ENTRIES: usize = 512;
const ENTRY_TTL: Duration = Duration::from_secs(600);
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

pub static IDEMPOTENCY_KEY_HEADER: HeaderName = HeaderName::from_static("idempotency-key");
pub static IDEMPOTENCY_REPLAYED_HEADER: HeaderName = HeaderName::from_static("idempotency-replayed");

#[derive(Clone, Debug)]
pub struct AuthPrincipal(pub String);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CompositeKey {
    principal: String,
    method: String,
    path_and_query: String,
    key: String,
}

#[derive(Clone)]
struct CachedResponse {
    request_hash: [u8; 32],
    status: StatusCode,
    content_type: Option<HeaderValue>,
    body: Vec<u8>,
    created_at: Instant,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<CompositeKey, CachedResponse>,
    order: VecDeque<CompositeKey>,
}

#[derive(Clone, Default)]
pub struct IdempotencyStore {
    inner: Arc<Mutex<Inner>>,
}

enum Lookup {
    Miss,
    Hit(CachedResponse),
    Conflict,
}

impl IdempotencyStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn prune_expired(inner: &mut Inner, now: Instant) {
        while let Some(front) = inner.order.front() {
            let expired = inner
                .entries
                .get(front)
                .is_none_or(|entry| now.saturating_duration_since(entry.created_at) >= ENTRY_TTL);
            if expired {
                if let Some(key) = inner.order.pop_front() {
                    inner.entries.remove(&key);
                }
            } else {
                break;
            }
        }
    }

    fn lookup(&self, key: &CompositeKey, request_hash: &[u8; 32]) -> Lookup {
        let mut inner = self.inner.lock().unwrap();
        let now = Instant::now();
        Self::prune_expired(&mut inner, now);
        match inner.entries.get(key) {
            None => Lookup::Miss,
            Some(entry) if &entry.request_hash == request_hash => Lookup::Hit(entry.clone()),
            Some(_) => Lookup::Conflict,
        }
    }

    fn store(&self, key: CompositeKey, entry: CachedResponse) {
        if entry.status.is_server_error() || entry.body.len() > MAX_BODY_BYTES {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        let now = Instant::now();
        Self::prune_expired(&mut inner, now);
        while inner.entries.len() >= MAX_ENTRIES {
            let Some(oldest) = inner.order.pop_front() else {
                break;
            };
            inner.entries.remove(&oldest);
        }
        if !inner.entries.contains_key(&key) {
            inner.order.push_back(key.clone());
        }
        inner.entries.insert(key, entry);
    }
}

fn validate_key(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Idempotency-Key header must not be empty");
    }
    if trimmed.len() > MAX_KEY_LEN {
        return Err("Idempotency-Key header exceeds 128 characters");
    }
    if !trimmed.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("Idempotency-Key header must contain printable ASCII characters without spaces");
    }
    Ok(trimmed.to_owned())
}

fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

pub async fn middleware(
    State(store): State<IdempotencyStore>,
    request: Request<Body>,
    next: Next,
) -> Result<Response, (StatusCode, String)> {
    let method = request.method().clone();
    if !matches!(
        method,
        Method::POST | Method::PATCH | Method::PUT | Method::DELETE
    ) {
        return Ok(next.run(request).await);
    }
    let Some(raw_header) = request.headers().get(&IDEMPOTENCY_KEY_HEADER) else {
        return Ok(next.run(request).await);
    };
    let raw_key = raw_header.to_str().map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            "Idempotency-Key header must be valid ASCII".into(),
        )
    })?;
    let key = validate_key(raw_key).map_err(|msg| (StatusCode::BAD_REQUEST, msg.into()))?;

    let principal = request
        .extensions()
        .get::<AuthPrincipal>()
        .map(|p| p.0.clone())
        .unwrap_or_else(|| "anonymous".into());
    let path_and_query = request
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| request.uri().path().to_owned());

    let (parts, body) = request.into_parts();
    let body_bytes = to_bytes(body, MAX_BODY_BYTES).await.map_err(|_| {
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "request payload exceeds idempotency buffer limit".into(),
        )
    })?;
    let request_hash = hash_bytes(&body_bytes);
    let composite = CompositeKey {
        principal,
        method: method.as_str().to_owned(),
        path_and_query,
        key,
    };

    match store.lookup(&composite, &request_hash) {
        Lookup::Hit(cached) => {
            let mut builder = Response::builder()
                .status(cached.status)
                .header(&IDEMPOTENCY_REPLAYED_HEADER, HeaderValue::from_static("true"));
            if let Some(content_type) = cached.content_type {
                builder = builder.header(header::CONTENT_TYPE, content_type);
            }
            return builder
                .body(Body::from(cached.body))
                .map_err(|err| (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()));
        }
        Lookup::Conflict => {
            return Err((
                StatusCode::CONFLICT,
                "Idempotency-Key was already used with a different request payload".into(),
            ));
        }
        Lookup::Miss => {}
    }

    let rebuilt = Request::from_parts(parts, Body::from(body_bytes));
    let response = next.run(rebuilt).await;
    let status = response.status();
    let content_type = response.headers().get(header::CONTENT_TYPE).cloned();
    let (res_parts, res_body) = response.into_parts();
    let res_bytes = to_bytes(res_body, MAX_BODY_BYTES).await.map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed reading response body: {err}"),
        )
    })?;

    store.store(
        composite,
        CachedResponse {
            request_hash,
            status,
            content_type,
            body: res_bytes.to_vec(),
            created_at: Instant::now(),
        },
    );

    Ok(Response::from_parts(res_parts, Body::from(res_bytes)))
}
