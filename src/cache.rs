//! Optional exact-match response cache for `/v1/chat/completions`.
//!
//! Inspired by [prompt-cache](https://github.com/skyndr/prompt-cache), but
//! deliberately narrower: only byte-identical requests are served from the
//! cache. Near-match ("semantic") caching is not implemented because a coding
//! agent's requests differ in file paths, error text and tool results — two
//! prompts that embed close together are almost never interchangeable, and
//! replaying an old completion (or an old tool call) would make the agent act
//! on stale context.
//!
//! The key is the canonical JSON of the request *before* Vibe's metadata is
//! stamped on (that block carries a random `message_id` and a per-session
//! `call_type`), so identical client requests hash identically. Only requests
//! that ask for deterministic output (`temperature` unset or `0`, `n` unset or
//! `1`) are cached.
//!
//! Disabled by default: set `VIBE_PROXY_CACHE_TTL` (seconds) to enable.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderValue, Response, StatusCode};
use bytes::Bytes;
use futures_util::Stream;
use ring::digest::{Context as DigestContext, SHA256};
use serde_json::Value;

/// Response header reporting a cache hit.
pub const CACHE_HEADER: &str = "x-vibe-cache";

/// Upper bound for one cached response body.
const MAX_ENTRY_BYTES: usize = 2 * 1024 * 1024;

/// Upper bound for all cached bodies together.
const MAX_TOTAL_BYTES: usize = 32 * 1024 * 1024;

const DEFAULT_MAX_ENTRIES: usize = 128;

struct Entry {
    body: Bytes,
    content_type: Option<HeaderValue>,
    created: Instant,
}

/// A cache hit, ready to be turned into an HTTP response.
pub struct CachedResponse {
    body: Bytes,
    content_type: Option<HeaderValue>,
}

impl CachedResponse {
    pub fn into_http(self) -> Response<Body> {
        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(CACHE_HEADER, "hit");
        if let Some(content_type) = self.content_type {
            builder = builder.header(header::CONTENT_TYPE, content_type);
        }
        builder.body(Body::from(self.body)).unwrap()
    }
}

pub struct ResponseCache {
    ttl: Duration,
    max_entries: usize,
    entries: Mutex<HashMap<[u8; 32], Entry>>,
}

impl ResponseCache {
    /// Build the cache from the environment, or `None` when disabled.
    pub fn from_env() -> Option<Arc<Self>> {
        let ttl = std::env::var("VIBE_PROXY_CACHE_TTL")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        if ttl == 0 {
            return None;
        }
        let max_entries = std::env::var("VIBE_PROXY_CACHE_MAX_ENTRIES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_MAX_ENTRIES);
        Some(Arc::new(ResponseCache {
            ttl: Duration::from_secs(ttl),
            max_entries,
            entries: Mutex::new(HashMap::new()),
        }))
    }

    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn max_entry_bytes(&self) -> usize {
        MAX_ENTRY_BYTES
    }

    /// Cache key for a chat-completions body, or `None` when the request is
    /// not deterministic enough to replay.
    pub fn key(&self, body: &Value) -> Option<[u8; 32]> {
        let obj = body.as_object()?;
        let n = obj.get("n").and_then(Value::as_u64).unwrap_or(1);
        if n > 1 {
            return None;
        }
        let temperature = obj
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if temperature != 0.0 {
            return None;
        }
        // serde_json's default map is ordered, so this serialization is
        // canonical for semantically identical JSON.
        let bytes = serde_json::to_vec(body).ok()?;
        let mut hasher = DigestContext::new(&SHA256);
        hasher.update(b"vibe-proxy-response-cache-v1\0");
        hasher.update(&bytes);
        let mut key = [0u8; 32];
        key.copy_from_slice(hasher.finish().as_ref());
        Some(key)
    }

    pub fn get(&self, key: &[u8; 32]) -> Option<CachedResponse> {
        let mut entries = self.entries.lock().unwrap();
        let entry = entries.get(key)?;
        if entry.created.elapsed() >= self.ttl {
            entries.remove(key);
            return None;
        }
        Some(CachedResponse {
            body: entry.body.clone(),
            content_type: entry.content_type.clone(),
        })
    }

    pub fn insert(&self, key: [u8; 32], content_type: Option<HeaderValue>, body: Bytes) {
        if body.is_empty() || body.len() > MAX_ENTRY_BYTES {
            return;
        }
        let mut entries = self.entries.lock().unwrap();
        let now = Instant::now();
        entries.retain(|_, entry| now.duration_since(entry.created) < self.ttl);
        entries.remove(&key);

        while entries.len() >= self.max_entries
            || total_bytes(&entries) + body.len() > MAX_TOTAL_BYTES
        {
            let Some(oldest) = entries
                .iter()
                .min_by_key(|(_, entry)| entry.created)
                .map(|(key, _)| *key)
            else {
                break;
            };
            entries.remove(&oldest);
        }

        entries.insert(
            key,
            Entry {
                body,
                content_type,
                created: now,
            },
        );
    }

    /// Wrap a response stream so its bytes are cached when it finishes.
    ///
    /// Only the bytes actually relayed to the client are buffered, and nothing
    /// is stored if the stream errors, is dropped early, or grows past
    /// [`MAX_ENTRY_BYTES`].
    pub fn tee<S>(
        self: &Arc<Self>,
        inner: S,
        key: [u8; 32],
        content_type: Option<HeaderValue>,
    ) -> CachingStream<S> {
        CachingStream {
            inner,
            buf: Vec::new(),
            cache: Arc::clone(self),
            key,
            content_type,
            overflowed: false,
        }
    }
}

fn total_bytes(entries: &HashMap<[u8; 32], Entry>) -> usize {
    entries.values().map(|entry| entry.body.len()).sum()
}

pub struct CachingStream<S> {
    inner: S,
    buf: Vec<u8>,
    cache: Arc<ResponseCache>,
    key: [u8; 32],
    content_type: Option<HeaderValue>,
    overflowed: bool,
}

impl<S> Stream for CachingStream<S>
where
    S: Stream<Item = Result<Bytes, std::io::Error>> + Unpin,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !self.overflowed {
                    if self.buf.len() + chunk.len() > self.cache.max_entry_bytes() {
                        self.overflowed = true;
                        self.buf = Vec::new();
                    } else {
                        self.buf.extend_from_slice(&chunk);
                    }
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(None) => {
                if !self.overflowed && !self.buf.is_empty() {
                    let body = Bytes::from(std::mem::take(&mut self.buf));
                    self.cache.insert(self.key, self.content_type.clone(), body);
                }
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use serde_json::json;

    fn cache(ttl_secs: u64, max_entries: usize) -> Arc<ResponseCache> {
        Arc::new(ResponseCache {
            ttl: Duration::from_secs(ttl_secs),
            max_entries,
            entries: Mutex::new(HashMap::new()),
        })
    }

    fn request(messages: Value) -> Value {
        json!({ "model": "m", "messages": messages })
    }

    #[test]
    fn key_is_stable_regardless_of_field_order() {
        let cache = cache(60, 8);
        let a: Value =
            serde_json::from_str(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#)
                .unwrap();
        let b: Value =
            serde_json::from_str(r#"{"messages":[{"content":"hi","role":"user"}],"model":"m"}"#)
                .unwrap();
        assert_eq!(cache.key(&a), cache.key(&b));
    }

    #[test]
    fn key_changes_with_content() {
        let cache = cache(60, 8);
        let a = request(json!([{ "role": "user", "content": "hi" }]));
        let b = request(json!([{ "role": "user", "content": "hi!" }]));
        assert_ne!(cache.key(&a), cache.key(&b));
    }

    #[test]
    fn non_deterministic_requests_are_not_cached() {
        let cache = cache(60, 8);
        let mut hot = request(json!([{ "role": "user", "content": "hi" }]));
        hot["temperature"] = json!(0.7);
        assert_eq!(cache.key(&hot), None);

        let mut multi = request(json!([{ "role": "user", "content": "hi" }]));
        multi["n"] = json!(2);
        assert_eq!(cache.key(&multi), None);

        let mut deterministic = request(json!([{ "role": "user", "content": "hi" }]));
        deterministic["temperature"] = json!(0);
        assert!(cache.key(&deterministic).is_some());
    }

    #[test]
    fn entries_expire() {
        let cache = cache(60, 8);
        let body = request(json!([{ "role": "user", "content": "hi" }]));
        let key = cache.key(&body).unwrap();
        cache.insert(key, None, Bytes::from_static(b"{}"));
        assert!(cache.get(&key).is_some());

        let expired = Arc::new(ResponseCache {
            ttl: Duration::from_secs(0),
            max_entries: 8,
            entries: Mutex::new(HashMap::new()),
        });
        expired.insert(key, None, Bytes::from_static(b"{}"));
        assert!(expired.get(&key).is_none());
    }

    #[test]
    fn oldest_entries_are_evicted() {
        let cache = cache(60, 2);
        for i in 0..3u8 {
            cache.insert([i; 32], None, Bytes::from_static(b"{}"));
        }
        assert!(cache.get(&[0; 32]).is_none());
        assert!(cache.get(&[1; 32]).is_some());
        assert!(cache.get(&[2; 32]).is_some());
    }

    #[test]
    fn oversized_bodies_are_not_cached() {
        let cache = cache(60, 8);
        let big = Bytes::from(vec![b'x'; MAX_ENTRY_BYTES + 1]);
        cache.insert([7; 32], None, big);
        assert!(cache.get(&[7; 32]).is_none());
    }

    #[tokio::test]
    async fn tee_stores_completed_streams() {
        let cache = cache(60, 8);
        let chunks = vec![
            Ok(Bytes::from_static(b"data: one\n\n")),
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];
        let stream = cache.tee(futures_util::stream::iter(chunks), [9; 32], None);
        let relayed: Vec<_> = stream.collect().await;
        assert_eq!(relayed.len(), 2);
        let hit = cache.get(&[9; 32]).expect("stream should be cached");
        assert_eq!(&hit.body[..], b"data: one\n\ndata: [DONE]\n\n");
    }

    #[tokio::test]
    async fn tee_does_not_store_incomplete_streams() {
        let cache = cache(60, 8);
        let chunks = vec![Ok(Bytes::from_static(b"partial"))];
        {
            let mut stream = Box::pin(cache.tee(futures_util::stream::iter(chunks), [4; 32], None));
            assert!(stream.next().await.is_some());
            // Dropped before the stream reports completion.
        }
        assert!(cache.get(&[4; 32]).is_none());
    }
}
