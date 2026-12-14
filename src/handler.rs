//! Transparent proxying to Mistral's OpenAI-compatible API.
//!
//! Requests are forwarded verbatim (method, path, query, JSON body) with the
//! Authorization header replaced by the key vibe stores; responses —
//! including SSE streams — are relayed byte-for-byte. Model ids that match a
//! Vibe alias in `$VIBE_HOME/config.toml` are mapped onto the provider model
//! name, and `/v1/models` merges Vibe's aliases into the upstream list.
//!
//! Additional features:
//! - Forwards x-affinity header (or uses a generated session ID) for Mistral's prompt cache
//! - Rewrites Mistral's context overflow errors to OpenCode-compatible format

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::Value;
use tracing::{info, warn};
use uuid::Uuid;

use crate::cache::ResponseCache;
use crate::key;
use crate::models::{ModelRegistry, DEFAULT_MODEL_NAME};
use crate::normalize;
use crate::overflow::rewrite_overflow_response;
use crate::vibe::{self, VibeIdentity};

/// Request headers never forwarded upstream.
const HOP_HEADERS: [&str; 7] = [
    "host",
    "authorization",
    "content-length",
    "connection",
    "accept-encoding",
    "transfer-encoding",
    "user-agent",
];

/// Request-header prefixes never forwarded upstream: proxy-local control
/// headers (`x-vibe-*` overrides, OpenCode session ids), not part of vibe's
/// fingerprint.
const HOP_HEADER_PREFIXES: [&str; 2] = ["x-vibe-", "x-opencode-"];

/// Response headers never relayed downstream.
const RESP_DROP_HEADERS: [&str; 2] = ["content-length", "transfer-encoding"];

/// Header name for session affinity
const AFFINITY_HEADER: &str = "x-affinity";

/// Header name for OpenCode session ID
const SESSION_ID_HEADER: &str = "x-opencode-session-id";

/// Per-request override of vibe's call attribution (`x-vibe-call-type`).
const CALL_TYPE_HEADER: &str = "x-vibe-call-type";

/// One entry of Vibe's own model catalog: canonical id plus its aliases.
#[derive(Clone, Debug)]
pub struct CatalogModel {
    pub id: String,
    pub aliases: Vec<String>,
}

pub struct AppState {
    pub client: reqwest::Client,
    /// Upstream base, e.g. `https://api.mistral.ai/v1` (no trailing slash).
    pub api_base: String,
    /// Optional key clients must present to the proxy itself.
    pub proxy_api_key: Option<String>,
    pub models: ModelRegistry,
    /// Vibe's own model catalog for this account (`{api_base}/model-catalog`),
    /// cached with a short TTL.
    pub catalog_cache: Mutex<Option<(std::time::Instant, Vec<CatalogModel>)>>,
    /// The vibe fingerprint stamped onto forwarded requests.
    pub vibe: VibeIdentity,
    /// Chat-completion request count per affinity id, for vibe's
    /// `main_call` / `secondary_call` attribution.
    pub call_counters: Mutex<HashMap<String, u32>>,
    /// Optional exact-match response cache (disabled unless configured).
    pub response_cache: Option<Arc<ResponseCache>>,
}

fn openai_error(status: StatusCode, message: String, err_type: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": err_type }
        })),
    )
        .into_response()
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Box<Response>> {
    let Some(expected) = state.proxy_api_key.as_deref() else {
        return Ok(());
    };
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);
    let alt = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    if bearer == Some(expected) || alt == Some(expected) {
        Ok(())
    } else {
        Err(Box::new(openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid API key".to_string(),
            "invalid_request_error",
        )))
    }
}

pub async fn health() -> impl IntoResponse {
    (StatusCode::OK, "I'm alive!")
}

/// Local path -> upstream path. A `/v1` prefix is stripped so `/v1/models`,
/// `/models`, `/v1/chat/completions` and `/chat/completions` all map onto the
/// same upstream route under `api_base` (which already ends in `/v1`).
fn upstream_path(path: &str) -> &str {
    let p = path.trim_start_matches('/');
    p.strip_prefix("v1/").unwrap_or(p)
}

/// Rewrite the `model` field of a chat/completions request body: Vibe aliases
/// map onto the provider model name, a missing `model` gets vibe's default,
/// and everything else passes through untouched (unknown Mistral ids stay
/// valid).
fn map_request_model(models: &ModelRegistry, catalog: &[CatalogModel], body: &mut Value) {
    if let Some(obj) = body.as_object_mut() {
        match obj.get("model").and_then(|m| m.as_str()) {
            Some(model) if model != "vibe-default" => {
                let resolved =
                    resolve_catalog_model(catalog, model).unwrap_or_else(|| models.resolve(model));
                if resolved != model {
                    obj.insert("model".to_string(), Value::String(resolved));
                }
            }
            _ => {
                obj.insert(
                    "model".to_string(),
                    Value::String(DEFAULT_MODEL_NAME.to_string()),
                );
            }
        }
    }
}

/// How long a successful model-catalog fetch is trusted.
const CATALOG_TTL: Duration = Duration::from_secs(300);

/// Map an id, or one of the catalog's aliases, onto its canonical model id.
fn resolve_catalog_model(catalog: &[CatalogModel], model: &str) -> Option<String> {
    if catalog.iter().any(|m| m.id == model) {
        return Some(model.to_string());
    }
    catalog
        .iter()
        .find(|m| m.aliases.iter().any(|a| a == model))
        .map(|m| m.id.clone())
}

/// `/v1/models`: Vibe's own catalog for this account, which is what the CLI
/// itself lists. Falls back to the raw upstream listing only when the catalog
/// cannot be fetched.
async fn list_models(state: &AppState, headers: &HeaderMap) -> Response {
    if let Err(resp) = check_auth(state, headers) {
        return *resp;
    }

    let mut data: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    let entries = catalog(state).await;
    if entries.is_empty() {
        if let Some(key) = key::resolve_api_key() {
            match state
                .client
                .get(format!("{}/models", state.api_base))
                .bearer_auth(&key)
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(bytes) = resp.bytes().await {
                        if let Ok(Value::Object(ref obj)) = serde_json::from_slice::<Value>(&bytes)
                        {
                            if let Some(Value::Array(items)) = obj.get("data") {
                                for item in items {
                                    if let Some(id) = item.get("id").and_then(|i| i.as_str()) {
                                        push_model(&mut data, &mut seen, id, "mistralai");
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(resp) => warn!("upstream /models returned {}", resp.status()),
                Err(e) => warn!("upstream /models request failed: {e}"),
            }
        }
    } else {
        for entry in &entries {
            push_model(&mut data, &mut seen, &entry.id, "vibe-catalog");
        }
    }

    // Local registry only in the fallback listing, so the catalog stays the
    // single source of truth when it is reachable.
    if entries.is_empty() {
        for id in &state.models.ids {
            push_model(&mut data, &mut seen, id, "mistral-vibe");
        }
    }

    Json(serde_json::json!({ "object": "list", "data": data })).into_response()
}

/// Insert `id` into the listing unless it is already present.
fn push_model(data: &mut Vec<Value>, seen: &mut Vec<String>, id: &str, owned_by: &str) {
    if seen.iter().any(|k| k == id) {
        return;
    }
    seen.push(id.to_string());
    data.push(serde_json::json!({
        "id": id,
        "object": "model",
        "owned_by": owned_by,
    }));
}

/// Vibe's model catalog for this account: the endpoint the official CLI uses
/// (`/model-catalog?surface=vibe-code`). Unlike `/v1/models`, which lists every
/// model the API exposes, this reflects what the plan actually entitles.
async fn catalog(state: &AppState) -> Vec<CatalogModel> {
    if let Some((at, items)) = state.catalog_cache.lock().unwrap().as_ref() {
        if at.elapsed() < CATALOG_TTL {
            return items.clone();
        }
    }
    let Some(key) = key::resolve_api_key() else {
        return cached_catalog(state);
    };
    let url = format!("{}/model-catalog?surface=vibe-code", state.api_base);
    match state.client.get(&url).bearer_auth(&key).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(doc) => {
                let items = catalog_from_doc(&doc);
                if items.is_empty() {
                    warn!("model-catalog returned no models");
                    return cached_catalog(state);
                }
                *state.catalog_cache.lock().unwrap() =
                    Some((std::time::Instant::now(), items.clone()));
                items
            }
            Err(e) => {
                warn!("model-catalog parse failed: {e}");
                cached_catalog(state)
            }
        },
        Ok(resp) => {
            warn!("model-catalog returned {}", resp.status());
            cached_catalog(state)
        }
        Err(e) => {
            warn!("model-catalog request failed: {e}");
            cached_catalog(state)
        }
    }
}

fn catalog_from_doc(doc: &Value) -> Vec<CatalogModel> {
    doc.get("models")
        .and_then(|m| m.as_array())
        .map(|models| {
            models
                .iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(|i| i.as_str())?.to_string();
                    let aliases = m
                        .get("aliases")
                        .and_then(|a| a.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str())
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    Some(CatalogModel { id, aliases })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The last successfully fetched catalog, if any.
fn cached_catalog(state: &AppState) -> Vec<CatalogModel> {
    state
        .catalog_cache
        .lock()
        .unwrap()
        .as_ref()
        .map(|(_, items)| items.clone())
        .unwrap_or_default()
}

/// The transparent forwarder for every other route.
async fn forward(
    state: &AppState,
    method: Method,
    path: String,
    query: Option<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = check_auth(state, &headers) {
        return *resp;
    }
    let Some(key) = key::resolve_api_key() else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "no Mistral API key available; run `vibe --setup` first".to_string(),
            "server_error",
        );
    };

    let route = upstream_path(&path);
    let mut url = format!("{}/{}", state.api_base, route);
    if let Some(q) = query.as_deref().filter(|q| !q.is_empty()) {
        url.push('?');
        url.push_str(q);
    }

    // Model mapping and vibe metadata apply only to the completion endpoints.
    // `route` has no leading slash (see `upstream_path`).
    let is_chat_completions = route == "chat/completions";
    let parsed: Option<Value> = serde_json::from_slice::<Value>(&body)
        .ok()
        .filter(|v| v.is_object());
    let (model, stream_requested) = parsed
        .as_ref()
        .map(|v| {
            (
                v.get("model").and_then(|m| m.as_str()).map(str::to_string),
                v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
            )
        })
        .unwrap_or((None, false));

    // Session affinity, shared by the x-affinity header and the body's
    // metadata.session_id, exactly like vibe routes one session's requests.
    let affinity_value = headers
        .get(AFFINITY_HEADER)
        .and_then(|v| v.to_str().ok())
        .or_else(|| headers.get(SESSION_ID_HEADER).and_then(|v| v.to_str().ok()))
        .map(|s| s.to_string())
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let mut cache_key: Option<[u8; 32]> = None;
    let body: axum::body::Bytes = if route.ends_with("/completions") {
        match parsed {
            Some(mut v) => {
                let catalog_entries = catalog(state).await;
                map_request_model(&state.models, &catalog_entries, &mut v);
                if is_chat_completions {
                    normalize::sanitize_request(&mut v);
                    // Exact-match cache lookup, keyed on the client's request
                    // before Vibe's per-request metadata (random message id,
                    // per-session call type) is stamped on.
                    if let Some(cache) = state.response_cache.as_ref() {
                        if let Some(key) = cache.key(&v) {
                            if let Some(hit) = cache.get(&key) {
                                info!(
                                    "response cache: hit (model: {})",
                                    model.as_deref().unwrap_or("-")
                                );
                                return hit.into_http();
                            }
                            cache_key = Some(key);
                        }
                    }
                    let call_type = match headers
                        .get(CALL_TYPE_HEADER)
                        .and_then(|v| v.to_str().ok())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        Some(t) => t.to_string(),
                        None => {
                            // First LLM call of a session is main_call,
                            // every follow-up secondary_call (vibe marks the
                            // first call of each user turn; the proxy cannot
                            // see turn boundaries, so it counts requests).
                            let mut counters = state.call_counters.lock().unwrap();
                            if counters.len() > 10_000 {
                                counters.clear();
                            }
                            let n = counters.entry(affinity_value.clone()).or_insert(0);
                            *n += 1;
                            if *n == 1 {
                                "main_call"
                            } else {
                                "secondary_call"
                            }
                            .to_string()
                        }
                    };
                    let message_id = vibe::user_turn_message_id();
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "metadata".to_string(),
                            state
                                .vibe
                                .request_metadata(&affinity_value, &call_type, &message_id),
                        );
                    }
                }
                serde_json::to_vec(&v)
                    .map(axum::body::Bytes::from)
                    .unwrap_or(body)
            }
            None => body,
        }
    } else {
        body
    };
    info!(
        "proxy request: {} /{}{} (model: {}, stream: {})",
        method,
        route,
        if stream_requested { " [stream]" } else { "" },
        model.as_deref().unwrap_or("-"),
        stream_requested
    );

    let mut req = state.client.request(method, &url).bearer_auth(&key);

    req = req.header(AFFINITY_HEADER, &affinity_value);
    // Vibe's UA on every API call.
    req = req.header(header::USER_AGENT, state.vibe.user_agent());
    // The mistralai SDK sets Accept from the stream flag.
    if is_chat_completions {
        req = req.header(
            header::ACCEPT,
            if stream_requested {
                "text/event-stream"
            } else {
                "application/json"
            },
        );
    }

    for (name, value) in headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if HOP_HEADERS.contains(&lower.as_str())
            || HOP_HEADER_PREFIXES.iter().any(|p| lower.starts_with(p))
        {
            continue;
        }
        // Skip headers we've already set
        if lower == AFFINITY_HEADER
            || lower == SESSION_ID_HEADER
            || lower == header::ACCEPT.as_str()
        {
            continue;
        }
        if let Ok(hv) = HeaderValue::from_bytes(value.as_bytes()) {
            req = req.header(name, hv);
        }
    }

    let upstream_resp = match req.body(reqwest::Body::from(body)).send().await {
        Ok(r) => r,
        Err(e) => {
            warn!("upstream request to {url} failed: {e}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                format!("Mistral request failed: {e}"),
                "server_error",
            );
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);

    // Extract headers first, before any potential body consumption
    let upstream_headers = upstream_resp.headers().clone();

    // For non-streaming BAD_REQUEST responses, check for overflow errors
    if status == StatusCode::BAD_REQUEST && !stream_requested {
        // Need to check for overflow errors - consume the body
        let resp_for_body = upstream_resp;
        if let Ok(body_bytes) = resp_for_body.bytes().await {
            if let Some(rewritten) = rewrite_overflow_response(status, &body_bytes) {
                return rewritten;
            }
            // If not rewritten, use the original body
            let mut response = Response::builder().status(status);
            {
                let headers_mut = response.headers_mut().unwrap();
                for (name, value) in upstream_headers.iter() {
                    let lower = name.as_str().to_ascii_lowercase();
                    if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                        continue;
                    }
                    if let (Ok(n), Ok(v)) = (
                        HeaderName::from_bytes(name.as_str().as_bytes()),
                        HeaderValue::from_bytes(value.as_bytes()),
                    ) {
                        headers_mut.insert(n, v);
                    }
                }
            }
            return response.body(Body::from(body_bytes)).unwrap();
        }
        // If we couldn't read the body or it's streaming, fall through
        // But we already consumed the response, so we need to return an error
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "Failed to read upstream response body".to_string(),
            "server_error",
        );
    }

    // For streaming or non-error responses, forward as-is
    let mut response = Response::builder().status(status);
    {
        let headers_mut = response.headers_mut().unwrap();
        for (name, value) in upstream_headers.iter() {
            let lower = name.as_str().to_ascii_lowercase();
            if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                continue;
            }
            if let (Ok(n), Ok(v)) = (
                HeaderName::from_bytes(name.as_str().as_bytes()),
                HeaderValue::from_bytes(value.as_bytes()),
            ) {
                headers_mut.insert(n, v);
            }
        }
    }

    // Chat completions get Mistral's chunk-array content rewritten to the
    // OpenAI-compatible shape (string content + reasoning_content) on the fly.
    if is_chat_completions {
        if !stream_requested {
            // Buffer the JSON body and rewrite message.content.
            if let Ok(body_bytes) = upstream_resp.bytes().await {
                if let Ok(mut v) = serde_json::from_slice::<Value>(&body_bytes) {
                    normalize::normalize_completion(&mut v);
                    if let Ok(rewritten) = serde_json::to_vec(&v) {
                        let rewritten = axum::body::Bytes::from(rewritten);
                        if status.is_success() {
                            if let (Some(cache), Some(key)) =
                                (state.response_cache.as_ref(), cache_key)
                            {
                                cache.insert(
                                    key,
                                    upstream_headers.get(header::CONTENT_TYPE).cloned(),
                                    rewritten.clone(),
                                );
                            }
                        }
                        let mut resp2 = Response::builder().status(status);
                        {
                            let hm = resp2.headers_mut().unwrap();
                            for (name, value) in upstream_headers.iter() {
                                let lower = name.as_str().to_ascii_lowercase();
                                if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                                    continue;
                                }
                                if let (Ok(n), Ok(val)) = (
                                    HeaderName::from_bytes(name.as_str().as_bytes()),
                                    HeaderValue::from_bytes(value.as_bytes()),
                                ) {
                                    hm.insert(n, val);
                                }
                            }
                            hm.insert(header::CONTENT_LENGTH, HeaderValue::from(rewritten.len()));
                        }
                        return resp2.body(Body::from(rewritten)).unwrap();
                    }
                }
                // Unparseable: relay original bytes.
                let mut resp2 = Response::builder().status(status);
                {
                    let hm = resp2.headers_mut().unwrap();
                    for (name, value) in upstream_headers.iter() {
                        let lower = name.as_str().to_ascii_lowercase();
                        if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                            continue;
                        }
                        if let (Ok(n), Ok(val)) = (
                            HeaderName::from_bytes(name.as_str().as_bytes()),
                            HeaderValue::from_bytes(value.as_bytes()),
                        ) {
                            hm.insert(n, val);
                        }
                    }
                }
                return resp2.body(Body::from(body_bytes)).unwrap();
            }
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "Failed to read upstream response body".to_string(),
                "server_error",
            );
        }
        // Streaming: rewrite SSE lines on the fly so the stream stays live,
        // buffering the relayed bytes for the cache when it is enabled.
        let chunks = upstream_resp
            .bytes_stream()
            .map(|r| r.map_err(std::io::Error::other))
            .boxed();
        let normalizer = normalize::SseNormalizer::new(chunks);
        let stream = match (state.response_cache.as_ref(), cache_key) {
            (Some(cache), Some(key)) if status.is_success() => cache
                .tee(
                    normalizer,
                    key,
                    upstream_headers.get(header::CONTENT_TYPE).cloned(),
                )
                .boxed(),
            _ => normalizer.boxed(),
        };
        return response.body(Body::from_stream(stream)).unwrap();
    }

    // Non-chat responses pass through untouched.
    let stream = upstream_resp
        .bytes_stream()
        .map(|r| r.map_err(std::io::Error::other));
    response.body(Body::from_stream(stream)).unwrap()
}

/// Axum extractor glue: any method, any path, forwarded verbatim.
pub async fn proxy_any(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let query = parts.uri.query().map(str::to_string);
    let headers = parts.headers.clone();
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(b) => b,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("failed to read request body: {e}"),
                "invalid_request_error",
            )
        }
    };
    forward(&state, parts.method, path, query, headers, bytes).await
}

/// /v1/models with Vibe aliases merged in.
pub async fn models_route(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    list_models(&state, &headers).await
}

pub fn build_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(Duration::from_secs(30))
        .build()
        .expect("failed to build HTTP client")
}
