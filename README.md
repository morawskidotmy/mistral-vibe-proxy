# mistral-vibe-proxy

A small transparent HTTP proxy that exposes Mistral's OpenAI-compatible API using the key stored by [Mistral Vibe](https://mistral.ai/products/vibe). If `vibe` works on your machine, this proxy works — you don't need to copy a key.

Written in Rust (axum + reqwest).

## What it does

- **Vibe mimicry**: forwarded requests carry Vibe's fingerprint, so the API sees them as coming from the `vibe` CLI itself:
  - `user-agent: mistral-client-python/Mistral-Vibe/<version>` (default `3.2.0`)
  - `x-affinity: <session id>`, shared with the request's `metadata.session_id` for prompt-cache routing
  - a Vibe `metadata` block on `/v1/chat/completions` (`os`, `arch`, `os_version`, `version`, `session_id`, `call_type`, `call_source`, `host_kind`, `message_id`, `agent_entrypoint`, `agent_version`, `client_name`, `client_version`, `terminal_emulator`), mirroring `vibe/core/telemetry/build_metadata.py`
  - `accept: text/event-stream` / `application/json` following the request's `stream` flag, like the mistralai SDK
  - `call_type` is `main_call` on a session's first completion and `secondary_call` afterwards; override with `x-vibe-call-type`
  - a missing `model` defaults to `mistral-large-4-0` (vibe 3.2.0's active model)
- **Client identity scrubbing**: the caller's `user-agent` and any `x-vibe-*` / `x-opencode-*` headers never reach upstream.
- **Key resolution, mirroring `vibe` itself** (env wins, re-read every 60 s):
  1. `MISTRAL_API_KEY` in the proxy's environment
  2. `MISTRAL_API_KEY` in `$VIBE_HOME/.env` (default `~/.vibe/.env`)
  3. OS keyring via `secret-tool`: service `ai.mistral.vibe` (legacy `vibe`), account `MISTRAL_API_KEY`
- **Transparent forwarding** of every route to the upstream API — method, path, query and JSON body pass through verbatim; responses, including SSE streams, are relayed byte-for-byte.
- **Model alias mapping**: `model` ids matching Vibe's built-in aliases or `[[models]]` entries in `$VIBE_HOME/config.toml` are rewritten to the provider model name; unknown ids pass through untouched.
- **`/v1/models`** merges Vibe's aliases into the upstream listing and always returns the OpenAI `{"object":"list","data":[...]}` shape.
- **`x-affinity`**: requests carry an affinity id (taken from the client's `x-affinity` / `x-opencode-session-id` header, or generated) so related requests reuse upstream prompt caching. The same id is `metadata.session_id` in the vibe fingerprint.
- **Context-overflow rewriting**: upstream `400` responses of the form `Prompt N > M maximum context length` are rewritten into the common `context_length_exceeded` form, so clients (e.g. OpenCode) recognize them and can compact + retry.

## Why mimic Vibe? (API pricing update)

Mistral's billing change taking effect **December 1, 2026**: usage made through
non-Mistral products (third-party coding tools/harnesses) counts towards your
monthly free **API allowance** instead of your Vibe allowance, and the Free
plan no longer includes free API usage. Because this proxy makes third-party
tools present themselves exactly like the `vibe` CLI (user-agent, `x-affinity`,
`metadata`, model ids), their requests count as Vibe usage, not API usage —
your dedicated Vibe allowance keeps covering them.

## Usage

```sh
cargo build --release
./target/release/vibe-proxy
```

Then point any OpenAI-compatible client at `http://127.0.0.1:6933/v1`.

```sh
curl http://127.0.0.1:6933/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vibe-default","messages":[{"role":"user","content":"hello"}]}'
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIBE_PROXY_HOST` | `127.0.0.1` | Bind address |
| `VIBE_PROXY_PORT` | `6933` | Listen port |
| `VIBE_PROXY_API_BASE` | `https://api.mistral.ai/v1` | Upstream base URL |
| `VIBE_PROXY_TIMEOUT` | `600` | Upstream timeout (seconds) |
| `VIBE_PROXY_API_KEY` | unset | If set, clients must present this key (`Authorization: Bearer` or `x-api-key`) |
| `VIBE_PROXY_VIBE_VERSION` | `3.2.0` | Vibe version reported in the `Mistral-Vibe/<v>` user-agent |
| `VIBE_PROXY_ENTRYPOINT` | `cli` | `metadata.agent_entrypoint` (`cli`, `programmatic`, `acp`, `desktop`) |
| `VIBE_PROXY_CLIENT_NAME` | `vibe_rs` | `metadata.client_name` (interactive CLI); `vibe_programmatic` in headless runs |
| `VIBE_HOME` | `~/.vibe` | Vibe config directory (`.env`, `config.toml`) |
| `MISTRAL_API_KEY` | unset | Overrides keyring/dotenv resolution |
| `VIBE_PROXY_CACHE_TTL` | `0` (off) | Seconds to keep responses in the exact-match cache — branch `feat/response-cache` only |
| `VIBE_PROXY_CACHE_MAX_ENTRIES` | `128` | Max cached responses (oldest evicted first, 2 MiB each, 32 MiB total) — branch `feat/response-cache` only |

## Response cache (experimental, branch `feat/response-cache`)

> This section describes the **`feat/response-cache`** branch. `main` forwards
> every request upstream and has no cache.

[PromptCache](https://github.com/skyndr/prompt-cache) suggests putting a
semantic cache in front of the LLM. This proxy only implements the safe subset:
a **byte-exact** response cache for `/v1/chat/completions`.
Set `VIBE_PROXY_CACHE_TTL=300` to enable it; unset (or `0`) leaves forwarding
unchanged.

- The key is the SHA-256 of the request's canonical JSON **before** Vibe's
  metadata is added (that block contains a random `message_id` and a
  per-session `call_type`), so every message, tool schema and sampling
  parameter still participates. Identical request → same key.
- Only deterministic requests are cached: `temperature` must be absent or `0`,
  and `n` absent or `1`. Requests with `temperature > 0` always hit upstream.
- A hit replays the response the proxy would have sent: the normalized JSON
  body, or the normalized SSE stream byte-for-byte, marked with
  `x-vibe-cache: hit`. Upstream is not called.
- Cached entries are in memory only, capped at 128 entries / 2 MiB per entry /
  32 MiB total, and dropped after the TTL. Cache hits are global across
  sessions (the cache is not a tenant or auth boundary); leave it off on a
  shared deployment.
- Streaming responses are buffered as they are relayed and stored only when the
  stream completes; a dropped or oversized stream is not cached.

Semantic (near-match) caching is deliberately not implemented: coding-agent
requests embed close together while differing in the details that matter (file
paths, error output, tool results), and replaying an old completion or tool call
would make the agent act on stale context. It would also add an embedding call
per request, which costs more than the rare exact duplicate it could avoid.
Prompt-prefix reuse is already handled upstream via `x-affinity`.

## Credits

Inspired by [thorstenkramm/opencode-mistral-vibe](https://github.com/thorstenkramm/opencode-mistral-vibe), an OpenCode plugin with the same key-handling approach.
