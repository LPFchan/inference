# Inference

This repository contains the Grimoire inference backbone. Its OpenAI-compatible
gateway runs on the grimoire host and serves local llama.cpp models there plus
remote vLLM models on Mangchi.

```
client ──/v1──► chat.lost.plus ──► grimoire :9001 ──┬── local llama.cpp GPU
                                                     └── mangchi vLLM over lost.plus
```

## Quick Start

```bash
docker run --name grimoire --gpus all -p 9001:9001 \
  -e GRIMOIRE_AUTH_ORIGIN="https://auth.lost.plus" \
  -e GRIMOIRE_PUBLIC_ORIGIN="https://chat.lost.plus" \
  -v /path/to/models:/models \
  -v grimoire-state:/var/lib/grimoire \
  grimoire:local --model qwen-3.6-27B
```

CLI management:

```bash
docker exec grimoire grimoire list                    # registered models
docker exec grimoire grimoire ingest --alias X --url Y  # download + register
docker exec grimoire grimoire pin gemma-4-31B 1        # pin to GPU
docker exec grimoire grimoire unpin gemma-4-31B        # release
curl -X POST http://localhost:9001/switch/qwen-3.6-27B -H "Authorization: Bearer $LOST_PLUS_TOKEN"
```

Concurrent loads wait for backend readiness before reusing a process, including
compatible reasoning aliases. A failed unload keeps the model tracked as
`failed` for retry. During cleanup it reports `unloaded` and withdraws its proxy
route; concurrent loads wait for cleanup and recheck readiness. Remote health
refreshes cannot override cleanup with an overlapping probe. Proxy routes
include only loaded, running models.

## Auth

`auth.lost.plus` is the only public identity and credential authority.

- Browsers use the shared `lp_auth` cookie and must have `chat` visibility.
- API clients use a global or `chat-v1` bearer token through `Authorization: Bearer ...`; `X-API-Key` is accepted as a compatibility spelling.
- Shared model lifecycle, presets, registry files, uploads, and ingest operations require the common-auth `administrator` role. History, settings, usage, and dashboard layout remain private to the immutable account `sub`.
- An explicit credential header is authoritative. Invalid or empty credentials never fall back to a browser cookie.

`GRIMOIRE_API_KEY` is retained only for one-time legacy usage migration and existing deployment tooling. It no longer authenticates public requests.

## Model Registry

Seed at `/etc/grimoire/models.json`, persisted to `/var/lib/grimoire/models.json`:

```json
{
  "models": {
    "qwen-3.6-27B": {
      "file": "gguf/Qwen3.6-27B-Q4_K_M.gguf",
      "gpu-ids": [0, 1],
      "ctx-size": 262144,
      "cache-type-k": "turbo4",
      "cache-type-v": "turbo4",
      "extra-args": ["--tensor-split", "1,1"]
    },
    "gemma-4-mtp-31B": {
      "file": "gguf/Gemma4-31B-Q4_K_M.gguf",
      "mtp-head": "gguf/gemma4-mtp-head-q8_0.gguf",
      "speculative-type": "mtp",
      "ctx-size": 184832,
      "cache-type-k": "q8_0",
      "cache-type-v": "q8_0",
      "fa-window": 2048,
      "budget": 18,
      "kv-cache-disk-dir": "/var/lib/grimoire/kv_cache/gemma-4-mtp-31B",
      "kv-cache-ram-budget-mb": 512,
      "kv-cache-disk-budget-mb": 2048,
      "kv-cache-ttl-hours": 168
    }
  },
  "fixed": {
    "qwen-3.6-27B": 0
  }
}
```

- `models` — model definitions; `gpu-ids` optionally assigns one ordinary llama-server process to an ordered list of physical GPUs
- The first `gpu-ids` member is the primary physical GPU reported by the backward-compatible `gpu` field. llama.cpp defaults to layer splitting; `extra-args` may set `--tensor-split` proportions in the same visible-device order.
- `gpu-ids` is initially incompatible with `cpu-only` and `vram-budget-mib`
- `fixed` — alias → GPU ID (pinned, never evicted); for a model with `gpu-ids`, the fixed ID must equal the first member
- `predict` — maximum generated tokens passed to llama-server; `-1` means no separate output cap, so generation is limited by the model context and stop conditions

Temporary runtime controls are available through admin-authenticated POST requests. They live only in manager memory, never change the registry or preset state, and clear on restart:

```bash
curl -X POST "$GRIMOIRE_ORIGIN/models/qwen/clone" \
  -H "Authorization: Bearer $LOST_PLUS_TOKEN" -H "Content-Type: application/json" \
  -d '{"gpu_ids":[0,1],"tensor_split":[1,1]}'
curl -X POST "$GRIMOIRE_ORIGIN/models/qwen/declone" -H "Authorization: Bearer $LOST_PLUS_TOKEN"
curl -X POST "$GRIMOIRE_ORIGIN/models/qwen/pin" \
  -H "Authorization: Bearer $LOST_PLUS_TOKEN" -H "Content-Type: application/json" -d '{"gpu":0}'
curl -X POST "$GRIMOIRE_ORIGIN/models/qwen/unpin" -H "Authorization: Bearer $LOST_PLUS_TOKEN"
```

`clone` runs one llama-server process sharded across the ordered GPUs; it does not create a replica. Clone/declone reload active models with rollback on failure. Pin reloads only when residency must move; unpin changes eviction protection without moving a running model. `/status` keeps `gpu`/`gpus` for actual residency and reports requested placement, placement/pin sources, and runtime overrides separately. Locked presets clear runtime overrides and reconcile target models; manual-control presets retain them but enforce their GPU mask.
- Dynamic allocation: free GPU preferred, oldest non-pinned evicted when all busy. Only an administrator's request may push another model out, on Grimoire or on Mangchi (the agent's `load?evict=false`); anyone else's request for a cold model loads it into free room or gets 409
- `backend: "llama"` starts a local llama-server and participates in Grimoire's GPU allocator.
- `backend: "vllm-remote"` asks the Mangchi residency agent to load or unload `remote-model-id`, forwards inference to `remote-url`, and does not consume or evict Grimoire GPU residency. Without `remote-agent-url` (and `remote-model-id`), the remote is kept running by its own host: loading waits for `remote-url/health`, unloading only drops Grimoire's claim, and the model selector's refresh reads that health directly. The pinned Mangchi image emits live prefill progress, live decode speed, and final timing statistics in the same SSE fields used by the web UI's llama.cpp path.
- A hosted OpenAI-compatible API is a `vllm-remote` entry without an agent whose `remote-url` may carry the API's base path (for opencode-go, `https://opencode.ai/zen/go`). `remote-api-key-env` names the gateway environment variable that holds its key; the gateway sends it as a bearer token, keeps the client's `User-Agent`, and checks health with an authenticated `GET v1/models`. `remote-session-header` names a header that carries a stable session id: the client's own value if it sent one, otherwise one id per caller. Point `backend-model-id` at the provider's model id; clients keep using the alias.
- For `https://api.anthropic.com`, chat completions are translated to the Claude Messages API, which gives prompt caching, visible summarized thinking and `reasoning_effort` (`none` turns thinking off on models that allow it, and maps to `low` on always-thinking Fable models). Anthropic's own OpenAI-compatible route has none of them. Thinking from earlier turns is not sent back.
- `accounts` limits a model to the listed auth.lost.plus account ids (the `sub` from `/api/whoami`). Everyone else gets a 404 for it and does not see it in `/v1/models`; administrators get no exception. It also stays out of `/models`' `active` list, which Chat uses to pick background models. `/models`, `/registry` and `/status` still name it.
- `fallback` holds remote fields (for example `remote-url`, `remote-api-key-env`, `backend-model-id`) that replace the entry's own when the model cannot be reached: the connection is refused or times out (`GRIMOIRE_REMOTE_CONNECT_TIMEOUT`, default 5 s), or a cold load times out (`startup-timeout`). The fallback must be an API that is always up; nothing is loaded for it. Only requests that never reached the backend move; a reply that breaks midway does not. After a failure the fallback serves directly for 60 s, then the model is tried again. Clients keep the same alias. Chat, Responses and the other manager-served `/v1` routes follow it; embeddings and rerank, served by the proxy workers, do not.
- Restarting: `POST /restart` (administrator) restarts the gateway and leaves remote models loaded; the next request finds them resident. A residency agent's `POST /restart` likewise leaves its model containers running for the restarted agent to adopt. A plain stop (`docker restart`, `systemctl`, reboot) is a shutdown: the gateway unloads its remote models and an agent stops its residents.
- Grimoire keeps the public common-auth boundary. Mangchi's agent accepts only its configured private source CIDRs and does not receive the client credential.

### Prompt Cache Reuse

Grimoire applies `reasoning_effort` and Muse Glimmer's `reasoning_strength` from model `--chat-template-kwargs` to each request. Model aliases that produce the same llama-server command share one running process, so changing reasoning level keeps the existing KV cache. Other template defaults are merged into one startup argument.

The web UI pre-encodes the final conversation branch after each response, including reasoning and tool messages. This keeps the next user turn aligned with the serialized prompt already in the server cache. The production Compose profile reserves 4 GiB per llama-server process for its RAM prompt cache through `LLAMA_ARG_CACHE_RAM`.

Mangchi vLLM models use vLLM's automatic prefix cache instead. Matching token
prefixes reuse content-addressed KV blocks already held by the running engine;
there is no conversation slot to save or restore. Those blocks are evicted as
the engine needs cache space and disappear when the model process exits, so
this is fast in-process reuse rather than llama.cpp's RAM/disk persistence.

### KV Cache Store (Content-Hash)

Content-hash KV caching replaces the legacy snapshot daemon. On every decode, the gateway saves a content-addressed KV persist to RAM (tmpfs) with async disk mirroring. On the next request with the same system prompt prefix, the cached KV is restored directly — no daemon round-trip.

| Key | Description |
| --- | --- |
| `kv-cache-disk-dir` | Persistent KV cache directory |
| `kv-cache-ram-budget-mb` | Max tmpfs usage before LRU eviction |
| `kv-cache-disk-budget-mb` | Max disk usage before LRU eviction |
| `kv-cache-ttl-hours` | Entry TTL in hours (default 168 = 7 days) |

Content-hash deduplication means two conversations with the same system prompt share a single cached KV entry, skipping re-prefill entirely.

### Speculative Decoding

Two modes, both driven by `speculative-type` in the model config:

- `nextn` — Qwen models whose MTP layers live in the same GGUF. The server
  auto-detects them, so no separate draft model is loaded.
- `mtp` — Gemma4 models with a separate assistant GGUF, passed via `mtp-head`.

Both emit `--spec-type draft-mtp`. Any other value is rejected at validation
rather than silently ignored, because the launcher would otherwise load an
ordinary non-speculative model that looks like it worked.

DFlash and PFlash were retired in DEC-20260902-001.

## Building

```bash
git clone --recursive <repo> ~/inference
cd ~/inference
docker compose build        # ~90 min first build (llama.cpp)
```

## Systemd

```bash
sudo install -d /etc/grimoire
sudo install -m 600 /dev/stdin /etc/grimoire/grimoire.env <<'EOF'
GRIMOIRE_AUTH_ORIGIN=https://auth.lost.plus
GRIMOIRE_PUBLIC_ORIGIN=https://chat.lost.plus
GRIMOIRE_LEGACY_STATS_PATH=/var/lib/grimoire/token-stats.json
EOF
sudo install -m 644 etc/grimoire.service /etc/systemd/system/grimoire.service
sudo systemctl daemon-reload
sudo systemctl enable --now grimoire.service
journalctl -t grimoire -f
```

`docker run --rm` per restart. State in `grimoire-state` volume. Logs via `--log-driver=journald`.

## Ingest

HTTPS-only, rejects private hosts, atomic writes, size-limited.

| Env | Default | Effect |
| --- | --- | --- |
| `GRIMOIRE_INGEST_MAX_BYTES` | 80 GiB | Max download size |
| `GRIMOIRE_ALLOW_HTTP_INGEST=1` | off | Allow plain HTTP |
| `GRIMOIRE_ALLOW_PRIVATE_INGEST=1` | off | Allow private/loopback |

## Stats

`GET /stats` — per-key totals. `GET /stats/global` — admin auth required.

Legacy import (`GRIMOIRE_LEGACY_STATS_PATH=/path/to/token-stats.json`) is idempotent. Appended to `/var/lib/grimoire/usage.sqlite3`.

## Chat UI

Forked llama.cpp SvelteKit webui at `https://chat.lost.plus/` (submodule at `webui/`). Router-mode API: `GET /props`, `GET /v1/models`, `POST /models/load`, `POST /models/unload`.

`GET /v1/models` includes registry capabilities plus `input_modalities` and
the configured native reasoning advertisement. Multimodal aliases advertise
`["text", "image"]`; aliases without a configured reasoning kwarg advertise
reasoning as unsupported. Native alias levels are kept verbatim.

`GRIMOIRE_WEBUI_DIR` overrides asset path.

### Server-Side History

The `webui/src/lib/services/database.service.ts` replaces IndexedDB with HTTP to `/history` (tree-aware: branches, forks, cascade delete). Per `user_hash` (SHA-256 of API key).

| Method | Path |
| --- | --- |
| `GET` | `/history` — list conversations |
| `POST` | `/history` — create/upsert |
| `GET` | `/history/{id}` — conversation + tree |
| `PATCH` | `/history/{id}` — update |
| `DELETE` | `/history/{id}?with_forks=true` — delete + cascade forks |
| `POST` | `/history/{id}/messages` — create branch |
| `PATCH` | `/history/messages/{id}` — update message |
| `DELETE` | `/history/messages/{id}` — delete message |
| `DELETE` | `/history/{id}/messages/{id}?cascade=true` — cascade delete |
| `POST` | `/history/{id}/fork` — fork at message |
| `POST` | `/history/import` — bulk import |

## Drop-In Cutover

Replaces legacy `eastself-gateway` on port 9001. Same Cloudflare tunnel target, same API key, same `/v1` path. Stop legacy services before enabling grimoire (port/GPU conflict).

Mounts: `/home/yeowool/models`, `/home/yeowool/templates`, `/home/yeowool/structured-cot/grammars`.
