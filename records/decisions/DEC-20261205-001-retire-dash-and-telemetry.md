# DEC-20261205-001: Retire dash.lost.plus And The Telemetry Sampler

Opened: 2026-12-05 08-19-00 KST
Recorded by agent: antigravity

## Metadata

- Status: accepted
- Deciders: operator
- Related ids: DEC-20260830-001

## Decision

Retire the standalone telemetry dashboard at `dash.lost.plus` and remove the
gateway's 5-second hardware telemetry sampler and `/stats/dashboard` endpoints,
while preserving historical databases on disk (`state/telemetry.sqlite3` and
`state/usage.sqlite3`).

Specifically:

1. Remove the `dash/` site, the `dash` compose service (port `9002`), its
   Cloudflare DNS record, and its `grimoire` tunnel ingress rule.
2. Remove `src/grimoire/telemetry.py`, `src/grimoire/limits.py`,
   `GET /stats/dashboard`, `PUT /stats/card-order`, `GRIMOIRE_CORS_ORIGINS`,
   `GRIMOIRE_TELEMETRY_RETENTION_DAYS`, and the `/host-powercap` mount.
3. Keep token and equivalent-cost accounting (`src/grimoire/usage.py`,
   `GET /stats`, and `GET /stats/global`) in `src/grimoire/routes/stats.py`.
4. Leave `state/telemetry.sqlite3` and `state/usage.sqlite3` untouched on disk
   as archived historical data.

## Context

`dash.lost.plus` was split out of the chat webui in `DEC-20260830-001`. It had
no authentication gate, no remaining links from `lost.plus` or `chat.lost.plus`,
and no callers across Common Auth or fleet automation. Meanwhile, the gateway
continued polling GPU, CPU, fan, RAM, and disk sensors every 5 seconds into a
1.45 GB SQLite database solely to feed `/stats/dashboard`.

## Options Considered

### Remove only the `dash` frontend container and keep the sampler

- Upside: preserves live telemetry collection for a possible future dashboard
- Downside: keeps running a 5-second background sampler and carrying dead
  `/stats/dashboard`, `telemetry.py`, and `limits.py` code with zero consumers

### Remove the frontend, sampler, and historical database files

- Upside: reclaims 1.45 GB on disk immediately
- Downside: permanently destroys historical telemetry records

### Remove the frontend and sampler, keep the historical databases on disk

- Upside: eliminates the unauthenticated endpoint, dead code, and background
  sampling overhead
- Upside: preserves all past telemetry and usage history on disk
- Downside: `state/telemetry.sqlite3` remains on disk until archived or pruned

## Rationale

The operator chose to retire both `dash.lost.plus` and the telemetry sampler
while keeping the past data files intact. Token usage recording (`usage.py`,
`GET /stats`, `GET /stats/global`) stays because it is lightweight, part of
account-scoped state, and independent of the hardware sampler.

## Consequences

- `DEC-20260830-001` is superseded.
- `dash.lost.plus` DNS and `grimoire` tunnel ingress are removed; nothing
  listens on port `9002`.
- `GET /stats/dashboard` and `PUT /stats/card-order` return 404; `GET /stats`,
  `GET /stats/global`, and `/stats/plugins` continue to work unchanged.
- `state/telemetry.sqlite3` and `state/usage.sqlite3` remain preserved on disk.
