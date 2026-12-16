# UPS-20261216-001 · Mia v1.4 on the two Sparks

## Review Metadata

- Review id: UPS-20261216-001
- Opened: `2026-12-16 22-37-00 KST`
- Recorded by agent: codex-gpt-6.3-astra
- Review date: 2026-12-16
- Upstream window: `f740dc9...b8e638d` against `inference@f5e4a68`

## This Period At A Glance

All four patches are live. Two replies kept streaming while a 16K-token
image request loaded. A fourth request finished in 1.1 seconds. Both
267K-token retrievals returned the exact codes.

The new containers reused the existing weights. The service was ready
in 31.4 seconds, compared with 186.8 seconds for the cold migration.
Changing images still clears conversation caches.

## Decisions Requiring Operator Input

None.

## Watchlist

The head estimated 4.87 GiB available at peak, above the 4 GiB floor
and below the 5 GiB target. Keep the current pool size and monitor
memory during mixed workloads.

## Decisions Made Autonomously

Kept the existing split FP4 setup. Adjusted pacing to preserve tool
calls and bounded cache reuse to text before the first image.
[Review and verification](../internal-records/UPS-20261216-001-mia-sparks-v14.md)
