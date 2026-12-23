# UPS-20261223-001 · Mia v1.5.2 on the two Sparks

## Review Metadata

- Review id: UPS-20261223-001
- Opened: `2026-12-23 08-24-58 KST`
- Recorded by agent: claude-opus-5-6
- Review date: 2026-12-23
- Upstream window: `b8e638d...f8a3630` against `inference@adc5cc7`

## This Period At A Glance

All 39 patches are live, without PR #292. Conversations with screenshots
now reuse the cache. Before, every turn read everything after the first
image again, which made up 83% of all prompt tokens read. In a five-turn
test the last turn started in 1.9 s instead of 5.5 s.

The engine also needs less memory. Its worst-case estimate on spark2
rose from 4.77 to 6.13 GiB free, above the 5 GiB target. The service still
has four slots.

## Decisions Requiring Operator Input

None.

## Watchlist

The operator approved deleting the previous prepared weights, about 98 GiB
on each Spark. A rollback to `mia14d` must rebuild them first.

## Decisions Made Autonomously

Kept our memory floors and left upstream's session marks off, which is
their default. Dropped local patches that upstream now covers.
[Review and verification](../internal-records/UPS-20261223-001-mia-sparks-v152.md)
