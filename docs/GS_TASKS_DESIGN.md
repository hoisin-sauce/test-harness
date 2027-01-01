# GS task designs (larger-scope, per-phase held-out tests)

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are the
> canonical onboarding/rules; use `docs/TASK_RUN_CLI.md` for task runs/restores. Task
> designs/data belong under `buildchain/longscope/<task>/` (or the documented
> staging directory); core harness behavior must stay generic (no task ids,
> repo/package names, domain symbols, scenario-specific prompt
> examples/literals/heuristics). New generic harness features need regression
> tests, compatibility/contract preservation, and green
> `tools/run_cpu_checks.py`, purity, ratchet, and task-bundle linter; use
> model-free red/reference checks for task edits and `gpuq` for live runs.

Design-only staging directory. Nothing here is auto-discovered by the task
runner until promoted into `buildchain/longscope/gs{1,2,3}`. All three tasks
are meant to run through the existing two-agent harness (`agent` mode,
`--planner model --protocol two-agent`), with explicitly fixed phases and an
exhaustive held-out test suite per phase.

Held-out phase tests should run at the end of each phase when the task fixes
its phases (all three designs do).  If a future task leaves phases open, the
same suites run after all phases in the final hidden gate.  Harness support for
declarative per-phase held-out suites is intentionally generic (no task ids or
symbols in core `tools/`): e.g. task metadata maps a phase id to a list of
held-out test files; the phase gate copies them into an isolated snapshot and
runs only that phase's suite.

---

## gs1 — End-to-end research ingestion contract hardening

- Repo/package: `whack-26` / `whack26`
- Why larger scope than ls1-3: spans source registry metadata, all HTTP adapter
  implementations, pagination/retry/cache interaction, pipeline orchestration,
  and persisted store projections in one four-phase contract.
- Required files:
  - `whack26/research/registry.py`
  - `whack26/research/base.py`
  - `whack26/research/cache.py`
  - `whack26/research/pipeline.py`
  - `whack26/research/arxiv.py`, `openalex.py`, `semantic_scholar.py`, `datagov.py`, `datacite.py`, `catalog.py`
  - `whack26/store.py` (projection hook only)
- Phases:
  1. **Registry + static contract**: frozen source specs, strict registration,
     kind/capability tables, base source sets derived from registry, catalog
     accessor. Failure modes: duplicate registration, wrong kind, missing
     capabilities, pre-import static queries.
  2. **Adapter protocol + retry/cache semantics**: every adapter declares its
     contract; shared HTTP path enforces monotonic `Retry-After`, bounded
     exponential backoff, no retry on 4xx except 408/429, TTL-aware cache keys
     and invalidation.
  3. **Pipeline batching + pagination orchestration**: deterministic query
     planning across paper/dataset/web sources, stable source ordering, page
     continuation until `limit` or exhaustion, partial-failure isolation, and
     result dedupe/merge precedence.
  4. **Store projection + report**: persisted scrape/research artifacts preserve
     raw/merged provenance (`also_seen_in`), cache counters, retry counters and
     per-kind totals; offline replay never performs network calls.
- Held-out phase tests (exhaustive edge cases):
  - Phase 1 (`test_gs1_p1_hidden.py`): import every adapter in fresh interpreter,
    assert exact kinds/capabilities; duplicate name at call time before decorator
    application; invalid kind; immutable `SourceSpec`; base sets before adapter
    import; `source_catalog()` copy not shared mutable state; registration order
    independence; unknown source lookup.
  - Phase 2 (`test_gs1_p2_hidden.py`): 429 with missing/malformed `Retry-After`;
    retry count ceiling; non-retryable 400/404; timeouts; transport reset mid-body;
    TTL boundary equality; stale offline replay; schema/namespace separation;
    invalidate prefix only exact segment boundary (`a` must not kill `ab`);
    concurrent duplicate cache fills leave one row.
  - Phase 3 (`test_gs1_p3_hidden.py`): deterministic query order across all
    source kinds; pagination with provider returning short/duplicate/out-of-order
    pages; per-source failures do not abort others; merged records preserve best
    relevance and union `also_seen_in`; empty query/zero limit; cache hit avoids
    network.
  - Phase 4 (`test_gs1_p4_hidden.py`): store projection round-trip for all record
    kinds; provenance counts; retry counters and cache hits/misses serialized;
    offline mode `httpx.MockTransport` fails on any request; report deterministic
    key ordering; duplicate run idempotency.
- Final hidden: cross-phase invariants above plus public API stability.
- Relations: invariants (baseline public call shapes, offline no-network);
  deltas (registration, retry/cache, pagination, projection).
- Reference: apply.py implements all four phases from baseline.

## gs2 — Versioned transactional note graph, tags and cursor search

- Repo/package: `unseen-notes` / `notes`
- Why larger scope: stateful graph + tag hierarchy + version history + paginated
  search + transactional bulk operations, spanning four modules/phases.
- Required files: `notes/store.py`, `notes/links.py`, `notes/tags.py`,
  `notes/query.py`, `notes/operations.py`, `notes/__init__.py`.
- Phases:
  1. **Atomic note graph**: bidirectional links, delete cascade, dangling-link
     prevention, idempotent link/unlink, transactional failure rollback.
  2. **Hierarchical tags + versions**: slash-tag normalization, descendant
     filtering, prefix-only rename, immutable revision snapshots per note edit,
     restore-to-revision.
  3. **Cursor search + bulk operations**: stable `(updated_at,id)` cursors across
     inserts/deletes, combined tag/date filters, bulk tag edits with expected
     version/count conflict detection and operation idempotency keys, audit log.
  4. **Export/import + package surface**: deterministic JSON export/import with
     links/tags/revisions/audit, legacy data compatibility, package re-exports.
- Held-out phase tests:
  - Phase 1 (`test_gs2_p1_hidden.py`): self-link/unknown target rejection; link
    idempotency; delete cascades both directions; failed batch rollback leaves
    export byte-identical; legacy notes normalize to empty link sets; ordering
    deterministic across insertion order.
  - Phase 2 (`test_gs2_p2_hidden.py`): `A/B` vs `a/b/` normalization; parent
    query includes all descendants; removing parent keeps explicit child tags;
    rename `a/b` never touches `a/bc`; revision restore then further edit; tag
    counts match filtered results; collision rollback.
  - Phase 3 (`test_gs2_p3_hidden.py`): insert between pages no duplicate/omission;
    delete cursor anchor; equal timestamps tie by id; invalid/tampered cursor
    typed error; bulk conflict rolls back all notes; duplicate targets applied
    once; replay with same idempotency key creates no extra audit rows; filter
    composition tag+date+cursor.
  - Phase 4 (`test_gs2_p4_hidden.py`): export→fresh store→import equality;
    legacy store without revisions/audit imports with defaults; unicode/escaping;
    deterministic key order; package-level exports callable; unknown format/version
    rejection.
- Relations: invariants (legacy compatibility, deterministic export round-trip);
  deltas (graph mutations, tag hierarchy, cursor stability, transactions).
- Reference: apply.py implementing four phases from baseline.

## gs3 — Multi-currency double-entry ledger with budgets, schedules and closing

- Repo/package: `unseen-ledger` / `ledger`
- Why larger scope: accounting invariants across accounts, FX conversion,
  budgets, recurring schedules, closing/reconciliation and immutable audit.
- Required files: `ledger/accounts.py`, `ledger/currency.py`, `ledger/postings.py`,
  `ledger/budgets.py`, `ledger/recurring.py`, `ledger/periods.py`,
  `ledger/reports.py`, `ledger/audit.py`.
- Phases:
  1. **Accounts + multi-currency postings**: account currencies, half-even minor
     unit conversion with explicit rate, missing-rate rejection, zero rejection,
     double-entry balance invariant, failure atomicity, immutable rate snapshot.
  2. **Budgets + rollover + transfers**: period budgets per category, rollover of
     unspent balances, explicit rollover caps/decay, category transfers atomic,
     spent calculation from postings only, historical period immutability.
  3. **Recurring schedules + idempotency + closing**: cadence/month-end clamping,
     chronological catch-up, stable `(schedule_id, due_date)` idempotency key,
     cancellation cutoff, period close locks postings, reopen requires explicit
     adjustment entry.
  4. **Reconciliation + reporting + audit**: import statement rows with stable
     dedupe fingerprints, match/unmatch atomic, balances in account currency,
     per-currency summary without implicit FX, append-only audit hash chain and
     tamper verification, deterministic full export.
- Held-out phase tests:
  - Phase 1 (`test_gs3_p1_hidden.py`): half-even ties (0.005, 0.015, negative);
    cross-currency missing rate; zero/negative sign handling; reversed posting
    balances to zero; failed posting leaves balances/rates/audit unchanged.
  - Phase 2 (`test_gs3_p2_hidden.py`): rollover cap and decay; rollover computed
    from prior closed period only; transfer between categories same currency;
    cross-currency budget transfer rejection; posting after period close blocked;
    zero-amount budget allowed/rejected consistently; history immutability.
  - Phase 3 (`test_gs3_p3_hidden.py`): Jan 31→Feb clamp in leap/non-leap; yearly
    leap day; repeated materialize no duplicate; catch-up ordering; partial
    failure then retry continues without duplicates; cancel preserves history;
    time zone independent dates.
  - Phase 4 (`test_gs3_p4_hidden.py`): statement import duplicate fingerprint
    idempotency; match/unmatch atomic and audit append-only; mismatch amount/date
    conflict no partial apply; report per-currency totals equal posting sums;
    audit hash chain detects tamper; full export/import byte-stable; close/reopen
    adjustment visible in report.
- Relations: invariants (balance, deterministic report/export, legacy account
  compatibility); deltas (FX, budgets/rollover, schedules, reconciliation/audit).
- Reference: apply.py implementing four phases from baseline.

---

## Phase-held-out test wiring (generic harness feature)

Proposed generic metadata (documented here, not yet enabled to avoid changing
existing task behavior):

```json
"phase_hidden_tests": {
  "1": ["hidden/phase1/test_gs1_p1_hidden.py"],
  "2": ["hidden/phase2/test_gs1_p2_hidden.py"]
}
```

When a task declares fixed `phases` and `phase_hidden_tests`, the harness copies
only that phase's held-out files into an isolated gate snapshot at the end of
the phase and runs them; failures give the usual non-leaking hidden summary and
block phase promotion.  If a task has no fixed phases/mapping, all held-out
suites run together in the final hidden gate.  The implementation must stay
entirely generic (phase id + metadata lookup only), with purity tests ensuring
no task ids/symbols appear in core `tools/`.
