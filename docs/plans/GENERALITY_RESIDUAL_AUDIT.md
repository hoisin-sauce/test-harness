> **Onboarding/rules:** start with `docs/ONBOARDING.md`, `AGENTS.md` and
> `docs/CODE_QUALITY.md`. This page tracks a read-only generality audit; it is not
> an execution or operating-rules document.

# Generality Residual Audit (2026-12-30)

Two read-only sub-agent audits scanned `harness/`, production prompt modules,
and generality/purity gates for residual test-case-specific features after the
first strict-generality cleanup.

## Fixed in the follow-up cleanup

- Removed the `HH:MM` / ordered `start_*`–`end_*` semantic check and the
  one-off non-ASCII positive-row audit precheck.
- Removed tailored graph, status-class, state-rejection, string
  case/whitespace, underscore/non-ASCII separator, and optional-prefix
  obligations/families.
- Reverted pair-element type coverage to generic wrong-type checking.
- Generalized `case_obligations` pair-element nouns and scalar types; removed
  the hyphen-specific character-class message example.
- Removed fixture-derived words from generic tables: `dollar`/`currency`/
  `formatted` (`constraint_model.py`), `park`/`leave`/`push`
  (`test_sizing.py`), `no client`/clock/sleep/client propagation markers and
  `zero balance` (`contract_eval.py`), and clock/sleep diagnostic wording
  (`runtime_guards.py`).
- Genericized semantic/revision prompts and removed clock/time, repeated-block,
  and mask-condition phrasing added during case hardening.
- Renamed harness runner utility `slugify` to `make_slug`; aliased stdlib
  `tokenize` import so vocabulary scans do not need blanket exemptions.
- Strengthened generality gates:
  - `tools/run_cpu_checks.py` includes generality, purity, oracle-free hygiene,
    and no-gold-leakage tests.
  - Purity scan now includes vocab manifest `modules` and `gold_test_names`
    keys and treats stdlib module-name collisions explicitly.
  - `test_oracle_free_hygiene.py` resolves real `harness/` prompt modules,
    fails on missing modules, checks `H*` case IDs, and uses boundary-aware
    checks for secret-like markers.
  - `test_harness_generality.py` checks removed domain obligations stay absent,
    ordered-time heuristic stays removed, and harness source misses case-domain
    terms.

## Remaining pre-existing residual items (not yet removed)

These were flagged by the sub-agent audits as still present after the cleanup:

- `harness/invariant/support/contract_eval.py`: semantic alias tables
  `_SEMANTIC_CHARSET_ALIASES` / `_SEMANTIC_ZERO_RETENTION_ALIASES` and
  `expand_semantic_text` still encode semantic equivalences motivated by
  observed contracts; `tools/test_contract_rubric_semantics.py` asserts them.
- `harness/invariant/support/case_obligations.py`: fixed row/matrix obligation
  bundle and evidence-text regex, `ValueError|TypeError`-only raise authority,
  narrow `alnum_only` and `empty_is_valid` phrasing.
- `harness/invariant/support/case_coverage.py`: unused helper
  `_is_ascii_digits_only`, orphan `pair_type_invalid` handler, broad
  leading-zero component heuristic.
- `harness/design/test_audit.py`: deterministic stateful trace only models
  documented `None` returns; some phrase-based inference helpers remain.
- `harness/invariant/prompts.py`: concrete synthetic worked example
  `GOLD_EXEMPLAR` (`demolib.textwrap.indent_block`), stdlib
  `HTTPStatus`/`HTTPMethod` import allowlist, and legacy exemplar wording.
- Generality tests still use partially curated lists rather than deriving every
  check from the full vocabulary manifest; manifest-sync negative controls and
  some subagent-recommended scanner self-tests are not yet added.
- Minor legacy items: plugin fixture names in `_KNOWN_FIXTURES`, dead/orphan
  helpers, and a pre-existing stale `_target_names` reference in
  `harness/invariant/prompts.py`.

## Current validation state

- `tools/run_tasks.py invariants`: **250 passed** after the cleanup.
- Targeted design/purity/generality/oracle suites: passed after final fixes.
- 69-probe public-validation false-positive audit: **69/0**.
- Final full-suite sweep `full-suite-case-obligations17-20261230`
  (`job-69e665a5`) is running on the cleaned code; results are pending.
