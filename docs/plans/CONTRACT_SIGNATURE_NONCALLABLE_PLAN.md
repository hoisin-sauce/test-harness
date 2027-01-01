# Plan: allow non-callable contract signatures without repair

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

## Problem

`design_contract.contract_check` validates the `signature` field for every export
that has one using `contract_eval.signature_info`, which only accepts callable
syntax (`name(a, b=1, *, c=None)` or `def name(...)`). As a result, valid planner
output for non-callable exports such as:

- `{"symbol": "RETRYABLE", "kind": "constant", "signature": "RETRYABLE"}`
- `{"symbol": "SourceError", "kind": "exception", "signature": "SourceError"}`

fails with `contract_signature: signature 'RETRYABLE' is invalid: invalid
signature`, forcing a `contract repair (contract+invariants)` turn. In the live
H4 run that single repair consumed 129.85s (~2m10s, 34% of H4's 377.5s design
stage) and 5976 predicted tokens while the model guessed what callable syntax to
emit for constants (`RETRYABLE()` etc.).

## Goals

1. Accept bare symbol names and type-annotation forms for non-callable exports
   (at minimum `constant` and `exception`) without requiring `()` call syntax.
2. Keep strict callable-signature validation for `function`, `method`, `class`,
   `protocol`, and `property`, including parameter/default/keyword-only checks.
3. Reject malformed/junk signatures rather than accepting any non-empty string.
4. Preserve all existing production/benchmark contract grading parity, CLI/env
   schemas, and compatibility facades.
5. Update the contract prompt so models emit clean non-callable signatures and
   stop wasting repair turns guessing the validator.

## Non-goals

- Do not weaken callable signature validation or accept missing callable
  signatures.
- Do not remove the contract repair loop (it must remain for real failures).
- Do not change public task specs or answer oracles.
- Do not add case-specific logic or fixture symbols to core tools.

## Proposed design

### 1. Explicit signature validation by kind

Move the kind-aware signature check into a small shared helper in
`harness/design/contract_eval.py` (or a new <=1000-line
`harness/design/contract_signature.py`) so production `contract_check` and
benchmark grading share it. Proposed `non_callable_signature_problem(kind,
symbol, signature) -> str`:

- For `function`, `method`, `class`, `protocol`, `property`:
  unchanged `signature_info` requirement and full parameter validation.
- For `constant`:
  - missing/empty signature is allowed;
  - allowed explicit forms:
    - bare identifier equal to the export symbol (or its tail after `.`);
    - type annotation `NAME: <type-expression>` whose target matches symbol,
      parsed with `ast.parse`, simple annotation expression only;
    - (optional) a plain type expression if it names a builtin/known type, but
      prefer the first two forms to keep strictness.
  - reject arbitrary prose, mismatched symbol names, unbalanced brackets, and
    syntax errors.
- For `exception`:
  - missing/empty signature is allowed;
  - bare identifier matching the symbol is allowed;
  - callable constructor syntax is allowed through `signature_info` (e.g.
    `SourceError(*args, **kwargs)` or `SourceError(Exception)`? use the same
    callable parser for parenthesized forms);
  - reject mismatched names, malformed parentheses, and arbitrary prose.
- For other non-callable kinds if any are added later, apply the same
  conservative identifier/annotation rule.

Only `parsed_signatures[idx]` for callable kinds should participate in
parameter/default/keyword-only checks. Non-callable signatures should not be
passed through callable parsing unless they use constructor form for an
exception.

### 2. Wire into `design_contract.contract_check`

- Replace the current `if kind in CALLABLE_KINDS or (kind in CONTRACT_KINDS and sig):`
  block with kind-aware validation:
  - callable: current logic unchanged;
  - non-callable: call shared helper only when `signature` is present, or rely
    on helper for both missing/present.
- Keep `contract_signature` as the failure id, with clearer evidence:
  - `"callable export needs a signature with parameter names, defaults and
    keyword-only markers"`
  - `"constant signature must be a matching symbol name or NAME: type annotation"`
  - `"exception signature must be a matching symbol name or constructor signature"`
- Ensure `normalize_contract` preserves the original signature string so
  grading/export comparison still sees exactly what the planner emitted.

### 3. Audit grading parity

Check every consumer that compares contract signatures or export surfaces:

- `harness/design/contract_eval.py` (`signature_matches`,
  `required_exports_match`, `grade_obligation_facts`);
- `design_contract.py` contract/obligation fact generation;
- `design_heldout_bench.py` grading path;
- `design_heldout_cases.py` gold contracts for H1–H24.

Ensure constants/exceptions compare by symbol/kind/value/bases as today and do
not require callable signature equality. Add paired parity tests proving
production `contract_check` and benchmark grading both accept the new forms and
both reject malformed variants.

### 4. Update prompt guidance

In `tools/design.py` `CONTRACT_SYS` (facade prompt; implementation in
`harness/design/stage.py` if mirrored), add one concise generic rule:

> For `constant` and `exception` exports, `signature` may be the bare symbol
> name or a `NAME: type` annotation; exceptions may alternatively use constructor
> syntax such as `SourceError(*args, **kwargs)`. Do not invent `CONSTANT()` call
> signatures for non-callable values.

No fixture-specific examples or names beyond generic placeholders.

### 5. Regression tests

Add focused CPU regression tests (extend `test_design_contract_codesign.py` or
new `test_contract_signature_noncallable.py`):

1. **Acceptance**
   - constant with bare `"RETRYABLE"` passes `contract_check`;
   - constant with `"RETRYABLE: set[int]"` passes;
   - constant with omitted signature passes;
   - exception with bare `"SourceError"` passes;
   - exception with `"SourceError(*args, **kwargs)"` passes.
2. **Negative controls**
   - `function`/`method`/`class`/`protocol` missing or bare signature still fails
     with `contract_signature`;
   - malformed callable signatures (`helper(`, `name(a=)`) still fail;
   - constant with mismatched name, arbitrary prose, or invalid type annotation
     fails;
   - exception with mismatched name or malformed `SourceError(` fails.
3. **H4-shaped end-to-end regression**
   - fake planner emits constants with bare signatures + exception with bare
     signature; `run_design_stage` reaches tests/phases with **zero** contract
     repair calls (`stages["contract_repair_calls"] == []`) and no
     `contract_signature` failures.
4. **Parity**
   - add paired accepted/rejected controls in `test_contract_eval_parity.py` for
     the shared helper and production vs benchmark grading.
5. **Freeze/compat**
   - existing H1–H24 CPU selftest remains 24/24 strict 1.0;
   - no changes to frozen public specs, visible tests, gold source/tests,
     mutants, or answer oracles.

### 6. Validation sequence

While the current full 24-case GPU sweep is running, do not edit code or
fixtures. After it finishes:

1. Implement helper + `design_contract` hook + prompt guidance without
   exceeding the module line ratchet (`design_contract.py` is at 996/1000 lines;
   put implementation in a helper module or compact tiny lines).
2. Run:
   - targeted contract/codesign/parity tests;
   - `tools/run_cpu_checks.py`;
   - `tools/test_harness_purity.py`;
   - quality ratchet;
   - full 24-case blind CPU selftest (`design_heldout_bench.py --selftest
     --evaluation-mode blind --out ...selftest-blind.json`).
3. Run a focused live H4 check through `gpuq`:
   - `--only H4_get_with_retries --evaluation-mode blind --no-fail-fast
     --answers-dir buildchain/design_heldout_answers`
   - verify H4 reaches D2/D3/supervisor with no `contract repair` stage and
     compare planner design wall time against the 377.5s baseline (expect
     ~2m saved).
   - verify any remaining question is resolved by the contract quick check or
     answer oracle as appropriate.
4. Optionally rerun a full 24-case sweep if the focused check is green.

## Risks and guardrails

- **False acceptance risk:** keep non-callable validation to symbol-matched
  identifiers, simple `NAME: type` annotations, and exception constructor/class
  forms; do not accept arbitrary text.
- **Parity drift:** both production `contract_check` and benchmark grading must
  call the same shared predicate; add paired controls.
- **Repair regression:** keep `contract_signature` failure id and gap-question
  generation unchanged for genuine invalid signatures.
- **Module size caps:** implement in a focused helper rather than growing
  over-cap legacy modules.
- **Prompt hygiene:** generic rule only; no fixture symbol/name leakage.

## Success criteria

- H4-style contracts with bare/annotated constant and exception signatures pass
  deterministic validation with no repair round.
- All malformed/callable negative controls still fail.
- H4 focused live run shows **0 contract repair calls** and material reduction
  in planner design time.
- All CPU checks, purity/ratchet, parity, and 24/24 blind selftest stay green.

## Implementation status (2026-12-26)

Implemented and validated after the full 24-case sweep completed:

- Added `contract_eval.non_callable_signature_problem` with kind-aware rules:
  constants/attributes/modules accept bare matching symbol names and
  `NAME: type` annotations; exceptions accept bare symbol names, constructor
  signatures, and `NAME: type` annotations; malformed/mismatched forms fail.
- Wired strict callable checks unchanged and non-callable checks into
  `design_contract.contract_check`.
- Added matching signature validation to benchmark `grade_contract` so
  production and benchmark grading reject malformed non-callable signatures.
- Added generic prompt guidance in `tools/design.py`.
- Added `tools/test_contract_signature_noncallable.py` (5 tests) covering
  acceptance, malformed controls, H4-shaped no-repair design flow, and
  benchmark grading parity.
- CPU validation: targeted tests passed; `run_cpu_checks.py` **695 passed**;
  purity **2 passed**; quality ratchet clean; full 24-case blind selftest
  **24/24 strict 1.0**.
- Focused live H4 validation (`live-focus-h4-signature-fix.json`):
  `repair_rounds=0`, no contract repair stage, contract accepted bare/annotated
  signatures (`RETRYABLE: set[int]`, `BACKOFF: tuple[float, ...]`,
  `SourceError(*args, **kwargs)`), planner design elapsed **199.3s** versus the
  prior 377.5s baseline (~178s / ~47% design-stage time saved).

