> **Onboarding/rules:** start with `docs/ONBOARDING.md`, `AGENTS.md` and
> `docs/CODE_QUALITY.md` (canonical rules); this page is a findings report, not
> onboarding or operating rules.

# Invariant Generator Task-Specificity Audit

Date: 2026-12-31  
Scope: `Z:\ivy-harness\research\bench\whack-arch`  
Status: findings report from three parallel read-only subagent audits; no files
were modified during the audit.

## 1. Bottom line

The invariant generator and validator do not contain explicit held-out case
IDs, package names, module names, or symbol names in `harness/`. The existing
purity/generality vocabulary scans pass.

However, the system is **still substantially task-shaped**. Several generic
harness modules contain rules keyed to the exact natural-language prose or
formulas in held-out contracts, or hardcode the corresponding algorithm. These
rules are active in prompt-card generation, pre-freeze validation, static
recovery, and test audit. In addition, maintained generality tests closely
mirror held-out phrasing and therefore do not detect paraphrased overfitting.

Conclusion: **identifier-clean, but not yet semantically generic.** The main
risk is hidden held-out-shaped logic behind generic module and family names.

## 2. Audit method

Three independent read-only subagents audited non-overlapping scopes:

1. **Core harness generality** — `harness/invariant/`, `harness/design/`, and
   related tests under `tools/`.
2. **Generator/data boundary** — `buildchain/design_heldout_*`,
   `buildchain/bench_full_suite_parallel.py`, prompt/audit/recovery
   orchestration, and fixture-data confinement.
3. **Adversarial generality scan** — held-out vocabulary comparison against
   `harness/` and `tools/`, review of supposed generic rules for task-shaped
   triggers, and review of tests that may mask overfitting.

Findings from the three audits were consistent and are consolidated below.

## 3. High-severity findings

### H1. Exact-prose formula rules hardcoded in generic harness

**Files**

- `harness/invariant/support/public_contract_checks.py`
  - `_partition_rule()` / `_partition_expected()` /
    `_partition_override_issue()` / `_partition_row_expectation_issue()`
  - `_default_attempt_limit()`

**Evidence**

- The partition validator matches the exact held-out behavior sentence:

  > `first len(items) % groups ... receiving one extra`

  It then reimplements that exact `divmod(len(items), groups)` distribution
  algorithm and rejects candidate tests differing from it.
- The default-attempt validator matches the exact relation:

  > `retries + 1 attempts`

  and only recognizes that `param + 1` form.

**Impact**

`public_contract_conflict_problems()` is called by
`public_validator.validate_public_tests()` and therefore gates:

- blind freeze validation,
- static recovery,
- post-audit candidate validation,
- audit precheck/rejection retry.

Equivalent contract wording or a different arithmetic relation silently skips
the checks.

**Recommendation**

Move distribution/attempt semantics into structured public contract metadata
(for example a declarative formula/rule field) and evaluate candidate tests
from that metadata with a general expression evaluator. If prose cannot be
parsed structurally, fail closed/diagnostic rather than matching one held-out
sentence.

### H2. Fixture-prose-keyed case obligations drive prompts and blocking coverage

**Files**

- `harness/invariant/support/case_obligations.py`
- `harness/invariant/support/public_family_checks.py`

**Evidence**

- `optional leading ['"]...['"]` creates the `repeated_prefix_invalid`
  obligation; this matches a specific currency-prefix contract.
- `letters A-Z for ... values ... through ...` creates
  `output_alphabet_bounds`; the checker only searches raw values for the
  letters `A`/`Z` instead of verifying the output mapping.
- `non-ASCII ... separator/ignore/discard` and
  `all/other characters ... separator` create separator obligations; these
  match tokenizer-like prose and are weak because they only check that some
  positive input contains a non-ASCII or punctuation character.
- Pair-element obligations are suppressed by the word list
  `known|self-edges|distinct|unique`, matching graph-edge wording.

**Impact**

`derive_case_obligations()` feeds both:

- `contract_card.render_contract_api_card()` → blind generation prompt;
- `case_coverage.case_coverage_problems()` → blocking public validation and
  recovery diagnostics.

Thus fixture prose changes can toggle harness prompt content and blocking
gates without any task-ID branch.

**Recommendation**

Represent these properties as structured contract metadata or fixture-local
obligations:

- optional prefix/suffix tokens and placement rules,
- output alphabet/range mappings,
- allowed character classes and separator policy,
- pair/container schemas and cross-field relations.

If validation remains in core harness, derive obligations from structured
fields and verify actual output/assertion semantics rather than substring
presence.

### H3. Blind generation prompt contains a held-out-shaped task checklist

**File**

- `harness/invariant/prompts.py` (`build_blind_generation_prompt`, line 614)

**Evidence**

The prompt enumerates edge-case categories that map closely to held-out task
quirks:

- repeated optional prefixes/suffixes,
- zero-filled/exact-length extensions,
- clamp/cycle limits,
- status/category boundary classes,
- time/numeric fractional boundaries,
- mixed-case adjacent values,
- duplicate stateful insertion/removal and non-first-item removal,
- snapshot copy isolation before mutating returned collections.

**Impact**

Although no identifiers are present, the prompt acts as an implicit benchmark
checklist and gives held-out-specific answer hints.

**Recommendation**

Replace the enumeration with generic contract-derived guidance:

- enumerate each stated constraint/boundary/state rule,
- generate one discriminating negative case per stated rule,
- keep other inputs valid for isolated negatives,
- verify expected values with a public-rule reference helper.

Any domain-shaped examples should be fixture-local or removed from the core
blind prompt.

### H4. Fail-open vocabulary blocklist disables semantic validation for parser-like contracts

**File**

- `harness/invariant/support/deterministic_semantics.py`
  (`_RAISES_DOMAIN_SKIP_WORDS` and `_simple_raises_domain`)

**Evidence**

The skip list includes `optional`, `format`, `grammar`, `prefix`, `suffix`,
`leading`, `part`, `component`, `comma`, `whitespace`, `sign`, `parse`,
`normalize`, `length`, `exact`, `pattern`, `digit`, `uppercase`, `lowercase`,
`strip`, `trim`, `allow`, `allowed`, and related terms.

These words describe much of the held-out string-parser vocabulary, so
semantic negative-context checks silently disable for those contracts while
remaining active for simpler integer/container contracts.

**Impact**

This is fail-open behavior-shaped around the benchmark’s parser tasks.

**Recommendation**

Decide checkability from structured constraint parsing rather than domain-word
blocklists. If a descriptor contains constraints the checker cannot model,
expose an explicit unsupported/not-checked diagnostic instead of silently
skipping only the held-out-style phrases.

### H5. Leakage audit exempts model-visible derived prompts from hidden-name checks

**Files**

- `buildchain/design_heldout_bench.py` (`_DERIVED_PROMPT_MARKERS`,
  `external_prompt_blob`, `audit_leakage`)
- `tools/test_blind_evaluation.py`

**Evidence**

`external_prompt_blob` filters out prompts containing audit/semantic/revision/
guard/recovery markers. Visible test names and gold test names are checked
against this filtered blob, while gold source/test code and mutant descriptions
are checked against the full blob.

`tools/test_blind_evaluation.py:275-290` explicitly constructs a derived audit
prompt containing an actual held-out gold test name and asserts that leakage
checking returns `ok=True`.

**Impact**

Audit/recovery/guard prompts are model-visible. If one contained a hidden gold
or visible test name, the current leakage check would not flag it.

**Recommendation**

Do not blanket-exempt derived prompts. Scan all model-visible prompt text and
subtract only content that provably came from the model-authored generated
test payload. Replace the test that allows a hidden gold name in a derived
prompt with a positive rejection regression.

### H6. Generality tests mirror held-out phrasing and miss paraphrased/renamed overfitting

**Files**

- `tools/test_generality_validator_plan.py`
- `tools/test_invariant_case_coverage.py`
- `tools/test_harness_generality.py`
- `tools/test_invariant_deterministic_semantics.py`
- `tools/test_invariant_public_rules.py`
- `tools/test_invariant_protocol_fake_checks.py`
- `tools/test_invariant_test_quality.py`

**Evidence**

- Several “neutral synthetic” tests reproduce held-out wording almost verbatim:
  - `retries + 1 attempts`,
  - `first len(items) % groups groups receiving one extra`,
  - `optional leading '$'`,
  - `letters A-Z for digit values 10 to 35`,
  - `all other characters ... separators`,
  - tokenizer/reference helper prose resembling a held-out slugifier.
- `tools/test_harness_generality.py:197-224` checks only a fixed list of old
  family names and misses renamed task-shaped families such as
  `ascii_punctuation_separator`.
- `tools/test_invariant_deterministic_semantics.py` and other tests embed actual
  held-out modules/symbols such as `batchpkg.partition.split_evenly`,
  `rangepkg.intervals.merge_intervals`, `checkpkg.luhn.luhn_valid`,
  `parkingpkg.lot.ParkingLot`, `graphpkg.dag.topological_order`,
  `bankpkg.money.parse_cents`, and `unitpkg.radix.to_base`.
- Purity/generality gates are token/phrase denylists and do not detect
  prose-triggered algorithms or near-specific heuristics.

**Impact**

The current gates can pass while rules remain task-shaped; the tests validate
that rules match held-out prose rather than that rules generalize to equivalent
contracts.

**Recommendation**

Add paraphrase and invariance tests using neutral contracts:

- rename identifiers and parameter nouns,
- reorder/rephrase behavior prose while preserving meaning,
- vary optional prefix tokens, container names, and formula formatting,
- assert rules either generalize to the equivalent contract or fail closed
  explicitly, never silently special-case only held-out wording.

## 4. Medium-severity findings

### M1. Leading-zero and whole-value charset parsing contain fixture-shaped heuristics

**Files**

- `harness/invariant/support/constraint_model.py`
- `harness/invariant/support/case_coverage.py`

`constraint_model.charset_flags()` derives `leading_zero_scope` using prose
patterns, and `case_coverage._leading_zero_segment()` hardcodes tokens such as
`integer`, `int part`, `whole`, `fraction`, `decimal`, and `frac` with `.`
splitting. These mirror decimal/currency/version fixtures. Named-component
grammars using other separators are not modeled, and the scope extractor often
yields an empty scope for held-out cases, falling back to weak prefix checks.

**Recommendation:** represent leading-zero rules on structured grammar
components, or parse general component separators and digit runs.

### M2. Type-only rejection parsing uses a hand-picked word whitelist

**File**

- `harness/invariant/support/public_contract_checks.py`
  (`_TYPE_ONLY_ALLOWED_WORDS`, `_clause_is_type_only_str_rejection`)

The classifier recognizes short held-out-style clauses such as “raises
ValueError when text is not a str or string” but misses equivalent paraphrases
such as “when either argument is not a string”.

**Recommendation:** parse rejection clauses into structured predicates
(wrong-type vs empty vs length vs charset vs relation), rather than matching an
allowlist of surface words.

### M3. Audit precheck/retry includes failure-shaped heuristics

**File**

- `harness/design/test_audit.py`

Specific rules target observed failure shapes, including a bespoke
wrong-arity-lambda exception check and an additive literal-parametrize check
that only tests `rules.formula`/`entry.formula` while reporting “formula/example
verification”. Structured public examples are not evaluated there.

**Recommendation:** generalize additive-row verification to evaluate structured
public examples/formulas, and derive exception-authority checks from structured
contract metadata rather than failure-specific special cases.

### M4. Blind benchmark orchestration uses reference contract/invariants via a fake planner

**Files**

- `buildchain/bench_full_suite_parallel.py`
- `buildchain/design_heldout_bench.py`

`bench_full_suite_parallel.py` calls `run_case(...,
evaluation_mode="blind", planner_fn=dh.make_fake_planner(case,
include_visible_tests=False))`. `make_fake_planner()` loads the reference
contract and invariants from the fixture case.

This is not hidden source/test leakage into a real planner, but the run is not
an end-to-end blind planner benchmark. Labeling it simply “blind” is
misleading.

**Recommendation:** use a live planner for true end-to-end runs or label this
mode explicitly as fake-planner/reference-contract selftest.

### M5. Benchmark-level rubric synonym tables and recovery downgrade policy are task-shaped

**Files**

- `buildchain/design_heldout_bench.py`
  (`_rubric_expand_text`, `_SEMANTIC_CHARSET_ALIASES`,
  `_SEMANTIC_ZERO_RETENTION_ALIASES`)
- static-recovery exhausted handling in `run_case()`

The rubric compatibility layer hardcodes synonym/normalization tables for
held-out prose, and recovery failure downgrades blockers to warnings when the
blocking rule names are exactly `missing_case_obligation` /
`case_obligation_warning`.

**Recommendation:** move equivalences into fixture obligations/clause data and
implement waiver/downgrade policy as explicit metadata/config rather than
exact rule-name checks.

### M6. Fixture prose edits can toggle harness control flow

The recent H11/H22 wording edits were confined to task data. However, because
harness checks key on exact prose patterns, editing fixture prose still changes
prompt-card obligations and blocking validator behavior. This violates the
intended boundary even without task-ID branches.

**Recommendation:** make behavior declarative in structured contract metadata
so prose edits are presentation-only and cannot alter harness gating.

## 5. Areas that are clean or legitimately generic

- **No explicit held-out identifiers in `harness/`:** purity and vocabulary
  scans found no held-out case IDs, package names, module names, or symbol
  names in core harness source. Task IDs remain confined to `buildchain/` and
  `tools/test_*`.
- **No hidden-data injection in blind generation/recovery/audit:** aside from
  the derived-prompt leakage-audit exemption, blind generation prompts,
  static-recovery diagnostics, and audit prompts are built from public
  spec/contract/invariant/generated-test data; they do not receive held-out
  tests, gold source, mutants, baseline tails, coverage, or evaluation results.
- **Generic mechanisms:** `contract_conformance.py`, `pure_eval.py`, core
  AST/dataflow extraction in `case_coverage.py`, `test_sizing.py`,
  `static_recovery.py`, and most `test_audit.py` quote/derivation/AST-delta
  machinery are generic contract/AST mechanisms.
- **Safe preprocessing:** structured parametrize rendering/import
  normalization/pair-container unwrapping and unused-loop-target renaming are
  schema/AST-driven rather than symbol-name-driven.

## 6. Recommended remediation priority

1. **Leakage integrity first:** remove the derived-prompt exemption in
   `audit_leakage`, and change the test that accepts a hidden gold test name in
   an audit prompt.
2. **Remove prose-keyed semantic rules from core harness:** replace partition,
   attempt-limit, alphabet, prefix, separator, and leading-zero heuristics with
   structured contract metadata plus generic evaluators/parsers.
3. **Depoison the blind prompt:** delete the held-out-shaped checklist from
   `prompts.py`; retain only contract-derived generic instructions.
4. **Replace fail-open skip-word lists** with structural checkability and
   explicit unsupported diagnostics.
5. **Correct orchestration labeling:** separate fake-planner/reference-contract
   selftests from true live blind-planner runs.
6. **Strengthen generality tests:** add paraphrase/invariance regressions with
   neutral vocabulary and renamed identifiers; test failure modes, not just
   absence of banned tokens and old family names.
7. **Extend prompt-module hygiene coverage:** include diagnostic/recovery
   modules whose strings can reach model prompts in `BLIND_PROMPT_MODULES`.

## 7. Verification note

The latest full-suite acceptance run (`full-suite-generality42-20261231`,
`job-25c24cf5`) met the numerical acceptance targets: `22/24` pass, `18/24`
strict, `0` early aborts, `0` audit-introduced baseline failures, and clean
leakage. Those results demonstrate benchmark performance; they do **not**
establish semantic generality. This audit specifically identifies where
performance is supported by held-out-shaped rules and tests that should be
replaced or constrained before treating the generator as generally
reusable.
