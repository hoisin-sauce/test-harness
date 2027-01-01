> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`, `docs/CODE_QUALITY.md`, and `docs/HARNESS_MISTAKES.md`. This document is root-cause evidence/analysis, not the canonical operating rules.

# High-Value Sweep: Root Causes of Failures and Non-Strict Results

## Scope and Evidence

Run: `full-suite-highvalue-20261231` (`job-a9699b39`), 24 cases, 19 pass / 13 strict, 5 baseline failures.

Artifacts inspected under:

`buildchain/design_heldout_runs/full-suite-highvalue-20261231/seed_0/<case>/`

For each case: `report.json`, `generated_tests.json`, `audited_tests.json` (when present), generated test code, contract/invariant clauses, baseline counts, mutation misses, coverage, audit findings, and guard accept/reject records.

Cases covered: all 5 baseline failures (`H20`, `H3`, `H22`, `H4`, `H13`) and all 6 non-strict passes (`H8`, `H9`, `H14`, `H17`, `H18`, `H19`).

## Executive Summary

| Case | Outcome | Mutation | Main root cause | Audit/guard contribution |
|---|---|---:|---|---|
| `H20_parse_cents` | failure | 8/20 (0.400) | Generated invalid row invents an upper digit limit absent from the public rule | Audit not called |
| `H3_slugify` | failure | 6/9 (0.667) | Hand-written expected table contradicts its own correct reference helper | Guard rejected a still-incorrect replacement patch |
| `H22_tokenpkg` | failure | 2/20 (0.100) | Expected table and duplicate-token block contradict its own correct helper | Guard rejected conflicting patch rows; no repair |
| `H4_get_with_retries` | failure | 2/10 (0.200) | Malformed `parametrize` row shape wraps values in tuples, crashing three tests at runtime | Guard rejected no-ops and an invalid candidate patch |
| `H13_parking_lot` | failure | 14/18 (0.778) | Manual state arithmetic mistakes 2 occupied/3 capacity for a full lot | Audit kept 0 findings; guard patched only validation tests |
| `H17_shopping_cart` | non-strict | 14/22 (0.636) | Entire public `remove` surface is untested despite clause/export metadata | Audit/guard reviewed add-focused tests but changed nothing |
| `H8_run_length_encode` | non-strict | 10/11 (0.909) | Missing case-sensitivity adjacency partition | Audit kept 0 findings |
| `H9_transpose_matrix` | non-strict | 9/11 (0.818) | Two negative tests are masked by downstream checks; one always-true assertion remains | Guard rejected a bundled, partly unsupported patch |
| `H14_ledger_totals` | non-strict | 18/20 (0.900) | Top-level container negatives masked; no zero-sum account case | Audit kept 0 findings; guard improved unrelated validation tests |
| `H18_sched_time_slots` | non-strict | 20/21 (0.952) | Colon-position negative case is masked by digit check | Audit kept 0 findings; guard rejected broken/unsupported patches |
| `H19_topological_order` | non-strict | 16/20 (0.800) | Masked container/endpoint negatives; no indegree >= 2 fan-in graph | Guard rejected a row/id-mismatched patch; no repair |

Common thread: most defects originate in generated test construction and are not introduced by audit or guard. Audit/guard mostly avoided adding new baseline failures (0 audit-introduced failures across the run), but several times they either could not repair the failing/gap-ridden test or only reviewed nearby validation tests.

---

## Detailed Case Analyses

### 1. `H20_parse_cents` — baseline failure

**Observed evidence**

- Baseline: 1/2 passed. `test_parse_cents_invalid_inputs_raise_value_error` failed with an exception (the tested 30-digit value `"123456789012345678901234567890"` did not raise `ValueError`).
- Public invariant: after optional `$`, the integer part is `0` or a nonzero digit followed by zero or more ASCII digits; no maximum length is stated.
- Implementation accepts arbitrary-length digit strings and returns the integer cents.
- Only the valid-input test remained in mutation scoring: 8/20 (0.400), coverage 83.3%; 12 mutants survived, including invalid-character/grammar mutants that the failing negative test would otherwise exercise.
- Audit was not called for this case (`audit_called = false`).

**Root cause**

1. The generated negative table invented a constraint (maximum integer length) not grounded in the public specification. It copied a plausible-looking "big number" into the invalid list instead of deriving invalid inputs from explicit rule violations.
2. The resulting baseline failure removed the entire invalid-input test from mutation scoring, hiding broad validation gaps.
3. Selective audit skipped the suite entirely, so no semantic review or repair was triggered.

**Generalizable fix suggestions**

- Build invalid-input rows from explicit negative rule categories, not free-form invented examples. For each row, require a machine-checkable grounding record: rule/clause violated, expected exception, and why the value violates that rule.
- Add a pre-freeze spec-consistency filter for exception rows: reject any invalid test case whose failure cannot be explained by a public validation clause. Do not let an ungrounded row silently fail baseline.
- Run at least a lightweight deterministic preflight on suites that selective audit skips; expensive semantic audit can stay selective, but structural/spec consistency should not be skipped.
- When a test fails baseline, feed the exact failure into a targeted repair pass before freezing, and report a diagnostic "potential mutation coverage including failing tests" metric so lost validation coverage is visible.
- In repair prompts, explicitly ask: "Does the public rule actually forbid this value, or was a bound invented?"

---

### 2. `H3_slugify` — baseline failure

**Observed evidence**

- Baseline: 3/4 passed. `test_slugify_max_len_truncation` failed an assertion.
- The test defines a correct reference helper implementing lowercase, non-alphanumeric collapse, hyphen strip, truncate, and trailing-hyphen strip.
- Several literal table rows contradict that helper:
  - `("hello-world", 6)` expects `"hello-"` instead of `"hello"`.
  - `("a-b-c-d", 5)` expects `"a-b"` instead of `"a-b-c"`.
  - `("hello---world", 7)` expects `"hello"` instead of `"hello-w"`.
  - `("hello---world", 8)` expects `"hello-"` instead of `"hello-wo"`.
  - `("hello---world", 9)` expects `"hello-w"` instead of `"hello-wor"`.
- The test compares direct calls:
  - `assert slugify(text, max_len=max_len) == expected`
  - `assert slugify(text, max_len=max_len) == _reference_slugify(text, max_len)`
- Audit ran two semantic passes and kept two findings, but guard rejected the patch because the proposed replacement still contained wrong rows for lengths 8 and 9 and bundled an unsupported keyword-only `TypeError` check.
- No test changed. Mutation score was 6/9 (0.667), missing truncation mutants because the failing truncation test was excluded from scoring.

**Root cause**

1. The expected literal table was authored manually and not derived from the test's own reference helper.
2. The helper-versus-literal contradiction checker did not catch the contradiction because the test never assigned `slugify(...)` to a tracked result variable before comparing it to both `expected` and `_reference_slugify(...)`.
3. The repair attempt was not minimal/accurate, so the guard correctly rejected it and no subsequent repair retry occurred.

**Generalizable fix suggestions**

- Extend pure local-helper contradiction analysis to direct-call assertions and parametrized rows: bind each distinct call expression to a symbolic/value result during static evaluation so `f(x) == literal` and `f(x) == helper(x)` are checked against each other.
- Before freezing, execute pure local reference helpers (or evaluate them symbolically) on every parametrized row and reject/repair rows where the helper output disagrees with the literal expectation.
- Treat "literal table vs local helper mismatch" as a high-priority preflight error with exact row-level diagnostics.
- On guard rejection, return the detailed row-level failure to a bounded repair retry that is allowed to fix only the erroneous rows. Keep rejection of bundled unsupported changes, but do not let a rejected bundled patch prevent an isolated minimal correction.
- Prioritize baseline-failing tests for audit/guard repair rather than spending patch budget only on validation tests.

---

### 3. `H22_tokenpkg` — baseline failure

**Observed evidence**

- Baseline: 1/2 passed. `test_tokenize_and_token_counts_behavior` failed an assertion.
- Correct reference helper uses `re.findall(r'[A-Za-z0-9]+', text)` and lowercases tokens.
- Literal row `("Hello123Hello", ["hello123", "hello"])` contradicts the helper: the helper produces one token `"hello123hello"`.
- The duplicate-token block is also self-contradictory:
  - It computes `ref_tokens` preserving duplicates, then for duplicate-bearing inputs asserts `tokenize(text) == list(seen)` using a deduplicating `set`, contradicting both the helper and the public duplicate-preserving behavior.
- Tests compare `tokenize(text)` directly to both `ref_tokens` and `expected_tokens`, so the tracked-result contradiction guard did not detect the mismatch.
- Audit kept three findings. Guard deterministically rejected the proposed behavior-test patch for conflicting expected values on duplicate rows, and rejected the type-validation patch for an unjustified exact `type(result) is dict` check. No tests changed.
- Mutation score collapsed to 2/20 (0.100); coverage 29.4% because the failing behavior test was excluded from scoring.

**Root cause**

1. Manual expected table and an auxiliary dedup check disagree with the correct reference helper and specification.
2. Direct-call assertions hide helper/literal contradictions from the existing tracked-variable checker.
3. The guard found the conflicts in a new patch but could not repair the original test; the module remained dominated by one broken behavioral test.

**Generalizable fix suggestions**

- Same direct-call helper contradiction evaluation as `H3`: evaluate every parametrized row against the reference helper and compare with the literal table before baseline execution.
- Add a static check for assertions derived from a different data interpretation than the helper, such as preserving-duplicates helper output versus comparing against `list(set(...))` / `list(seen)` when the expected contract preserves multiplicity.
- When a parametrized behavioral test is self-contradictory, produce a minimal correction patch that preserves original rows and corrects only contradicted values; give the repair model rejection details and require it not to bundle type checks not grounded in the spec.
- If any baseline behavioral test fails, treat its repair as the highest priority; mutation score is invalid while most behavior is excluded from scoring.

---

### 4. `H4_get_with_retries` — baseline failure

**Observed evidence**

- Baseline: 1/4 passed. Three tests failed with runtime exceptions:
  - `test_retryable_statuses_backoff_and_return`
  - `test_exhausted_retries_raises_source_error`
  - `test_default_retries_and_sleep`
- All three share the same malformed parametrization shape:
  - `@pytest.mark.parametrize("statuses", [([429, 200], "retry_429_then_ok"), ...], ids=[...])`
  - Only one parameter name is declared, but each row is a 2-tuple `(status_list, inline_label)`.
  - Pytest binds the entire tuple to `statuses`; `FakeClient` then returns a list or string as `status_code`, causing unhashable/type/exception failures in implementation logic.
  - Inline labels duplicate the separate `ids=[...]` list.
- Audit kept 0 findings. Guard deterministically rejected two no-op patches, rejected the `test_retryable_statuses_backoff_and_return` patch for 10 ids vs 8 rows and dead `retries=0` branches, and rejected the default-test patch for bundling an unnecessary `default_sleep(0.1)` invocation.
- Mutation: 2/10 (0.200), coverage 65%; only the one passing non-retryable test was scored.

**Root cause**

1. Generated test code misused pytest parametrization syntax: tuple-wrapped values with a single argname and redundant `ids`.
2. No static schema validation caught the mismatch between declared parameter names, row structure, and ids length before running.
3. Baseline failures were not repaired; guard rejection prevented worsening the file but did not correct the malformed original.

**Generalizable fix suggestions**

- Add a deterministic AST preflight validator for `pytest.mark.parametrize`:
  - ensure row arity matches the number of declared argnames (or `pytest.param` is used);
  - reject tuple rows where a single argname receives `(value, label)` patterns;
  - ensure `ids` length matches row count or use `pytest.param(..., id=...)`;
  - ensure generated ids are unique enough and not duplicated inline.
- Run pytest collection/baseline against the reference implementation before freezing, and feed exact collection/runtime errors into a bounded static-recovery repair.
- Improve static-recovery prompts to include actual exception text and line numbers; malformed parametrization should be a deterministic repair pattern, not a blind regeneration.
- When a candidate patch is rejected by guard for row/id mismatch, attempt a minimal corrected patch or flag the original test structure as invalid so a repair retry can fix the root cause.

---

### 5. `H13_parking_lot` — baseline failure

**Observed evidence**

- Baseline: 5/6 passed. `test_park_branches` failed an assertion.
- Test creates `ParkingLot(3)`, parks `"AAA"` and `"BBB"` (2 occupied, 1 space free), checks duplicate `"AAA"` returns `False` with state unchanged (`available() == 1`), then comments "Branch: lot full -> False" and asserts `lot.park("CCC") is False`.
- Correct implementation returns `True` for `"CCC"` because capacity is 3 and only 2 spaces are occupied.
- Audit kept 0 findings and checked 6/37 assertions. Guard approved patches to three validation tests (`test_capacity_validation`, `test_park_plate_validation`, `test_leave_plate_validation`) only; it did not touch the baseline-failing behavioral test.
- Mutation: 14/18 (0.778), coverage 96.6%; missed mutants include duplicate parking, parking beyond capacity, `park` returning `None` instead of `True`, and `leave` removing oldest plate. The failing behavioral test was excluded from scoring.

**Root cause**

1. Manual state arithmetic/capacity reasoning error in a branch test: the author advanced the narrative to "full" without actually filling the lot.
2. Hard-coded branch comments and literal booleans replaced a derived state oracle.
3. Audit/semantic review focused elsewhere; guard repaired nearby validation tests but did not prioritize the failing behavioral test.

**Generalizable fix suggestions**

- Generate stateful branch tests from a small reference state machine or simulation model; derive expected state/capacity by evaluating the model, not by hand-written comments.
- Add a deterministic state-consistency linter for tests using capacity/count invariants: whenever a test asserts `available() == 0`/full behavior, verify the number of setup insertions equals capacity (or compute expected state from prior operations).
- Prefer assertions derived from relational invariants (e.g., `available() == capacity - occupied`) and reference models, especially after repeated operations.
- Baseline-failing tests must be prioritized in audit and guard; guard patch budget should first attempt to repair failing tests and only then strengthen passing validation tests.
- Add a failure-triage stage that measures "baseline-failing test likely covers these surviving mutants" so mutation misses obscured by exclusion are visible.

---

### 6. `H17_shopping_cart` — non-strict pass

**Observed evidence**

- Baseline: 3/3 passed; coverage 70%; mutation 14/22 (0.636).
- Generated tests only three functions:
  - `test_empty_cart_initial_state`
  - `test_add_validation_and_success`
  - `test_add_merge_and_price_conflict`
- No test references `remove` at all, even though `ShoppingCart.remove` is an exported method and the contract includes the `remove_rules` clause.
- All 8 missed mutants target `remove`: zero quantity, default quantity two, return value zero vs `None`, partial removal deleting line, allowing over-removal, mutating before rejecting over-removal, `KeyError` vs `ValueError` for unknown SKU, keeping zero-quantity line after full removal.
- Audit ran two semantic passes, 2 findings kept, 30 assertions checked / 19 expected, 4 trace contradictions; guard called full review on the three test functions, applied no patches and rejected none.

**Root cause**

1. Contract/obligation matching checked declaration-level facts (export exists, clauses listed) but did not enforce that generated tests actually exercise every exported behavior/clause.
2. The generator produced a reasonable add-only suite and omitted an entire public method; completeness/audit did not treat missing method coverage as a blocking finding.
3. Low coverage (70%) and huge remove-mutant cluster were not converted into targeted repair.

**Generalizable fix suggestions**

- Enforce exercised-behavior completeness before freeze: map every exported public method/function and every public behavioral clause to at least one runtime-executed test assertion or branch; metadata presence alone must not satisfy coverage.
- Use static AST call/reference mapping plus coverage output to detect public methods never invoked; a missing exported behavior is a hard finding that triggers recovery/repair, not a soft audit note.
- Add clause-level test obligation checks: each behavioral clause must have a corresponding test (or explicit justified exemption) and the audit/completeness pass should verify actual executed assertions cover it.
- When mutation diagnostics show a cluster of surviving mutants in one untested API surface, target repair with concrete missing-behavior feedback (without hard-coding fixture names in harness logic; derive from uncovered exports/mutants generically).
- In guard/audit review, report "reviewed 3 tests, no patches" as a gap signal when a public method is unexercised; guard should not treat a no-op audit outcome as satisfactory when coverage/completeness gates fail.

---

### 7. `H8_run_length_encode` — non-strict pass

**Observed evidence**

- Baseline 2/2 passed; 100% coverage; mutation 10/11 (0.909).
- Missed mutant: `merge runs case-insensitively`.
- Valid inputs cover lowercase strings, empty, spaces, digits, ordering permutations, but no adjacent runs differing only by case (e.g., mixed-case adjacent letters).
- Audit ran two semantic passes (`parametrized_cases`, `ordering_semantics`), kept 0 findings.

**Root cause**

- The generated property inputs did not partition the alphabet/equality relation around case sensitivity. The reference helper uses case-sensitive `==`, but no input forces a distinction between same-case and case-insensitive equality at a run boundary.
- Audit's partition lens did not compute equivalence-class adjacency coverage or notice the missing case-sensitivity boundary.

**Generalizable fix suggestions**

- Add generic relation-boundary partition synthesis to generation/audit prompts for string/sequence rules:
  - same element repeatedly;
  - adjacent distinct elements;
  - adjacent elements equal under common transformations (case-folded, stripped, Unicode-normalized, ASCII-vs-non-ASCII) where the spec makes a distinction;
  - boundary pairs around whitespace, digits, punctuation, and non-ASCII characters.
- Require at least one input that distinguishes the declared relation from nearby plausible alternative relations (case-insensitive equality, whitespace-insensitive equality, sorting, etc.).
- In audit, deterministically check presence of boundary pairs derived from the public rule's predicates/comparators, rather than relying only on general "ordering_semantics" hints.
- Add property inputs with uppercase/lowercase adjacency when a rule mentions character equality/identity; keep the generation rule generic by deriving transformation classes from spec terms.

---

### 8. `H9_transpose_matrix` — non-strict pass

**Observed evidence**

- Baseline 3/3 passed; 100% coverage; mutation 9/11 (0.818).
- Missed mutants:
  - `accept tuples as the outer matrix`
  - `accept string rows as sequences`
- Relevant generated tests:
  - Non-list matrix negatives: `"not a list"`, `42`, `None`. When the outer type check is skipped, these still fail downstream because iterating/producing rows hits the row-type/length checks.
  - Non-list row negative: `[[1, 2, 3], "hello"]`. Length of `"hello"` is 5 while row width is 3, so the row-length check rejects it even if the row-type check is skipped.
  - Valid test contains an always-true predicate: `assert matrix == _reference_transpose(matrix) or True  # verify below`.
- Audit ran one semantic pass (pass 2 skipped), kept 0 findings. Guard rejected the proposed patch because it bundled unsupported list-type requirements and removed the existing assertion without authorization; no tests changed.

**Root cause**

1. Negative validation cases were not branch-isolating: each container/type negative also violated a downstream length/type check, so the targeted top-level/row-type validation mutants survived.
2. An always-true assertion remained in the valid test, weakening the test and inviting audit/guard conflict.
3. Audit missed the masked validation gaps; guard correctly rejected a non-minimal partly justified patch but no clean repair followed.

**Generalizable fix suggestions**

- Enforce validation-branch isolation as a generic test-generation invariant: for every declared validation branch/type check, include a negative case that satisfies all other validation constraints so only the targeted branch can reject it.
  - For top-level container checks, use a different container/iterable holding otherwise-valid inner rows/entries (e.g., tuple-of-lists for a list-only contract, set/generator of valid pairs for list/tuple-only containers).
  - For row/element type checks, keep length/arity valid so only the type check rejects (e.g., equal-length string row when strings are invalid).
- Add deterministic linting for tautological assertions (`assert X or True`, `assert expr == expr`), removing or flagging them as no-op coverage.
- In audit, simulate/symbolically evaluate whether a negative case is rejected solely by the targeted clause; an OR of multiple failing validation conditions is insufficient coverage.
- When guard rejects a bundled patch, split it into minimal finding-scoped subpatches and retry safe pieces; preserve rejection of unjustified additions while allowing authorized/no-op cleanup separately.

---

### 9. `H14_ledger_totals` — non-strict pass

**Observed evidence**

- Baseline 3/3 passed; 100% coverage; mutation 18/20 (0.900).
- Missed mutants:
  - `accept non-list/tuple entries containers`
  - `drop accounts whose total sums to zero`
- Negative container tests `total_by_account("ABC123")` and `total_by_account({"ABC123": 100})` also fail downstream item validation (iterating characters/keys yields invalid elements), so removing the top-level container check is masked.
- Public rule explicitly says accounts whose zero total sums to zero remain present entries, but no test uses cancellation amounts (positive + negative summing to zero).
- Audit kept 0 findings. Guard approved two valuable patches:
  - removed an incorrect object-identity/alias assertion and added no-whitespace/mixed-case normalization cases;
  - added input non-mutation check, bool/container amount negatives, and empty list/tuple checks.
- Guard's validation additions did not cover the two surviving mutants.

**Root cause**

1. Masked validation partition for top-level container type check.
2. Missing explicit zero-sum/cancellation partition even though the rule states it.
3. Audit did not map every clause to concrete test cases; guard focused on nearby validation gaps instead of the two uncovered semantic cases.

**Generalizable fix suggestions**

- Apply the same validation-branch-isolation rule: use e.g. a set/generator/other container of valid two-element pairs to isolate the top-level list/tuple requirement.
- Build a clause-to-case checklist from public rules: for every explicit clause (including zero-total retention, cancellation, ordering, collision, idempotence, empty-result behavior), require at least one concrete case unless explicitly impossible. Prompt generator/audit to enumerate the checklist before writing tests.
- For numeric aggregation rules, include cancellation/zero-sum, negative values, duplicate-key merging, and zero-result retention as standard partition classes when applicable to the public rule.
- Audit should test each clause against generated code/assertions deterministically, not just rely on "validation_heavy" hints.

---

### 10. `H18_sched_time_slots` — non-strict pass

**Observed evidence**

- Baseline 15/15 passed; 100% coverage; mutation 20/21 (0.952).
- Missed mutant: `skip the colon position check`.
- Wrong-length cases include `"090:5"` (length 5, but colon at position 3), so when colon-position check is skipped, minute slice `text[3:]` becomes `":5"` and still fails the ASCII-digit validation. Thus the existing negative case remains rejected by the digit branch and does not isolate the colon-position branch.
- Need a length-5 string with digits at positions 0,1,3,4 and a non-colon at position 2 (e.g., all-digit `"09005"` or `"09-05"`) so only the separator check can reject it.
- Audit kept 0 findings and checked 7/23 assertions. Guard deterministically rejected a patch introducing a broken test-local `_MyInt` subclass (`_MyInt(60)` constructor takes no arguments), and rejected the `test_parse_hhmm_wrong_length` patch for an invalid/unverified semantic derivation; no tests changed.

**Root cause**

1. Validation partition for fixed-position syntax only varied length/range/digit membership; it did not isolate separator position while preserving all other valid structural conditions.
2. Audit missed the masked separator branch; audit assertion-checking coverage was partial (7 of 23 expected).
3. Repair attempts introduced new defects or unsupported derivations, so guard correctly rejected them and the mutation gap remained.

**Generalizable fix suggestions**

- For fixed-format grammar validation, generate one negative per structural predicate while keeping every other predicate valid: wrong length, wrong separator character/position, each digit position non-digit, out-of-range component, non-ASCII digit, surrounding whitespace/sign, etc.
- Add a generic "single-violation" negative generator: start from a valid example, mutate exactly one character/component, and assert the expected exception; this naturally isolates each check.
- Audit should verify validation-branch isolation, not just total negative count.
- When guard rejects a candidate patch, return the exact deterministic/semantic issue to a minimal repair loop; prevent test-local helper constructions that are not validated for all parametrized inputs.

---

### 11. `H19_topological_order` — non-strict pass

**Observed evidence**

- Baseline 4/4 passed; coverage 98%; mutation 16/20 (0.800).
- Missed mutants:
  - `accept any iterable edges container such as a set`
  - `skip edge endpoint string validation`
  - `assign indegree one instead of incrementing`
  - `release successors while indegree is still one`
- Negative edge-container tests are `"ab"` and `{"ab": 1}`; both also fail downstream element-shape checks, so removing the top-level list/tuple container check is masked.
- No test passes a non-string edge endpoint. Existing unknown-endpoint test uses string `"c"`, so skipping the endpoint-string check does not get isolated. An unhashable non-string endpoint (e.g., list) would turn a skipped type check into a `TypeError` instead of the required `ValueError`.
- All valid order tests use chains or disjoint branches with indegree <= 1; none has a node with indegree >= 2 (fan-in/diamond). Thus both indegree increment and premature release mutations survive.
- Valid tiebreak test was strengthened by guard; guard rejected the validation-test patch because the ids list had 19 entries for 18 rows. Audit kept 0 findings; audit checked 0/24 expected assertion metrics.

**Root cause**

1. Masked validation partitions for top-level `edges` container and edge endpoint type.
2. Missing graph-shape partition around indegree >= 2 / converging predecessors, which jointly hides both indegree state mutations.
3. Guard rejected a patch with inconsistent parametrize ids/rows, and no repair followed to add the missing cases.
4. Audit's semantic/validation coverage was incomplete for the validation surface.

**Generalizable fix suggestions**

- Apply single-violation validation negatives and masked-branch isolation (set/generator of valid edge pairs for container check; unhashable/non-string endpoint for endpoint type check).
- Add state-machine/graph partition templates for indegree/ordering algorithms: indegree 0, 1, 2+; diamond/fan-in; multiple ready nodes; cycle; isolated nodes; verify release only after the final incoming predecessor is processed.
- For counting/state variables, require boundary values around thresholds (0/1/2, decrement to 0 vs decrement to 1) rather than only simple chains.
- Validate parametrize row/id consistency in a deterministic preflight and on guard failure trigger a minimal corrected patch retry.
- Audit completeness should ensure every validation branch and every state-threshold class is covered before labeling suite non-strict/strict.

---

## Cross-Cutting Root Causes and Generic Harness Improvements

### A. Test-oracle self-consistency is not enforced before baseline freeze

Affected: `H3`, `H22` (helper vs literal), `H20` (invented invalid bound), `H13` (manual state arithmetic), `H4` (malformed parametrize).

**Generic improvements**

1. **Pre-freeze semantic/test preflight** on generated tests:
   - evaluate pure local reference helpers for every parametrized row and compare with literal expected values;
   - support direct call expressions as well as assigned result variables;
   - validate each exception row against explicit public validation clauses, rejecting invented restrictions;
   - detect tautological/no-op assertions;
   - validate pytest parametrize schema (argnames vs row arity, inline labels vs `ids`, id counts).
2. **Fail-closed generation**: if preflight finds a contradiction or malformed test schema, trigger targeted static recovery rather than freezing a guaranteed baseline failure.
3. **Reference-model oracles for stateful tests**: derive expected available counts, totals, ordering, and return values from a model/reference helper; keep branch comments descriptive only, never sole source of truth.
4. **Plan validation**: if blocking gaps or constructed cases are missing, return them to the planner/generator rather than only hardening tests.

### B. Validation-branch isolation and partition coverage

Affected: `H8`, `H9`, `H14`, `H18`, `H19`, plus validation portions of `H20`/others.

**Generic improvements**

1. For every validation branch, require an isolating negative case that satisfies all other declared constraints. Add deterministic synthetic mutation checks or symbolic branch analysis in generation/audit to confirm the target predicate is the only rejection cause.
2. Generate single-violation negatives from valid examples by mutating one structural/type/value condition at a time (character classes, separator position, container type, element arity/type, bounds, signs, whitespace, Unicode).
3. Derive partition checklist from public rule predicates and comparators:
   - equality/case sensitivity/Unicode normalization;
   - container/element type vs length/arity;
   - fixed-position grammar (separator positions, digit positions);
   - numeric thresholds and state transitions (0/1/2+, fan-in/fan-out, increment/release).
4. Require clause-level explicit cases for special semantic rules (zero-sum retention, empty result, mutation-free behavior, default arguments, return `None`).

### C. Obligation/completeness semantics are declaration-level rather than exercised-behavior-level

Affected: `H17` (and contributes to all mutation gaps).

**Generic improvements**

1. Map every exported public method/function and behavioral clause to **executed test behavior** using runtime coverage plus AST/import/call mapping; an export/clause merely listed in metadata must not count as covered.
2. Treat unexercised public API or clause as a hard completeness finding that triggers targeted test generation/recovery before freeze.
3. Make completeness evaluation deterministic and separate from optional semantic audit, so missing entire behavioral surfaces cannot be masked by audit no-findings.
4. In guard/audit summaries, surface "no patches applied" when completeness/coverage gates fail; require actionable repair or explicit exemption rather than silent pass.

### D. Failure-driven repair and guard feedback loop

Affected: `H3`, `H4`, `H9`, `H13`, `H18`, `H19`, `H20`, `H22`.

**Generic improvements**

1. **Baseline failures always trigger targeted repair** with the failing test name, assertion/exception details, and relevant contract clause. Do not let baseline-failing tests sit while guard patches unrelated validation tests.
2. **Prioritize failing tests in guard/audit patch budget**: first fix baseline correctness, then strengthen coverage.
3. **On guard rejection, feed exact rejection reason back into a bounded repair retry** (row/id mismatch, conflicting helper values, unsupported derivation, broken test-local helper, unauthorized removal). The repair should produce a minimal finding-scoped patch; avoid bundling unrelated edits that cause whole patch rejection.
4. **Split bundled patches**: when a guard rejects a mixed patch, deterministically separate safe minimal corrections (e.g., fixing wrong literal rows, removing tautology) from unsupported additions so a valid correction can still land.
5. **Mutation diagnostics with baseline failures**: compute and report potential coverage/missed mutants that a baseline-failing test would likely cover, so scoring exclusion cannot hide major regressions.
6. **Audit coverage metric gate**: use checked-vs-expected assertion metrics as an actionable signal; low checked ratios in validation-heavy/non-strict cases (`H18` 7/23, `H19` 0/24, `H13` 6/37) should trigger a more complete deterministic validation pass or targeted repair.

### E. Selective audit blind spots

Affected: `H20` (audit skipped despite baseline failure); `H8`/`H14`/`H18`/`H19` (audit called but kept 0 findings despite clear mutation gaps); `H17` (findings kept but no repair).

**Generic improvements**

1. Keep expensive semantic audit selective, but run deterministic structural/spec/preflight/partition-completeness checks on **all** suites, every time.
2. If baseline fails, force deterministic triage/repair even when selective semantic audit would skip.
3. Add deterministic audit lenses for validation-branch isolation, relation-boundary partitions, public-method exercised coverage, and parametrize schema; these are cheap and catch the recurring classes above without fixture-specific heuristics.
4. Treat audit's "0 findings" carefully: when mutation misses are concentrated in an uncovered surface or validation branch, audit should return actionable findings rather than approve no-op.

---

## Suggested Implementation Priority

1. **P0: Deterministic test preflight** — helper-vs-literal direct-call evaluation, parametrize schema validation, exception-row spec grounding, tautology/no-op lint, and state arithmetic/reference-model checks. This directly prevents all five baseline failures.
2. **P0: Validation-branch isolation + clause-completeness gate** — single-violation negative synthesis and exported-behavior executed coverage; directly addresses most remaining non-strict cases and prevents `H17`-type omissions.
3. **P1: Baseline-failure repair loop with guard feedback** — manifest-driven minimal repair, failing-test priority, rejection reason retry, bundled-patch splitting.
4. **P1: Audit deterministic completeness lenses** — relation boundaries, state/numeric threshold partitions, validation isolation, audit checked-ratio trigger; keep semantic LLM audit selective behind these hard checks.
5. **P2: Diagnostic mutation visibility for baseline-failing tests** — report surviving mutants even when excluded from score, so missing validation coverage is visible before freeze/final report.

All suggested fixes are generic structural/semantic checks driven by public contracts, test AST, schema validation, reference helpers, coverage, and mutation classes; no held-out IDs, symbol names, fixture phrases, or domain-shaped heuristics belong in `harness/` implementation.
