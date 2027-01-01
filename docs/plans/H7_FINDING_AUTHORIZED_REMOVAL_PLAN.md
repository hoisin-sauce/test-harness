> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an implementation plan/evidence note, not the canonical onboarding or operating rules.

# H7 Finding-Authorized Removal/Replacement Implementation Plan

Date: 2026-12-30
Scope: `harness/design/test_audit.py` (guard payload/decisions,
weakening/semantic-change deltas, derivation validation, revision retry),
`tools/test_test_audit.py`, `tools/test_harness_generality.py`.
Status: implemented 2026-12-30 (CPU regression green; fresh full-suite
validation in progress); no hidden/task-specific logic.

## 1. Observed Failure (H7-class)

Synthetic/held-out pattern:

- A generated test parametrizes inputs with a fixed negative assertion:
  ```python
  @pytest.mark.parametrize("text", ["([)]", "(", "()[]", "())", ...])
  def test_rejects(text):
      assert accepts(text) is False
  ```
- One row (`"()[]"`) is actually valid according to the public spec.
- Audit emits accepted findings of lens `spec_true_breaks_tests` that:
  - quote the exact public rule;
  - give the row as the concrete counterexample;
  - state the test asserts the wrong result and the fix is to remove/move
    that row (or replace the assertion).
- A separate coverage finding may also propose adding the row to the
  positive test. That positive patch is approved and applied.

The correct repair patch for the negative test:
- removes the contradicted row;
- optionally adds valid negative rows (all individually derived).

It was rejected because:

1. `_weakening_deltas` recorded a removed parametrize row; the guard model
   interpreted removal as unauthorized weakening because the public quote
   never literally says “remove `()[]`”.
2. Guard returned `removes_existing_check: true` but empty
   `removal_justification`, so removal validation failed.
3. Guard `expected_derivations` included the removal claim with
   `matches_patch: false` (“removal not explicitly authorized”).
   `_derivations_valid` requires every derivation item to be true/valid, so
   that single removal entry invalidated all valid derivations for added
   rows.
4. Rejection-retry feedback caused the next revision to keep the bad row and
   only add new rows; guard then rejected because the contradiction remained.

The missing feature is **finding-authorized removal/replacement**: when an
accepted `spec_true_breaks_tests` finding proves a specific existing
row/assertion contradicts the public rule, removing/replacing exactly that
item is authorized by the finding’s public quote, not “unapproved weakening”.

## 2. Non-negotiables

- Public-only evidence: findings, `spec_quote`, weakening deltas, generated
  code, contract/spec/invariants. No hidden data or benchmark IDs/vocabulary.
- Fail-closed: unauthorized removals/weakening, unrelated row/assertion
  removal, or removal without a valid public finding remain rejected.
- Guard safety: added expectations/rows still require valid guard/derivation
  checks; only removal authorization is normalized.
- Schema compatibility: new candidate/guard metadata fields additive;
  existing result fields remain.
- Preserve positive controls:
  - deleting a negative boundary row without `spec_true_breaks_tests`
    authority is still rejected;
  - `test_guard_precheck_rejects_boundary_weakening` stays green;
  - one rejected patch still does not reject independent patches.
- Core harness remains generic: no H7/benchmark literals in production code;
  tests use neutral synthetic contracts/functions.

## 3. Design

### 3.1 Deterministic authorized-removal extractor

New helper in `test_audit.py`:

```python
def _authorized_removals(candidate: dict, findings: list[dict]) -> list[dict]
```

Inputs:
- candidate name, `weakening` (removed rows/assertions/raises/
  `removed_parametrize`, new `removed_assertion_texts`), and relevant
  accepted findings whose `test_names` include candidate name.

Rules:
1. Only consider findings with `lens == "spec_true_breaks_tests"` and a valid
   public `spec_quote` (already filtered against corpus).
2. For each removed parametrize row:
   - normalize row text and unquoted literal value(s) (e.g. `'()[]'` and
     `()[]`);
   - match when the row literal/value appears in the finding’s
     `counterexample`, `problem`, or `fix` (normalized, case-insensitive);
   - record `{kind: "parametrize_row", text, finding_id, spec_quote}`.
3. For each removed assertion (need readable unparse alongside AST dump):
   - match when its unparsed assertion text appears in the finding text, or
     the finding explicitly names the contradicted assertion/row and the
     removed assertion is the test’s sole expectation change;
   - record `{kind: "assertion", text, finding_id, spec_quote}`.
4. Do **not** authorize:
   - removal of whole other test functions (already rejected separately);
   - removal of rows/assertions from a different test than finding target;
   - removal backed only by `spec_violating_passes_tests` (coverage) findings;
   - removal when no finding cites the removed row/value.
5. Deduplicate by `(kind, normalized_text, finding_id)`.

### 3.2 Readable removed-assertion metadata

Extend `_weakening_deltas`:

- compute an assertion dump→unparsed-text map from original code;
- add additive field `removed_assertion_texts: [...]` (and keep existing
  `removed_assertions` dumps unchanged).

This lets authorization matching and diagnostics refer to the actual
assertion text without guessing from AST dumps.

### 3.3 Guard payload and prompt

In `run_test_audit`, before guard messages/decisions (both initial and retry
candidate paths), attach:

```python
candidate["authorized_removals"] = _authorized_removals(candidate, kept)
```

In `_guard_messages` payload per patch add:

```json
"authorized_removals": [
  {"kind": "parametrize_row", "text": "'()[]'", "finding_id": "F1",
   "spec_quote": "exact public rule"}
]
```

Update `GUARD_SYS`:

- A `spec_true_breaks_tests` finding with valid public quote and concrete
  counterexample authorizes **removing/replacing exactly the contradicted
  parametrize row/assertion**, or moving it to a correct test/expectation.
- Do not reject solely because the quote does not literally contain the word
  “remove”; the contradiction plus public rule is the authority.
- For authorized removals set `removes_existing_check: true` and use the
  finding’s exact `spec_quote` as `removal_justification`.
- Do not emit `expected_derivations` for authorized removals; derivations
  are for added/changed expectations/rows only.
- Unrelated removals/assertions remain forbidden as before.

### 3.4 Guard decision normalization

In `_guard_decisions`:

1. **Approved patch with removals:**
   - Existing behavior when guard supplies a valid `removal_justification`.
   - New: if guard approves and `candidate.authorized_removals` covers every
     removed row/assertion in `weakening`, accept even if
     `removal_justification` is empty or `removes_existing_check` omitted;
     normalize the verdict metadata with the finding’s spec quote as
     authorization source.
   - If only some removed items are authorized and others lack valid
     justification → reject as before (no partial blanket authorization).
2. **Guard rejection solely over removal authority:**
   - Add a narrowly scoped deterministic normalization: if
     `authorized_removals` covers every removal in the patch and the guard
     reason is about removal authorization (e.g. contains removal/delete/
     silence/“never explicitly states”/“unapproved removal” language and
     does not raise a factual/derivation/added-row problem), re-evaluate as
     approve provided addition derivations pass.
   - Keep explicit rejection when guard identifies any added row/assertion as
     factually wrong, underived, or contradictory.
3. **Metadata:**
   - record additive `authorization_source: "finding:<id>"` and preserve
     reasons in guard metadata for diagnostics.

### 3.5 Derivation validation separation

Current issue: `semantic_changes.requires_derivation` counts additions, but
`expected_derivations` may include a removal claim with
`matches_patch: false`, causing `_derivations_valid` to fail all.

Implementation:

1. Keep `needed = min(6, max(1, total_additions))` based on additions only.
2. Before `_derivations_valid`, filter guard derivations:
   - drop entries whose claim is explicitly a removal/deletion/row-removal
     claim when that removal is in `authorized_removals`;
   - do **not** drop entries about added rows/assertions/arithmetic.
3. Validate the remaining derivations as before: at least `needed` valid
   entries, all with non-trivial steps, computed value, and
   `matches_patch is True`.
4. If the patch has both authorized removal and added rows, require valid
   derivations only for the added/changed expectations.
5. Optionally accept guard derivations presented as a separate
   `removal_derivations` field, but treat that as additive; existing
   `expected_derivations` remains supported.

### 3.6 Revision/retry feedback

- Include finding-authorized removal context in guard and rejection retry:
  - state which rows/assertions are pre-authorized for removal/replacement
    with finding ID/quote;
  - explicitly say “remove/replace the contradicted row; do not retain it in
    the same incorrect expectation”.
- On retry, preserve `authorized_removals` computation for retry candidates.
- Ensure retry prompt does not encourage a no-op that keeps the contradicted
  row (existing retry instructions still require addressing findings).

### 3.7 Precheck/removal-conflict alignment

- Keep `_precheck_candidate` protections for unauthorized removals and
  boundary weakening.
- For removed parametrize rows that are finding-authorized by
  `spec_true_breaks_tests` (exact row cited), skip `_removed_bound_conflict`
  (a quoted bound conflict was about protecting valid negative coverage; an
  explicitly contradicted row should not block its own authorized removal).
- Numeric row removal authorized only when finding cites that row and current
  evidence; otherwise keep conflict rejection.

### 3.8 Failure-safe behavior

- If authorization extraction cannot determine a row/assertion match, do
  nothing: guard's normal rejection applies (fail closed).
- If guard rejects for another reason, authorization does not bypass it.
- All existing guard/weakening tests remain unchanged.

## 4. Test Plan (neutral synthetic fixtures)

Add tests to `tools/test_test_audit.py` / `tools/test_harness_generality.py`:

1. **H7-class remove-row repair accepted:**
   - synthetic function/contract rule states balanced/valid value returns
     True;
   - test parametrizes valid row in expected-False test;
   - accepted `spec_true_breaks_tests` finding cites that row and exact
     public rule;
   - candidate removes row + adds valid rows;
   - guard receives `authorized_removals`;
   - derivation list includes removal claim + valid addition derivations;
   - result: patch accepted, bad row gone, valid rows present.
2. **Authorized assertion replacement:**
   - candidate changes `assert result is False` to expected matrix/derived
     assertion; finding cites assertion/row; replacement accepted.
3. **Unauthorized removal still rejected:**
   - `spec_violating_passes_tests` finding or no finding; removal rejected.
4. **Partial/extra removal rejected:**
   - candidate removes cited row plus unrelated valid row; rejected because
     extra removal is unauthorized.
5. **Removal-only authorization without valid additions still checks derivations:**
   - if patch adds rows without valid derivations, remain rejected.
6. **Guard rejection solely removal-authority normalized:**
   - mock guard reject with reason “removal not explicitly stated in quote”;
     authorized removal + valid additions → accepted; guard reason recorded.
   - mock guard reject with “added row contradicts spec” → still rejected.
7. **Retry preserves authorization:**
   - first guard rejection leads to retry; retry candidate removes row and
     adds valid rows; accepted without retaining bad row.
8. **Positive controls preserved:**
   - existing `test_guard_precheck_rejects_boundary_weakening` unchanged;
   - deleting a valid boundary row without `spec_true_breaks_tests` finding
     or `removed_bound_conflict` still blocked;
   - independent patch approval/rejection unaffected.
9. **Metadata schema:**
   - `authorized_removals`, `authorization_source`, and rejection details
     additive; no existing keys removed.
10. **Purity/generality:** neutral names only; full `test_harness_purity.py`
    and generality tests pass.

## 5. Sequencing

1. Add readable assertion text metadata + `_authorized_removals` helper with
   unit tests (pure functions, no model calls).
2. Update guard payload/prompt and guard decision normalization.
3. Fix derivation filtering/separation.
4. Wire retry candidate authorization metadata and feedback.
5. Run targeted audit tests + full invariant suite + purity/generality +
   69-probe false-positive audit.
6. Fresh H1–H24 sweep validation:
   - H7-class regression expected pass;
   - no audit-introduced baseline failures;
   - track audit-changed failing tests recovered vs rejected;
   - compare pass/strict against baseline 20/11 and recent sweeps.

## 5.1 Implementation Evidence (2026-12-30)

Implemented in `harness/design/test_audit.py`:

- Added readable removed-assertion text metadata and
  `_authorized_removals` / `_removal_fully_authorized` /
  `_filter_removal_derivations` / `_removal_only_rejection`.
- Guard payload now includes per-patch `authorized_removals`; guard prompt
  explains exact finding-authorized row/assertion removal/replacement.
- Guard decisions accept fully authorized removals with missing justification
  metadata, normalize removal-only rejection reasons while validating addition
  derivations, and filter authorized removal claims from derivation checks.
- Precheck preserves unauthorized/boundary weakening rejection while skipping
  the quoted-bound conflict only for explicitly cited, evidence-backed
  authorized numeric rows.
- Retry feedback includes accepted `spec_true_breaks_tests` removal context.
- Neutral synthetic tests added in `tools/test_test_audit.py` (authorized
  removal + additions accepted, partial/extra removal rejected, added-row
  contradiction still rejected; boundary-weakening positive control unchanged).
- CPU evidence: full invariant suite **246 passed**, design held-out bench
  **22 passed**, purity/generality/onboarding **15 passed**, 69-probe
  false-positive audit **0 remaining false positives**.

## 6. Acceptance Criteria

- H7-class patch (remove cited contradicted row + add valid rows) passes
  guard and is applied; final test suite has no contradicted row.
- Authorized replacement/removal changes never bypass added-row error checks
  or unrelated-removal protections.
- Derivation check requires valid derivations for additions and does not let
  authorized-removal entries poison them.
- Existing CPU suites green (238+ invariant tests, generality/purity,
  69/0 false positives).
- No hidden/gold data enters prompts or decisions; no task IDs/fixture
  phrases in `harness/`.
- Fresh full-suite sweep shows no H7-class failure, no audit-introduced
  baseline failures, and pass count no lower than baseline/current target.

## 7. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Over-permissive removal override | Authorize only exact row/assertion cited in a valid `spec_true_breaks_tests` finding for the same test; require all removals covered; keep unauthorized-removal tests. |
| Weak finding quote/fabricated row citation | Existing finding filter requires public corpus quote; row literal/value must appear in counterexample/problem/fix; unknown matches fail closed. |
| Guard rejection bypass masks added-row errors | Override only when rejection reason is removal-authority wording and no added/contradiction/derivation complaint; otherwise keep reject. |
| Derivation filtering hides missing addition derivations | Filter only explicit removal claims; require `needed` count from added/changed expectations and validate all remaining entries strictly. |
| Retry reintroduces bad row | Pass authorized removal context and feedback; tests assert retry removes/moves row and final suite has no contradiction. |
| Schema coupling/compatibility | Additive only; existing guard fields/tests unchanged when no authorized removal. |
