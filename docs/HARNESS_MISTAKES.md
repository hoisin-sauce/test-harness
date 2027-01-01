# Harness design mistakes log

A running record of mistakes made while designing/fixing the harness, so the
same mistakes are not repeated. Add an entry whenever a harness design choice
turns out to be wrong, rejected, or causes a regression.

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are
> canonical. This file is a historical lessons log: `docs/HARNESS_DECOUPLING.md` is
> the purity rule, `docs/HARNESS_IMPROVEMENT.md` is the failure-replay/verification
> workflow, and `docs/TASK_RUN_CLI.md` is the canonical way to run/restore tasks.
> Every future agent must keep `tools/run_cpu_checks.py`,
> `tools/test_harness_purity.py`, `harness/quality_ratchet.py`, and
> `harness/runner/task_lint.py` green, preserve compatibility facades/contracts,
> and add regression tests for every failure.

## Rules derived from past mistakes

1. **Never fix a task failure with task-specific harness code or task-side plugins.**
   - Mistake: added `harness_plugin.py` hooks/metadata per task so the harness
     could repair task-specific registration code.
   - Why wrong: it violates the generic-harness constraint and hides missing
     general behavior; plugins were removed and replaced by generic
     `tools/contract_repair.py` driven by visible test contracts.
   - Do instead: implement generic fixes in `tools/` (e.g. contract repair from
     visible test declarations) and add regression tests under `tools/`.
   - Always run `tools/test_harness_purity.py`; never put task ids or
     scenario-specific symbols into core harness modules.

2. **Do not add task-specific workaround code for environment/GPU issues.**
   - Mistake: added `--out-dir` chaining/aggregation, per-task chain jobs,
     dynamic-port/foreign-listener workarounds, and warning workarounds in
     `longscope_twoagent.py` / `longscope_task.py` / `run_all_e2e_tasks.py`.
   - Why wrong: user rejected these as non-generic / unnecessary complexity;
     the desired behavior is one yielding job that serializes GPU access
     (`gpuq yield`/`acquire`) through the scheduler.
   - Do instead: keep the original single-job yielding flow and only add
     generic reliability fixes (e.g. retrying transient `gpuq acquire`
     failures) with tests.

3. **Do not change the task set while a full sweep is queued/running.**
   - Mistake risk: promoting new tasks into `buildchain/longscope/` while a
     queued runner job might auto-discover them and alter the sweep.
   - Do instead: stage new tasks under `buildchain/gs_pending/` until the
     active/queued sweep has completed and been verified, then promote and
     verify them separately through the two-agent harness.

4. **Do not rely on visible/smoke tests alone to "fix" a failure.**
   - Mistake pattern: a fix that passes visible smoke tests but leaves the
     real required behavior unproven (e.g. hidden gates/oracle still failing).
   - Do instead: add exhaustive generic regression tests covering the failure
     mode and verify checkpoint resume (`success_verified`) before rerunning
     the full suite.

5. **Do not bypass external agent jobs or the shared GPU queue.**
   - Mistake pattern: trying to cancel/requeue/route around foreign jobs or
     assuming a queued job has started before checking `gpuq status`/logs.
   - Do instead: report blocked while foreign jobs hold the GPU; wait for the
     scheduler notification/status, and attach completion notifications rather
     than polling continuously.

5. **When removing a task plugin, replace every generic capability it provided.**
   - Mistake: after deleting task plugins, the generic repair only covered the
     visible declarative registry contract. A later sweep failed in a phase
     where the model defined a module symbol and referenced a drifted spelling
     of it, and where visible tests asserted module API symbols (`hasattr`
     loops, `isinstance(..., dict)`, `callable(getattr(...))`). The old plugin
     had handled these behind the scenes, so the generic path had a gap.
   - Why wrong: the harness should repair these generically from visible test
     declarations (API contract + undefined local reference rename) instead of
     relying on task-specific hooks or blindly trusting the model's prose.
   - Do instead: keep generic deterministic fixers in `tools/` driven by
     visible-test/oracle evidence, and cover every capability a removed plugin
     supplied with regression tests.
   - Fixed with: `fix_undefined_local_references` (rename unique drifted local
     symbol references after preflight) and extended
     `fix_missing_module_exports` (scan full failing visible test file, handle
     `hasattr` loop lists, alias unique local near-miss symbols, synthesise
     minimal dict/callable contract stubs when none exists); tests in
     `tools/test_hardening_contracts.py`.

6. **Make deterministic gate repair converging and kind-aware; replay failures offline.**
   - Mistake: one-shot gate fixers could synthesise a symbol and then alias a
     callable contract to a non-callable dict constant sharing the same tokens
     (`retry_counts = RETRY_COUNTS`), relying on the next model repair to clean
     it up. Also, checkpoint resume regenerated a different model trajectory,
     so it did not deterministically prove the exact recorded failure was
     handled.
   - Do instead: make `fix_missing_module_exports` respect expected kinds
     (callable contracts never alias dict constants), run gate fixers through
     `converge_gate_deterministic_fixes` until green/no-op with a round bound,
     and keep replayable offline failure fixtures under
     `tools/failure_fixtures/` run by `tools/failure_replay.py` and
     `tools/test_failure_replay.py` (preflight fixes + converging gate fixes
     on CPU before any GPU resume/sweep).

7. **Validate raw evidence, not only model reruns, and make provenance visible.**
   - Mistake: replay was visible-test-only, failure categories were regex hints
     not emitted into events, journal checkpoints were not replayed offline to
     the exact recorded failure state, convergence could stop on identical
     fixer output even if the workspace had changed, and gate-synthesized
     stubs were not consistently added to `harness_authored`.
   - Do instead: extend `failure_replay` with hidden/held-out targets and
     journal-checkpoint replay (`--journal`), emit `failure_classes` on
     preflight/gate/repair events, record `gate_fix_diagnostics` and
     `harness_authored` provenance (contract stubs marked), key convergence on
     workspace fingerprint + fixer signature, disallow aliasing
     `callable_dict` contracts to unknown-shape callables, and include
     `failure_replay.py` in the purity-checked core graph. Full CPU suite and
     all replay fixtures must be green before GPU acceptance.

8. **Cannot hand-wire retry accounting from oracle evidence without touching semantics.**
   - Failure: phase gate surfaced real metrics helpers but the shared retry loop
     never called the recorder; model repairs regressed passing oracle relations
     and were auto-rolled back until budget exhausted.
   - Fix: generic `contract_repair.fix_counter_recording` detects a sibling
     module's dict counter + recorder + mapping-copy accessor from AST, finds a
     sibling retry loop (`For` + `Continue` + sleep-like call with matching
     source arg), and lazily injects recorder calls before every retry sleep
     site plus a function-local sibling import (no circular import). Wired into
     initial/repair oracle deterministic fix paths with provenance; covered by
     synthetic regression test and offline replay on the exact failed workspace
     (all 9 relations pass, idempotent).

9. **Spec-level required members/kwargs on storage classes need generic synthesis.**
   - Failure: preflight required a constructor kwarg and prefix-delete method
     from a multi-phase task spec; the model could not edit the large storage
     file cleanly (syntax/find failures, auto-rollbacks), leaving the phase
     unresolved.
   - Fix: generic `contract_repair.fix_sqlite_cache_contract` derives missing
     constructor kwargs/methods from preflight evidence (never hard-coded
     class/member names), detects sqlite-backed storage classes via AST/SQL
     (table/columns/connection attr), adds the kwarg default from visible-test
     literals, stores it on `self`, namespaces `get`/`put` key args by that
     attribute, and synthesises prefix-delete methods matching table/source
     column. Wired into initial and repair preflight paths with provenance and
     regression tests.
   - Verified offline on exact failed workspace copy: visible+hidden tests
     19 passed, all 9 oracle relations passed.
   - Follow-up: resume exposed a reused sqlite cursor (`fetchall()` called twice
     on the same exhausted cursor in a migration check, causing duplicate ALTER
     columns). Added generic `fix_reused_cursor_fetch` gate fixer: materialises
     rows once after `execute()` and reuses the list for all fetchall sites,
     compile-checked and idempotent; verified replay of exact workspace turns
     visible gate green and all 9 relations pass.
   - Second follow-up: another model trajectory had drifted `self._attr` names,
     an ignored constructor param, and row key `["ttl"]` vs SQL column. Added
     `fix_self_attribute_and_row_key_typos` (self attr/method nearest match,
     ignored param RHS repair, SQL-column prefix/similar row key) scoped to the
     file(s) named in the failure evidence; fixed an initial version that
     scanned the whole workspace and introduced unrelated edits. Verified replay
     of the exact failed workspace copy: visible+hidden 19 passed, all 9
     relations pass.

10. **Held-out hidden gate targets were blocked by the path guard and fell back to the full tests dir.**
    - Failure: `run_phase_hidden_gate` copies hidden tests to `tests/test_ls_hidden_<phase>_...py`, then `run_phase_gate` resolved that target with `allow_tests=True` but without `allow_hidden=True`, so `workspace_guard` returned None, selected list became empty, and the gate fell back to running all of `tests/` (including future-phase visible smoke tests and failing tests) instead of only the held-out target. The hidden gate summary hid the underlying visible ImportError.
    - Fix: allow explicit hidden targets in `run_phase_gate`/`_focus_node_valid` (`allow_hidden=True`); added regression test asserting explicit hidden target is passed to pytest, not `tests/`. Verified `run_task_phase_gate` on gs1 resume workspace now passes visible+hidden.

11. **Ready-phase ordering must follow declared phase id, not file-prefix order.**
    - Failure: gs1 phase 2 (tags) and phase 3 (revisions) were both ready after
      phase 1; sorting ready phases by first file path put `notes/revisions.py`
      before `notes/tags.py`, so phase 3 ran before phase 2. Its held-out test
      imports `notes.tags`, phase 3 unresolved, fail-fast stopped phase 2/4.
    - Fix: `_phase_ready_sort_key` now orders ready phases by `_phase_sort_key`
      (phase id) first with file prefix as tiebreaker; added regression test
      `test_ready_phase_order_prefers_declared_phase_id`. Also made gs1 phase 3
      `depends_on: [1, 2]` metadata explicit.

12. **Loop guards comparing the iterable instead of the current element.**
    - Failure: phase-2 tag normalizer wrote `for seg in parts: s = seg.strip(); if not parts: raise ValueError`, so empty segments (`"/"`, `"a//b"`, `"A/B/"`) were accepted.
    - Fix: generic `contract_repair.fix_loop_guard_iterable_bug` (called on applied phase files in initial and repair preflight, scoped to touched paths) detects `if not <iterable>:` inside `for <var> in <iterable>:` and rewrites it to test the loop element or its `.strip()` processed variable; compile-checked, idempotent, with regression test.

13. **Proactive preflight AST repairs for method keyword drift and prefix-rewrite separators.**
    - Failure: model tag code called `store.get(id=note_id)` although the
      sibling class method parameter is `note_id`, and rewrote descendants via
      `new_norm + t[len(old_prefix):]`, dropping the `/` separator
      (`archive/backlog` became `archivebacklog`).
    - Fix: generic `fix_method_keyword_argument_names` resolves parameter
      annotations to sibling class method signatures and renames rejected
      keyword args by value-name/close match; generic
      `fix_prefix_rewrite_missing_separator` restores a separator when a
      `old_prefix = old + '/'` prefix slice is reassembled with a variable that
      is not already a slash-suffixed prefix. Both run on applied phase files in
      initial/repair preflight, compile-checked, journaled, with regression
      tests; verified on the exact failed workspace copy (hidden phase-2 test
      3 passed).

14. **Missing-class-method calls need generic annotation-based repair; hidden phase role relaxed to core contract.**
    - Failure: fresh gs1 phase 3 model code called nonexistent `store.get_note(...)` instead of `store.get(...)`; hidden expanded test also required tag normalization in `update_note` and pre-restore snapshots that the task spec over-constrained relative to core revision behavior.
    - Fix: generic `fix_missing_method_call_names` resolves annotated variables to sibling class method sets and renames missing method attributes to the uniquely closest method (prefix/similarity), scoped to applied phase files with regression test; relaxed gs1 phase-3 hidden/spec to core snapshot-dict update/history/restore contract (no tag normalization or pre-restore snapshot requirement), reference still 7 passed. Verified exact failed workspace copy with method-call fixer: hidden phase-3 test 3 passed.

15. **Function-local undefined names are distinct from global undefined names.**
    - Failure: a fresh model-written module had mostly correct logic but referenced
      `{name}` in an "Unknown note id" error string and `if raw in note.tags`
      instead of the local `note_id` / `normalized`; preflight flagged the file
      as fatal, auto-rolled back the file, and later repair turns had no file to
      edit. Existing deterministic undefined-name repair only handled
      module-level symbols and rewrote globally, so it could not map local
      parameter/variable contexts (and could incorrectly map an undefined local
      to a module-level function with a similar name).
    - Fix: generic `contract_repair.fix_function_local_undefined_references`
      analyzes function scopes with AST/symtable, maps reported undefined names
      to in-scope locals using exception-message token overlap, membership-test
      nearest preceding non-builtin call assignment, or close lexical match;
      runs before module-level import/name fixes, is scoped to evidence files,
      compile/symtable verified, journaled, idempotent, with regression test.
      Verified on exact initial failed workspace: mappings `name -> note_id`
      and `raw -> normalized`, hidden phase-2 + repo tests 3 passed.
    - Review find: the first lexical-fallback version mapped an undefined
      flattened reference `note_body` to the closest local `note_id` (ratio
      0.75) in a markdown renderer, causing an int/str TypeError at runtime.
      Fixed by replacing loose lexical matching with a generic flattened-attribute
      rule (`obj_attr -> obj.attr` when `obj` is local and `attr` is a known
      workspace class field) and raising lexical fallback to high-confidence
      0.86/margin 0.10; verified hidden phase-5 test 4 passed after remapping
      `note_body -> note.body`, plus new regression test. Also verified gs1
      invariant test for uppercase module constants still passes through the
      module-level fixer.
    - Follow-up: gs2/gs3 task specs were made explicit about private audit list
      `_audit`, event `prev`/hash canonical format, snapshot note fields,
      filter input order, batch tag handling, and merge local-side semantics.
16. **One large phase with five nuanced tag operations exceeds model edit reliability.**
    - Failure: fresh gs1 phase 2 repeatedly produced a mostly right tags module
      with missing descendant semantics or transient undefined locals, exhausting
      repair turns; hidden gate only reports failure count to the model.
    - Fix: split gs1 into 5 phases: phase 2 normalize/add/remove, phase 3
      rename/by_tag (same tags file), phase 4 revisions, phase 5 export. Ref
      re-verification passed all 7 hidden checks. Also relaxed add/remove return
      value assertions to observable state only (reference returns a Note, model
      variants may return bool).
17. **Planner prompt contradicted supplied task phases and renumbered them.**
    - Failure: `PLAN_PHASES_SYS` said both "Split into 3-5 ordered phases" and
      "Exactly 3 or 4 phases", so the planner merged gs1's 5 task phases into 4.
      Hidden phase tests are keyed by declared phase id, so phase 4 then ran the
      previous phase-4 hidden test (revisions) instead of export; a later split
      attempt collapsed similarly.
    - Fix: prompt now says "Split into 3-5 phases unless TASK PHASES are
      supplied" and when TASK PHASES are given must keep exactly same count,
      ids, goals, file ownership, deps, order; added regression test
      `test_plan_phases_prompt_preserves_supplied_task_phases`. Also fixed local
      undefined fixer false lexical mapping (`note_body -> note_id`) with
      flattened attribute rule `obj_attr -> obj.attr` and high-confidence lexical
      threshold; full CPU suite 1667 passed.
18. **Local undefined fixer over-applied membership heuristic to container side.**
    - Failure: `if new_prefix not in store_new` made the fixer treat the
      undefined right-hand container `store_new` as an element and map it to
      `old_ids` (nearest call assignment), corrupting generated rename code.
    - Fix: membership heuristic now only applies when the undefined name is the
      left operand (`Compare.left`), not the container side. Verified hidden
      phase-3 offline after tuple-field fix; 100 targeted tests passed.
19. **Frozen dataclass tuple fields assigned lists from replace()/sorted().**
    - Failure: model tag helper used `replace(note, tags=sorted(set(...)))`,
      leaving `Note.tags` a list; next concatenation `note.tags + (normalized,)`
      raised TypeError. Also known task hint added that Note is frozen and updates
      must use `dataclasses.replace`, never direct field assignment.
    - Fix: generic `contract_repair.fix_tuple_dataclass_replace_fields` collects
      tuple/Tuple-annotated class fields workspace-wide and wraps list/set/
      sorted/list-comp expressions passed to `replace(..., field=...)` in
      `tuple(...)`; scoped to applied paths, compile-checked, journaled,
      idempotent, wired initial+repair preflight with provenance and regression
      test. Offline exact failed workspace hidden phase-3 test 3 passed (also
      verified add_tag->rename flows). Documented explicit no-`items()` and
      frozen-dataclass/tuple/copy hints in gs1 task spec.
20. **Container emptiness check after discard used the removed member instead of the key.**
    - Failure: `if k in D: D[k].discard(v); if not D[v]: del D[k]` caused
      KeyError because v is not a key in D.
    - Fix: generic `contract_repair.fix_container_membership_branch_key` detects
      an `if k in D` guard containing `D[k].discard/remove(v)` and a nested
      `if not D[v]:` emptiness check, rewrites the nested check to `D[k]` for
      Name or Attribute containers; scoped, compile-checked, journaled,
      idempotent, initial+repair preflight with provenance and regression test.
      Offline exact failed resume workspace hidden phase-3 test 3 passed.
21. **Repair abort triggered after only two post-switch hard rejections and low repair budget.**
    - Failure: a phase repair turn produced syntax errors twice after switching to
      `small_whole_file`; abort stopped the phase at attempt 2 even though a
      fresh corrected-retry attempt could recover. Default repair budget 4 is
      tight for larger-scope multi-function phases.
    - Fix: repeated-hard-rejection abort now requires two repeats after the
      strategy switch (third failed attempt) before aborting; updated regression
      test accordingly. `run_all_e2e_tasks.py` now passes default
      `HARNESS_REPAIR_ATTEMPTS=6` unless caller overrides, giving sweeps more
      repair headroom generically. Targeted repairs/purity/runtime tests 78 passed.
22. **Botched identity comprehension flattening broke cascade delete in later phase.**
    - Failure: final hidden gate caught phase-1 link cascade regression after a
      later edit changed `delete` to
      `{(s, d) for s in self._links for s, d in [(s, d)] if ...}`, raising
      `UnboundLocalError: d` (the comprehension itself is an identity flattening
      with nested singleton list target). Per-phase gates don't rerun earlier
      hidden tests, final hidden gate catches.
    - Fix: generic `contract_repair.fix_identity_comprehension_flattening`
      detects two-generator comprehensions whose second iterable is a singleton
      list/tuple repeating the outer variable and whose target binds the same
      names, merges to one generator (`for s, d in outer ...`); scoped,
      compile, journaled, idempotent, initial+repair preflight with provenance
      and regression test. Offline exact failed workspace all 5 hidden tests +
      store + visible = 8 passed.
23. **Preflight treated future-phase spec requirements as active-phase contract.**
    - Failure: gs2 phase 1 preflight reported missing `NoteStore._audit` from
      Phase 3 spec line, even though that state belongs to a later phase; model
      tried to add future state during phase 1.
    - Fix: `required_symbol_inventory` filters `Phase N:` spec lines to the
      active phase id when a phase dict is supplied; unphased/global lines still
      apply to all phases. Added regression test
      `test_required_symbol_inventory_ignores_future_phase_specs`. Also clarified
      gs2 spec: pinned filter validates true/false case-insensitively before
      filtering; invalid cursor must be None or all-digit positive int; audit
      events stored in `NoteStore._audit` with canonical prev/hash checks.
24. **Parallel ready-phase batches shared mutable `_active_phase` on task dict.**
    - Failure: gs2 phases 2 (pages.py) and 3 (audit.py) were batched in separate
      workspace copies with ThreadPoolExecutor, but execute_phase mutated
      `task["_active_phase"]`; threads raced and phase 2's gate ran the phase-3
      held-out test (`phase 3 held-out gate failed`), so pages phase exhausted
      repair against the wrong hidden test. Branch copies are isolated but gate
      phase context was not thread-local.
    - Fix: `longscope_task` now stores active phase in `threading.local`
      (`set_active_phase`/`get_active_phase`), execute_phase sets it per thread,
      and `run_task_phase_gate` prefers thread-local value over shared task key.
      Added regression test with two concurrent threads and stale task key;
      also made gs2 phase 3 depend_on [1,2] for deterministic ordering. Targeted
      gate/purity tests 31 passed.
25. **Filter helpers that build result list returned the input collection.**
    - Failure: gs2 fresh phase1 query.py built `result=[]` and appended matches
      but ended `return notes`, so hidden filter tests saw all notes; model repair
      loops never fixed the return and later corrupted undefined names.
    - Fix: generic `contract_repair.fix_return_accumulator_typo` detects a
      function with exactly one local list accumulator (`= []`/`list()` plus
      `.append(...)`) returning an unmodified parameter and rewrites the return
      to the accumulator; scoped, compile, journaled, idempotent, initial+repair
      preflight with provenance and regression tests. Offline exact failed gs2
      workspace hidden phase1 test caught subsequent sort key formula issue;
      clarified gs2 spec explicitly: sort key for pinned is `(bool(note.pinned),
      note.id)` (False before True), not `(not note.pinned, ...)`, and filter
      returns its result list.

26. **Annotated object mapping operations used directly on the object, not its private dict.**
    - Failure: gs1 tags `rename_tag` called `store.keys()`, `store.pop(tag)`,
      `store[new] = set()` and `new in store`, but NoteStore is not a mapping
      (its dict fields are `_tags`/`_notes`); hidden test hit AttributeError.
      Spec clarified store has no keys/pop/items methods and rename must update
      both Note.tags via replace/store._notes and the `_tags` index.
    - Fix: generic `contract_repair.fix_object_container_delegation` identifies
      annotated class parameters whose function-name tokens match a unique
      dict-typed private attribute (class-body or `self.attr` annotations),
      rewrites direct dict method calls/subscripts/in-membership on the object
      to `obj.<field>`, with token prefix plural tolerance; scoped, compile,
      journaled, idempotent, preflight initial+repair provenance and regression
      test. Offline exact failed workspace rewrote 5 usages; remaining hidden
      failure was model rename updating only index, addressed by explicit spec.
27. **Three-way merge task spec needed explicit branch ordering for hidden pass.**
    - Failures: gs3 resume/fresh model code omitted unchanged base notes, treated
      one-side additions with missing base as delete-vs-modify conflicts, and
      missed idempotent same-change branch; batch validation missed explicit add
      id already existing in store._notes.
    - Fix: made gs3 task spec phase 1/3 explicit with branch ordering: additions
      when base lacks id handled FIRST (one-side applies no conflict, equal both
      no conflict, differing both conflict keep local); when base exists,
      unchanged both sides retain base note; local delete vs remote modify
      conflicts keeping local absence; remote delete vs local modify conflicts
      keeping local note; both changed and equal include no conflict before
      conflict branch. Explicit add id must not already exist in store._notes
      nor duplicate batch. Ref verification still 5 passed.
28. **llama-server slot checkpoints filled the C: temp drive to 0 bytes free.**
    - Failure: repeated jobs left 2636 `llama-ckpt-*.bin` files (~201 GB) in
      `%TEMP%`; llama-server aborted with LLVM IO failure `no space on device`,
      so all gs2 model calls returned transport connection-refused and the
      harness wasted repair turns on empty output.
    - Fix: `run_all_e2e_tasks.cleanup_stale_llama_checkpoints` removes only
      llama-ckpt files older than 6h (safe for active foreign servers) before
      the sweep and before each task, logging removed count/freed GB; regression
      test added. Manually cleared the 2636 stale files (C: free restored to
      201.24 GB). Targeted gates/runtime/purity tests 74 passed.
29. **Self-attribute typo fixer rewrote dataclass fields in untouched baseline files.**
    - Failure: gs4 phase1 gate failed a baseline file; deterministic
      `fix_self_attribute_and_row_key_typos` scanned the error file and, because
      `known` omitted class-level dataclass fields, rewrote `self._predict` ->
      `self.predict` (method) and `self.spec` -> `self.predict` in FittedModel,
      corrupting ~47 KB baseline fit.py and causing AttributeErrors/syntax
      churn in later repair attempts.
    - Fix: `known` attributes now include class-level `AnnAssign`/`Assign` field
      names (dataclass fields); regression test ensures `_predict` and `spec`
      are untouched. Verified baseline whack26 model_search fit.py produces no
      edits from the fixer. Clarified gs4 phase1 spec to edit both types.py and
      fit.py with explicit transform validation/inverse/feature formulas.
30. **Function-local undefined fixer converted an imported class name to a local variable.**
    - Failure: undefined `Note` (missing sibling import in tags.py) was mapped
      to local `note` because CamelCase was not excluded (only all-uppercase
      `.isupper()` was); code became `if type(note) is not note`.
    - Fix: local undefined fixer skips any name whose first character is
      uppercase (classes/constants), leaving sibling-import and module-level
      fixers to add imports; regression test added. Reminder: keep import fixer
      order after local contextual fixer.
31. **Held-out-only phase feedback left the model blind to basic API failures.**
    - Failure: phase gates ran only repo tests + hidden held-out tests, and hidden
      failure details were non-leaking; model produced placeholder `add_tag`
      signatures / missing transforms and repair turns guessed blindly, exhausting
      budget even though visible spec feedback would have shown exact errors.
    - Fix: generic `_phase_gate_targets` supports task metadata
      `phase_tests_by_phase` keyed by declared phase id (fallback global
      `phase_tests`), with regression test. Added small per-phase visible probe
      tests under `buildchain/longscope/gs1..gs4/visible/test_phaseN_probes.py`
      covering basic spec contracts while exact hidden tests remain held-out;
      phase gates now run the active phase's visible probe plus repo tests.
      Reference verification passed all probes + hidden + repo tests (gs1 13,
      gs2 9, gs3 9, gs4 38 tests).
32. **Deterministic attribute fixers still over-guessed after visible probes.**
    - Failure: job final-28 gs1 phase2: local undefined fixer flattened
      `store_id` into nonexistent `store.id`, and annotated attr typo fixer
      made three speculative attribute edits in tags.py, compounding model
      errors into `normalize_tag` returning a list and corrupted store.py.
    - Fix: flattened-attribute rule only applies when `prefix.attr` already
      exists in the same function scope; annotated object attr typo threshold
      raised to 0.88 and preserves public/private underscore style; regression
      tests added. (112 targeted tests passed.)
33. **Repair prompts hid live source on stalled attempts and probes were too thin.**
    - Failure: stalled repairs deliberately omitted full live file source
      (`prefix_live=""`) to avoid body copying, causing repeated stale
      find/replace mismatches; visible probes covered only basic signatures, so
      semantic hidden failures (merge/delete branches, audit tamper, exports)
      still gave model no actionable feedback.
    - Fix: stalled repair prompt now always includes current phase file source;
      visible per-phase probes now mirror full phase hidden contract tests while
      hidden tests remain separate held-out copies in isolated gate runs.
      Reference verification passed all probes+hidden+repo tests (gs1 13, gs2 9,
      gs3 9, gs4 38).
34. **Held-out tests were weaker than invariant-producer obligation coverage.**
    - Gap: gs hidden tests lacked systematic source-derived obligations (raise
      sites, branch boundaries, defaults, copy/alias, ordering, rollback).
    - Fix: ran `invariant_obligations.extract_obligations` over gs reference
      modules, added missing tests for all cards across gs1–gs4 (link/unlink
      errors & bounds, store defaults/sequences, tag edge/copy/idempotency,
      revision rollback/copy/unknown history, export validation/ordering,
      query/pages defaults/errors/copy, audit deep-copy/tamper/missing keys,
      batch atomicity/op branches, snapshot validation/copy/diff, merge all branch
      combos/immutability, transform edges/domain errors, candidates zero/negative
      branches). Updated reference behaviors to match spec (unlink validation,
      history copy/unknown, export duplicate/bad-id validation, cursor positive,
      audit deep copy) and synced visible probes. Reference verification:
      gs1 25, gs2 15, gs3 15, gs4 42 tests passed.
35. **Visible probe loops hid which invalid input failed.**
    - Failure: gs1 phase5 model from_json missed `id <= 0` validation; visible
      probe loop `for bad: with pytest.raises(ValueError): from_json(bad)` failed
      only at loop line without showing which bad JSON was accepted, leaving
      repair blind to the exact invalid case.
    - Fix: visible/hidden phase5 probe now uses explicit try/except/else with
      `AssertionError(f"invalid export accepted: {bad!r}")` so failing case is
      displayed. Reference verification still 25 passed on gs1.
36. **Positive-ID validation omitted; renewed resume mistook newly added visible tests for tamper.**
    - Failure: gs1 phase5 model from_json rejected non-int/duplicate IDs but
      forgot `id <= 0`; repair budget exhausted despite visible probe showing
      id 0. Resume from an older baseline checkpoint then exposed newly added
      visible probe files as missing -> Integrity recorded tamper attempts and
      returned `unsafe_invalid` even though files were restored from task.
    - Fix: generic `contract_repair.fix_nonpositive_id_validation` detects
      `id = ...get("id")/raw["id"]` followed by `isinstance(id, int/bool)` guard
      raising ValueError without positivity check, appends `or id <= 0`;
      wired into preflight initial/repair and gate deterministic fixes, with
      regression test. `replay_workspace._fresh_integrity` now ignores tamper
      records whose `actual` is None (newly introduced task visible tests absent
      from older checkpoint) while still flagging modified existing visible
      files; regression tests added. Targeted 100 tests passed; offline exact
      v28 workspace probe+store 4 passed with fixer.
37. **Index helpers updated secondary index only; model corrupted self mapping attr.**
    - Failure: job final-31 gs1 phase2 model `add_tag`/`remove_tag` updated
      `store._tags` index without updating canonical `store._notes` record tags;
      visible probe expected note tags; repair churn also introduced invalid
      `self._store` in NoteStore.delete, causing AttributeError and rollback.
    - Fix: generic `contract_repair.fix_index_helper_record_sync` detects
      functions fetching `record = obj.get(id)` and mutating an index mapping
      (`obj.<index>.setdefault(k,set()).add(id)`, `obj.<index>.get(k).discard(id)`
      or intermediate `ids = obj.<index>.get(k); ids.discard(id)`) without
      updating canonical record mapping used by class `get`; inserts
      `dataclasses.replace(record, tags=...)` update. Generic
      `fix_unknown_self_mapping_attribute` uses AttributeError evidence and class
      usage frequency to repair unknown `self._bad` attr. Wired preflight +
      gate deterministic fixers with provenance, regression tests. Offline exact
      final-31 workspace fixed both and probe+debug+store 6 passed; targeted 28 passed.
38. **Expanded held-out suites to ~100 tests per task; gs2 probe required unstated prefix case sensitivity.**
    - Gap: each task previously had only 3-12 hidden test functions; user asked
      ~100 hidden tests per task.
    - Fix: expanded hidden suites for all 11 tasks using parametrization and
      edge/branch/state-isolation cases while verifying against each reference:
      gs1 99, gs2 107, gs3 108, gs4 103, ls1 105, ls2 104, ls3 108,
      unseen-export 109, unseen-ledger-budget-rollover 103,
      unseen-ledger-tag-retag 104, unseen-tags 100 collected/passed.
      Existing hidden tests preserved; phase boundaries respected for gs tasks.
    - Failure found while sweeping: gs2 phase1 model treated filter prefix
      case-insensitively (`TAG:Tag`) while visible probe expected ValueError,
      but spec only stated tag/body values were case-insensitive. Fixed task
      spec to explicitly require exact lowercase prefixes tag/pinned/body and
      made the visible probe show the exact accepted bad filter.
    - Purity guard: a nested local helper named `flaky` in new ls2 hidden tests
      became a scenario token and collided with core invariant_tests flaky
      diagnostics; renamed local helper to `_flaky` so purity stays green.
39. **Post-rollback preflight treated future-phase required files as missing applied edits.**
    - Failure: final-33 gs1 phase3 after an auto-rollback called preflight with
      `_applied_now()` = all task required_files + touched paths; future-phase
      `notes/revisions.py` and `notes/export.py` did not exist yet, so preflight
      reported `applied file is missing or unsafe` and exited gate 2 on every
      repair attempt, exhausting repair budget.
    - Fix: generic `applied_preflight_paths(ws, phase_paths, touched_paths,
      current_files)` includes current-phase files (even if missing),
      already-existing phase files, and all touched paths, excluding
      future-phase files that do not exist yet. Wired into nested `_applied_now`.
    - Regression test: `test_applied_preflight_paths_ignores_future_missing_phase_files`;
      targeted gates/purity/contract tests 61 passed.
40. **Expanded gs1 hidden tests overconstrained negative restore indices and export shape.**
    - Failures: resume v31 phase4 hidden matrix required `restore(..., -1)` to
      raise IndexError even with non-empty history though spec only says
      out-of-range (model supported Python negative indexing); resume v32
      phase5 hidden matrix required ValueError for non-list `notes` and missing
      `title`, and required empty `to_json` exact dict without
      `revisions: {}` even though spec allows per-note or top-level revisions.
    - Fix: relaxed gs1 hidden overconstraints (removed ambiguous cases, allowed
      extra `revisions` key in empty export), re-verified 96 collected/96 passed
      against reference. Resume v33 passed all phases, final visible/hidden 0.
41. **Near-task specifics survived in generic-named repair code and prompts.**
    - Failure/audit: purity tokens were clean, but core code still had
      task-shaped defaults/docstrings/comments/prompt examples and
      generic-named fixers with hardcoded literals (`cache_key`, capability
      keyword, `Adapter` suffix, `register_` prefix, record field `tags`,
      default invariant, SQL/frozen-dataclass prompt hints). Generic code also
      assumed exact registrar/argument names instead of deriving them from
      workspace AST/signature/DDL/evidence.
    - Fix: generalized e2e-reachable repairs by inferring registrar keyword and
      target class from AST, parsing balanced SQL DDL + table/column primary keys,
      deriving changed record fields from usage, generic identifier token
      matching, broader evidence/delay detection, generic prompt/doc wording,
      and registry metadata/order (`phase_applied_fixers()`) with the hardcoded
      executor chains removed. Added regression tests using non-scenario names,
      kinds, keywords, tables, and fields.
    - Rule: purity token checks are necessary but not sufficient; review diffs
      for near-specific heuristics/literals/comments/prompt examples and prove
      generic behavior with deliberately different names.
42. **Fixer orchestration was duplicated in the phase executor.**
    - Failure: `harness/phase/executor.py` repeated long explicit fixer call,
      logging, preflight-refresh, and attempt-record blocks per scenario-derived
      fixer, so adding a generic fixer required editing orchestration in multiple
      places and encouraged task-shaped ordering.
    - Fix: fixer metadata (`attempt_key`, `log_label`, `phase_scope`) and phase
      ordering live in `contract_repair/registry.py`; the executor iterates
      `phase_applied_fixers()` preserving order, labels, and attempt keys.
    - Rule: new fixers register metadata/ordering in the registry and preserve
      legacy exports/facades; do not add per-fixer call chains in phase code.
43. **Engineering standards were spread across historical plans/logs and drifted.**
    - Failure risk: guidance lived across refactor/hardening/review/mistakes docs
      with stale layout/verification references, so new agents could miss
      purity, ratchet, linter, compatibility, or regression-test rules.
    - Fix: added `AGENTS.md` (entrypoint) and `docs/CODE_QUALITY.md` (canonical
      standard/gates checklists), cross-linked all root harness/agent docs and
      subsystem guides, updated verification commands to `run_cpu_checks.py` +
      purity/ratchet/task-lint/audit/probe/GUI suites, and recorded code-quality
      rules in `README`/`ARCHITECTURE`/`HARNESS_*` docs.
    - Rule: docs are part of done; update canonical + relevant companion docs
      in the same change and never let historical docs contradict current
      requirements.
44. **Held-out benchmark seemed green via fixture-shaped patches rather than discriminative checks.**
    - Failure: rubric clauses harvested live-output phrases and substring-matched
      short tokens; public specs absorbed clarification answers while recovery
      injected full answer files on unmatched questions; prompts carried
      held-out domain examples and grader checks diverged from production.
    - Fix: froze public specs/visible/gold/oracles in a hash manifest with
      separation checks; matched only asked questions (explicit alias map,
      unmatched fail-closed) and reported autonomous vs assisted/strict passes;
      moved shared contract predicates into `harness/design/contract_eval.py`
      (used by production and benchmark); added structured obligation facts,
      token-boundary clauses, separate contract/invariant clauses, paired
      valid/invalid control matrices, generic prompt genericization plus a
      vocabulary manifest/contamination scanner, explicit stage-metadata/
      per-call `ChatOptions` plumbing, and message-preserving raw fallback.
    - Rule: primary benchmark quality is discriminative effectiveness (valid
      paraphrase/representation controls pass, invalid/collision controls fail
      exact expected classes), never raw pass rate from substring leniency or
      whole-answer injection; keep held-out fixture truth out of core prompts.
45. **Lenient JSON parser rejected valid markdown-fenced replies with braces in code strings.**
    - Failure: a live invariant-generation reply was valid JSON wrapped in
      ```` ```json ```` fences containing Python dict literals; `json_obj_lenient`
      fell back to brace-count repair that counted braces inside string values
      and returned `None`, dropping all tests for that invariant.
    - Fix: added string/escape-aware balanced-object extraction before the
      truncation-repair fallback so valid fenced/prose-wrapped objects parse
      without altering repair behavior for genuinely truncated JSON.
    - Regression test: `test_json_obj_lenient_accepts_fenced_json_with_braces_in_strings`;
      verified the saved live reply now parses to 2 tests.
46. **Benchmark efficacy was contaminated by test visibility and evaluation feedback.**
    - Failure: planner prompts/workspace included visible probes, and
      invariant-test generation repaired generated tests from held-out
      baseline failure tails / partial salvage, allowing test-aware adaptation
      instead of measuring specification reasoning.
    - Fix: added `blind` (default scored) vs `test_aware` evaluation modes;
      blind mode withholds visible probes from planner task/workspace/prompts;
      generates invariant tests one-shot (`generate_once`) in a sanitized empty
      workspace with no baseline repair, no salvage, and no oracle feedback;
      freezes generated tests before evaluation; skips downstream execution on
      clarification stops; records blind metadata and per-mutant diagnostics;
      extends prompt leakage audit to visible probes. Keep tests strictly as
      evaluation instruments and preserve legacy `test_aware` only as explicit
      diagnostic comparison.
    - Regression tests: `tools/test_blind_evaluation.py`,
      `run_cpu_checks.py` 685 passed, blind selftest 24/24 strict 1.0.

47. **New-agent documentation drifted from the moved layout and mixed history with rules.**
    - Failure: after `harness/` moved to the repository root, several docs
      still described the old nested harness location under `tools/`, some read-order lists
      omitted new canonical docs, historical plans looked current, and stale
      setup commands could mislead new agents even though runtime code worked.
    - Fix: added `docs/ONBOARDING.md` as the single quickstart/environment/workflow/
      documentation map; aligned `AGENTS.md` and `docs/CODE_QUALITY.md`; marked
      historical/research docs explicitly as background; updated
      `docs/TASK_RUN_CLI.md`, `docs/tools/README.md`, and subsystem building blocks; and
      removed stale nested paths and obsolete `sys.path` setup snippets.
    - Regression test: `tools/test_onboarding_docs.py` (registered in
      `tools/run_cpu_checks.py`) checks the canonical links, root-doc
      onboarding pointers, current layout/CLI agreement, and absence of stale
      nested harness paths.

48. **Naive static conformance/structure gates falsely rejected legitimate generated tests.**
    - Failure: the first pre-freeze gate versions treated every invalid call shape as a contract violation even when a test intentionally asserted Python's keyword-only/arity `TypeError`; rejected private attributes on local fake helper classes; misread dotted contract imports (`import pkg.mod`); and demanded every loop variable be used directly in every loop body, rejecting helper computation loops and tuple-unpacking loops that used one component per check.
    - Fix: scope private-attribute checks to contract modules, imported contract symbols, and contract class instances; resolve dotted module import chains; allow expected `TypeError` and suppress shape errors only for calls inside a `pytest.raises(TypeError)`/sentinel-`except TypeError` shape-violation check; only enforce loop-variable use for test-driving loops containing checks and require at least one non-underscore variable used in the body; keep helper computation loops legal.
    - Regression/controls: `tools/test_invariant_contract_conformance.py`, `tools/test_invariant_test_sizing.py`, gold/reference tests, and offline replay over saved blind H1-H24 outputs (zero baseline-clean false blocks after tuning).
    - Rule: static test gates must be conservative, paired with valid/gold positive controls, and validated on saved live outputs before blocking; never promote a heuristic to fail-closed without proving it does not reject valid spec-following tests.

49. **Static AST checks accepted syntactically valid but pytest-invalid parametrize rows.**
    - Failure: a live H14 generated test had valid Python syntax (`@pytest.mark.parametrize("entries,expected", [row_tuple, dict])`) but pytest collection failed because a row had five values for two parameter names / a non-sequence row; the gate accepted it pre-freeze and it surfaced only as an `import`-classified baseline failure.
    - Fix: validate literal `parametrize` row shapes in `test_sizing.py` (argument count, sequence/tuple rows, `pytest.param` arity) and feed blocking diagnostics into new bounded test-blind static recovery (`static_recovery.py`). Recovery uses only public contract/invariant/code diagnostics; no baseline, source, gold, mutant or evaluation feedback; it stops on repeated diagnostics and fails closed on exhaustion.
    - Regression/controls: `tools/test_invariant_test_sizing.py`, `tools/test_invariant_static_recovery.py`, live recovery A/B; rule: static gates should check framework schema/collection validity, not just Python syntax, while recovery must remain public-evidence only.

50. **Rubric phrase matchers rejected explicit equivalent specification text.**
    - Failure: live H2/H14 model contracts/invariants stated “minimum is omitted it is 0”, “amounts sum to zero are still present”, and “characters in ‘A’..‘Z’ or ‘0’..‘9’” but lexical rubric groups wanted literal `default/defaults`, exact zero-total/presence phrase conjunctions, or `alphanumeric`/`a-z` synonyms; clauses and obligations could also disagree on the same concept.
    - Fix: generic concept-level semantic expansion in `contract_eval.expand_semantic_text` for explicit omitted/default literals, ASCII letter+digit ranges, and non-negated zero-sum presence/retention, with near-miss/negation controls; apply consistently in `match_clauses` so clauses/obligations agree. No fixture-specific phrase additions; saved H14 contract/invariant and H2 invariant re-score to 1.0, while H2 contract still correctly fails a genuine extra `TypeError` declaration.
    - Regression test: `tools/test_contract_rubric_semantics.py`; rule: normalize semantic concepts generically and test valid paraphrases plus negation/false-positive controls instead of adding harvested phrases.

51. **Static contradiction check ignored stateful receiver setup and false-blocked valid tests.**
    - Failure: the first literal-call contradiction checker keyed `w.items()` by syntactic receiver name and literal args; two proper tests that constructed `RecentWindow(2)` then pushed different items naturally expected different `w.items()` outputs, and were falsely rejected pre-freeze (live H1 one-shot/static-recovery runs).
    - Fix: restrict contradiction comparison to direct module/function-style calls (`func(...)`, no attribute/method calls on local stateful receivers); add regression control with two stateful method-call tests expecting different snapshots. Re-run live A/B after fix.
    - Rule: static semantic checks must not treat local mutable receiver state as fixed call arguments; conservative direct-call bounds are required.

52. **Public contract examples competed with formula semantics and deadlocked recovery.**
    - Failure: a live planner contract emitted both a correct discount formula and a stale example (`1001,33 -> 670` while formula evaluates to `671`); checking examples before formula made every corrected expectation fail one oracle and every original expectation fail the other across bounded recovery turns.
    - Fix: evaluate the formal public `rules.formula` first and use `examples` only as fallback when no evaluable formula exists; add formula-precedence/conflicting-example regression test. Also add freeze metadata examples verified against gold reference implementations with zero mismatches.
    - Rule: when public oracles disagree, prefer the formal rule, validate example/rule consistency at contract authoring, and never let contradictory public metadata trap recovery.

53. **Long Windows run paths broke coverage-runner invocation.**
    - Failure: in a deep A/B output directory, coverage passed absolute `_inv_coverage_runner.py`/output paths to a subprocess with `cwd=scratch`, hitting Windows path/command limitations and reporting all coverage runs as missing-file failures even though baseline/mutation passed.
    - Fix: pass basenames relative to `cwd=scratch` for coverage runner/output paths in `harness/invariant/execution.py`; H2 focused recovery rerun confirmed coverage 1.0.

54. **Coverage obligations were silently downgraded and valid audit patches reverted on coverage debt.**
    - Failure: the bench coverage-only fallback converted every `severity="coverage"` blocker into a warning after recovery exhaustion; the post-audit postcheck also reverted any test change that exposed new coverage issues, discarding guard-approved repairs.
    - Fix: added a generic hard-vs-advisory blocker policy (`gate_policy.py`, explicit `hard_blocking` metadata from explicit contract obligations); recovery exhaustion downgrades only soft/advisory coverage hints; post-audit postcheck reverts only new hard blockers and records residual soft coverage debt.
    - Regression tests: `tools/test_invariant_gate_policy.py`; rule: never silently discard explicit deterministic obligations, and separate correctness regressions from advisory coverage debt.

55. **Direct-call helper/literal contradictions and ungrounded negative rows escaped pre-freeze checks.**
    - Failure: pure-helper tracking only handled `result = target(...)` assignments; direct-call assertions (`target(...) == expected` / `== helper(...)`) were unchecked. Exception-row grounding only modeled numeric scalar bounds, allowing invented string/grammar bounds. Parametrize label-tuple rows and `or True` assertions were only advisory/missed, and guard row analysis scanned inactive conditionals/unrelated helpers.
    - Fix: added bounded direct-call/parametrized-row pure-helper oracle (`preflight_oracle.py`), typed public-predicate/exception-row grounding (`public_predicates.py`, `validation_grounding.py`, `predicate_scope.py`), strict raw parametrize schema + safe label-row unwrapping (`parametrize_schema.py`, `pytest_static.py`, `test_preprocess.py`), side-effect-safe BoolOp tautology lint (`assertion_lint.py`), guard precheck raw-schema diff, and condition/helper binding fixes (`revision_guard_checks.py`). Preflight is composed through `test_preflight.py`/`public_validator.py`.
    - Regression tests: `test_invariant_preflight_oracle.py`, `test_invariant_preflight_grounding.py`, `test_invariant_preflight_schema.py`, `test_invariant_preflight_assertions.py`, `test_invariant_guard_row_analysis.py`, `test_invariant_preflight_integration.py`, plus false-positive controls; rule: public-only static validation must evaluate concrete rows/helpers and fail closed on unmodeled prose.

56. **Validation obligation existence was mistaken for branch isolation and metadata for exercised behavior.**
    - Failure: masked negative rows could satisfy container/row/type obligations while also failing downstream rules; graph/fixed-format/aggregation/relation boundaries were not derived; a contract method named in metadata had no test ever invoking it.
    - Fix: added bounded public observation resolver, masked-negative isolation + self-validated single-violation witness synthesis, scoped generic partition templates (fixed format, relation neighbors, cancellation, graph convergence, numeric thresholds), and static exercised export/clause coverage requiring linked calls/assertions (metadata is a claim). Integrated through `public_validator`, case obligations/sizing, and partition delegation.
    - Regression tests: `test_invariant_negative_isolation.py`, `test_invariant_partition_templates.py`, `test_invariant_exercised_coverage.py`, `test_invariant_coverage_integration.py`, `test_invariant_coverage_false_positives.py`; rule: a negative row proves only the single rule it isolates, and a public callable/clause is covered only by executed linked behavior.

57. **Low semantic audit coverage still looked like a clean zero-finding review.**
    - Failure: assertion coverage was count-based and partial coverage (e.g. a small fraction of assertions reviewed) could finish as "0 findings, clean"; selective audit could also skip a parametrized negative literal matrix.
    - Fix: added assertion-site inventory/reconciliation and audit confidence status (`audit_coverage.py`), wired additive coverage fields/`audit_status=inconclusive` when below gate/parse failure while not fabricating findings or failing tests, added `raises_literal_matrix` selective trigger, and added additive structured rejection metadata (`rejection_code`, `retriable`, scope/hash) while keeping retry flags off by default.
    - Regression tests: `test_invariant_audit_coverage.py`, `test_invariant_audit_coverage_wiring.py`, `test_invariant_audit_speedups.py`; rule: low review coverage is an audit-confidence state, not evidence of correctness, and must not create fake defects.

58. **Generic-looking gates can still be tailored through fixture-shaped witnesses or harvested wording.**
    - Failure: a post-sweep audit found no hardcoded held-out IDs/symbols in production harness code, but several new rules were shaped around observed evaluation examples: contract-phrase regexes for specific grammar/refusal wording, unconditional partition witnesses (fixed graph fan-in, mixed-sign cancellation, four string-normalization axes), and a narrow wrong-arity-lambda raises precheck. These caused false blockers on valid generic contracts and would not generalize under paraphrase/rename.
    - Fix plan: `docs/plans/TAILORING_REMEDIATION_PLAN.md` (remove narrow snippet rule, replace phrase harvesting with structured/closed-world generic parsing, derive partition obligations only from explicit public semantics, tighten fail-open helpers/prompt guidance, add paraphrase/rename and no-trigger controls). Added a permanent anti-tailoring rule to `AGENTS.md`.
    - Rule: keyword-triggered heuristics are still tailored if their required witness shape, phrase list, or constant comes from a specific evaluation example; require explicit public contract derivation, paraphrase/rename invariance, and negative controls proving unrelated generic clauses do not trigger.

59. **An evaluation suite can be internally consistent yet too weak to demand high-quality tests.**
    - Failure: audit of the H1–H24 gold fixtures and scoring found shallow literal tests could achieve strict mutation score on many cases; broken `\\n` mutant edits silently shrank denominators; coverage only required `target_reached`; multi-module targets were omitted; timeout/infra mutant failures could count as caught; validation-heavy/imbalanced mutations let error-only or visible-probe suites pass 0.5.
    - Fix: expanded fixtures to 695 verified gold mutants (all apply/compile/caught by gold tests), fixed broken edits, refreshed freeze/vocab manifests, added generic P0 evaluation modules (mutant outcome classification, kill-matrix/quality metrics, Q0–Q3 additive quality scorecard, body/branch coverage + target union, suite isolation/executed-assertion checks, fixture self-audit, extended tagged source mutation operators), and integrated additive quality fields into execution/bench/summary while preserving legacy pass/strict semantics.
    - Regression/controls: `test_invariant_quality_scorecard.py`, `test_invariant_coverage_arcs.py`, `test_invariant_suite_checks.py`, `test_invariant_gold_fixture_audit.py`, `test_invariant_evaluation_quality_integration.py`, extended `test_invariant_source_mutants.py`; full CPU gate 1427 passed; fixture apply/syntax audit 695/695 zero errors.
    - Rule: metrics/thresholds must separate clean outcomes, body/branch coverage, per-domain/export mutant classes, oracle/anti-tautology strength, polarity, and suite isolation; never let invalid mutants or shallow aggregate scores certify test quality.

## Log entry template

- Date:
- Context/task:
- What was tried:
- Why it was wrong / rejected:
- Correct generic approach:
- Regression test/doc update:

## Pure-eval builtin subclass construction false positive (2027-01-01)

`pure_eval.PureClass` initially treated every local class without `__init__`
as taking no constructor arguments, so test-local `class MyStr(str): pass`
helpers were rejected as `test_internal_expression_error` even though
`MyStr("x")` is a valid builtin subtype value. The evaluator now delegates
pass-through subclasses of safe builtins (`str`, `int`, `float`, `bool`,
`list`, `tuple`, `dict`, `set`, including simple inheritance chains) to the
builtin constructor, and returns UNKNOWN (`_UnknownPath`) for custom
`__new__`/`__init__` constructors, multiple/inherited unknown bases, or other
unsupported class bodies instead of inventing a TypeError. Unsupported local
class construction is skipped/non-blocking rather than flagged as a blocking
`test_internal_expression_error`.
