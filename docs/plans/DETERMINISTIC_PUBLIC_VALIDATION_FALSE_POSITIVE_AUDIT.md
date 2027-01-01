> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel runs. This page is an audit/evidence note, not the canonical onboarding or operating rules.

# Deterministic Public-Validation False-Positive Audit

Date: 2026-12-30
Scope: `Z:\ivy-harness\research\bench\whack-arch`

## Scope and method

The deterministic public-validation pipeline in
`harness/invariant/support/public_validator.py` was split into small
assignments and audited by five parallel read-only subagents:

1. `deterministic_semantics.py` + integration
2. `test_sizing.py` + `test_quality.py`
3. `contract_conformance.py`
4. `public_rules.py` + `assertion_quality.py`
5. `runtime_guards.py` + `pytest_static.py` + `test_preprocess.py` +
   `prompts.ast_problems`

The main agent then reproduced representative high-confidence findings with an
executable verification harness (69 probes; initially 68 directly matched and
the remaining `contract_conformance` helper/`TypeError` case was confirmed by a
follow-up probe, for 69/69 confirmed false positives).

## Executive summary

All validator layers contain false-positive paths that can block or mutate
legitimate generated tests. The highest-impact classes are:

1. **Descriptor parsing by raw substring** (`deterministic_semantics`):
   words such as `point`, `interval`, `distinct`, `strictly`, `pairwise`,
   `list`, `dict`, and `int` trigger unrelated type/shape/range rules.
2. **No scope/binding/control-flow model** (`deterministic_semantics`,
   `contract_conformance`, `public_rules`, `test_quality`,
   `assertion_quality`): imports, aliases, local variables, params, guards,
   loops, rebinding, returns/skips, and shadowing are treated globally or
   conditionally-inactive branches are checked.
3. **Overbroad negative-test context detection** (`deterministic_semantics`):
   `try/except` failure guards in `else`, custom validation helpers, and
   indirect `TypeError` shape tests are still flagged.
4. **Exact AST/name heuristics without semantics** (`runtime_guards`,
   `pytest_static`, `test_preprocess`, `public_rules`,
   `assertion_quality`): prefix matches (`timer`, `timeout`), blanket
   `datetime` blocks, fixture decorator forms, dynamic parametrize rows,
   source-rendering position assumptions, and `!=`/`sorted`-style
   classification errors.
5. **Incomplete descriptor/formula/example matching** (`public_rules`,
   `deterministic_semantics`): unsupported formula operators fall back to
   stale examples, tuple/list/bool/int values are conflated, formula/equation
   assertions are counted as hardcoded literals.

---

## `deterministic_semantics.py`

### Blocking false positives

| # | Rule | Location | Valid test / why | Confidence |
|---|---|---|---|---|
| DS1 | `tautological_assertion` | `_tautology_issues` ~470-483 | `x = float("nan"); assert x != x`, or `assert next(it) == next(it)`—AST-identical operands are re-evaluated and NaN/stateful comparisons are legitimate | High (NaN) / Medium (stateful) |
| DS2 | `tautological_assertion` | `_copy_of_self` ~484-498 | `p = make_namedtuple(); assert p == tuple(p)`—not an identity copy if custom equality is under test | Low |
| DS3 | `tautological_assertion` | `_tautology_issues` ~470-474 | `f(valid_input); assert True`—assertion-free smoke test; weak, but valid | Low |
| DS4 | `contract_argument_type_mismatch` | `_check_descriptor` ~423-427 | `"int (not bool) >= 1, strictly positive"` with `f(1)`—`"str"` matches inside `"strictly"` | High |
| DS5 | `contract_argument_type_mismatch` / shape | `_check_descriptor` ~414-420, 448-452 | `"bool; true if point is inside the interval"` with `f(True)`—`"int"` matches `"point"`/`"interval"`; `"list of floats representing coordinates of a point"` rejected as ints | High |
| DS6 | `contract_argument_shape_mismatch` | `_check_descriptor` ~326-350 | `{"x": "int index into the list"}` with `f(3)`, or `{"x": "str input to split into a list of words"}` with `f("a b")`—any `"list"`/`"tuple"` word forces the argument itself to be a container | High |
| DS7 | `contract_argument_type_mismatch` | `_check_descriptor` ~328-333, 448-456 | `{"x": "dict mapping str keys to int counts"}` with `f({"a": 1})`; `{"x": "str; must not use a dictionary"}` with `f("abc")`—substring type checks | High |
| DS8 | `contract_argument_type_mismatch` | `_check_descriptor` ~399-420 | `"list of int or str tokens"` with `[1, 2]`, or `"list of int or float numbers"` with `[1.5, 2]`—first matching type wins; union semantics ignored | High |
| DS9 | `contract_argument_shape_mismatch` / type | `_check_descriptor` ~354-398 | `"flat list of ints (not a list of lists)"` with `[1, 2]`; `"list of non-empty lists of ints; rows may have different lengths"` with `[[1], [2, 3]]`; `"list of lists of str"` with `[["a"]]`; `"list of non-empty lists or tuples of ints"` with `[(1, 2)]` | High |
| DS10 | `contract_argument_shape_mismatch` | `_check_descriptor` ~399-413 | `"non-empty list of str; empty strings allowed"` with `[""]`—outer non-empty applies to elements | High |
| DS11 | `contract_argument_shape_mismatch` / type | `_check_descriptor` ~360-384 | `"a 2-element list or tuple [x, y] of ints"` with `[1, 2]`; `"list of ints; pairwise distinct"` with `[1, 2]`—`"pair"` matches `"pairwise"` and requires each scalar be a pair | High |
| DS12 | `contract_argument_type_mismatch` | `_check_descriptor` ~368-384 | `"list of (key, value) pairs with str keys and int values"` with `[("a", 1)]`—heterogeneous pair endpoints rejected | High |
| DS13 | `contract_argument_type_mismatch` | `_check_descriptor` ~294-298 | `"nullable str"` with `f(None)`—only `"none"`/`"optional"` recognized | High |
| DS14 | `contract_argument_bound_mismatch` | `_check_descriptor` ~300-315 | `"int (not bool) >= 0; negative (< 0) raises ValueError"` with `f(5)`—all inequalities in prose treated as hard bounds, including invalid/error branches | High |
| DS15 | `contract_argument_range_mismatch` | `_check_descriptor` ~316-323 | `"int seed; generated output lies in 0..100"` with `f(200)`—output range applied to input seed | Medium |
| DS16 | `contract_argument_shape_mismatch` | `_check_descriptor` ~433-446 | `"non-empty string of ASCII digits 0-9; whitespace trimmed first"` with `" 12 "`—digits-only ignores preprocessing/sign/separators | High |
| DS17 | argument binding | `_bind_values` ~252-268 | `f(*[1, 2], "ok")` for `f(x, y, z)`—`ast.Starred` shifts later literal into wrong parameter | High |
| DS18 | `contract_argument_shape_mismatch` | `_parametrize_envs` ~123-130 | `@parametrize("items", [[1], [2, 3]])` with `f(items)`—single-param list row unpacked as scalar `1` | High |
| DS19 | `contract_argument_bound_mismatch` | `_parametrize_envs` + main loop ~101-133, 526-541 | Param row `[0, 1, 2]`; `if x == 0: with raises... else: assert f(x)==x`—guarded positive call still checked with `x=0` | High |
| DS20 | `contract_argument_bound_mismatch` | `_parametrize_envs` / `_loop_envs` ~101-180, 529-541 | `@parametrize("x", [-1,-2])`; `x = -x`; `assert f(x)==x`—rebinding ignored, original negative values checked | High |
| DS21 | `contract_argument_bound_mismatch` | `_loop_envs` ~150-180 | `for x in [0,1,2]: if x == 0: continue; assert f(x)==x`—skipped iteration still validated | High |
| DS22 | type/bound | `_loop_envs`/main loop ~153, 526-541 | Separate positive loop `[1,2]` and negative loop `[True,"bad"]`; loop envs flat-unioned, contaminating positive calls | High |
| DS23 | `contract_argument_bound_mismatch` | `_literal_assignments`/`_loop_envs` ~136-168 | `cases = make_valid(); for x in cases: assert f(x)...; cases = [-1]; ...`—later literal overrides earlier iterable used by first loop | High |
| DS24 | negative context | `_in_raises_context`/`_has_failure_guard` ~52-98 | `try: f(-1) except ValueError: pass else: pytest.fail(...)`—failure guard in `else` not recognized | High |
| DS25 | negative context | `_in_raises_context`/`_is_raises_call` ~34-41,84-98 | `expect_error(lambda: f(-1))`, `with expect_raises(ValueError): f(-1)`, `assertRaisesRegex`—only literal `raises`/`assertRaises` recognized | High |
| DS26 | all arg rules | `_import_map`/`_call_entry` ~189-239 | `from otherpkg.helpers import f` mapped to unique contract symbol `pkg.mod:f`; local shadowing; cross-function import leak | Medium |

---

## `test_quality.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| TQ1 | `contradictory_expected_values` | `_extract_simple_contradictions`/`test_quality_problems` ~21-48, 102-132 | Two tests configure module/fixture state (`set_mode("fast")` vs `"slow"`) then `compute(1)` returns `2` vs `3`; direct calls assumed pure | High |
| TQ2 | `contradictory_expected_values` | alias collection ~60-80 | `result = build(1); result.append(2); assert result == [1,2]` vs `assert build(1) == [1]`—alias not invalidated after mutation/reassignment | High |
| TQ3 | `contradictory_expected_values` | alias collection ~59-66 | Helper assigns `result = fn(1)`, another test assigns `result = 99`; global alias dict attributes `assert result == 99` to `fn(1)` | High |
| TQ4 | `contradictory_expected_values` | `_call_key` ~28-48 | Local nested `def fn(x)` in test A vs module `fn` in test B; same text name treated as same callable | High |
| TQ5 | `contradictory_expected_values` | `ast.walk(tree)` ~54-88 | Assertion inside unexecuted helper/branch (`def check(flag): if flag: assert fn(1)==2; check(False)`) extracted as active | Medium |
| TQW1 | `weak_assertion_evidence` | ~111-123 | `assert isinstance(result, int) and result == 1`—substring `"isinstance("` marks whole assert weak though concrete check present | High (warning-only) |

---

## `test_sizing.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| TS1 | `parametrize_row_shape` | `_param_decorator_info` ~257-282 | `ROW_1=(1,2); ROW_2=(3,4); @parametrize("a,b",[ROW_1,ROW_2])`—non-Tuple/List row expressions rejected | High |
| TS2 | `parametrize_row_shape` | ~261-270 | `pytest.param(*(1,2))`—starred args counted as one value | High |
| TS3 | `parametrize_row_shape` | ~261-270 | Custom `param(x)` helper or `obj.param(...)` mistaken for `pytest.param` by bare name `"param"` | High |
| TS4 | `parametrize_arg_unused` | `_function_structure_problems` ~328-336 | `@parametrize("mode", [...], indirect=True)` fixture argument not referenced in body flagged unused | High |
| TS5 | `parametrize_arg_unused` | ~329-336 | `@parametrize("_case",[1,2]); def test(_case): ...`—underscore-prefixed intentional unused params not exempt (loops are exempt) | High |
| TS6 | `parametrize_arg_unused` | `_drop_assert_messages` ~48-51 + ~328-336 | `assert fn(1)==1, f"{label} failed"`—assert-message use stripped before param-use check | Medium |
| TS7 | `loop_variable_unused` | ~48-51, 357-373 | `for label in (...): assert fn(1)==1, label`—assert-message/loop `else` usage missed | Medium |
| TS8 | `unknown_obligation` | `_obligation_info`/`check_test_structure` ~391, 526-532 | `check_test_sizing([{...,"covers":["I1:clause:1"]}])` with default `invariants=None` blocks every covers value | Medium |
| TS9 | `loop_variable_unused` | ~345-373 | `for iteration in range(3): assert fn(1)==fn(1)`—descriptive repetition counter not underscore gets blocked | Low-Medium |
| TSW1 | duplicate-intent warnings | ~581-664 | Distinct tests sharing `intent`/`kind` but different `covers`/templates flagged duplicate/consolidate despite message "unless distinct obligations" | High (warning-only) |

---

## `contract_conformance.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| CC1 | `private_import_symbol` / `private_import_alias` | `visit_ImportFrom` ~320-323, `visit_Import` ~285-288 | `from pkg.mod import fn as _fn`—public `fn` with private local alias blocked | High |
| CC2 | `undeclared_import_symbol` | `visit_ImportFrom` ~314-342 | `from pkg import mod` when `pkg.mod:fn` is declared and `pkg` has no direct export—submodule branch is nested under `bucket is not None` | High |
| CC3 | call shape / module symbol | `_call_target`/`_validate_call_args`/`_record_assignment` ~196-233, 384-443 | Local `fn = lambda: 42` shadowing imported `fn`; helper parameter `fn`; same local shadowed by later import; module alias reassigned—imports permanently bound | High |
| CC4 | exception expectations | `_extract_exception_names`/`_validate_expected_names` ~35-47, 455-466 | `ValidationError as Err` then `pytest.raises(Err)`; helper parameter `exc`; alias names not resolved | High |
| CC5 | `unexpected_exception_class` / shape | `_shape_invalid_calls_in`/`visit_With` ~468-485, 499-521 | Helper `_bad_call()` calls `fn()` inside helper; `with pytest.raises(TypeError): _bad_call()`—helper call missing-arg flagged plus TypeError unallowed (verified with helper probe) | High |
| CC6 | `unstated_return_assertion` | `_record_assignment`/`visit_Assign` ~409-453 | `out = void_fn([]); out, = [7]; assert out == 7`—tuple/for/with/except/augmented rebinding doesn't clear `empty_return_vars` | High |
| CC7 | `unexpected_exception_class` | `_allowed_exception_context`/`_EXCEPTION_RE` ~24-25, 145-159 | Invariant names public exception class `Boom` (no Error/Exception suffix) exported by contract—only suffix regex captures names | High |
| CC8 | `unstated_return_assertion` | `_CALLABLE_KINDS`/`_record_assignment` ~20-23, 430-438 | `Box(2).size == 2` or `b=Box(2); assert b.size==2` when class export has empty/omitted `returns`—constructors treated as void callables | Medium-High |
| CC9 | shape/class vars | ~410, 396-406 | `b = Box(1); b, = [Other()]; b.add()`—tuple rebinding doesn't clear stale `class_vars` | Medium-High |
| CC10 | protocol fake checks | `_collect_local_classes` ~656-671 | Fake protocol implementation using `__call__`, inherited base methods, or class attr lambda rejected as missing methods | Medium |
| CC11 | `undeclared_module_symbol`/import | `visit_Attribute` ~361-380, `visit_ImportFrom` ~320-345 | `mod.__name__` / `from pkg.mod import __all__` flagged because dunders exempt from private check but not undeclared-symbol check | Medium |
| CC12 | `undeclared_module_symbol` | `visit_Attribute` ~372-380 vs package import ~335-342 | `tpkg.fn()` package re-export blocked despite `from tpkg import fn` allowed | Medium |
| CC13 | wrong duplicate symbol | `visit_ImportFrom` ~337-342 | `from tpkg import make` with both `tpkg.a:make` and `tpkg.b:make` picks first candidate arbitrarily | Medium |
| CC14 | `undeclared_import_module` | `_STDLIB_MODULES`/`_is_allowed_module` ~17-19, 266-276 | Contract documents `numpy.ndarray` input; `import numpy` blocked (only stdlib/pytest/unittest/contract modules allowed) | Medium |
| CC15 | `unstated_return_assertion` | `_direct_empty_return_calls` ~614-625 | `assert (push(xs), xs == [1])[1]`—void call used for side effect inside assertion expression blocked | Medium |
| CC16 | exception expectations | `_allowed_exception_context` ~145-159 | Contract `behavior` prose says `UserWarning`; invariant says warns; `raises` empty—warning class not recognized | Medium |
| CC17 | exception superclass | `_validate_expected_names` ~455-466 | Declared `ValidationError(ValueError)` caught via `pytest.raises(ValueError)`/`Exception`—no hierarchy info | Medium-Low |
| CC18 | `unexpected_exception_class` | `visit_With` ~494-504 / `visit_Call` ~574-581 | Ordinary API method named `warns`/`raises` (e.g. `log.warns(level)`) mistaken for pytest helper | Low-Medium |

---

## `public_rules.py` and `assertion_quality.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| PR1 | `contract_formula_mismatch` | `_check_test_code` ~546-594 | `result = f(2); assert result == 4; result = f(3); assert result == 6`—all assignments scanned before assertions; second overwrites binding | High |
| PR2 | `contract_formula_mismatch` | `_iter_active_asserts` ~509-519 | Param row `x=-1`: `if x < 0: pytest.skip(...); assert f(x) == expected`—skip/return/raise not terminating; assertion after if still checked | High |
| PR3 | `contract_formula_mismatch` | `_iter_active_asserts` ~524-529 | `try: assert f(x)==expected except ValueError: pass` for row that raises—try body assertion checked unconditionally; handlers/orelse all traversed | Medium |
| PR4 | `contract_example_mismatch` | `_eval_node`/`evaluate_formula`/`_check_expected` ~17-24, 90-99, 263-290 | Formula `x / 2` unsupported (`ast.Div` missing) falls back to stale example `4`; valid test `assert half(6)==3` blocked | High |
| PR5 | `contract_formula_mismatch` | `_imports_map` ~294-325 | `from pkg.other import f` mapped to unique contract `pkg.mod:f` fallback; valid `f(3)==9` blocked | High |
| PR6 | `contract_formula_mismatch` | `_imports_map` ~305-321 | Local `def f(x)` or fixture param `f` shadows import, still checked as contract function | Medium-High |
| PR7 | `contract_formula_mismatch` | `_call_values`/`_check_test_code` ~328-351, 582-592 | `x += 1; assert f(x)==expected`—param row value unchanged | Medium |
| PR8 | `contract_example_mismatch` | `_bind_call_params`/`_jsonish`/`_check_expected` ~223-285 | Example arg `[1,2]` conflates tuple `(1,2)`, bool/int, float/int, stringified dict keys; variadic signature binds empty env | Medium |
| AQ1 | `literal_expected_with_public_formula` / literal-only | `_classify_test` ~141-164, 208-215, 228-233 | `assert f(3) != 0` counted as literal expected `0`; two `!=` checks trigger literal-only warning | High |
| AQ2 | `literal_expected_with_public_formula` | alias map ~122-126, 151-156 | `result = g(3); assert result == 21; result = f(3); assert result == 6`—later alias overwrites earlier `g` attribution | High |
| AQ3 | literal warning | `_imports_map` ~48-82 | Unrelated `from pkg.other import f(3)==9` attributed to contract `f`, warns formula mismatch | High |
| AQ4 | `relational_assertion_missing` | `_is_weak_assert` ~102-108 + ~136-138 | `assert f(3) is not None and f(3) == 6`—substring `" is not None"` marks whole assertion weak, discards relational content | High |
| AQ5 | `relational_assertion_missing` | `_classify_test` ~141-170 | `assert f(3) + 1 == 3 * 2 + 1`—BinOp endpoints not counted relational | High |
| AQ6 | `literal_only_assertion_suite` | `_classify_test` ~147-164, 228-233 | `assert f(2) - 4 == 0; assert f(3) - 6 == 0`—algebraic formula checks counted literals, no relational | High |
| AQ7 | `relational_assertion_missing` | `_classify_test` ~177-180 | `assert math.isclose(f(3), 6)` / custom `check_relation(...)`—calls only relational if `all(`/`any(` in source | High |
| AQ8 | `literal_only_assertion_suite` | ~228-233 | Fires when contract has no formula/rule (`classify("a")==1`, `classify("b")==2`) despite message to derive from public rule | High |
| AQ9 | `relational_assertion_missing` | `_RELATION_HINT_RE` ~14-21 | Invariant word `"summary"` matches `sum\w*`; simple literal formatting test warns relational missing | Medium |
| AQ10 | typing stats | ~234-252 | `def test(*args, **kwargs)->None` counted fully annotated (vararg/kwarg omitted from annotation check); class-based tests uncounted | High |

---

## `runtime_guards.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| RG1 | `nondeterministic_time_use` | `runtime_guard_problems` ~86-96 (line 90) | `timer.time()`, `timeout.sleep()`, `timeline.monotonic()`, local injected fake `time = FakeTime(); time.sleep(5)`—`base_name.startswith("time")` matches any `time*` object | High |
| RG2 | `nondeterministic_datetime_use` | ~117-130 (line 126) | `from datetime import datetime; datetime(2020,1,1)`, `timedelta(...)`, `timezone.utc`—whole `datetime.*` namespace blocked, not just `now/utcnow/today` | High |
| RG3 | `nondeterministic_time_use` | ~119-125 | `from time import strptime; strptime("2020","%Y")`—whole `time.*` namespace blocked, not just clock/sleep functions | Medium |

---

## `pytest_static.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| PS1 | `unknown_test_fixture` | `fixture_defs` ~175-180, check ~199-209 | `@pytest.fixture()` with parentheses (also `scope=...`, `autouse=True`) not recognized as local fixture | High |
| PS2 | `unknown_test_fixture` | `_literal_str_list` ~38-47, extraction ~186-196 | `ARGNAMES = "a, b"; @pytest.mark.parametrize(ARGNAMES, [...])` treated as no parametrization; args flagged unknown fixtures | High |
| PS3 | `parametrize_row_shape` | `_parametrize_problems` ~116-133 | `CASE=(1,2); @parametrize("a,b", [CASE])`—non-literal row Name/Attribute/Subscript rejected | High |
| PS4 | `unknown_test_fixture` | `_KNOWN_FIXTURES` ~11-16 | Documented built-in `cache` fixture (and plugin fixtures) rejected as unknown | Medium |

---

## `test_preprocess.py`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| TP1 | structured parametrize render | `render_structured_parametrize` ~159-162 | File begins `from __future__ import annotations`; renderer prepends `import pytest`, producing invalid future-import order / SyntaxError | High |
| TP2 | structured parametrize render | ~159-170 | `from pytest import mark` or function-local `import pytest` satisfies import regex, so inserted `pytest.mark.parametrize` name is undefined at module scope | High |
| TP3 | wrong function decorator | ~143-172 | Entry contains `def test_helper()` followed by `def test_matrix(a)`; regex inserts targeted decorator on `test_helper`, leaves `test_matrix` unbound | Medium-High |
| TP4 | `structured_parametrize_conflict` | `_strip_existing_parametrize` ~46-49, conflict ~135-142 | Docstring/comment contains literal `@pytest.mark.parametrize`; regex sees conflict and rejects valid metadata | Medium |
| TP5 | import normalization | `normalize_contract_imports` ~199-235 | `from numpy import f` / `from tpkg.other import f` rewritten to contract `pkg.mod:f` when symbol name collides, even if real non-stdlib module exists | Medium |

---

## `prompts.ast_problems`

| # | Rule | Location | Valid example / why | Confidence |
|---|---|---|---|---|
| AP1 | `tautology` | `_guarded_fallback_assert` ~840-845 | `try: result = f(1) except TypeError: assert False, ...`—handler `assert False` rejected because try body has <2 statements, though it is only reachable on wrong exception | High |
| AP2 | `tautology` | `_guarded_fallback_assert` ~844-845, `_is_broad_handler` ~766-771 | `try: value=f() except Exception as exc: assert False, ...`—broad handler containing failure `assert False` rejected though handler is exceptional path | Medium |
| AP3 | `tautology` | tautology loop ~853-857 | `if not accepts(x): assert False` / `for ...: if ...: assert False`—reachable non-try failure branches rejected as tautology | Medium |
| AP4 | `tautology` | `_guarded_fallback_assert` ~792-851 | `with pytest.raises(ValueError): int("bad"); assert False`—guarded fallback inside `pytest.raises` not recognized; `assert 0` variants rejected | Medium |
| AP5 | `network import` | `BANNED_IMPORTS` ~131-132, scan ~858-866 | `from urllib.parse import urlparse` / `from http import HTTPStatus`—pure stdlib utilities blocked as network imports | Medium |
| AP6 | test presence | ~713-715 | `class TestFoo: def test_bar(self)`—valid pytest class tests rejected ("must define at least one test_ function at module level"); may be intentional | Low |

---

## Recommended fix order

1. **Stop raw substring classification in `deterministic_semantics._check_descriptor`**:
   parse leading type clauses with word-boundary regex; support unions, optional/nullable,
   container-of vs scalar, capability words (`can contain`, `maps`, `output`, `returns`),
   and only apply bounds/format constraints explicitly scoped to the argument.
2. **Add scope/binding/control-flow awareness** for import/call attribution and
   parametrize/loop checks in `deterministic_semantics`, `contract_conformance`,
   `public_rules`, `test_quality`, `assertion_quality`.
3. **Fix negative-test context detection**: `try/else` failure guards, helper/custom
   raises contexts, indirect `TypeError` shape tests.
4. **Harden static parsers**: `@pytest.fixture()` call decorators, variable argnames,
   row expressions, `pytest.param(*...)`, `ast`-based structured-parametrize rendering
   and import placement, built-in fixtures.
5. **Narrow runtime/network heuristics**: exact import modules/attributes instead of
   `startswith("time")`/whole `datetime.*`; word-boundary import bans (`urllib.parse`
   allowed, `urllib.request` blocked).
6. **Fix formula/example and assertion classification**: positional alias binding,
   control-flow terminators (`return`/`skip`/`raise`), unsupported operators in
   formulas (parse all safe arithmetic or evaluate robustly), strict type identity in
   example matching, `!=`/BinOp/helper relational classification.
7. **Audit tests**: turn each confirmed probe into a regression test as fixes land;
   keep all current false-positive probes in a permanent CPU test matrix.

---

## Implementation status (2026-12-30)

All confirmed audit findings were fixed with conservative public-only logic;
genuine positive controls remain blocking.

| Slice | Implemented fixes |
|---|---|
| `deterministic_semantics.py` | Word-boundary/plural type tokens; primary-type descriptor parser with scoped bounds/ranges; nullable/None synonyms; pair/pairwise handling; union/negated/nested-shape descriptors; digits-only precision; starred-arg expansion; single-param list rows; rebind filtering; per-call order-aware loop envs with control-flow skip; try/else and custom negative helpers; per-function exact import attribution and local shadowing; NaN/side-effect/call-assigned tautology exemptions. |
| `test_quality.py` | Per-function scope, setup/mutation invalidation, local-definition/import attribution; skips controlled/stateful paths; AST-aware compound weak assertions. |
| `test_sizing.py` | Named row expressions, true `pytest.param` loosening/starred rows, custom helpers, indirect fixtures, underscore/assert-message uses, loop `orelse`; unknown obligation only with supplied invariants; duplicate-intent warnings only for identical normalized templates. |
| `contract_conformance.py` | Public symbols under underscore local aliases; package submodule imports; alias clearing on all bindings/scopes and parameter/local shadowing; exception aliases and dynamic helper params; transitive helper `TypeError` shape allowances; constructors exempt from void returns and value-only empty-return assertions; local class `__call__`/inheritance/class-attr lambdas; dunder/package re-export/ambiguity handling; contract-documented third-party modules; pytest-helper-only raises/warns; warning prose. |
| `public_rules.py` | Sequential result-binding snapshots; skip/return/raise control-flow termination; guarded `try` skipping; division support and no stale-example fallback on unsupported formulas; exact import attribution and local shadowing; parametrize rebinding skip; strict example type/value/env matching and variadic binding. |
| `assertion_quality.py` | `!=` no longer treated as literal expected; sequential per-function alias and import attribution; compound weak assertions; BinOp/formula-`==0`/helper relational classification; literal-only warning gated on public formula/rule; relation regex word fixes; varargs/class-based typing stats. |
| `runtime_guards.py` | Exact imported `time`/`datetime` resolution with local/module shadowing; only nondeterministic clock/datetime functions blocked; deterministic `datetime(...)` and `time.strptime` allowed; injected/local fake clocks allowed. |
| `pytest_static.py` | `@pytest.fixture()` call forms, module-constant argnames/rows, non-literal row expressions, documented `cache` fixture. |
| `test_preprocess.py` | Future-import-safe pytest import insertion; real module-level pytest binding detection; AST-targeted decorator insertion; AST decorator conflict detection; no rewriting of existing unrelated third-party imports (`numpy`). |
| `local_attribute_guards.py` | Scope-aware checks for undefined attribute reads on fully inspectable test-local classes and their instances (including `self`/`cls` method accesses and constructor results); skips unknown bases, class decorators/metaclasses, dynamic hooks (`__getattr__`, `__setattr__`, `setattr`/`__dict__`/`vars`) and unresolved bindings; allows attributes assigned in the test scope or via literal `setattr`. Wired into `public_validator.py` and `prompts.ast_problems`. |
| `prompts.ast_problems` | Guarded falsy/failure sentinels allowed in handlers, reachable conditionals, `pytest.raises`, broad failure handlers; `urllib.parse` and `http.HTTPStatus` allowed while network modules remain blocked; `Test*` class tests accepted; undefined local-class attributes rejected. |

### Verification evidence

- `buildchain/verify_public_validation_false_flags.py`: all 69 historical
  false-positive probes now report **TOTAL 69 REMAINING_FALSE_POSITIVES 0**
  (nonzero exit if any regress).
- New permanent CPU regression matrix:
  `tools/test_public_validation_false_positive_regressions.py` —
  **11 passed** (includes genuine positive controls).
- Local-class attribute guard regressions:
  `tools/test_invariant_local_attribute_guards.py` - **6 passed**
  (missing instance/method/class attributes blocked; defined/inherited/test-
  assigned attributes accepted; unknown bases and dynamic attribute constructs
  skipped).
- Targeted module suites:
  contract conformance, sizing, quality, public rules, assertion quality,
  runtime guards, pytest static, preprocess, guard fallback, and false-positive
  regressions — **63 passed**.
- Full invariant suite `tools/run_tasks.py invariants` — **197 passed**.
- Held-out bench suite `tools/test_design_heldout_bench.py` — **22 passed**.
- Documentation guardrail `tools/test_onboarding_docs.py` — **5 passed**.
