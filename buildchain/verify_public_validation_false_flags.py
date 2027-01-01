"""Verify candidate false positives in deterministic public validators."""
import sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT/'tools'), str(ROOT/'buildchain')):
    if p not in sys.path:
        sys.path.insert(0, p)
from harness.invariant.support import deterministic_semantics as ds
from harness.invariant.support import test_quality as tq
from harness.invariant.support import test_sizing as ts
from harness.invariant.support import contract_conformance as cc
from harness.invariant.support import public_rules as pr
from harness.invariant.support import assertion_quality as aq
from harness.invariant.support import runtime_guards as rg
from harness.invariant.support import pytest_static as ps
from harness.invariant.support import test_preprocess as tp
import harness.invariant.prompts as prompts

def contract(params=None, signature='f(x)', symbol='f', module='pkg.mod', **extra):
    e = {'module': module, 'symbol': symbol, 'kind': 'function',
         'signature': signature, 'parameters': params or {'x': 'value'},
         'returns': 'int', 'raises': [], 'behavior': [], 'contract_refs': []}
    e.update(extra)
    return {'exports': [e]}

def tests(code, name='test_case'):
    return [{'name': name, 'code': code}]

def has_rule(res, rule):
    return any(x.get('rule') == rule for x in (res.get('blocking') or []))

def has_warn(res, rule):
    return any(x.get('rule') == rule for x in (res.get('warnings') or []))

def check(label, cond, detail=''):
    """Return True when the historical false positive is still reproducible."""
    print(('FALSE-POSITIVE' if cond else 'OK'), label, detail)
    return bool(cond)

results = []
# 1 deterministic semantics
results.append(check('DS tautology x != x NaN',
    has_rule(ds.deterministic_semantic_problems(tests('def test_case():\n    x = float("nan")\n    assert x != x\n'), {}), 'tautological_assertion')))
c = contract({'x': 'int (not bool) >= 1, strictly positive'})
results.append(check('DS str substring in strictly',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(1) == 1\n'), c), 'contract_argument_type_mismatch')))
c = contract({'x': 'bool; true if point is inside the interval'})
results.append(check('DS int substring in point',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(True) is True\n'), c), 'contract_argument_type_mismatch')))
c = contract({'x': 'list of floats representing coordinates of a point'})
results.append(check('DS list float point blocked as int',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([1.5, 2.5]) == [1.5, 2.5]\n'), c), 'contract_argument_type_mismatch')))
c = contract({'x': 'int index into the list'})
results.append(check('DS list word in descriptor',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(3) == 3\n'), c), 'contract_argument_shape_mismatch')))
c = contract({'x': 'dict mapping str keys to int counts'})
results.append(check('DS dict descriptor blocked as str/int',
    bool(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f({"a": 1}) == 1\n'), c)['blocking'])))
c = contract({'x': 'list of int or str tokens'})
results.append(check('DS union list element type',
    bool(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([1, 2]) == [1, 2]\n'), c)['blocking'])))
c = contract({'x': 'flat list of ints (not a list of lists)'})
results.append(check('DS negated list of lists',
    bool(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([1, 2]) == [1, 2]\n'), c)['blocking'])))
c = contract({'x': 'list of non-empty lists of ints; rows may have different lengths'})
results.append(check('DS unequal length nested lists',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([[1], [2, 3]]) == []\n'), c), 'contract_argument_shape_mismatch')))
c = contract({'x': 'list of non-empty lists or tuples of ints'})
results.append(check('DS tuple rows in nested list',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([(1, 2)]) == []\n'), c), 'contract_argument_shape_mismatch')))
c = contract({'x': 'list of ints; pairwise distinct'})
results.append(check('DS pairwise substring pair rule',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([1, 2]) == [1, 2]\n'), c), 'contract_argument_shape_mismatch')))
c = contract({'x': 'list of (key, value) pairs with str keys and int values'})
results.append(check('DS heterogeneous pair endpoints',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f([("a", 1)]) == []\n'), c), 'contract_argument_type_mismatch')))
c = contract({'x': 'nullable str'})
results.append(check('DS None synonym nullable',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(None) is None\n'), c), 'contract_argument_type_mismatch')))
c = contract({'x': 'int (not bool) >= 0; negative (< 0) raises ValueError'})
results.append(check('DS negative branch bound',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(5) == 5\n'), c), 'contract_argument_bound_mismatch')))
c = contract({'x': 'int seed; generated output lies in 0..100'})
results.append(check('DS output range as arg range',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(200) == 1\n'), c), 'contract_argument_range_mismatch')))
c = contract({'x': 'non-empty string of ASCII digits 0-9; whitespace trimmed first'})
results.append(check('DS digits with trimming',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(" 12 ") == 12\n'), c), 'contract_argument_shape_mismatch')))
c = contract({'x': 'int', 'y': 'int', 'z': 'str'}, signature='f(x, y, z)')
results.append(check('DS starred arg bind shift',
    has_rule(ds.deterministic_semantic_problems(tests('from pkg.mod import f\ndef test_case():\n    assert f(*[1, 2], "ok") == 1\n'), c), 'contract_argument_type_mismatch')))
c = contract({'items': 'list of ints'}, signature='f(items)')
code = 'import pytest\nfrom pkg.mod import f\n@pytest.mark.parametrize("items", [[1], [2, 3]])\ndef test_case(items):\n    assert f(items) == items\n'
results.append(check('DS single parametrize list row unpack',
    has_rule(ds.deterministic_semantic_problems(tests(code), c), 'contract_argument_shape_mismatch')))
c = contract({'x': 'int (not bool) >= 1'})
code = 'import pytest\nfrom pkg.mod import f\n@pytest.mark.parametrize("x", [-1, -2])\ndef test_case(x):\n    x = -x\n    assert f(x) == x\n'
results.append(check('DS rebind parametrize variable',
    has_rule(ds.deterministic_semantic_problems(tests(code), c), 'contract_argument_bound_mismatch')))
code = 'import pytest\nfrom pkg.mod import f\ndef test_case():\n    try:\n        f(-1)\n    except ValueError:\n        pass\n    else:\n        pytest.fail("expected ValueError")\n'
results.append(check('DS try/else pytest.fail negative context',
    has_rule(ds.deterministic_semantic_problems(tests(code), c), 'contract_argument_bound_mismatch')))
code = 'from pkg.mod import f\ndef expect_error(fn):\n    try:\n        fn()\n    except ValueError:\n        return\n    raise AssertionError\ndef test_case():\n    expect_error(lambda: f(-1))\n'
results.append(check('DS custom expect_error helper',
    has_rule(ds.deterministic_semantic_problems(tests(code), c), 'contract_argument_bound_mismatch')))

# 2 test_quality
code1 = 'def test_a():\n    set_mode("fast")\n    assert compute(1) == 2\n'
code2 = 'def test_b():\n    set_mode("slow")\n    assert compute(1) == 3\n'
results.append(check('TQ stateful pure assumption',
    has_rule(tq.test_quality_problems([{'name':'test_a','code':code1},{'name':'test_b','code':code2}]), 'contradictory_expected_values')))
code1 = 'def test_mutated():\n    result = build(1)\n    result.append(2)\n    assert result == [1, 2]\n'
code2 = 'def test_base():\n    assert build(1) == [1]\n'
results.append(check('TQ alias stale after mutation',
    has_rule(tq.test_quality_problems([{'name':'test_mutated','code':code1},{'name':'test_base','code':code2}]), 'contradictory_expected_values')))
code1 = 'def helper():\n    result = fn(1)\n    return result\ndef test_constant():\n    result = 99\n    assert result == 99\n'
code2 = 'def test_b():\n    assert fn(1) == 1\n'
results.append(check('TQ alias leak across functions',
    has_rule(tq.test_quality_problems([{'name':'test_a','code':code1},{'name':'test_b','code':code2}]), 'contradictory_expected_values')))
code1 = 'def test_a():\n    def fn(x):\n        return x + 1\n    assert fn(1) == 2\n'
code2 = 'def test_b():\n    assert fn(1) == 3\n'
results.append(check('TQ local function shadow',
    has_rule(tq.test_quality_problems([{'name':'test_a','code':code1},{'name':'test_b','code':code2}]), 'contradictory_expected_values')))

# 3 test_sizing
code = 'import pytest\nROW_1 = (1, 2)\nROW_2 = (3, 4)\n@pytest.mark.parametrize("a, b", [ROW_1, ROW_2])\ndef test_case(a, b):\n    assert a + b != 0\n'
results.append(check('TS named tuple row rejected',
    has_rule(ts.check_test_sizing(tests(code)), 'parametrize_row_shape')))
code = 'import pytest\n@pytest.mark.parametrize("a, b", [pytest.param(*(1, 2)), (3, 4)])\ndef test_case(a, b):\n    assert a != b\n'
results.append(check('TS pytest.param starred row',
    has_rule(ts.check_test_sizing(tests(code)), 'parametrize_row_shape')))
code = 'import pytest\ndef param(x):\n    return (x, x + 1)\n@pytest.mark.parametrize("a, b", [param(1), param(2)])\ndef test_case(a, b):\n    assert b - a == 1\n'
results.append(check('TS custom param() helper',
    has_rule(ts.check_test_sizing(tests(code)), 'parametrize_row_shape')))
code = 'import pytest\n@pytest.mark.parametrize("mode", ["strict", "lenient"], indirect=True)\ndef test_parse(mode):\n    assert parse("1") == 1\n'
results.append(check('TS indirect fixture unused param',
    has_rule(ts.check_test_sizing(tests(code)), 'parametrize_arg_unused')))
code = 'import pytest\n@pytest.mark.parametrize("_case", [1, 2])\ndef test_repeat(_case):\n    assert fn(1) == 1\n'
results.append(check('TS underscore param flagged unused',
    has_rule(ts.check_test_sizing(tests(code)), 'parametrize_arg_unused')))
code = 'import pytest\n@pytest.mark.parametrize("label", ["edge", "zero"])\ndef test_label(label):\n    assert fn(1) == 1, f"{label} failed"\n'
results.append(check('TS assert message param unused',
    has_rule(ts.check_test_sizing(tests(code)), 'parametrize_arg_unused')))
code = 'def test_x():\n    assert fn(1) == 1\n'
res = ts.check_test_sizing([{'name':'test_x','code':code,'covers':['I1:clause:1']}])
results.append(check('TS unknown_obligation without invariants',
    has_rule(res, 'unknown_obligation')))

# 4 contract_conformance
c = contract({'x': 'value'}, signature='f(x)')
code = 'from pkg.mod import f as _fn\ndef test_case():\n    assert _fn(1) == 1\n'
results.append(check('CC private alias _fn',
    has_rule(cc.check_test_conformance(tests(code), c, []), 'private_import_symbol')))
c = contract({'x': 'value'}, signature='fn(x)', symbol='fn')
# need module pkg.mod:fn; from pkg import mod
code = 'from pkg import mod\ndef test_case():\n    assert mod.fn(1) == 1\n'
results.append(check('CC from pkg import submodule',
    has_rule(cc.check_test_conformance(tests(code), c, []), 'undeclared_import_symbol')))
c = contract({'items': 'list', 'limit': 'int'}, signature='fn(items, *, limit=5)', symbol='fn')
code = 'from pkg.mod import fn\ndef test_case():\n    fn = lambda: 42\n    assert fn() == 42\n'
results.append(check('CC local shadowing imported callable',
    has_rule(cc.check_test_conformance(tests(code), c, []), 'missing_required_argument')))
c = contract({'x': 'value'}, signature='fn(x)', symbol='fn', raises=['ValueError: bad'])
code = 'import pytest\nfrom pkg.mod import fn\nValidationError = ValueError\ndef test_bad():\n    with pytest.raises(ValidationError):\n        fn(0)\n'
results.append(check('CC exception alias',
    bool(cc.check_test_conformance(tests(code), c, []).get('blocking'))))
code = 'import pytest\nfrom pkg.mod import fn\ndef _bad_call():\n    fn()\ndef test_bad():\n    with pytest.raises(TypeError):\n        _bad_call()\n'
_cc_r = cc.check_test_conformance(tests(code), c, [])
_cc_rules = {x.get('rule') for x in (_cc_r.get('blocking') or [])}
results.append(check('CC helper/indirect TypeError shape exception',
    'missing_required_argument' in _cc_rules
    or 'unexpected_exception_class' in _cc_rules))
code = 'from pkg.mod import fn\ndef test_bad():\n    out = fn([])\n    out, = [7]\n    assert out == 7\n'
c2 = contract({'items': 'list'}, signature='fn(items)', symbol='fn', returns='')
results.append(check('CC stale empty return after tuple unpack',
    has_rule(cc.check_test_conformance(tests(code), c2, []), 'unstated_return_assertion')))
code = 'import pytest\nfrom pkg.mod import fn, Boom\ndef test_bad():\n    with pytest.raises(Boom):\n        fn(0)\n'
c3 = contract({'x': 'value'}, signature='fn(x)', symbol='fn', raises=[])
c3['exports'].append({'module':'pkg.mod','symbol':'Boom','kind':'exception'})
results.append(check('CC suffix-less custom exception',
    bool(cc.check_test_conformance(tests(code), c3, [{'id':'I1','statement':'fn rejects invalid x by raising Boom'}]).get('blocking'))))

# 5 public_rules
c = contract({'x': 'int'}, rules={'formula': 'x * 2'})
code = 'from pkg.mod import f\ndef test_seq():\n    result = f(2)\n    assert result == 4\n    result = f(3)\n    assert result == 6\n'
results.append(check('PR stale result reassignment',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_formula_mismatch')))
code = 'import pytest\nfrom pkg.mod import f\n@pytest.mark.parametrize("x, expected", [(-1, None), (2, 4)])\ndef test_rows(x, expected):\n    if x < 0:\n        pytest.skip("domain non-negative")\n    assert f(x) == expected\n'
results.append(check('PR pytest.skip guard not terminating',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_formula_mismatch')))
c = contract({'x': 'int'}, rules={'formula': 'x / 2'}, examples=[{'args':[6],'kwargs':{},'expected':4}])
code = 'from pkg.mod import f\ndef test_half():\n    assert f(6) == 3\n'
results.append(check('PR unsupported Div falls back stale example',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_example_mismatch')))
c = contract({'x': 'int'}, rules={'formula': 'x * 2'})
code = 'from pkg.other import f\ndef test_other():\n    assert f(3) == 9\n'
results.append(check('PR import fallback unrelated module',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_formula_mismatch')))
code = 'from pkg.mod import f\ndef test_local():\n    def f(x):\n        return x + 1\n    assert f(3) == 4\n'
results.append(check('PR local shadow import',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_formula_mismatch')))
code = 'import pytest\nfrom pkg.mod import f\n@pytest.mark.parametrize("x, expected", [(2, 6)])\ndef test_adjusted(x, expected):\n    x += 1\n    assert f(x) == expected\n'
results.append(check('PR param reassignment',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_formula_mismatch')))
c = contract({'x': 'value'}, rules={}, examples=[{'args':[[1,2]],'kwargs':{},'expected':3}])
code = 'from pkg.mod import f\ndef test_tuple():\n    assert f((1, 2)) == 30\n'
results.append(check('PR tuple/list example conflation',
    has_rule(pr.public_contract_rule_problems(tests(code), c), 'contract_example_mismatch')))

# 6 assertion_quality
c = contract({'x': 'int'}, rules={'formula': 'x * 2'})
code = 'from pkg.mod import f\ndef test_nonzero():\n    assert f(3) != 0\n'
r = aq.assertion_quality_problems(tests(code), c, None)
results.append(check('AQ != treated as literal expected',
    has_warn(r, 'literal_expected_with_public_formula')))
code = 'from pkg.mod import f\nfrom pkg.other import g\ndef test_seq():\n    result = g(3)\n    assert result == 21\n    result = f(3)\n    assert result == 6\n'
r = aq.assertion_quality_problems(tests(code), c, None)
results.append(check('AQ global alias overwrite warning',
    any("'21'" in w.get('message', '')
        for w in r.get('warnings', []))))
code = 'from pkg.mod import f\ndef test_scaling():\n    assert f(3) + 1 == 3 * 2 + 1\n'
r = aq.assertion_quality_problems(tests(code), c, {'statement':'f preserves doubling'})
results.append(check('AQ BinOp relational not counted',
    has_warn(r, 'relational_assertion_missing')))
code = 'from pkg.mod import f\ndef test_formula():\n    assert f(2) - 4 == 0\n    assert f(3) - 6 == 0\n'
r = aq.assertion_quality_problems(tests(code), c, None)
results.append(check('AQ formula==0 counted literal-only',
    has_warn(r, 'literal_only_assertion_suite')))
c_nof = contract({'x': 'value'}, rules={})
code = 'from pkg.mod import f\ndef test_lookup():\n    assert f("a") == 1\n    assert f("b") == 2\n'
r = aq.assertion_quality_problems(tests(code), c_nof, None)
results.append(check('AQ literal_only fires without formula',
    has_warn(r, 'literal_only_assertion_suite')))
code = 'from pkg.mod import f\ndef test_var(*args, **kwargs) -> None:\n    assert f(3) == 6\n'
r = aq.assertion_quality_problems(tests(code), c, None)
results.append(check('AQ varargs counted fully annotated',
    r.get('typing', {}).get('fully_annotated_test_functions') == 1))

# 7 runtime guards
results.append(check('RG timer.time false positive',
    has_rule(rg.runtime_guard_problems('class Timer:\n    def time(self):\n        return 0\ndef test_x():\n    timer = Timer()\n    assert timer.time() == 0\n', 'test_x'), 'nondeterministic_time_use')))
results.append(check('RG local fake time.sleep false positive',
    has_rule(rg.runtime_guard_problems('def test_x():\n    time = FakeTime()\n    time.sleep(5)\n    assert True\n', 'test_x'), 'nondeterministic_time_use')))
results.append(check('RG datetime deterministic constructor',
    has_rule(rg.runtime_guard_problems('from datetime import datetime\ndef test_x():\n    assert datetime(2020, 1, 1).year == 2020\n', 'test_x'), 'nondeterministic_datetime_use')))
results.append(check('RG time.strptime deterministic',
    has_rule(rg.runtime_guard_problems('from time import strptime\ndef test_x():\n    assert strptime("2020", "%Y").tm_year == 2020\n', 'test_x'), 'nondeterministic_time_use')))

# 8 pytest_static
code = 'import pytest\n@pytest.fixture()\ndef value():\n    return 3\ndef test_x(value):\n    assert value == 3\n'
results.append(check('PS fixture() decorator unknown fixture',
    has_rule(ps.pytest_static_problems(tests(code)), 'unknown_test_fixture')))
code = 'import pytest\nARGNAMES = "a, b"\n@pytest.mark.parametrize(ARGNAMES, [(1, 2)])\ndef test_x(a, b):\n    assert a != b\n'
results.append(check('PS variable argnames unknown fixture',
    has_rule(ps.pytest_static_problems(tests(code)), 'unknown_test_fixture')))
code = 'import pytest\nCASE = (1, 2)\n@pytest.mark.parametrize("a, b", [CASE])\ndef test_x(a, b):\n    assert a != b\n'
results.append(check('PS named row shape rejected',
    has_rule(ps.pytest_static_problems(tests(code)), 'parametrize_row_shape')))
code = 'def test_x(cache):\n    assert cache is not None\n'
results.append(check('PS builtin cache fixture unknown',
    has_rule(ps.pytest_static_problems(tests(code)), 'unknown_test_fixture')))

# 9 test_preprocess
tests_in = [{'name':'test_m','code':'from __future__ import annotations\ndef test_m(a: int) -> None:\n    assert a == 1\n','parametrize':{'params':['a'],'rows':[[1]]}}]
r = tp.render_structured_parametrize(tests_in)
outcode = (r.get('tests') or [{}])[0].get('code','')
try:
    compile(outcode, '<s>', 'exec'); syntax_ok = True
except SyntaxError:
    syntax_ok = False
results.append(check('TP future import rendered invalid syntax', not syntax_ok, repr(outcode[:80])))
tests_in = [{'name':'test_m','code':'from pytest import mark\ndef test_m(a):\n    assert a == 1\n','parametrize':{'params':['a'],'rows':[[1]]}}]
r = tp.render_structured_parametrize(tests_in)
outcode = (r.get('tests') or [{}])[0].get('code','')
results.append(check('TP from pytest import mark missing pytest name', 'pytest.mark.parametrize' in outcode and 'import pytest' not in outcode))
tests_in = [{'name':'test_matrix','code':'def test_helper():\n    assert True\n\ndef test_matrix(a):\n    assert a == 1\n','parametrize':{'params':['a'],'rows':[[1]]}}]
r = tp.render_structured_parametrize(tests_in)
outcode = (r.get('tests') or [{}])[0].get('code','')
results.append(check('TP decorator inserted on first test not target',
    'def test_helper' in outcode and outcode.find('parametrize') < outcode.find('def test_helper')))
tests_in = [{'name':'test_m','code':'def test_m(a):\n    """Exercises @pytest.mark.parametrize matrix."""\n    assert a == 1\n','parametrize':{'params':['a'],'rows':[[1]]}}]
r = tp.render_structured_parametrize(tests_in)
results.append(check('TP conflict regex inside string', bool(r.get('issues'))))
c = contract({'x':'value'}, rules={'formula':'x'})
r = tp.normalize_contract_imports(tests('from numpy import f\ndef test_x():\n    assert f(1) == 1\n'), c)
outcode = (r.get('tests') or [{}])[0].get('code','')
results.append(check('TP normalize unrelated numpy import rewritten', 'from pkg.mod import f' in outcode, outcode.strip()[:80]))

# 10 prompts.ast_problems
code = 'def test_x():\n    try:\n        result = f(1)\n    except TypeError:\n        assert False, "valid input must not raise"\n    assert result == 1\n'
results.append(check('AP handler assert False try single stmt', any('tautolog' in p.lower() for p in prompts.ast_problems(code))))
code = 'def test_x():\n    for x in (1, 2):\n        if not accepts(x):\n            assert False, f"rejected {x}"\n    assert accepts(2)\n'
results.append(check('AP if-branch assert False', any('tautolog' in p.lower() for p in prompts.ast_problems(code))))
code = 'import pytest\ndef test_x():\n    with pytest.raises(ValueError):\n        int("bad")\n        assert False, "should have raised"\n'
results.append(check('AP assert False inside pytest.raises', any('tautolog' in p.lower() for p in prompts.ast_problems(code))))
code = 'from urllib.parse import urlparse\ndef test_x():\n    assert urlparse("/a").path == "/a"\n'
results.append(check('AP urllib.parse network import ban', any('network import' in p.lower() for p in prompts.ast_problems(code))))

print('TOTAL', len(results), 'REMAINING_FALSE_POSITIVES', sum(results))
if sum(results):
    sys.exit(1)
