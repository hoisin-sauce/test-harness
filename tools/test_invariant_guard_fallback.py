"""CPU tests for guarded try/except fallback asserts in ast_problems."""
from __future__ import annotations

import invariant_tests as it


def test_plain_assert_false_still_rejected():
    code = "def test_bad():\n    assert False, 'always fails'\n"
    assert any("tautology" in p for p in it.ast_problems(code))


def test_assert_true_still_rejected():
    code = "def test_bad():\n    assert True\n"
    assert any("tautology" in p for p in it.ast_problems(code))


def test_try_except_specific_fallback_assert_allowed():
    code = (
        "from mypkg import f\n\n"
        "def test_raises():\n"
        "    try:\n"
        "        f()\n"
        "        assert False, 'should raise ValueError'\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert it.ast_problems(code) == []


def test_wrong_exception_handler_sentinel_assert_allowed():
    code = (
        "from mypkg import f\n\n"
        "def test_raises_value_error():\n"
        "    try:\n"
        "        f(1.5)\n"
        "        assert False, 'should raise ValueError'\n"
        "    except TypeError:\n"
        "        assert False, 'wrong exception type'\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert it.ast_problems(code) == []
    # A broad handler still makes the sentinel assert a tautology.
    broad = code.replace("except TypeError:", "except Exception:")
    assert any("tautology" in p for p in it.ast_problems(broad))


def test_loop_wrapped_fallback_assert_allowed():
    code = (
        "from mypkg import f\n\n"
        "def test_bad_inputs():\n"
        "    for x in (1, 2, 3):\n"
        "        try:\n"
        "            f(x)\n"
        "            assert False, 'should raise'\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    assert it.ast_problems(code) == []


def test_try_except_tuple_specific_fallback_assert_allowed():
    code = (
        "from mypkg import f\n\n"
        "def test_raises():\n"
        "    try:\n"
        "        f()\n"
        "        assert False\n"
        "    except (ValueError, TypeError):\n"
        "        pass\n"
    )
    assert it.ast_problems(code) == []


def test_try_except_broad_fallback_assert_rejected():
    for exc in ("Exception", "BaseException", "AssertionError", ""):
        clause = f"    except {exc}:\n" if exc else "    except:\n"
        code = (
            "from mypkg import f\n\n"
            "def test_raises():\n"
            "    try:\n"
            "        f()\n"
            "        assert False\n" + clause +
            "        pass\n"
        )
        probs = it.ast_problems(code)
        assert any("tautology" in p for p in probs), (exc, probs)


def test_unreachable_or_nested_fallback_assert_rejected():
    code = (
        "from mypkg import f\n\n"
        "def test_bad():\n"
        "    if False:\n"
        "        try:\n"
        "            assert False\n"
        "        except ValueError:\n"
        "            pass\n"
    )
    assert any("tautology" in p for p in it.ast_problems(code))
    lone = (
        "def test_bad():\n"
        "    try:\n"
        "        assert False\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert any("tautology" in p for p in it.ast_problems(lone))

def test_unexercised_if_branch_assert_false_still_rejected():
    code = (
        "def test_x():\n"
        "    flag = True\n"
        "    if flag:\n"
        "        assert False, 'no exercised call'\n"
    )
    assert any("tautology" in p for p in it.ast_problems(code))


def test_raise_assertion_error_counts_as_check():
    code = (
        "def test_raises_valueerror():\n"
        "    from mypkg import f\n"
        "    try:\n"
        "        f('bad')\n"
        "        raise AssertionError('should raise ValueError')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert it.ast_problems(code) == []
    import_code = (
        "import pytest\n\n"
        "def test_raises_valueerror():\n"
        "    from mypkg import f\n"
        "    try:\n"
        "        f('bad')\n"
        "        pytest.fail('should raise ValueError')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    assert it.ast_problems(import_code) == []

def test_broad_handler_that_checks_exception_type_allows_sentinel():
    code = (
        "from mypkg import f\n\n"
        "def test_raises_source_error():\n"
        "    try:\n"
        "        f()\n"
        "        assert False, 'should raise SourceError'\n"
        "    except Exception as e:\n"
        "        assert type(e).__name__ == 'SourceError', (\n"
        "            f'Expected SourceError, got {type(e).__name__}')\n"
    )
    assert it.ast_problems(code) == []
    # A broad handler that swallows AssertionError with no type check is still
    # a tautology.
    bad = code.replace(
        "        assert type(e).__name__ == 'SourceError', (\n"
        "            f'Expected SourceError, got {type(e).__name__}')\n",
        "        pass\n")
    assert any("tautology" in p for p in it.ast_problems(bad))


def test_wrong_exception_tuple_handler_sentinel_allowed_with_sibling_broad():
    code = (
        "from mypkg import f\n\n"
        "def test_no_validation_error():\n"
        "    try:\n"
        "        resp = f()\n"
        "        assert resp is not None\n"
        "    except (TypeError, ValueError):\n"
        "        assert False, 'should not raise TypeError/ValueError'\n"
        "    except Exception:\n"
        "        pass\n"
    )
    assert it.ast_problems(code) == []
