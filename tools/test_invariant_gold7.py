"""Ninth gold white-box fixture: safe pure-POSIX path joining.

Self-contained (does not import the other gold modules).  Same standard: the
white-box tests must be `enforced` against the hand-written mutant set, with
mutation score 1.0 and target coverage reached.

Run: python -m pytest tools/test_invariant_gold7.py -q
"""

import json
from pathlib import Path

import invariant_tests as it

GUARD_SRC = r'''"""Pure POSIX path joining for untrusted relative paths.

`base` and `relative` are plain POSIX path strings; no filesystem access is
performed.  Backslash characters are treated as path separators: every "\\"
is converted to "/" in both arguments before any other processing.

Rules, in order:

1. The converted `base` must be non-empty and must not start with "/";
   otherwise raise PathTraversal.  It is normalized with posixpath.normpath;
   a normalized base equal to "." or ".." or starting with "../" is also
   rejected with PathTraversal.
2. The converted `relative` must be non-empty and must not start with "/";
   otherwise raise PathTraversal.
3. `relative` is normalized with posixpath.normpath.  A normalized relative
   equal to "." (e.g. ".", "./", "a/..") raises PathTraversal, and so does one
   equal to ".." or starting with "../" (e.g. "..", "../x", "a/../../x").
   Internal ".." that stays inside is allowed: "a/../b" normalizes to "b".
4. Otherwise the result is base_norm + "/" + rel_norm.  It is fully
   normalized: duplicate slashes and "." components are collapsed, ".."
   components are resolved, there is no trailing slash, it never starts with
   "/", and it contains no "." or ".." components.
"""
import posixpath


class PathTraversal(ValueError):
    """Raised when a base or relative path is unsafe."""


def safe_join(base, relative):
    base_norm = base.replace("\\", "/")
    if base_norm == "" or base_norm.startswith("/"):
        raise PathTraversal("base must be a non-empty relative path")
    base_norm = posixpath.normpath(base_norm)
    if base_norm == "." or base_norm == ".." or base_norm.startswith("../"):
        raise PathTraversal("base must not normalize to '.' or escape upward")
    rel = relative.replace("\\", "/")
    if rel == "" or rel.startswith("/"):
        raise PathTraversal("relative path must be non-empty and relative")
    rel_norm = posixpath.normpath(rel)
    if rel_norm == ".":
        raise PathTraversal("relative path must not normalize to '.'")
    if rel_norm == ".." or rel_norm.startswith("../"):
        raise PathTraversal("relative path escapes the base directory")
    return base_norm + "/" + rel_norm
'''

GUARD_INVARIANT = {
    "id": "G9",
    "statement": (
        "safe_join(base, relative) treats backslash as a separator (both "
        "arguments have \\ converted to / first), rejects an empty base or a "
        "base starting with / and a base whose posixpath.normpath is '.' or "
        "'..' or starts with '../' with PathTraversal (a ValueError subclass), "
        "rejects an empty relative path, a relative starting with '/', and a "
        "relative whose posixpath.normpath is '.' (e.g. '.' or 'a/..') or is "
        "'..' or starts with '../' (e.g. '..', '../x', 'a/../../x') with "
        "PathTraversal; it allows internal '..' steps that stay inside like "
        "'a/../b' -> base/b, collapses duplicate slashes and '.' components, "
        "strips a trailing slash, normalizes base too, and otherwise returns "
        "the normalized base_norm/relative_norm string that never starts with "
        "'/' and has no '.' or '..' components"
    ),
    "target": "pathpkg.guard:safe_join",
    "covers": ["PathTraversal", "safe_join"],
}

GUARD_CODE_A = r'''from pathpkg.guard import PathTraversal, safe_join


def _raises_traversal(fn):
    try:
        fn()
    except PathTraversal:
        return True
    except Exception:
        return False
    return False


def test_exception_type_is_value_error():
    assert issubclass(PathTraversal, ValueError)
    assert _raises_traversal(lambda: safe_join("base", ".."))
    caught = False
    try:
        safe_join("base", "../x")
    except PathTraversal as exc:
        caught = isinstance(exc, PathTraversal)
    assert caught, "escape must raise PathTraversal"


def test_simple_and_nested_joins():
    assert safe_join("base", "file.txt") == "base/file.txt"
    assert safe_join("base", "a/b/c.txt") == "base/a/b/c.txt"
    assert safe_join("top/sub", "deep/file") == "top/sub/deep/file"
    assert safe_join("a", "b") == "a/b"


def test_dot_and_duplicate_slash_normalization():
    assert safe_join("base", "a//b") == "base/a/b"
    assert safe_join("base", "a///b//") == "base/a/b"
    assert safe_join("base", "a/./b") == "base/a/b"
    assert safe_join("base", "./a") == "base/a"
    assert safe_join("base", "a/") == "base/a"


def test_internal_parent_steps_stay_inside():
    assert safe_join("base", "a/../b") == "base/b"
    assert safe_join("base", "a/b/../../c") == "base/c"
    assert safe_join("top/sub", "x/../y") == "top/sub/y"


def test_escaping_parent_paths_rejected():
    for rel in ["..", "../x", "a/../../x", "a/../..", "a/b/../..",
                "x/../../y", "a/b/../../../c", "../base2/x"]:
        assert _raises_traversal(lambda rel=rel: safe_join("base", rel)), rel


def test_absolute_and_backslash_absolute_rejected():
    for rel in ["/x", "/", "//x", "\\x", "\\", "/etc/passwd"]:
        assert _raises_traversal(lambda rel=rel: safe_join("base", rel)), rel


def test_backslash_is_separator_in_relative():
    assert safe_join("base", "a\\b") == "base/a/b"
    assert safe_join("base", "a\\..\\b") == "base/b"
    assert safe_join("base", "a\\b\\c") == "base/a/b/c"
    assert _raises_traversal(
        lambda: safe_join("base", "a\\..\\..\\x"))


def test_empty_and_dot_normalizing_relative_rejected():
    for rel in ["", ".", "./.", "a/..", "a/b/../..", "./", "a/../."]:
        assert _raises_traversal(lambda rel=rel: safe_join("base", rel)), rel


def test_base_normalization_and_validation():
    assert safe_join("a//b/", "x") == "a/b/x"
    assert safe_join("a/./b", "x") == "a/b/x"
    assert safe_join("a/../b", "x") == "b/x"
    assert safe_join("a\\b", "x") == "a/b/x"
    assert safe_join("top/sub/", "x") == "top/sub/x"
    for base in ["", "/", "/abs", "\\abs", ".", "..", "a/..", "../a",
                 "a/../../b"]:
        assert _raises_traversal(lambda base=base: safe_join(base, "x")), base
'''

GUARD_CODE_B = r'''import posixpath

from pathpkg.guard import PathTraversal, safe_join


def _reference(base, relative):
    b = base.replace("\\", "/")
    if b == "" or b.startswith("/"):
        return None
    b = posixpath.normpath(b)
    if b == "." or b == ".." or b.startswith("../"):
        return None
    r = relative.replace("\\", "/")
    if r == "" or r.startswith("/"):
        return None
    r = posixpath.normpath(r)
    if r == "." or r == ".." or r.startswith("../"):
        return None
    return posixpath.normpath(b + "/" + r)


_PAIRS = [
    ("base", "file"),
    ("base", "a/b"),
    ("base", "a//b"),
    ("base", "a/./b"),
    ("base", "a/../b"),
    ("base", "a/b/../../c"),
    ("base", "a/.."),
    ("base", "."),
    ("base", "./."),
    ("base", ".."),
    ("base", "../x"),
    ("base", "a/../../x"),
    ("base", "a/../.."),
    ("base", "x/../../y"),
    ("base", "/x"),
    ("base", "/"),
    ("base", ""),
    ("base", "a\\b"),
    ("base", "a\\..\\b"),
    ("base", "a\\..\\..\\x"),
    ("base", "\\x"),
    ("base", "a/"),
    ("top/sub", "deep/file"),
    ("top/sub", "x/../y"),
    ("top/sub", "a/../../x"),
    ("top/sub", ".."),
    ("a//b/", "x"),
    ("a/./b", "x"),
    ("a/../b", "x"),
    ("a\\b", "x"),
    ("a\\b\\c", "x\\y"),
    ("", "x"),
    ("/abs", "x"),
    ("\\abs", "x"),
    (".", "x"),
    ("..", "x"),
    ("a/..", "x"),
    ("a/../../b", "x"),
    ("base", "nested/dir/file.txt"),
    ("deep/base", "../sibling"),
    ("base", "x/../../base/y"),
]


def test_matrix_matches_reference():
    for base, relative in _PAIRS:
        expected = _reference(base, relative)
        got = None
        err = None
        try:
            got = safe_join(base, relative)
        except PathTraversal as exc:
            err = exc
        except Exception as exc:
            err = exc
        if expected is None:
            assert isinstance(err, PathTraversal), (base, relative, got, err)
        else:
            assert err is None, (base, relative, expected, err)
            assert got == expected, (base, relative, got, expected)
            assert not got.startswith("/"), (base, relative, got)
            assert "\\" not in got, (base, relative, got)
            assert "." not in got.split("/"), (base, relative, got)
            assert ".." not in got.split("/"), (base, relative, got)
            assert got.split("/")[-1] != "", (base, relative, got)
'''

GUARD_MUTATIONS = [
    {"description": "accepts '..' escapes (relative escape check disabled)",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if rel_norm == \"..\" or rel_norm.startswith(\"../\"):\n"
                        "        raise PathTraversal(\"relative path escapes the base directory\")",
                "replace": "    if False:\n"
                           "        raise PathTraversal(\"relative path escapes the base directory\")"}]},
    {"description": "accepts absolute relative paths (leading '/' not rejected)",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if rel == \"\" or rel.startswith(\"/\"):\n"
                        "        raise PathTraversal(\"relative path must be non-empty and relative\")",
                "replace": "    if rel == \"\":\n"
                           "        raise PathTraversal(\"relative path must be non-empty and relative\")"}]},
    {"description": "backslashes not treated as separators in relative",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    rel = relative.replace(\"\\\\\", \"/\")",
                "replace": "    rel = relative"}]},
    {"description": "backslashes not treated as separators in base",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    base_norm = base.replace(\"\\\\\", \"/\")",
                "replace": "    base_norm = base"}]},
    {"description": "empty relative accepted and treated as the base",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if rel == \"\" or rel.startswith(\"/\"):\n"
                        "        raise PathTraversal(\"relative path must be non-empty and relative\")",
                "replace": "    if rel == \"\":\n"
                           "        return base_norm\n"
                           "    if rel.startswith(\"/\"):\n"
                           "        raise PathTraversal(\"relative path must be non-empty and relative\")"}]},
    {"description": "relative normalizing to '.' is accepted (returns base)",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if rel_norm == \".\":\n"
                        "        raise PathTraversal(\"relative path must not normalize to '.'\")",
                "replace": "    if False:\n"
                           "        raise PathTraversal(\"relative path must not normalize to '.'\")"}]},
    {"description": "only exact '..' rejected, leading '../' escapes allowed",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if rel_norm == \"..\" or rel_norm.startswith(\"../\"):",
                "replace": "    if rel_norm == \"..\":"}]},
    {"description": "base is not normalized before validation and join",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    base_norm = posixpath.normpath(base_norm)",
                "replace": "    base_norm = base_norm"}]},
    {"description": "trailing slash kept on the normalized base",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    base_norm = posixpath.normpath(base_norm)",
                "replace": "    trailing = \"/\" if base_norm.endswith(\"/\") else \"\"\n"
                           "    base_norm = posixpath.normpath(base_norm) + trailing"}]},
    {"description": "base starting with '/' accepted",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if base_norm == \"\" or base_norm.startswith(\"/\"):\n"
                        "        raise PathTraversal(\"base must be a non-empty relative path\")",
                "replace": "    if base_norm == \"\":\n"
                           "        raise PathTraversal(\"base must be a non-empty relative path\")"}]},
    {"description": "empty base accepted and returned as-is",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if base_norm == \"\" or base_norm.startswith(\"/\"):\n"
                        "        raise PathTraversal(\"base must be a non-empty relative path\")",
                "replace": "    if base_norm == \"\":\n"
                           "        return base_norm\n"
                           "    if base_norm.startswith(\"/\"):\n"
                           "        raise PathTraversal(\"base must be a non-empty relative path\")"}]},
    {"description": "base normalizing to '.' accepted",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if base_norm == \".\" or base_norm == \"..\" or base_norm.startswith(\"../\"):\n"
                        "        raise PathTraversal(\"base must not normalize to '.' or escape upward\")",
                "replace": "    if base_norm == \"..\" or base_norm.startswith(\"../\"):\n"
                           "        raise PathTraversal(\"base must not normalize to '.' or escape upward\")"}]},
    {"description": "escape checked before normalization so 'a/../..' slips",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    rel_norm = posixpath.normpath(rel)\n"
                        "    if rel_norm == \".\":\n"
                        "        raise PathTraversal(\"relative path must not normalize to '.'\")\n"
                        "    if rel_norm == \"..\" or rel_norm.startswith(\"../\"):\n"
                        "        raise PathTraversal(\"relative path escapes the base directory\")",
                "replace": "    if rel == \".\" or rel == \"..\" or rel.startswith(\"../\"):\n"
                           "        raise PathTraversal(\"relative path escapes the base directory\")\n"
                           "    rel_norm = posixpath.normpath(rel)\n"
                           "    if rel_norm == \".\":\n"
                           "        raise PathTraversal(\"relative path must not normalize to '.'\")"}]},
    {"description": "raises plain ValueError instead of PathTraversal on escape",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "        raise PathTraversal(\"relative path escapes the base directory\")",
                "replace": "        raise ValueError(\"relative path escapes the base directory\")"}]},
    {"description": "PathTraversal is no longer a ValueError subclass",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "class PathTraversal(ValueError):",
                "replace": "class PathTraversal(Exception):"}]},
    {"description": "relative normalization dropped (keeps slashes and dot components)",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    rel_norm = posixpath.normpath(rel)",
                "replace": "    rel_norm = rel"}]},
    {"description": "dot check compares raw relative so 'a/..' accepted",
     "edits": [{"path": "pathpkg/guard.py",
                "find": "    if rel_norm == \".\":\n"
                        "        raise PathTraversal(\"relative path must not normalize to '.'\")",
                "replace": "    if rel == \".\":\n"
                           "        raise PathTraversal(\"relative path must not normalize to '.'\")"}]},
]


def _chat(payload: dict):
    def chat(msgs, n):
        return {"content": json.dumps(payload), "timings": {"predicted_n": 10}}
    return chat


def test_gold_guard(tmp_path):
    ws = tmp_path / "guardws"
    (ws / "pathpkg").mkdir(parents=True)
    (ws / "pathpkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pathpkg" / "guard.py").write_text(GUARD_SRC, encoding="utf-8")
    invs = it.normalize_invariants([GUARD_INVARIANT])
    payload = {"tests": [
        {"name": "test_guard_white_box", "kind": "positive",
         "code": GUARD_CODE_A},
        {"name": "test_guard_matrix", "kind": "property",
         "code": GUARD_CODE_B},
    ], "mutations": GUARD_MUTATIONS}
    gen = it.generate_tests(_chat(payload), invs, ws)
    r = it.validate_generated(gen, ws, coverage=True, min_valid_mutants=3)[0]
    assert r["verdict"] == "enforced", r
    assert r["mutation_score"] == 1.0, [
        m for m in r["mutations"] if not m["caught"]]
    assert r["valid_mutants"] >= 8
    assert all(m["applied"] for m in r["mutations"]), [
        m for m in r["mutations"] if not m["applied"]]
    assert r["coverage"]["target_reached"] is True
