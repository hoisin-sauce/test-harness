"""Production oracle: relations, corpus, classification gate, adversarial loop.

A production change has no reference implementation.  Three things that do
exist supply the oracle:

    relations   metamorphic properties run against the untouched tree first.
                A relation that passes there is an *invariant* and any later
                failure is a regression.  A relation that fails there is the
                *delta* the requirement asks for, so its pre-fix failure is
                proof the requirement is not already satisfied.
    corpus      normalised captures at the boundary a change touches, replayed
                afterwards.  Unchanged output is an invariant; a case named as
                an allowed delta is the only thing permitted to move.
    naive model an independent implementation that lives in the test file, so
                the expectation is never computed by the unit under test.

Everything here is deterministic and model-free.  A model is only ever the
repairer of a failing item, never the judge of whether it passes.

CLI
    python oracle.py classify --tree TREE --relations FILE [--reference TREE]
    python oracle.py tautology FILE [--unit NAME ...]
    python oracle.py corpus-record --tree TREE --spec FILE --out FILE
    python oracle.py corpus-replay --tree TREE --corpus FILE [--allow-delta CASE]
    python oracle.py loop-demo
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
_root = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(_root), str(_root / "tools")]
import harness_paths as _hp
from harness.config import default_harness_root

ROOT = default_harness_root()
PY_GATE = _hp.default_repo_root() / ".venv" / "Scripts" / "python.exe"


def _python(py: str | Path | None = None) -> str:
    if py:
        return str(py)
    if Path(PY_GATE).exists():
        return str(PY_GATE)
    return sys.executable


# ---------------------------------------------------------------------------
# relation runner
# ---------------------------------------------------------------------------

RELATION_RUNNER = r'''
import importlib.util, json, os, sys, traceback
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = open(cfg["out"], "a", encoding="utf-8")
sys.dont_write_bytecode = True
sys.path.insert(0, cfg["tree"])
os.chdir(cfg["tree"])


def emit(obj):
    out.write(json.dumps(obj, default=str) + "\n")
    out.flush()


names = cfg["names"]
try:
    spec = importlib.util.spec_from_file_location("oracle_relations", cfg["file"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
except BaseException as exc:
    evidence = type(exc).__name__ + ": " + str(exc)[:400]
    for name in names:
        emit({"id": name, "status": "unclassified", "evidence": evidence})
    raise SystemExit(0)

def _frame_location(exc):
    tb = traceback.extract_tb(exc.__traceback__)
    if not tb:
        return ""
    fr = tb[-1]
    src = ""
    try:
        lines = Path(fr.filename).read_text(encoding="utf-8", errors="replace").splitlines()
        if 1 <= fr.lineno <= len(lines):
            src = lines[fr.lineno - 1].strip()
    except Exception:
        src = ""
    loc = f"{Path(fr.filename).name}:{fr.lineno}"
    return loc + (": " + src[:140] if src else "")


for name in names:
    fn = getattr(mod, name, None)
    if fn is None:
        emit({"id": name, "status": "missing", "evidence": "not defined"})
        continue
    try:
        fn()
        emit({"id": name, "status": "pass", "evidence": ""})
    except AssertionError as exc:
        loc = _frame_location(exc)
        msg = str(exc) or "assertion failed"
        emit({"id": name, "status": "fail",
              "evidence": ((loc + " | " + msg) if loc else msg)[:400]})
    except BaseException as exc:
        loc = _frame_location(exc)
        msg = type(exc).__name__ + ": " + str(exc)
        emit({"id": name, "status": "error",
              "evidence": ((loc + " | " + msg) if loc else msg)[:400]})
'''


def discover_relations(relations_file: str | Path) -> list[str]:
    """Return the relation_* function names in a relation file, in source order."""
    src = Path(relations_file).read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    return [n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("relation_")]


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True, timeout=30)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _run_python(py: str, script: str, cfg: dict, timeout: int,
                workdir: Path | None = None) -> tuple[list[dict], dict, Path]:
    scratch = Path(tempfile.mkdtemp(prefix="oracle-"))
    rows: list[dict] = []
    meta: dict = {"rc": None, "timed_out": False, "tail": [],
                  "scratch": str(scratch)}

    def _fail(exc: BaseException) -> tuple[list[dict], dict, Path]:
        msg = f"cannot start python {py!r}: {type(exc).__name__}: {exc}"
        meta.update({"rc": 127, "timed_out": False, "error": msg,
                     "tail": [msg[:400]], "scratch": ""})
        shutil.rmtree(scratch, ignore_errors=True)
        return rows, meta, scratch

    try:
        runner = scratch / "runner.py"
        runner.write_text(script, encoding="utf-8")
        cfg = {**cfg, "out": str(scratch / "out.jsonl")}
        cfg_path = scratch / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        log = scratch / "runner.log"
        try:
            log_fh = open(log, "w", encoding="utf-8", errors="replace")
        except OSError as exc:
            return _fail(exc)
        proc = None
        timed_out = False
        start_exc: BaseException | None = None
        with log_fh:
            try:
                proc = subprocess.Popen(
                    [py, str(runner), str(cfg_path)],
                    cwd=str(workdir or cfg.get("tree", ".")),
                    stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            except (OSError, ValueError, TypeError) as exc:
                start_exc = exc
            if start_exc is None:
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_tree(proc)
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        pass
        if start_exc is not None:
            return _fail(start_exc)
        out = scratch / "out.jsonl"
        if out.exists():
            for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    break
        try:
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
        except OSError:
            tail = []
        meta = {"rc": None if proc is None else proc.returncode,
                "timed_out": timed_out, "tail": tail, "scratch": str(scratch)}
        return rows, meta, scratch
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def _isolate_tree(tree: Path) -> tuple[Path, Path]:
    """Copy the evaluated tree so relations/corpus cannot mutate the live workspace."""
    root = Path(tempfile.mkdtemp(prefix="oracle-tree-"))
    dst = root / "ws"
    def _ignore(dirpath, names):
        skip = {"__pycache__", ".pytest_cache", ".git", ".venv", ".hypothesis"}
        ignored = {n for n in names if n in skip}
        try:
            if Path(dirpath).resolve() == Path(tree).resolve() and "cache" in names:
                ignored.add("cache")
        except OSError:
            pass
        return ignored
    shutil.copytree(tree, dst, ignore=_ignore)
    return dst, root


def run_relations(tree: str | Path, relations_file: str | Path, py: str | Path | None = None,
                  timeout: int = 240) -> dict[str, dict]:
    """Run every relation_* function against *tree*; one status per relation.

    The set runs in one subprocess and each verdict is written as it completes,
    so a hard crash only loses the relations after it.  A relation must use its
    own temp state (and clear any module globals it touches): the module-level
    state of the tree is shared across the set.
    """
    tree, relations_file = Path(tree), Path(relations_file)
    names = discover_relations(relations_file) if relations_file.exists() else []
    result: dict[str, dict] = {}
    if not tree.exists() or not relations_file.exists() or not names:
        evidence = ("missing tree" if not tree.exists() else
                    "missing relations file" if not relations_file.exists() else
                    "no relation_* functions")
        return {n: {"status": "unclassified", "evidence": evidence, "s": 0.0}
                for n in names} or {
            "__error__": {"status": "unclassified", "evidence": evidence, "s": 0.0}}
    iso_root = None
    run_tree = tree
    if os.environ.get("ORACLE_ISOLATE", "1").strip().lower() not in ("0", "false", "no"):
        try:
            run_tree, iso_root = _isolate_tree(tree)
        except Exception as exc:
            return {n: {"status": "unclassified",
                        "evidence": f"oracle tree isolation failed: {exc}", "s": 0.0}
                    for n in names}
    try:
        rows, meta, scratch = _run_python(
            _python(py), RELATION_RUNNER,
            {"tree": str(run_tree.resolve()), "file": str(relations_file.resolve()),
             "names": names},
            timeout=timeout, workdir=run_tree)
    finally:
        if iso_root is not None:
            shutil.rmtree(iso_root, ignore_errors=True)
    shutil.rmtree(scratch, ignore_errors=True)
    for row in rows:
        rid = str(row.get("id") or "")
        if rid:
            result[rid] = {"status": row.get("status", "error"),
                           "evidence": row.get("evidence") or "", "s": 0.0}
    for name in names:
        if name not in result:
            if meta.get("error"):
                result[name] = {"status": "unclassified",
                                "evidence": str(meta["error"]), "s": 0.0}
            else:
                result[name] = {
                    "status": "crashed" if not meta["timed_out"] else "timeout",
                    "evidence": "runner produced no verdict: " + " | ".join(meta["tail"][-2:]),
                    "s": 0.0}
    return result


# ---------------------------------------------------------------------------
# classification gate
# ---------------------------------------------------------------------------

PASSING = {"pass"}


def classify(baseline: dict[str, dict], reference: dict[str, dict] | None = None,
             allow_error_delta: bool = False) -> dict[str, dict]:
    """Classify each relation against the baseline (and optionally a reference).

    pass on baseline                  -> invariant
    AssertionError fail on baseline   -> delta (the requested behaviour)
    error on baseline                 -> delta only with explicit opt-in
    invariant that fails a reference  -> invalid (the change breaks a promise)
    delta that fails a reference      -> invalid (the reference does not deliver)
    crash/timeout/missing             -> unclassified
    """
    out: dict[str, dict] = {}
    for rid, res in baseline.items():
        status = str(res.get("status", "error"))
        entry = {"baseline": status, "reference": None, "evidence": res.get("evidence") or ""}
        if status == "pass":
            entry["kind"] = "invariant"
        elif status == "fail" or (status == "error" and allow_error_delta):
            entry["kind"] = "delta"
        else:
            entry["kind"] = "unclassified"
        if reference is not None and rid in reference:
            rstatus = str(reference[rid].get("status", "error"))
            entry["reference"] = rstatus
            if entry["kind"] == "invariant" and rstatus != "pass":
                entry["kind"] = "invalid"
                entry["why"] = "an invariant of the baseline fails on the reference"
            elif entry["kind"] == "delta" and rstatus != "pass":
                entry["kind"] = "invalid"
                entry["why"] = "the reference does not make the requested delta pass"
        out[rid] = entry
    return out


def expected_kinds(relations_file: str | Path) -> dict[str, str]:
    """Read an optional EXPECTED_KIND map from a relation file (literal only)."""
    try:
        tree = ast.parse(Path(relations_file).read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "EXPECTED_KIND" for t in targets):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, SyntaxError, TypeError):
            return {}
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
    return {}


def classification_gate(baseline: dict[str, dict], reference: dict[str, dict] | None = None,
                        expected: dict[str, str] | None = None,
                        allow_error_delta: bool = False) -> dict:
    """Classify a relation set and fail the gate on invalid/unclassified/mismatched entries."""
    cls = classify(baseline, reference, allow_error_delta=allow_error_delta)
    if not isinstance(expected, dict):
        expected = {}
    counts = {"invariant": 0, "delta": 0, "invalid": 0, "unclassified": 0}
    bad: list[str] = []
    mismatches: list[str] = []
    unknown_expected = sorted(str(k) for k in expected if str(k) not in cls)
    for rid, entry in cls.items():
        counts[entry["kind"]] = counts.get(entry["kind"], 0) + 1
        if entry["kind"] in {"invalid", "unclassified"}:
            bad.append(rid)
        want = expected.get(rid)
        entry["expected"] = want
        if want and want != entry["kind"]:
            entry["mismatch"] = True
            mismatches.append(rid)
    mismatches.extend(k for k in unknown_expected if k not in mismatches)
    return {"ok": not bad and not mismatches and not unknown_expected,
            "counts": counts, "invalid": bad,
            "mismatches": mismatches, "unknown_expected": unknown_expected,
            "relations": cls}


def check_relations(results: dict[str, dict], classification: dict[str, dict],
                    allow_unimplemented: bool = True) -> dict:
    """Verdict for a changed tree: invariants must pass, deltas should.

    ``allow_unimplemented`` keeps a not-yet-written delta out of the failure
    set (it is reported as pending); the final gate calls with False.
    """
    invariant_failures: list[dict] = []
    pending: list[str] = []
    delta_failures: list[dict] = []
    invalid: list[str] = []
    passed: list[str] = []
    for rid, entry in classification.items():
        kind = entry.get("kind")
        res = results.get(rid) or {"status": "crashed", "evidence": "not run"}
        ok = res.get("status") == "pass"
        if kind == "invariant":
            if ok:
                passed.append(rid)
            else:
                invariant_failures.append({"id": rid, "status": res.get("status"),
                                           "evidence": res.get("evidence", "")})
        elif kind == "delta":
            if ok:
                passed.append(rid)
            elif allow_unimplemented:
                pending.append(rid)
            else:
                delta_failures.append({"id": rid, "status": res.get("status"),
                                       "evidence": res.get("evidence", "")})
        else:
            invalid.append(rid)
    ok = not invariant_failures and not invalid and (allow_unimplemented or not delta_failures)
    return {"ok": ok, "passed": passed, "invariant_failures": invariant_failures,
            "pending_deltas": pending, "delta_failures": delta_failures, "invalid": invalid}


def prepare(tree: str | Path, relations_file: str | Path,
            reference_tree: str | Path | None = None,
            py: str | Path | None = None,
            allow_error_delta: bool = False) -> dict:
    """Run and classify a relation set against a baseline tree."""
    base = run_relations(tree, relations_file, py=py)
    ref = run_relations(reference_tree, relations_file, py=py) if reference_tree else None
    gate = classification_gate(base, ref, expected_kinds(relations_file),
                               allow_error_delta=allow_error_delta)
    return {"file": str(Path(relations_file).resolve()), "baseline": base,
            "reference": ref, "classification": gate["relations"], "gate": gate}


def evaluate(tree: str | Path, oracle: dict, py: str | Path | None = None,
             allow_unimplemented: bool = True) -> dict:
    """Re-run the oracle's relation set on a changed tree and return the verdict."""
    live = run_relations(tree, oracle["file"], py=py)
    verdict = check_relations(live, oracle["classification"],
                              allow_unimplemented=allow_unimplemented)
    return {"results": live, "verdict": verdict}


# ---------------------------------------------------------------------------
# tautology check
# ---------------------------------------------------------------------------

def _call_root(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Call):
        return _call_root(func.func)
    return None


def _call_signatures(node: ast.AST) -> list[tuple[str, tuple, str]]:
    out = []
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        root = _call_root(n.func)
        if not root:
            continue
        args = tuple(ast.dump(a) for a in n.args)
        kwargs = tuple(sorted((k.arg or "", ast.dump(k.value)) for k in n.keywords))
        out.append((root, args + kwargs, ast.dump(n)))
    return out


def _iter_test_functions(tree: ast.AST):
    def walk(body, in_test_class: bool):
        for node in body:
            if isinstance(node, ast.ClassDef):
                if node.name.startswith("Test"):
                    yield from walk(node.body, True)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if in_test_class:
                    if node.name.startswith(("test_", "relation_")):
                        yield node
                elif node.name.startswith(("test_", "relation_")):
                    yield node
    yield from walk(getattr(tree, "body", []), False)


def _compare_pair_issue(left: ast.AST, right: ast.AST,
                        unit_names: set[str] | frozenset[str]) -> tuple[str, str] | None:
    if ast.dump(left) == ast.dump(right):
        return ("error", "both sides of the comparison are the same expression")
    lsig = {(root, args) for root, args, _ in _call_signatures(left)}
    rsig = {(root, args) for root, args, _ in _call_signatures(right)}
    common = lsig & rsig
    if common:
        root, _args = sorted(common)[0]
        return ("error",
                f"the same call appears on both sides ({root} with identical arguments)")
    lroots = {r for r, _, _ in _call_signatures(left)}
    rroots = {r for r, _, _ in _call_signatures(right)}
    shared = lroots & rroots
    if not shared:
        return None
    if unit_names and (shared & set(unit_names)):
        root = sorted(shared & set(unit_names))[0]
        return ("error", f"the expected value calls the unit under test ({root})")
    root = sorted(shared)[0]
    return ("warning",
            f"both sides call {root} (verify this is a relation, not a tautology)")


def tautology_check(source: str, unit_names: set[str] | frozenset[str] = frozenset(),
                    filename: str = "<source>") -> list[dict]:
    """Find assertions whose expected value is the thing under test.

    The cheap ways for a production test to be worthless:
      * both sides of a comparison are the same expression;
      * the same call with the same arguments appears on both sides;
      * the assertion is a constant;
      * a test or relation contains no assertion at all.
    A same function on both sides with *different* arguments is a legitimate
    relation (``get(k1) == get(k2)`` when normalisation makes them equal), so it
    is only a warning unless ``unit_names`` marks it as the unit under test and
    the caller asked for strict treatment.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"level": "error", "function": filename, "line": exc.lineno,
                 "why": f"syntax: {exc.msg}"}]
    issues: list[dict] = []
    for fn in _iter_test_functions(tree):
        asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
        has_raises = any(
            isinstance(n, ast.With) and any(
                isinstance(i.context_expr, ast.Call)
                and _call_root(i.context_expr.func) == "raises"
                for i in n.items)
            for n in ast.walk(fn))
        if not asserts and not has_raises:
            issues.append({"level": "warning", "function": fn.name, "line": fn.lineno,
                           "why": "no assertion and no pytest.raises"})
            continue
        for node in asserts:
            test = node.test
            negated = False
            while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                negated = True
                test = test.operand
            if isinstance(test, ast.Constant):
                why = ("negated constant assertion" if negated
                       else f"assertion is a constant ({test.value!r})")
                issues.append({"level": "error", "function": fn.name,
                               "line": node.lineno, "why": why})
                continue
            if isinstance(test, ast.Compare):
                left = test.left
                for right in test.comparators:
                    found = _compare_pair_issue(left, right, unit_names)
                    if found:
                        level, why = found
                        issues.append({"level": level, "function": fn.name,
                                       "line": node.lineno, "why": why})
                    left = right
    return issues


def tautology_ok(source: str, unit_names: set[str] | frozenset[str] = frozenset()) -> bool:
    """True when a source has no error-level tautology issues."""
    return not any(i["level"] == "error" for i in tautology_check(source, unit_names))


# ---------------------------------------------------------------------------
# golden corpus
# ---------------------------------------------------------------------------

CORPUS_RUNNER = r'''
import dataclasses, importlib, json, os, re, sys, tempfile
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.dont_write_bytecode = True
sys.path.insert(0, cfg["tree"])
os.chdir(cfg["tree"])

TMP = str(Path(tempfile.mkdtemp(prefix="corpus-")).resolve())
spec = cfg["spec"]
mask = set(spec.get("mask") or [])
out_path = Path(cfg["out"])
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")


def norm(v):
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return norm({f.name: getattr(v, f.name) for f in dataclasses.fields(v)})
    if isinstance(v, dict):
        return {str(k): ("<masked>" if str(k) in mask else norm(x))
                for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((norm(x) for x in v), key=repr)
    if isinstance(v, Path):
        s = str(v)
        return s.replace(TMP, "<tmp>")
    if isinstance(v, float):
        return round(v, 9)
    if isinstance(v, str):
        if _TS.match(v):
            return "<ts>"
        return v.replace(TMP, "<tmp>")
    if isinstance(v, (int, bool)) or v is None:
        return v
    return repr(v)


vars = {}
made = []


def resolve(v):
    if isinstance(v, str):
        m = re.fullmatch(r"\{([A-Za-z_]\w*)\}", v)
        if m and m.group(1) in vars:
            return vars[m.group(1)]
        return v.replace("{tmp}", TMP)
    if isinstance(v, list):
        return [resolve(x) for x in v]
    if isinstance(v, dict):
        return {k: resolve(x) for k, x in v.items()}
    return v


def invoke(step):
    op = step.get("op")
    args = resolve(step.get("args") or [])
    kwargs = resolve(step.get("kwargs") or {})
    if op == "construct":
        mod = importlib.import_module(step["module"])
        result = getattr(mod, step["name"])(*args, **kwargs)
        made.append(result)
    elif op == "call":
        mod = importlib.import_module(step["module"])
        result = getattr(mod, step["name"])(*args, **kwargs)
    elif op == "method":
        result = getattr(vars[step["on"]], step["name"])(*args, **kwargs)
    elif op == "attr":
        result = getattr(vars[step["on"]], step["name"])
    else:
        raise ValueError("unknown op: " + repr(op))
    if step.get("as"):
        vars[step["as"]] = result
    return result


cases = []
setup_error = None
for i, step in enumerate(spec.get("steps") or []):
    case = step.get("case") or ("step%d" % i)
    try:
        value = invoke(step)
    except BaseException as exc:
        entry = {"case": case, "status": "error", "error": type(exc).__name__,
                 "message": str(exc)[:200]}
        if step.get("capture"):
            cases.append(entry)
        else:
            setup_error = entry
            break
    else:
        if step.get("capture"):
            cases.append({"case": case, "status": "ok", "output": norm(value)})
    out_path.write_text(json.dumps({"cases": cases, "setup_error": setup_error}),
                        encoding="utf-8")

for obj in reversed(made):
    closable = getattr(obj, "close", None)
    if callable(closable):
        try:
            closable()
        except BaseException:
            pass
'''


def _corpus_run(tree: Path, spec: dict, py: str | Path | None, timeout: int) -> tuple[dict, dict]:
    iso_root = None
    run_tree = tree
    if os.environ.get("ORACLE_ISOLATE", "1").strip().lower() not in ("0", "false", "no"):
        try:
            run_tree, iso_root = _isolate_tree(tree)
        except Exception as exc:
            return {}, {"rc": -1, "timed_out": False,
                        "tail": [f"oracle tree isolation failed: {exc}"]}
    try:
        rows, meta, scratch = _run_python(
            _python(py), CORPUS_RUNNER,
            {"tree": str(run_tree.resolve()), "spec": spec},
            timeout=timeout, workdir=run_tree)
    finally:
        if iso_root is not None:
            shutil.rmtree(iso_root, ignore_errors=True)
    payload: dict = {}
    out = scratch / "out.jsonl"
    if out.exists():
        try:
            payload = json.loads(out.read_text(encoding="utf-8", errors="replace") or "{}")
        except json.JSONDecodeError:
            payload = {}
    try:
        tail = (scratch / "runner.log").read_text(encoding="utf-8", errors="replace") \
            .strip().splitlines()[-8:]
    except OSError:
        tail = list(meta.get("tail") or [])
    shutil.rmtree(scratch, ignore_errors=True)
    out_meta = {"rc": meta["rc"], "timed_out": meta["timed_out"], "tail": tail}
    if meta.get("error"):
        out_meta["error"] = meta["error"]
    return payload, out_meta


def record_corpus(tree: str | Path, spec: str | Path | dict,
                  py: str | Path | None = None, timeout: int = 300) -> dict:
    """Capture normalised outputs at a boundary; the result is replayable."""
    spec_dict = json.loads(Path(spec).read_text(encoding="utf-8")) if not isinstance(spec, dict) else spec
    payload, meta = _corpus_run(Path(tree), spec_dict, py, timeout)
    cases = payload.get("cases") or []
    setup_error = payload.get("setup_error")
    return {"version": 1, "boundary": spec_dict.get("boundary", ""),
            "spec": spec_dict, "cases": cases,
            "setup_error": setup_error,
            "meta": meta,
            "ok": (bool(cases) and setup_error is None and not meta["timed_out"]
                   and meta["rc"] == 0 and not meta.get("error"))}


def _canon(v: object) -> str:
    return json.dumps(v, sort_keys=True, default=str)


def replay_corpus(tree: str | Path, corpus: str | Path | dict,
                  py: str | Path | None = None, allow_delta: list[str] | tuple[str, ...] = (),
                  timeout: int = 300) -> dict:
    """Replay a recorded corpus and separate unchanged, allowed deltas and regressions."""
    corpus_dict = json.loads(Path(corpus).read_text(encoding="utf-8")) if not isinstance(corpus, dict) else corpus
    spec = corpus_dict.get("spec") or {}
    payload, meta = _corpus_run(Path(tree), spec, py, timeout)
    live = {str(c.get("case")): c for c in (payload.get("cases") or [])}
    allowed = list(allow_delta)
    rows: dict[str, dict] = {}
    regressions: list[str] = []
    deltas: list[str] = []
    def _value(entry: dict) -> object:
        return {"status": entry.get("status"), "value": entry.get("output", entry.get("error"))}
    for rec in corpus_dict.get("cases") or []:
        case = str(rec.get("case"))
        can_delta = any(fnmatch.fnmatch(case, pat) for pat in allowed)
        new = live.get(case)
        if new is None:
            status = "missing"
        elif _canon(_value(rec)) == _canon(_value(new)):
            status = "unchanged"
        elif can_delta:
            status = "delta"
        else:
            status = "regression"
        if status in ("regression", "missing"):
            regressions.append(case)
        elif status == "delta":
            deltas.append(case)
        rows[case] = {"status": status, "recorded": rec.get("output", rec.get("error")),
                      "actual": None if new is None else new.get("output", new.get("error"))}
    rec_setup = corpus_dict.get("setup_error")
    new_setup = payload.get("setup_error")
    if rec_setup is not None or new_setup is not None:
        same = _canon(rec_setup or {}) == _canon(new_setup or {})
        status = "unchanged" if same else ("delta" if any(fnmatch.fnmatch("__setup__", p) for p in allowed) else "regression")
        if status == "regression":
            regressions.append("__setup__")
        elif status == "delta":
            deltas.append("__setup__")
        rows["__setup__"] = {"status": status, "recorded": rec_setup, "actual": new_setup}
    recorded = corpus_dict.get("cases") or []
    runner_error = (bool(meta["timed_out"])
                    or meta.get("rc") not in (0, None)
                    or bool(meta.get("error")))
    return {"ok": (not regressions and not meta["timed_out"]
                   and meta.get("rc") == 0 and not meta.get("error")
                   and bool(recorded)),
            "cases": rows, "regressions": regressions, "deltas": deltas,
            "meta": meta, "runner_error": runner_error}


# ---------------------------------------------------------------------------
# adversarial design loop
# ---------------------------------------------------------------------------

def _key(item: dict) -> str:
    name = item.get('item')
    return f"{item.get('id')}|{name}" if name else str(item.get('id'))


def _run_checks(checks, design) -> list[dict]:
    out: list[dict] = []
    for check in checks:
        name = getattr(check, "__name__", "check")
        try:
            raw = check(design)
        except Exception as exc:
            out.append({"id": name, "ok": False,
                        "evidence": f"check raised {type(exc).__name__}: {exc}"})
            continue
        if raw is None:
            out.append({"id": name, "ok": False,
                        "evidence": "check returned None (expected an object or list)"})
            continue
        raw_items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        for item in raw_items:
            if isinstance(item, str):
                item = {"id": item, "ok": True}
            elif not isinstance(item, dict):
                out.append({"id": name, "ok": False,
                            "evidence": (f"check returned invalid item "
                                         f"{type(item).__name__} (expected an object)")})
                continue
            item = dict(item)
            item.setdefault("id", name)
            item.setdefault("ok", True)
            out.append(item)
    return out


def _options(failures: list[dict], conflicts: list[dict]) -> list[dict]:
    options: list[dict] = []
    seen: set[str] = set()
    for f in failures:
        oid = f"repair:{f.get('id')}:{f.get('item', '')}".rstrip(":")
        if oid in seen:
            continue
        seen.add(oid)
        target = f.get("id") + (f":{f['item']}" if f.get("item") else "")
        options.append({"id": oid, "change": f"repair {target}",
                        "fixes": [f.get("id")], "costs": [], "risk": "low"})
    accept = {"id": "accept-tradeoff",
              "change": "accept the design and record the failing checks as known limitations",
              "fixes": [], "costs": sorted({str(f.get("id")) for f in failures}),
              "risk": "medium"}
    options.append(accept)
    for c in conflicts:
        oid = f"relax:{c.get('b')}"
        if oid in seen:
            continue
        seen.add(oid)
        options.append({"id": oid, "change": f"relax {c.get('b')} so it no longer requires {c.get('a')}",
                        "fixes": [str(c.get("b"))], "costs": [f"weakens {c.get('a')}"],
                        "risk": "high"})
    return options


def adversarial_loop(design: dict, checks, repair=None, max_rounds: int = 4) -> dict:
    """Check/repair until satisfied, or surface an evidenced tradeoff to the caller.

    ``checks`` is a list of callables ``design -> dict | list[dict]`` where each
    item has ``id``, ``ok``, optional ``item`` and ``evidence``.  ``repair`` gets
    ``(design, failures)`` and returns a new design (or None for no change).

    A tradeoff is declared when a repair breaks a check that passed before, when
    the same failure signature repeats, when a repair changes nothing, or when
    the round budget is exhausted.  The caller receives every option and its cost.
    """
    history: list[dict] = []
    best = design
    best_n = None
    seen_designs = {json.dumps(design, sort_keys=True, default=str)}
    prev_passed: set[str] = set()
    prev_targets: list[str] = []
    results: list[dict] = []
    rnd = 0
    for rnd in range(1, max_rounds + 1):
        results = _run_checks(checks, design)
        failures = [x for x in results if not x.get("ok")]
        passed = [x for x in results if x.get("ok")]
        passed_keys = {_key(x) for x in passed}
        keys = sorted(_key(x) for x in failures)
        history.append({"round": rnd, "passed": sorted(x.get("id") for x in passed),
                        "failed": [x.get("id") for x in failures]})
        if best_n is None or len(failures) <= best_n:
            best, best_n = design, len(failures)
        if not failures:
            return {"status": "satisfied", "design": design, "best_design": design,
                    "rounds": rnd,
                    "satisfied": sorted({x.get("id") for x in passed}),
                    "failures": [], "conflicts": [], "options": [], "history": history}
        regressed = sorted(prev_passed & set(keys))
        if regressed:
            conflicts = [{"a": prev_targets[0] if prev_targets else "the previous repair",
                          "b": regressed[0],
                          "why": "the last repair made this check pass in an earlier round; it fails now"}]
            return {"status": "tradeoff", "design": design, "best_design": best,
                    "rounds": rnd, "reason": "a repair traded one pass for a fail",
                    "satisfied": sorted({x.get("id") for x in passed}),
                    "failures": failures, "conflicts": conflicts,
                    "options": _options(failures, conflicts), "history": history}
        prev_passed = passed_keys
        if repair is None:
            return {"status": "tradeoff", "design": design, "best_design": best,
                    "rounds": rnd, "reason": "failures remain and no repair is available",
                    "satisfied": sorted({x.get("id") for x in passed}),
                    "failures": failures, "conflicts": [],
                    "options": _options(failures, []), "history": history}
        prev_targets = [str(x.get("id")) for x in failures]
        try:
            new_design = repair(design, failures)
        except Exception as exc:
            reason = f"the repair raised {type(exc).__name__}: {exc}"
            return {"status": "tradeoff", "design": design, "best_design": best,
                    "rounds": rnd, "reason": reason,
                    "error": f"{type(exc).__name__}: {exc}",
                    "satisfied": sorted({x.get("id") for x in passed}),
                    "failures": failures, "conflicts": [],
                    "options": _options(failures, []), "history": history}
        if new_design is None or new_design == design:
            return {"status": "tradeoff", "design": design, "best_design": best,
                    "rounds": rnd, "reason": "the repair produced no change",
                    "satisfied": sorted({x.get("id") for x in passed}),
                    "failures": failures, "conflicts": [],
                    "options": _options(failures, []), "history": history}
        canon = json.dumps(new_design, sort_keys=True, default=str)
        if canon in seen_designs:
            conflicts = [{"a": f.get("id"), "b": f.get("id"),
                          "why": "the repair cycled back to a design already checked"}
                         for f in failures[:1]]
            return {"status": "tradeoff", "design": design, "best_design": best,
                    "rounds": rnd, "reason": "the repair cycled back to a design already checked",
                    "satisfied": sorted({x.get("id") for x in passed}),
                    "failures": failures, "conflicts": conflicts,
                    "options": _options(failures, conflicts), "history": history}
        seen_designs.add(canon)
        design = new_design
    return {"status": "tradeoff", "design": design, "best_design": best,
            "rounds": rnd, "reason": "round budget exhausted",
            "satisfied": sorted({x.get("id") for x in results if x.get("ok")}),
            "failures": [x for x in results if not x.get("ok")], "conflicts": [],
            "options": _options([x for x in results if not x.get("ok")], []),
            "history": history}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print(obj: object) -> None:
    print(json.dumps(obj, indent=1, default=str))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for classify/tautology/corpus/loop-demo."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("classify")
    c.add_argument("--tree", required=True)
    c.add_argument("--relations", required=True)
    c.add_argument("--reference")
    c.add_argument("--py")

    t = sub.add_parser("tautology")
    t.add_argument("file")
    t.add_argument("--unit", action="append", default=[])

    cr = sub.add_parser("corpus-record")
    cr.add_argument("--tree", required=True)
    cr.add_argument("--spec", required=True)
    cr.add_argument("--out", required=True)
    cr.add_argument("--py")

    cp = sub.add_parser("corpus-replay")
    cp.add_argument("--tree", required=True)
    cp.add_argument("--corpus", required=True)
    cp.add_argument("--allow-delta", action="append", default=[])
    cp.add_argument("--py")

    sub.add_parser("loop-demo")
    args = ap.parse_args(argv)

    if args.cmd == "classify":
        oracle = prepare(args.tree, args.relations, args.reference, args.py)
        _print({"gate": oracle["gate"], "baseline": oracle["baseline"],
                "reference": oracle["reference"]})
        return 0 if oracle["gate"]["ok"] else 1
    if args.cmd == "tautology":
        src = Path(args.file).read_text(encoding="utf-8", errors="replace")
        issues = tautology_check(src, set(args.unit), str(args.file))
        _print({"ok": not any(i["level"] == "error" for i in issues), "issues": issues})
        return 0 if not any(i["level"] == "error" for i in issues) else 1
    if args.cmd == "corpus-record":
        corpus = record_corpus(args.tree, args.spec, args.py)
        Path(args.out).write_text(json.dumps(corpus, indent=1), encoding="utf-8")
        _print({k: v for k, v in corpus.items() if k not in {"cases", "spec", "meta"}}
               | {"cases": len(corpus["cases"])})
        return 0 if corpus["ok"] else 1
    if args.cmd == "corpus-replay":
        rep = replay_corpus(args.tree, args.corpus, args.py, args.allow_delta)
        _print({k: v for k, v in rep.items() if k != "cases"} | {"cases": len(rep["cases"])})
        return 0 if rep["ok"] else 1
    if args.cmd == "loop-demo":
        design = {"tests": ["A"]}

        def c1(d):
            return {"id": "coverage", "ok": "A" in d["tests"] and "B" in d["tests"],
                    "evidence": "B is not covered"}

        def c2(d):
            return {"id": "consistency", "ok": len(d["tests"]) <= 1,
                    "evidence": "A and B disagree"}

        def repair(d, failures):
            if len(d["tests"]) <= 1:
                return {"tests": d["tests"] + ["B"]}
            return {"tests": ["A"]}

        _print(adversarial_loop(design, [c1, c2], repair))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
