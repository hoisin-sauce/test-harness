"""Coverage-guided mutation testing for agent-written tests.

A mutation is only generated for a line that (a) the agent changed and (b) at
least one target test actually executes. Each mutant is then run against only
the tests that covered that line, so the cost scales with reachability rather
than with the size of the suite.
"""
from __future__ import annotations

import ast
import difflib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

_CMP_SWAP = {
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE, ast.LtE: ast.Lt,
    ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.In: ast.NotIn, ast.NotIn: ast.In,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}

_COV_SCRIPT = r'''
import os, sys, json, pytest, coverage
_srcs = [s for s in os.environ.get("MUTATION_SOURCE_PACKAGES", "").split(os.pathsep) if s]
cov = coverage.Coverage(data_file=None, source=_srcs or None)
cov.start()
rc = pytest.main(["-q", "-x", "--no-header", sys.argv[1]])
cov.stop()
data = cov.get_data()
out = {}
for f in data.measured_files():
    out[f] = sorted(data.lines(f) or [])
sys.stdout.write("\n@@COV@@" + json.dumps(out) + "\n")
sys.exit(rc)
'''


def _fresh_scratch(ws: Path, tag: str) -> Path:
    root = Path(tempfile.mkdtemp(prefix=ws.name + "-" + tag + "-", dir=str(ws.parent)))
    scratch = root / "ws"
    shutil.copytree(ws, scratch, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return scratch


def changed_line_numbers(before_src: str, after_src: str) -> set:
    a = (before_src or "").splitlines()
    b = (after_src or "").splitlines()
    out = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag != "equal":
            out.update(range(j1 + 1, j2 + 1))
    return out


def _indexed_nodes(tree):
    out = []

    def rec(node, path):
        out.append((path, node))
        for i, ch in enumerate(ast.iter_child_nodes(node)):
            rec(ch, path + (i,))

    rec(tree, ())
    return out


def _replace_child(tree, path, new_node):
    parent = tree
    for step in path[:-1]:
        parent = list(ast.iter_child_nodes(parent))[step]
    last = path[-1]
    children = list(ast.iter_child_nodes(parent))
    if not (0 <= last < len(children)):
        return False
    target = children[last]
    for fname, val in ast.iter_fields(parent):
        if isinstance(val, list):
            for i, item in enumerate(val):
                if item is target:
                    val[i] = new_node
                    return True
        elif val is target:
            setattr(parent, fname, new_node)
            return True
    return False


def generate_mutants(src: str, lines: set, cap: int = 10):
    """Return [(description, mutated_source)] limited to the given lines."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    cands = []
    for path, n in _indexed_nodes(tree):
        ln = getattr(n, "lineno", None)
        if ln is None or ln not in lines or not path:
            continue
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP_SWAP:
            cands.append((path, "cmp", ln))
        elif isinstance(n, ast.BoolOp):
            cands.append((path, "bool", ln))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            cands.append((path, "bin", ln))
        elif isinstance(n, ast.Constant) and isinstance(n.value, bool):
            cands.append((path, "boolconst", ln))
        elif isinstance(n, ast.Return) and n.value is not None and not (
                isinstance(n.value, ast.Constant) and n.value.value is None):
            cands.append((path, "ret", ln))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            cands.append((path, "not", ln))
    out = []
    for path, kind, ln in cands:
        if len(out) >= cap:
            break
        t2 = ast.parse(src)
        target = None
        for pth, n in _indexed_nodes(t2):
            if pth == path:
                target = n
                break
        if target is None:
            continue
        if kind == "cmp":
            target.ops[0] = _CMP_SWAP[type(target.ops[0])]()
        elif kind == "bool":
            target.op = ast.Or() if isinstance(target.op, ast.And) else ast.And()
        elif kind == "bin":
            target.op = ast.Sub() if isinstance(target.op, ast.Add) else ast.Add()
        elif kind == "boolconst":
            target.value = not target.value
        elif kind == "ret":
            target.value = ast.Constant(value=None)
        elif kind == "not":
            if not _replace_child(t2, path, target.operand):
                continue
        try:
            out.append((f"line {ln}: {kind} mutated", ast.unparse(t2)))
        except Exception:
            continue
    return out


def collect_nodes(ws: Path, targets: list, py: str, timeout: int = 120) -> list:
    try:
        r = subprocess.run([py, "-m", "pytest", "--collect-only", "-q", "--no-header", *targets],
                           cwd=str(ws), capture_output=True, text=True, timeout=timeout)
    except Exception:
        return []
    return [l.strip() for l in (r.stdout or "").splitlines() if "::" in l and not l.startswith(" ")]


def _pytest_nodes(ws: Path, nodes: list, py: str, timeout: int = 120) -> int:
    if not nodes:
        return 0
    try:
        r = subprocess.run([py, "-m", "pytest", "-q", "-x", "--no-header", *nodes],
                           cwd=str(ws), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return r.returncode
    except Exception:
        return 99


def test_line_map(ws: Path, nodes: list, py: str, timeout: int = 120) -> dict:
    """nodeid -> set of (relpath, lineno) executed while that test runs."""
    import os as _os
    out = {}
    ws_res = ws.resolve()
    skip = {".git", ".venv", "__pycache__", ".pytest_cache", "tests"}
    srcs = [p.name for p in ws.iterdir()
            if p.is_dir() and p.name not in skip and any(p.glob("*.py"))]
    env = dict(_os.environ)
    env["MUTATION_SOURCE_PACKAGES"] = _os.pathsep.join(srcs)
    for node in nodes:
        try:
            r = subprocess.run([py, "-c", _COV_SCRIPT, node], cwd=str(ws),
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout, env=env)
        except Exception:
            out[node] = set()
            continue
        lines = set()
        for line in (r.stdout or "").splitlines():
            if line.startswith("@@COV@@"):
                try:
                    data = json.loads(line[len("@@COV@@"):])
                except Exception:
                    data = {}
                for f, lns in data.items():
                    fp = Path(f)
                    if not fp.is_absolute():
                        rel = fp.as_posix().replace("\\", "/")
                    else:
                        try:
                            rel = fp.resolve().relative_to(ws_res).as_posix()
                        except Exception:
                            continue
                    for ln in lns:
                        lines.add((rel, ln))
        out[node] = lines
    return out


def mutation_check(ws: Path, base_snap: Path | None, applied: list, targets: list,
                   py: str, cap: int = 10) -> dict:
    """Coverage-guided mutation score for the lines the agent changed.

    Returns killed / total, the surviving mutants, and the changed lines that no
    target test executes (those are the real gaps: untested new code).
    """
    res = {"total": 0, "killed": 0, "survived": [], "uncovered": [], "skipped": "",
           "lines_covered": 0, "lines_changed": 0}
    if not applied or not targets or base_snap is None:
        res["skipped"] = "no targets or baseline"
        return res
    targets = [t for t in targets if (ws / t).exists()]
    if not targets:
        res["skipped"] = "no test files"
        return res
    nodes = collect_nodes(ws, targets, py)
    if not nodes:
        res["skipped"] = "no tests collected"
        return res
    # scratch copy: the working tree is never modified
    try:
        scratch = _fresh_scratch(ws, "mut")
    except Exception as exc:
        res["skipped"] = f"scratch copy failed: {exc}"
        return res
    if _pytest_nodes(scratch, nodes, py, timeout=240) != 0:
        res["skipped"] = "baseline tests do not pass"
        shutil.rmtree(scratch.parent, ignore_errors=True)
        return res
    tmap = test_line_map(scratch, nodes, py)
    covered = set()
    for lines in tmap.values():
        covered |= lines
    # lines inside string literals / docstrings are not executable; do not report them as gaps
    import io
    import tokenize
    _string_lines = {}
    for rel in applied:
        rel = str(rel).replace("\\", "/")
        try:
            txt = (ws / rel).read_text(encoding="utf-8")
        except OSError:
            continue
        bad = set()
        try:
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline):
                if tok.type == tokenize.STRING:
                    bad.update(range(tok.start[0], tok.end[0] + 1))
        except Exception:
            pass
        _string_lines[rel] = bad
    mutants = []
    for rel in applied:
        rel = str(rel).replace("\\", "/")
        if (not rel.endswith(".py") or rel.startswith("tests/")
                or "/" not in rel):
            continue
        cur = ws / rel
        old = base_snap / rel
        try:
            cur_src = cur.read_text(encoding="utf-8")
            old_src = old.read_text(encoding="utf-8") if old.exists() else ""
        except OSError:
            continue
        changed = changed_line_numbers(old_src, cur_src)
        # only mutate lines a test actually executes; report the rest as gaps
        live = set()
        for ln in sorted(changed):
            if (rel, ln) in covered:
                live.add(ln)
            elif ln not in _string_lines.get(rel, set()) and cur_src.splitlines()[ln - 1].strip() and not cur_src.splitlines()[ln - 1].strip().startswith("#"):
                res["uncovered"].append(f"{rel}:{ln}")
        res["lines_changed"] += len(changed)
        res["lines_covered"] += len(live)
        for desc, msrc in generate_mutants(cur_src, live, cap=cap - len(mutants)):
            if len(mutants) >= cap:
                break
            who = [n for n, lines in tmap.items() if (rel, int(desc.split()[1].rstrip(":"))) in lines]
            mutants.append((rel, desc, cur_src, msrc, who or nodes))
        if len(mutants) >= cap:
            break
    res["total"] = len(mutants)
    for rel, desc, orig, msrc, who in mutants:
        fp = scratch / rel
        fp.write_text(msrc, encoding="utf-8")
        rc = _pytest_nodes(scratch, who, py, timeout=120)
        fp.write_text(orig, encoding="utf-8")
        if rc == 0:
            res["survived"].append(f"{rel} {desc}")
        else:
            res["killed"] += 1
    shutil.rmtree(scratch.parent, ignore_errors=True)
    return res


def mutation_check_mutmut(ws: Path, base_snap: Path | None, applied: list, targets: list,
                          py: str, exe: str, cap: int = 10, gen_timeout: int = 60) -> dict:
    """Same contract as mutation_check, but mutants come from mutmut (libcst).

    mutmut has no notion of changed lines, so: generate its mutants once, read
    the line spans from the .meta file, keep only those intersecting the changed
    and covered lines, and run just those by name.
    """
    import json as _json
    import time as _time
    res = {"total": 0, "killed": 0, "survived": [], "uncovered": [], "skipped": "",
           "lines_covered": 0, "lines_changed": 0, "engine": "mutmut"}
    if not applied or not targets or base_snap is None or not Path(exe).exists():
        res["skipped"] = "no targets, baseline or mutmut"
        return res
    targets = [t for t in targets if (ws / t).exists()]
    if not targets:
        res["skipped"] = "no test files"
        return res
    nodes = collect_nodes(ws, targets, py)
    if not nodes:
        res["skipped"] = "no tests collected"
        return res
    try:
        scratch = _fresh_scratch(ws, "mm")
    except Exception as exc:
        res["skipped"] = f"scratch copy failed: {exc}"
        return res
    if _pytest_nodes(scratch, nodes, py, timeout=240) != 0:
        res["skipped"] = "baseline tests do not pass"
        shutil.rmtree(scratch.parent, ignore_errors=True)
        return res
    rels = [str(r).replace(chr(92), "/") for r in applied
            if str(r).replace(chr(92), "/").endswith(".py")
            and not str(r).replace(chr(92), "/").startswith("tests/")
            and "/" in str(r).replace(chr(92), "/")]
    if not rels:
        res["skipped"] = "no mutatable files"
        shutil.rmtree(scratch.parent, ignore_errors=True)
        return res
    _copy_dirs = sorted({r.split("/", 1)[0] for r in rels})
    cfg = ["[mutmut]", "source_paths ="] + ["    " + r for r in rels] + \
          ["also_copy ="] + ["    " + d for d in _copy_dirs] + ["    tests",
           "pytest_add_cli_args_test_selection ="] + ["    " + t for t in targets] + \
          ["mutate_only_covered_lines = false", "debug = false"]
    (scratch / "setup.cfg").write_text("\n".join(cfg) + "\n", encoding="utf-8")
    meta_paths = [scratch / "mutants" / (r + ".meta") for r in rels]
    # phase 1: let mutmut generate mutants, stop before it runs them
    proc = subprocess.Popen([exe, "run", "--max-children", "1"], cwd=str(scratch),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = _time.time() + gen_timeout
    stable, last_len, last_change = 0, -1, _time.time()
    while _time.time() < deadline and proc.poll() is None:
        _time.sleep(0.5)
        total = sum(m.stat().st_size for m in meta_paths if m.exists())
        if total != last_len:
            last_len, last_change = total, _time.time()
        elif total > 0 and _time.time() - last_change > 2.0:
            stable = total
            break
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    _time.sleep(0.5)
    del stable
    # parse spans
    by_key = {}
    for rel, mp in zip(rels, meta_paths):
        if not mp.exists():
            continue
        try:
            meta = _json.loads(mp.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        for k, span in (meta.get("source_span_by_key") or {}).items():
            by_key[k] = (rel, span)
    if not by_key:
        res["skipped"] = "mutmut generated no mutants"
        shutil.rmtree(scratch.parent, ignore_errors=True)
        return res
    # coverage filter
    try:
        tmap = test_line_map(scratch, nodes, py)
    except Exception:
        tmap = {}
    covered = set()
    for lines in tmap.values():
        covered |= lines
    changed_by_rel = {}
    for rel in rels:
        try:
            cur_src = (ws / rel).read_text(encoding="utf-8")
            old = base_snap / rel
            old_src = old.read_text(encoding="utf-8") if old.exists() else ""
        except OSError:
            continue
        changed_by_rel[rel] = changed_line_numbers(old_src, cur_src)
        res["lines_changed"] += len(changed_by_rel[rel])
    picked = []
    for k, (rel, span) in by_key.items():
        a, b = int(span[0]), int(span[2])
        cl = changed_by_rel.get(rel, set())
        touched = set(range(min(a, b), max(a, b) + 1))
        if touched & cl:
            picked.append((k, rel, a, b))
    # uncovered = changed lines nobody executes (same as the builtin check)
    import io, tokenize
    for rel, cl in changed_by_rel.items():
        try:
            txt = (ws / rel).read_text(encoding="utf-8")
        except OSError:
            continue
        bad = set()
        try:
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline):
                if tok.type == tokenize.STRING:
                    bad.update(range(tok.start[0], tok.end[0] + 1))
        except Exception:
            pass
        lines = txt.splitlines()
        for ln in sorted(cl):
            if (rel, ln) in covered:
                res["lines_covered"] += 1
            elif ln not in bad and lines[ln - 1].strip() and not lines[ln - 1].strip().startswith("#"):
                res["uncovered"].append(f"{rel}:{ln}")
    if not picked:
        res["skipped"] = "no mutant on a changed line"
        shutil.rmtree(scratch.parent, ignore_errors=True)
        return res
    picked = sorted(picked)[:cap]
    names = [k for k, _, _, _ in picked]
    res["total"] = len(names)
    r = subprocess.run([exe, "run", "--max-children", "1", *names], cwd=str(scratch),
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=60 + 30 * len(names))
    codes = {}
    for mp in meta_paths:
        if not mp.exists():
            continue
        try:
            meta = _json.loads(mp.read_text(encoding="utf-8", errors="replace"))
            codes.update(meta.get("exit_code_by_key") or {})
        except Exception:
            pass
    for k, rel, a, b in picked:
        c = codes.get(k)
        short = k.split(".")[-1]
        if c == 0:
            res["survived"].append(f"{rel}:{a} {short}")
        elif c is not None:
            res["killed"] += 1
    shutil.rmtree(scratch.parent, ignore_errors=True)
    return res
