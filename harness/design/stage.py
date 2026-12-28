"""Design-stage helpers (requirements -> contract/invariants -> tests -> phases)."""
from __future__ import annotations

import contextvars
import sys

from harness.compat import CallProxy
from harness.design import blind_eval as _blind, contract_question_check as _cqc

LEGACY_MODULE = 'design'
_STAGE_META_CTX: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "design_stage_metadata", default=None)


def current_stage_metadata() -> dict:
    """Explicit metadata for the design stage call currently executing."""
    meta = _STAGE_META_CTX.get()
    return dict(meta) if isinstance(meta, dict) else {}


def _sync_design_globals() -> None:
    """Refresh module globals from the legacy module (monkeypatch compat)."""
    legacy = sys.modules.get(LEGACY_MODULE)
    if legacy is None:
        return
    g = globals()
    for k, v in vars(legacy).items():
        if k.startswith("__") or k == '_sync_design_globals':
            continue
        g[k] = v



def norm_kind(value: object) -> str:
    """Normalise common spellings of a test kind to white/black."""
    _sync_design_globals()
    k = str(value or "").strip().lower().replace("_", "-")
    if k in ("white-box", "whitebox"):
        return "white"
    if k in ("black-box", "blackbox"):
        return "black"
    return k


def norm_oracle(value: object) -> str:
    """Normalise common spellings of an oracle type."""
    _sync_design_globals()
    o = str(value or "").strip().lower().replace("_", "-")
    if o in ALLOWED_ORACLES:
        return o
    if o in ("metamorphic", "property", "relation-test", "relations"):
        return "relation"
    if o in ("fixture", "example-based", "golden", "snapshot"):
        return "example"
    if o in ("model", "naive-model", "differential"):
        return "naive"
    return o


def _default_design_fanout() -> int:
    _sync_design_globals()
    try:
        return max(1, min(8, int(os.environ.get("HARNESS_DESIGN_FANOUT", "8"))))
    except (TypeError, ValueError):
        return 8


def _map_parallel(fn, items, workers: int):
    """Run ``fn(item)`` concurrently but return results in deterministic order."""
    _sync_design_globals()
    items = list(items)
    if not items:
        return []
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(int(workers), len(items))) as ex:
        futures = [ex.submit(fn, item) for item in items]
        return [fut.result() for fut in futures]


def _partition(items: list, k: int) -> list[list]:
    """Split ``items`` into at most ``k`` balanced contiguous groups."""
    _sync_design_globals()
    k = max(1, min(int(k), len(items)))
    q, r = divmod(len(items), k)
    out, pos = [], 0
    for i in range(k):
        size = q + (1 if i < r else 0)
        out.append(list(items[pos:pos + size]))
        pos += size
    return [g for g in out if g]


def _next_test_id(base: str, kind: str, used: set[str]) -> str:
    _sync_design_globals()
    prefix = (base[:1] if base and base[:1] in ("W", "B") else
              ("W" if norm_kind(kind) == "white" else "B" if norm_kind(kind) == "black" else "T"))
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


def merge_tests(branches: list[tuple[list[str], list[dict]]]) -> list[dict]:
    """Deterministically merge test subagent outputs.

    Each branch is ``(assigned_requirement_ids, tests)``.  Tests for an
    out-of-group requirement are dropped; exact duplicates are collapsed; and
    colliding ids from independent branches are renumbered deterministically.
    """
    _sync_design_globals()
    out: list[dict] = []
    used: set[str] = set()
    signatures: set[str] = set()
    for req_ids, tests in branches:
        allowed = {str(x) for x in (req_ids or [])}
        for raw in tests or []:
            if not isinstance(raw, dict):
                continue
            req = str(raw.get("requirement") or "").strip()
            if allowed and req not in allowed:
                continue
            sig = json.dumps([
                norm_kind(raw.get("kind")), req,
                str(raw.get("target") or "").strip(),
                str(raw.get("assertion") or "").strip(),
                norm_oracle(raw.get("oracle")),
                sorted(_str_list(raw.get("covers"))),
            ], sort_keys=True)
            if sig in signatures:
                continue
            signatures.add(sig)
            item = dict(raw)
            tid = str(item.get("id") or "").strip()
            if not tid or tid in used:
                tid = _next_test_id(tid, str(item.get("kind") or ""), used)
            used.add(tid)
            item["id"] = tid
            out.append(item)
    return out


def merge_alignment_outputs(outputs: list[dict | None], spec_text: str,
                            visible_text: str, design: dict,
                            clarifications: list[dict] | None = None) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Deduplicate raw critic outputs, then apply the existing citation filters."""
    _sync_design_globals()
    raw_issues: list = []
    raw_questions: list = []
    seen_issues: set[tuple] = set()
    for raw in outputs:
        if not isinstance(raw, dict):
            continue
        for issue in raw.get("issues") if isinstance(raw.get("issues"), list) else []:
            if isinstance(issue, dict):
                key = (str(issue.get("item") or "").strip(), _norm(issue.get("quote")),
                       _norm(issue.get("why")))
                if key in seen_issues:
                    continue
                seen_issues.add(key)
            raw_issues.append(issue)
        if isinstance(raw.get("questions"), list):
            raw_questions.extend(raw["questions"])
    kept_i, dropped_i = filter_supervisor_issues(raw_issues, spec_text, visible_text, design)
    kept_q, dropped_q = filter_questions(raw_questions, spec_text, visible_text, clarifications)
    return kept_i, kept_q, dropped_i, dropped_q


def _parse_lenient(text: str):
    _sync_design_globals()
    if not isinstance(text, str):
        return None
    t = text.strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0:
        return None
    frag = t[i:j + 1] if j > i else t[i:]
    try:
        return json.loads(frag)
    except Exception:
        pass
    for cut in range(len(frag), 0, -1):
        if frag[cut - 1] not in "}]":
            continue
        piece = frag[:cut]
        try:
            return json.loads(piece + "]" * max(0, piece.count("[") - piece.count("]"))
                               + "}" * max(0, piece.count("{") - piece.count("}")))
        except Exception:
            continue
    return None


def visible_test_names(ws: Path, task: dict) -> dict[str, list[str]]:
    """Map each visible test file to its test function/method names."""
    _sync_design_globals()
    out: dict[str, list[str]] = {}
    raw_paths = task.get("visible_test_paths")
    for rel in (raw_paths if isinstance(raw_paths, list) else []):
        try:
            p = Path(ws) / rel
            if not p.is_file():
                continue
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, UnicodeError, SyntaxError, ValueError):
            continue
        names: list[str] = []
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if n.name.startswith("test_"):
                    names.append(n.name)
            elif isinstance(n, ast.ClassDef) and n.name.startswith("Test"):
                for sub in n.body:
                    if (isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and sub.name.startswith("test_")):
                        names.append(f"{n.name}.{sub.name}")
        out[str(rel)] = names
    return out


def collect_symbols(ws: Path, task: dict) -> tuple[dict[str, set[str]], set[str]]:
    """Return {module: {symbols}} for the tree plus the modules required by the task.

    Existing files contribute their top-level functions, classes and methods as
    ``Class.method``.  A required file that does not exist yet accepts any
    symbol; a required file that exists may also gain new symbols.
    """
    _sync_design_globals()
    targets: dict[str, set[str]] = {}
    pkg = ""
    for r in (task.get("required_files") or []):
        first = str(r or "").replace("\\", "/").lstrip("/").split("/", 1)[0]
        if first and "." not in first:
            pkg = first
            break
    pattern = f"{pkg}/**/*.py" if pkg else "**/*.py"
    for f in sorted(Path(ws).glob(pattern)):
        rel = f.relative_to(ws).as_posix()
        mod = rel[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[:-9]
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        syms: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                syms.add(node.name)
            elif isinstance(node, ast.ClassDef):
                syms.add(node.name)
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        syms.add(f"{node.name}.{sub.name}")
        targets[mod] = syms
    required = [r for r in (task.get("required_files") or []) if str(r).endswith(".py")]
    required_mods = {str(r)[:-3].replace("/", ".") for r in required}
    return targets, required_mods


def _source_problem(source: object, spec_count: int, visible_names: set[str]) -> str:
    _sync_design_globals()
    src = str(source or "").strip()
    if not src:
        return "requirement has no source"
    if src.startswith("spec:"):
        num = src[5:].strip()
        if not num or not num.isascii() or not num.isdigit():
            return f"source '{src}' does not cite an existing spec line"
        try:
            n = int(num)
        except ValueError:
            return f"source '{src}' does not cite an existing spec line"
        # Prompts display spec lines 1-based (1..N); accept 0 as a legacy
        # 0-based alias, but reject anything outside 0..N.
        if spec_count <= 0 or n < 0 or n > spec_count:
            return f"source '{src}' does not cite an existing spec line"
        return ""
    if src.startswith("test:"):
        name = src[5:].strip()
        if not name or name not in visible_names:
            return f"source '{src}' does not name a visible test"
        return ""
    return f"source '{src}' must be 'spec:<n>' or 'test:<test name>'"


def _hashable(value: object) -> bool:
    _sync_design_globals()
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _target_problem(target: object, targets: dict[str, set[str]],
                    required_mods: set[str]) -> str:
    _sync_design_globals()
    if not isinstance(target, str) or not target.strip():
        return "target is empty"
    if ":" not in target:
        return f"target '{target}' must be 'module:symbol'"
    mod, sym = (x.strip() for x in target.split(":", 1))
    known_pkgs = {m.split(".", 1)[0] for m in list(targets) + list(required_mods)
                  if m}
    if known_pkgs and "." in mod and mod.split(".", 1)[0] not in known_pkgs:
        pkg = sorted(known_pkgs)[0] if len(known_pkgs) == 1 else ", ".join(
            sorted(known_pkgs))
        return f"target module '{mod}' is not in {pkg}"
    if mod not in targets and mod not in required_mods:
        return f"target module '{mod}' does not exist"
    if not sym:
        return "target symbol is empty"
    if any(not part.isidentifier() for part in sym.split(".")):
        return f"target symbol expression '{sym}' is invalid"
    if mod in required_mods:
        return ""
    if sym not in (targets.get(mod) or set()):
        return f"symbol '{sym}' not found in {mod}"
    return ""


def _str_list(v: object) -> list[str]:
    _sync_design_globals()
    if not isinstance(v, list):
        return []
    return [str(x) for x in v if isinstance(x, (str, int, float)) and str(x).strip()]


def design_check(design: dict, task: dict, ws: Path) -> list[dict]:
    """Validate a design document; return failure items (empty list = valid)."""
    _sync_design_globals()
    fails: list[dict] = []

    def fail(rule: str, item: str, evidence: str) -> None:
        fails.append({"id": rule, "item": str(item), "ok": False, "evidence": evidence})

    if not isinstance(design, dict):
        fail("schema", "design", "design is not an object")
        return fails

    reqs = design.get("requirements") if isinstance(design.get("requirements"), list) else []
    tests = design.get("tests") if isinstance(design.get("tests"), list) else []
    phases = design.get("phases") if isinstance(design.get("phases"), list) else []
    invariants = design.get("invariants") if isinstance(design.get("invariants"), list) else []
    spec_lines = task.get("spec") if isinstance(task.get("spec"), list) else []
    vis = visible_test_names(ws, task)
    visible_names = {name for names in vis.values() for name in names}

    # requirements
    if not reqs:
        fail("requirements_schema", "requirements", "requirements must be a non-empty list")
    req_ids: list[str] = []
    for i, r in enumerate(reqs):
        if not isinstance(r, dict):
            fail("requirements_schema", f"requirements[{i}]", "requirement is not an object")
            continue
        rid = str(r.get("id") or "").strip()
        if not rid:
            fail("requirements_schema", f"requirements[{i}]", "requirement has no id")
            continue
        if rid in req_ids:
            fail("requirements_schema", rid, "duplicate requirement id")
        req_ids.append(rid)
        if not str(r.get("text") or "").strip():
            fail("requirements_schema", rid, "requirement has no text")
        if not str(r.get("source") or "").strip():
            fail("requirements_schema", rid, "requirement has no source")
        else:
            source_problem = _source_problem(r.get("source"), len(spec_lines), visible_names)
            if source_problem:
                fail("requirements_source", rid, source_problem)
        if norm_oracle(r.get("oracle")) not in ALLOWED_ORACLES:
            fail("requirements_oracle", rid,
                 f"oracle '{r.get('oracle')}' is not one of {list(ALLOWED_ORACLES)}")

    # tests
    if not tests:
        fail("tests_schema", "tests", "tests must be a non-empty list")
    targets, required_mods = collect_symbols(ws, task)
    test_ids: list[str] = []
    kinds_seen: set[str] = set()
    by_req: dict[str, int] = {rid: 0 for rid in req_ids}
    covers_union: set[str] = set()
    for i, t in enumerate(tests):
        if not isinstance(t, dict):
            fail("tests_schema", f"tests[{i}]", "test is not an object")
            continue
        tid = str(t.get("id") or "").strip()
        if not tid:
            fail("tests_schema", f"tests[{i}]", "test has no id")
            continue
        if tid in test_ids:
            fail("tests_schema", tid, "duplicate test id")
        test_ids.append(tid)
        kind = norm_kind(t.get("kind"))
        if kind not in KINDS:
            fail("tests_schema", tid, f"kind '{t.get('kind')}' must be white or black")
        else:
            kinds_seen.add(kind)
        req = str(t.get("requirement") or "").strip()
        if req not in req_ids:
            fail("tests_requirement", tid, f"requirement '{req}' does not exist")
        else:
            by_req[req] = by_req.get(req, 0) + 1
        if not str(t.get("assertion") or "").strip():
            fail("tests_schema", tid, "test has no assertion")
        if norm_oracle(t.get("oracle")) not in ALLOWED_ORACLES:
            fail("tests_oracle", tid,
                 f"oracle '{t.get('oracle')}' is not one of {list(ALLOWED_ORACLES)}")
        problem = _target_problem(t.get("target"), targets, required_mods)
        if problem:
            fail("tests_target", tid, problem)
        if kind == "black":
            covers_union.update(_str_list(t.get("covers")))

    if tests and "white" not in kinds_seen:
        fail("tests_kinds", "white", "no white-box test is designed")
    if tests and "black" not in kinds_seen:
        fail("tests_kinds", "black", "no black-box test is designed")

    for rid in req_ids:
        if by_req.get(rid, 0) == 0:
            fail("requirements_tested", rid, f"requirement {rid} has no test")

    # visible tests must be covered by a black-box entry
    all_vis = [name for names in vis.values() for name in names]
    for name in all_vis:
        if name not in covers_union:
            fail("visible_coverage", name,
                 f"visible test {name} is not covered by any black-box test")

    # phases
    if len(phases) < 3:
        fail("phases_schema", "phases", f"design has {len(phases)} phases, need >= 3")
    phase_ids = []
    phase_rows: list[tuple[object, dict]] = []
    phase_files = set()
    phase_clauses = set()
    phase_tests = set()
    all_pids = [q.get("id", k + 1) for k, q in enumerate(phases) if isinstance(q, dict)]
    raw_visible_paths = task.get("visible_test_paths")
    allowed_visible_phase_files = {
        "/".join(p for p in str(x).replace("\\", "/").split("/")
                 if p not in ("", "."))
        for x in (raw_visible_paths if isinstance(raw_visible_paths, list) else [])
        if isinstance(x, str)
    }
    for i, p in enumerate(phases):
        if not isinstance(p, dict):
            fail("phases_schema", f"phases[{i}]", "phase is not an object")
            continue
        pid = p.get("id", i + 1)
        if pid is None or not _hashable(pid):
            fail("phases_schema", f"phases[{i}]", "phase id must be a scalar")
            pid = i + 1
        phase_ids.append(pid)
        phase_rows.append((pid, p))
        if not str(p.get("goal") or "").strip():
            fail("phases_schema", str(pid), "phase has no goal")
        raw_phase_files = p.get("files")
        files = _str_list(raw_phase_files) if isinstance(raw_phase_files, list) else []
        if not files:
            fail("phases_schema", str(pid), "phase has no files")
        for f in files:
            phase_files.add(f)
            rel_posix = "/".join(
                p for p in str(f).replace("\\", "/").split("/") if p not in ("", "."))
            resolved = _wg.resolve_workspace_path(
                ws, str(f), allow_tests=True, must_exist=False)
            if resolved is None:
                fail("phases_files", str(pid),
                     f"phase file is outside the workspace or unsafe: {f}")
                continue
            if _wg.is_locked_path(rel_posix) and rel_posix not in allowed_visible_phase_files:
                fail("phases_files", str(pid),
                     f"phase file is a locked test/infrastructure path: {f}")
                continue
            if not resolved.exists() and f not in (task.get("required_files") or []):
                fail("phases_files", str(pid), f"phase file does not exist and is not required: {f}")
        clauses = _str_list(p.get("clauses"))
        if not clauses:
            fail("phases_clauses", str(pid), "phase has no requirement clauses")
        for c in clauses:
            phase_clauses.add(c)
            if c not in req_ids:
                fail("phases_clauses", str(pid), f"unknown requirement '{c}'")
        ptests = _str_list(p.get("tests"))
        if not ptests:
            fail("phases_tests", str(pid), "phase has no designed tests")
        for t in ptests:
            phase_tests.add(t)
            if t not in test_ids:
                fail("phases_tests", str(pid), f"unknown test '{t}'")
        deps = p.get("depends_on")
        if deps is None:
            deps = []
        elif not isinstance(deps, list):
            fail("phases_deps", str(pid), "depends_on must be a list")
            deps = []
        for dep in deps:
            if not _hashable(dep):
                fail("phases_deps", str(pid), f"invalid dependency {dep!r}")
                continue
            if dep not in phase_ids and dep not in all_pids:
                fail("phases_deps", str(pid), f"unknown dependency {dep}")

    phase_id_keys = ["1" if pid is True else "0" if pid is False else str(pid)
                     for pid in phase_ids]
    if len(set(phase_id_keys)) != len(phase_id_keys):
        fail("phases_schema", "phases", "duplicate phase ids")
    by_id = dict(phase_rows)
    state: dict[object, int] = {}

    def visit(pid, path):
        if state.get(pid) == 1:
            fail("phases_deps", str(pid), f"dependency cycle: {path + [pid]}")
            return
        if state.get(pid) == 2:
            return
        state[pid] = 1
        deps = (by_id.get(pid) or {}).get("depends_on")
        for d in (deps if isinstance(deps, list) else []):
            if _hashable(d) and d in by_id:
                visit(d, path + [pid])
        state[pid] = 2

    for pid in by_id:
        visit(pid, [])

    for f in task.get("required_files") or []:
        if f not in phase_files:
            fail("phases_files", "required_files", f"design does not touch required file: {f}")
    for rid in req_ids:
        if rid not in phase_clauses:
            fail("requirements_phased", rid, f"requirement {rid} is not in any phase clause")
    for tid in test_ids:
        if tid not in phase_tests:
            fail("phases_tests", tid, f"test {tid} is not in any phase")

    if not invariants or not all(
            (isinstance(x, str) and x.strip())
            or (isinstance(x, dict) and (x.get("statement") or x.get("text")))
            for x in invariants):
        fail("plan_invariants", "invariants",
             "invariants must be a non-empty list of strings or invariant objects")

    # Pair the public API contract with invariants/tests/requirements in both
    # directions.  This is deliberately part of design_check so a design can
    # never validate without a complete, testable contract.
    contract = _dc.normalize_contract(design.get("api_contract"))
    contract_fails = _dc.contract_check(
        contract, invariants, task, ws, requirements=reqs, tests=tests,
        targets=targets, required_mods=required_mods)
    for failure in contract_fails:
        if isinstance(failure, dict) and failure.get("ok") is False \
                and failure not in fails:
            fails.append(failure)

    if not fails:
        return [{"id": "design_checks", "ok": True}]
    return fails


def _norm(text: str) -> str:
    _sync_design_globals()
    return " ".join(str(text or "").split())


def _question_key(text: object) -> str:
    """Aggressive question identity for answered/duplicate detection.

    Ignores case, whitespace and punctuation so a reworded punctuation-only
    variation of an already answered question is still dropped.
    """
    _sync_design_globals()
    return re.sub(r"[^\w]+", " ", str(text or "").casefold()).strip()


def filter_supervisor_issues(raw_issues: object, spec_text: str, visible_text: str,
                             design: dict) -> tuple[list[dict], list[dict]]:
    """Keep only issues that quote the spec/visible tests and name a design id."""
    _sync_design_globals()
    valid_ids = set()
    for key in ("requirements", "tests", "phases"):
        for item in design.get(key) or []:
            if isinstance(item, dict) and item.get("id") is not None:
                valid_ids.add(str(item["id"]))
    for inv in design.get("invariants") or []:
        if isinstance(inv, dict) and inv.get("id") is not None:
            valid_ids.add(str(inv["id"]))
    for exp in _dc.normalize_contract(design.get("api_contract")).get("exports") or []:
        if not isinstance(exp, dict):
            continue
        sym = str(exp.get("symbol") or "").strip()
        mod = str(exp.get("module") or "").strip()
        if sym:
            valid_ids.add(sym)
        if mod and sym:
            valid_ids.add(f"{mod}:{sym}")
    contract_prefixes = ("api_contract.", "api_contract[", "invariants.",
                         "invariants[", "invariant.", "contract.")
    corpus = _norm(spec_text + "\n" + visible_text)
    kept: list[dict] = []
    dropped: list[dict] = []
    if not isinstance(raw_issues, list):
        return kept, dropped
    for raw in raw_issues:
        if not isinstance(raw, dict):
            dropped.append({"reason": "not an object", "raw": str(raw)[:120]})
            continue
        item = str(raw.get("item") or "").strip()
        quote = str(raw.get("quote") or "").strip()
        why = str(raw.get("why") or "").strip()
        if not item or not why or len(quote) < 12:
            dropped.append({"reason": "missing item/why or quote too short", "item": item,
                            "quote": quote[:80]})
        elif item not in valid_ids and not item.startswith(contract_prefixes):
            dropped.append({"reason": f"unknown design id '{item}'", "item": item})
        elif _norm(quote) not in corpus:
            dropped.append({"reason": "quote not found in spec or visible tests",
                            "item": item, "quote": quote[:80]})
        else:
            kept.append({"item": item, "quote": quote, "why": why})
    return kept, dropped


def filter_questions(raw_questions: object, spec_text: str, visible_text: str,
                     clarifications: list[dict] | None = None,
                     limit: int = 5) -> tuple[list[dict], list[dict]]:
    """Keep well-formed clarifying questions; drop answered duplicates and bad quotes."""
    _sync_design_globals()
    corpus = _norm(spec_text + "\n" + visible_text)
    clar_items = [c for c in (clarifications or []) if isinstance(c, dict)]
    answered = {_question_key(c.get("question")) for c in clar_items
                if c.get("question")}
    answered.discard("")
    kept: list[dict] = []
    dropped: list[dict] = []
    if not isinstance(raw_questions, list):
        return kept, dropped
    seen: set[str] = set()
    ids: set[str] = {str(c.get("id")) for c in clar_items
                     if c.get("id") is not None}
    for i, raw in enumerate(raw_questions):
        if len(kept) >= limit:
            dropped.append({"reason": "question limit reached"})
            break
        if not isinstance(raw, dict):
            dropped.append({"reason": "not an object"})
            continue
        text = str(raw.get("text") or raw.get("question") or "").strip()
        quote = str(raw.get("quote") or "").strip()
        if len(text) < 8:
            dropped.append({"reason": "question too short", "text": text[:80]})
            continue
        norm_text = _question_key(text)
        if norm_text in answered:
            dropped.append({"reason": "already answered", "text": text[:80]})
            continue
        if norm_text in seen:
            dropped.append({"reason": "duplicate question", "text": text[:80]})
            continue
        if quote and _norm(quote) not in corpus:
            dropped.append({"reason": "quote not found in spec or visible tests",
                            "text": text[:80], "quote": quote[:80]})
            continue
        raw_qid = raw.get("id")
        if raw_qid is None or str(raw_qid).strip() == "":
            n = len(kept) + 1
            while f"Q{n}" in ids:
                n += 1
            qid = f"Q{n}"
        else:
            qid = str(raw_qid)
        if qid in ids:
            base = qid
            suffix = len(kept) + 1
            while qid in ids:
                qid = f"{base}_{suffix}"
                suffix += 1
        ids.add(qid)
        seen.add(norm_text)
        raw_options = raw.get("options")
        options = [str(o).strip() for o in (raw_options if isinstance(raw_options, list) else [])
                   if isinstance(o, (str, int, float)) and str(o).strip()][:4]
        kept.append({"id": qid, "text": text,
                     "why": str(raw.get("why") or "").strip(),
                     "options": options,
                     "default": raw.get("default"),
                     "item": raw.get("item"),
                     "quote": quote})
    return kept, dropped


def load_clarifications(source: object) -> list[dict]:
    """Normalise a clarifications file/object into ``{id, question, answer}`` entries.

    Accepted shapes: a path to JSON, ``{"clarifications": [...]}``,
    ``{"answers": [...]}``, ``{"lookup": {question: answer}}``,
    ``{"by_id": {id: answer}}``, a list of ``{id, answer, question?}``, or a
    mapping of question/id to answer.  The standard test-environment answers
    file (``answers.json``) uses the clarifications list plus lookup maps.
    """
    _sync_design_globals()
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            return []
        try:
            source = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return []
    out = _dc.clarify_from_payload(source)
    for i, item in enumerate(out):
        if not str(item.get("id") or "").strip():
            item["id"] = f"Q{i + 1}"
    return out


def merge_clarifications(existing: list[dict] | None, answers: object,
                         questions: list[dict] | None = None) -> list[dict]:
    """Merge new answers into existing clarifications, keyed by id."""
    _sync_design_globals()
    merged = [dict(c) for c in (existing or []) if isinstance(c, dict)]
    if isinstance(answers, dict):
        answers = [{"id": k, "answer": v} for k, v in answers.items()]
    if not isinstance(answers, list):
        return merged
    q_by_id = {str(q.get("id")): q for q in (questions or []) if isinstance(q, dict)}
    q_by_key: dict[str, dict] = {}
    for q in (questions or []):
        if not isinstance(q, dict):
            continue
        qkey = _question_key(q.get("text") or q.get("question"))
        if qkey:
            q_by_key.setdefault(qkey, q)
    existing_by_id = {str(c.get("id")): c for c in merged if c.get("id") is not None}
    for i, a in enumerate(answers):
        if isinstance(a, str):
            if i >= len(questions or []):
                continue
            q = questions[i]
            if not isinstance(q, dict):
                continue
            a = {"id": q.get("id"), "question": q.get("text") or q.get("question") or "",
                 "answer": a}
        if not isinstance(a, dict):
            continue
        ans = str(a.get("answer") or a.get("response") or "").strip()
        if not ans:
            continue
        raw_id = a.get("id")
        ans_q_text = str(a.get("question") or a.get("text") or "").strip()
        ans_q_key = _question_key(ans_q_text)
        q: dict = {}
        if ans_q_key and ans_q_key in q_by_key:
            q = q_by_key[ans_q_key]
        elif raw_id is not None and str(raw_id).strip() in q_by_id:
            cand = q_by_id[str(raw_id).strip()]
            cand_key = _question_key(cand.get("text") or cand.get("question"))
            if not ans_q_key or ans_q_key == cand_key:
                q = cand
            else:
                # A fresh run reused the same question id for a different
                # question; never inject an answer to the wrong question.
                continue
        if q and q.get("id") is not None:
            qid = str(q.get("id"))
        elif raw_id is None or str(raw_id).strip() == "":
            used = {str(c.get("id")) for c in merged if c.get("id") is not None}
            n = len(merged) + 1
            while f"Q{n}" in used:
                n += 1
            qid = f"Q{n}"
        else:
            qid = str(raw_id)
        prior = existing_by_id.get(qid)
        if prior is None and ans_q_key:
            prior = next((c for c in merged
                          if _question_key(c.get("question")) == ans_q_key), None)
            if prior is not None and prior.get("id") is not None:
                qid = str(prior.get("id"))
        prior = prior or {}
        question = str(q.get("text") or q.get("question")
                       or ans_q_text or prior.get("question")
                       or prior.get("text") or "").strip()
        merged = [c for c in merged if str(c.get("id")) != qid]
        merged.append({"id": qid, "question": question, "answer": ans})
        existing_by_id = {str(c.get("id")): c for c in merged
                          if c.get("id") is not None}
    return merged


def _clar_block(clarifications: list[dict] | None) -> str:
    _sync_design_globals()
    if not clarifications:
        return ""
    lines = ["RESOLVED CLARIFICATIONS (binding; do not ask these again):"]
    for c in clarifications:
        q = c.get("question") or ""
        lines.append(f"- {c.get('id', '')}: {q} -> ANSWER: {c.get('answer', '')}")
    return "\n".join(lines) + "\n\n"


def _stage_ask(chat_fn, messages: list[dict], n_predict: int, valid, retries: int = 1,
               shape: str = "", stage: str = "design stage", role: str = "planner",
               phase=None, extra: dict | None = None):
    """Call the model; on an unusable reply retry with the ORIGINAL prompt intact.

    ``chat()`` sends only the first system message and the last user message, so a
    retry that appends a new user turn would drop the task context.  The retry
    therefore rewrites the user message: shape correction first, original task
    prompt after, with the offending reply head quoted briefly.
    """
    _sync_design_globals()
    calls = []
    system_msg = messages[0]
    user_text = messages[-1]["content"]
    for attempt in range(retries + 1):
        if attempt == 0:
            msgs = [system_msg, {"role": "user", "content": user_text}]
        else:
            prev = calls[-1].get("raw_head", "")
            correction = (
                f"Your previous reply began {prev!r} and did not match the required JSON "
                f"shape. Reply with ONLY this JSON shape:\n{shape or '{\"key\": [...]}'}\n\n"
            )
            msgs = [system_msg, {"role": "user", "content": correction + user_text}]
        t0 = time.time()
        reply_error = ""
        meta_token = _STAGE_META_CTX.set({
            "stage": stage, "role": role, "phase": phase,
            "attempt": attempt, "extra": dict(extra or {}),
        })
        try:
            reply = chat_fn(msgs, n_predict)
        except Exception as exc:
            reply = None
            reply_error = f"{type(exc).__name__}: {exc}"
        finally:
            _STAGE_META_CTX.reset(meta_token)
        if not isinstance(reply, dict):
            reply = {}
        raw_content = reply.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        timings = reply.get("timings")
        timings = timings if isinstance(timings, dict) else {}
        obj = _parse_lenient(content)
        elapsed = round(time.time() - t0, 2)
        try:
            ok = isinstance(obj, dict) and bool(valid(obj))
        except Exception:
            ok = False
        calls.append({"attempt": attempt,
                      "prompt_n": timings.get("prompt_n"),
                      "predicted_n": timings.get("predicted_n"),
                      "elapsed_s": elapsed,
                      "raw_head": content[:100],
                      "empty_obj": isinstance(obj, dict) and not obj,
                      **({"error": reply_error} if reply_error else {})})
        prompt_chars = sum(len(str(m.get("content") or "")) for m in msgs)
        log_extra = {"attempt": attempt, "shape_ok": ok, "elapsed_s": elapsed,
                     "n_predict": n_predict}
        if extra:
            log_extra.update(extra)
        _agent_log.log_model(
            role, stage + (f" — attempt {attempt + 1}" if attempt else ""),
            content, reasoning=reply.get("reasoning") or reply.get("reasoning_content") or "",
            prompt_chars=prompt_chars, timings=timings, phase=phase,
            extra=log_extra)
        if not ok:
            _agent_log.log_action(
                "validator", f"{stage}: reply rejected by shape check",
                text=f"Attempt {attempt + 1} output did not match the required JSON shape. "
                     + (f"Retrying with shape hint: {shape}" if attempt < retries else
                        "No retries left."),
                phase=phase)
        if ok:
            return obj, calls
    return None, calls


def _visible_source(ws: Path, task: dict) -> str:
    _sync_design_globals()
    parts = []
    raw_paths = task.get("visible_test_paths")
    for rel in (raw_paths if isinstance(raw_paths, list) else []):
        p = Path(ws) / rel
        try:
            if not p.is_file():
                continue
            parts.append(f"# {rel}\n" + p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n\n".join(parts)


def _api_index(ws: Path, task: dict) -> str:
    """Compact text listing of symbols the design may target."""
    _sync_design_globals()
    targets, required_mods = collect_symbols(ws, task)
    lines = []
    for mod in sorted(set(targets) | required_mods):
        syms = sorted(targets.get(mod) or [])
        if syms:
            lines.append(f"{mod}: " + ", ".join(syms[:30]))
        else:
            lines.append(f"{mod}: (new module)")
    return "\n".join(lines[:80])


def _wait_for_live_answers(questions: list[dict], clarifications: list[dict]):
    """Poll an answers file while the run is paused for clarifying questions.

    Enabled by HARNESS_ALIGN_WAIT_FILE + HARNESS_ALIGN_WAIT_SEC (set by the GUI
    when live waiting is enabled).  Returns merged clarifications or None on
    timeout/misconfiguration.  An already-answered file is accepted at once,
    but only answers whose question matches the current question id (stale
    answers from a previous run with recycled ids are ignored).
    """
    _sync_design_globals()
    path = os.environ.get("HARNESS_ALIGN_WAIT_FILE", "").strip()
    try:
        secs = float(os.environ.get("HARNESS_ALIGN_WAIT_SEC", "0") or 0)
    except (TypeError, ValueError, OverflowError):
        secs = 0.0
    if not math.isfinite(secs) or secs <= 0:
        secs = 0.0
    if not path or secs <= 0:
        return None
    q_list = [q for q in (questions or [])
              if isinstance(q, dict) and q.get("id") is not None]
    if not q_list:
        return None
    q_by_id = {str(q.get("id")): q for q in q_list}
    q_keys = {qid: _question_key(q.get("text") or q.get("question") or "")
              for qid, q in q_by_id.items()}
    needed = set(q_by_id)

    def _accepted(raw_clar: list[dict]) -> list[dict]:
        out: list[dict] = []
        seen: set[str] = set()
        for c in raw_clar or []:
            if not isinstance(c, dict):
                continue
            cid = str(c.get("id"))
            if cid not in needed or cid in seen:
                continue
            ans = str(c.get("answer") or "").strip()
            if not ans:
                continue
            c_q = str(c.get("question") or "").strip()
            if c_q == cid:
                c_q = ""
            c_key = _question_key(c_q)
            if c_key and q_keys.get(cid) and c_key != q_keys[cid]:
                continue  # stale answer for a different question with the same id
            if not c_q:
                c_q = str(q_by_id[cid].get("text") or q_by_id[cid].get("question") or "")
            out.append({"id": cid, "question": c_q.strip(), "answer": ans})
            seen.add(cid)
        return out

    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    existing = load_clarifications(p) if p.exists() else []
    existing_by_id = {c["id"]: c for c in _accepted(existing)}
    tpl = _events.questions_template(q_list)
    for e in tpl["clarifications"]:
        ans = existing_by_id.get(str(e["id"]))
        if ans:
            e["answer"] = ans["answer"]
    try:
        p.write_text(json.dumps(tpl, indent=1), encoding="utf-8")
    except OSError:
        return None
    _events.emit("alignment_wait", file=str(p), timeout_s=secs, ids=sorted(needed))
    _agent_log.log_action("harness", "Waiting for live answers",
                          text=f"Waiting up to {secs:.0f}s for answers to {sorted(needed)}\nFile: {p}")

    deadline = time.time() + secs
    while True:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            data = None
        if data is not None:
            clar = load_clarifications(data)
            accepted = _accepted(clar)
            answered = {c["id"] for c in accepted}
            if needed <= answered:
                acc_by_id = {c["id"]: c for c in accepted}
                acc_list = [acc_by_id[str(q.get("id"))] for q in q_list
                            if str(q.get("id")) in acc_by_id]
                merged = merge_clarifications(clarifications, acc_list, q_list)
                answers = {str(c["id"]): c["answer"] for c in acc_list}
                _events.emit("alignment_answers", ids=sorted(needed), count=len(acc_list))
                _events.set_questions(q_list, status="answered", answers=answers)
                _agent_log.log_action("harness", "Live answers received",
                                      text=json.dumps(answers, indent=1))
                return merged
        if time.time() >= deadline:
            _events.emit("alignment_wait_timeout", timeout_s=secs)
            _agent_log.log_action("harness", "Live answer wait timed out",
                                  text=f"No complete answer set after {secs:.0f}s")
            return None
        time.sleep(min(1.0, max(0.01, deadline - time.time())))


def run_design_stage(ws: Path, task: dict, chat_fn, supervisor: bool = True,
                     max_rounds: int = 3, clarifications: object = None,
                     ask_fn=None, _clar_round: int = 0, fanout: int | None = None,
                     parallel_ok=None, prime_fn=None) -> dict:
    """Generate and validate a design; return the result contract.

    ``status`` is:
      satisfied           the design is validated and aligned; safe to execute
      needs_clarification the contract or alignment turn asked questions;
                          answer them and call again with ``clarifications``
                          / ``ask_fn``
      needs_contract_spec contract/invariant completeness checks found gaps
                          that could not be repaired in the bounded loop
      tradeoff            checks could not be satisfied together; stop and
                          hand the caller the failures, conflicts and options
      failed              a stage could not be parsed

    ``ask_fn(questions) -> answers`` lets a programmatic caller answer in the
    same process; otherwise the caller re-runs with ``--answers FILE``.

    When ``parallel_ok`` is a callable returning true and ``fanout > 1``, D2
    test design is split across requirement-group subagents and the alignment
    review is split across focused critics; their outputs are merged
    deterministically and still pass the same validators.  Without a
    ``parallel_ok`` callable the stage stays sequential (backward compatible
    for direct callers/tests).
    """
    _sync_design_globals()
    t_start = time.time()
    fanout = _default_design_fanout() if fanout is None else max(1, min(8, int(fanout)))
    can_parallel = bool(callable(parallel_ok) and parallel_ok())
    use_parallel = bool(can_parallel and fanout > 1)
    if clarifications is not None and not isinstance(clarifications, list):
        clarifications = load_clarifications(clarifications)
    incoming_clar = [c for c in (clarifications or [])
                     if isinstance(c, dict) and c.get("answer")]
    stored_clar = _dc.load_standard_answers(ws=ws, task=task)
    clarifications = (_dc._merge_lookup(stored_clar, incoming_clar)
                      if (stored_clar or incoming_clar) else [])
    clar_block = _clar_block(clarifications)
    plan_block = planned_changes_block(task.get("planned_changes") or "")
    _events.emit("design_start", clarifications=len(clarifications),
                 planned_changes_chars=len(plan_block))
    if clarifications:
        _events.emit("clarifications", items=[
            {"id": c.get("id"), "question": c.get("question", ""),
             "answer": c.get("answer", "")} for c in clarifications])

    spec_lines = list(task.get("spec") or [])
    spec_text = "\n".join(spec_lines)
    test_blind = bool(task.get("test_blind"))
    visible_text = "" if test_blind else _visible_source(ws, task)
    design_prefix = clar_block + plan_block + _blind.blind_note(test_blind)
    api_index = _api_index(ws, task)
    required = ", ".join(task.get("required_files") or [])
    stages: dict[str, dict] = {}
    align_stats = {"calls": 0, "kept": 0, "dropped": 0, "issues": [],
                   "issues_kept": 0, "issues_dropped": 0,
                   "questions_kept": 0, "questions_dropped": 0, "questions": [],
                   "dropped_detail": []}
    align_calls_meta: list[dict] = []
    history: list[dict] = []

    def _persist_answers(clar_list: list[dict]) -> None:
        try:
            _dc.persist_standard_answers(ws=ws, clarifications=clar_list,
                                         task=task)
        except Exception:
            pass

    def finish(status: str, design_obj, rounds: int, reason: str | None = None,
               failures: list[dict] | None = None, conflicts: list[dict] | None = None,
               options: list[dict] | None = None,
               questions: list[dict] | None = None,
               contract_gaps: list[dict] | None = None) -> dict:
        repair_calls = stages.get("repair_calls", [])
        clean_stages = {k: v for k, v in stages.items() if k != "repair_calls"}
        align_view = {**align_stats, "calls_meta": align_calls_meta}
        _events.emit("design_result", status=status, rounds=rounds, reason=reason,
                     questions=len(questions or []),
                     failures=len(failures or []), conflicts=len(conflicts or []),
                     requirements=len((design_obj or {}).get("requirements") or [])
                     if isinstance(design_obj, dict) else 0,
                     tests=len((design_obj or {}).get("tests") or [])
                     if isinstance(design_obj, dict) else 0,
                     phases=len((design_obj or {}).get("phases") or [])
                     if isinstance(design_obj, dict) else 0,
                     contract_exports=len((_dc.normalize_contract(
                         (design_obj or {}).get("api_contract")).get("exports") or []))
                     if isinstance(design_obj, dict) else 0)
        _agent_log.log_system(
            "Design finished",
            text=(f"status={status} rounds={rounds} reason={reason or 'none'} "
                  f"questions={len(questions or [])} failures={len(failures or [])}"),
            data={"status": status, "rounds": rounds, "reason": reason,
                  "questions": questions or [], "failures": failures or [],
                  "contract_gaps": contract_gaps or [],
                  "conflicts": conflicts or [], "options": options or [],
                  "history": history, "elapsed_s": round(time.time() - t_start, 1)})
        return {
            "status": status, "rounds": rounds, "reason": reason,
            "failures": failures or [], "contract_gaps": contract_gaps or [],
            "conflicts": conflicts or [],
            "options": options or [], "history": history,
            "design": design_obj,
            "questions": questions or [],
            "clarifications": clarifications,
            "supervisor": align_view,
            "alignment": align_view,
            "repair_calls": repair_calls,
            "stages": clean_stages,
            "parallel_fanout": fanout if use_parallel else 1,
            "elapsed_s": round(time.time() - t_start, 1),
        }

    def resolve_questions(questions: list[dict], status_reason: str,
                          stop_design) -> dict | None:
        """Answer via ask_fn/live wait and re-run; None means stop and ask."""
        _events.set_questions(questions, "pending")
        if ask_fn is not None and _clar_round < 2:
            answers = ask_fn(questions)
            merged = merge_clarifications(clarifications, answers, questions)
            if merged != clarifications:
                merged = _dc._merge_lookup(clarifications, merged)
                _events.set_questions(questions, status="answered",
                                      answers={str(c.get("id")): c.get("answer")
                                               for c in merged})
                _persist_answers(merged)
                inner = run_design_stage(
                    ws, task, chat_fn, supervisor=supervisor, max_rounds=max_rounds,
                    clarifications=merged, ask_fn=ask_fn,
                    _clar_round=_clar_round + 1)
                inner.setdefault("clarification_rounds", []).insert(
                    0, {"questions": questions, "answers": answers})
                return inner
        live = (_wait_for_live_answers(questions, clarifications)
                if _clar_round < 2 else None)
        if live is not None:
            live = _dc._merge_lookup(clarifications, live)
            _persist_answers(live)
            inner = run_design_stage(
                ws, task, chat_fn, supervisor=supervisor, max_rounds=max_rounds,
                clarifications=live, ask_fn=ask_fn, _clar_round=_clar_round + 1)
            inner.setdefault("clarification_rounds", []).insert(
                0, {"questions": questions, "answers": live})
            return inner
        return None

    # D1 requirements
    d1_user = (design_prefix
               + f"SPEC:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))
               + ("" if test_blind else f"\n\nVISIBLE TESTS:\n{visible_text[:6000]}")
               + f"\n\nREQUIRED FILES:\n{required}")
    d1, calls = _stage_ask(
        chat_fn, [{"role": "system", "content": REQ_SYS}, {"role": "user", "content": d1_user}],
        1200, lambda o: (isinstance(o.get("requirements"), list) and len(o["requirements"]) > 0
                         and all(isinstance(r, dict) and r.get("id") and r.get("text")
                                 for r in o["requirements"])),
        shape='{"requirements":[{"id":"R1","text":"...","source":"spec:0","oracle":"contract"}]}',
        stage="D1 requirements", role="planner")
    stages["requirements"] = {"ok": d1 is not None, "calls": calls}
    _events.emit("design_stage", stage="requirements", ok=d1 is not None,
                 count=len((d1 or {}).get("requirements") or []))
    if d1 is None:
        _events.emit("design_result", status="failed", reason="D1 requirements could not be parsed")
        return {"status": "failed", "reason": "D1 requirements could not be parsed",
                "stages": stages, "clarifications": clarifications,
                "elapsed_s": round(time.time() - t_start, 1)}

    # D1C paired API contract + invariants (co-designed before tests/code)
    reqs_d1 = d1.get("requirements") or []
    reqs_json = json.dumps(reqs_d1, separators=(",", ":"))
    dc_user = (design_prefix
               + f"SPEC:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))
               + f"\n\nREQUIREMENTS:\n{reqs_json}"
               + ("" if test_blind else f"\n\nVISIBLE TESTS:\n{visible_text[:5000]}")
               + f"\n\nAPI INDEX:\n{api_index}"
               + f"\n\nREQUIRED FILES:\n{required}")

    def _contract_obj(o):
        raw = o.get("api_contract") if isinstance(o, dict) else None
        if raw is None and isinstance(o, dict) and isinstance(o.get("exports"), list):
            raw = {k: o[k] for k in ("module", "exports", "testability",
                                     "open_questions", "questions", "assumptions",
                                     "constants", "exceptions", "protocols")
                   if k in o}
        return _dc.normalize_contract(raw) if raw is not None else None

    def _contract_shape(o) -> bool:
        if not isinstance(o, dict):
            return False
        norm = _contract_obj(o)
        if not isinstance(norm, dict) or not norm.get("exports"):
            return False
        inv_raw = o.get("invariants")
        if inv_raw is None and isinstance(o.get("api_contract"), dict):
            inv_raw = o["api_contract"].get("invariants")
        return isinstance(inv_raw, list)

    def _contract_questions(o, contract: dict) -> list[dict]:
        raw_q = _cqc.raw_contract_questions(o)
        if not raw_q:
            return []
        kept, _dropped = filter_questions(raw_q, spec_text, visible_text,
                                          clarifications)
        return kept

    dc, calls = _stage_ask(
        chat_fn, [{"role": "system", "content": CONTRACT_SYS},
                  {"role": "user", "content": dc_user}],
        2600, _contract_shape,
        shape='{"api_contract":{"exports":[{"module":"pkg.mod","symbol":"name",'
              '"kind":"function","signature":"name(a, b=1, *, c=None)",'
              '"parameters":{"a":"...","b":"...","c":"..."},"returns":"...",'
              '"raises":[],"behavior":["..."],"contract_refs":["R1"]}],'
              '"testability":["..."],"open_questions":[]},'
              '"invariants":[{"id":"I1","statement":"...",'
              '"contract_refs":["name"],"covers":["name"],"oracle":"relation"}]}',
        stage="D1C contract+invariants", role="planner")
    stages["contract"] = {"ok": dc is not None, "calls": calls}
    _events.emit("design_stage", stage="contract", ok=dc is not None,
                 count=len((_dc.normalize_contract(_contract_obj(dc)
                                                   if dc else {}).get("exports")
                            or [])))
    if dc is None:
        _events.emit("design_result", status="failed",
                     reason="D1C contract+invariants could not be parsed")
        return {"status": "failed",
                "reason": "D1C contract+invariants could not be parsed",
                "stages": stages, "clarifications": clarifications,
                "elapsed_s": round(time.time() - t_start, 1)}
    api_contract = _contract_obj(dc)
    c_inv_raw = dc.get("invariants")
    if not isinstance(c_inv_raw, list) and isinstance(dc.get("api_contract"), dict):
        c_inv_raw = dc["api_contract"].get("invariants")
    contract_invariants = list(c_inv_raw or [])

    # Explicit contract ambiguities stop before tests/code unless answered.
    c_questions = _contract_questions(dc, api_contract)
    if c_questions:
        c_questions, resolved_q, check_meta = _cqc.check_questions(chat_fn, _stage_ask, api_contract, c_questions)
        stages["contract"]["clarification_check"] = check_meta
        if c_questions:
            partial_design = {"requirements": reqs_d1,
                              "api_contract": api_contract,
                              "invariants": contract_invariants,
                              "tests": [], "phases": []}
            resolved = resolve_questions(c_questions, "contract clarification", partial_design)
            if resolved is not None:
                return resolved
            return finish("needs_clarification", partial_design, 0,
                          "clarifying questions required", questions=c_questions)

    # Deterministic contract+invariant co-design gate (bounded repair).
    def contract_repair(cur_contract: dict, cur_invariants: list, fails: list[dict]):
        hints = []
        for f in fails[:12]:
            hints.append(f"- {f.get('id')} {f.get('item', '')}: {f.get('evidence', '')}")
        prompt = (design_prefix
                  + f"SPEC:\n{spec_text}\n\nREQUIREMENTS:\n{reqs_json}\n\n"
                  + f"CURRENT API CONTRACT:\n{json.dumps(cur_contract, separators=(',', ':'))}\n\n"
                  + f"CURRENT INVARIANTS:\n{json.dumps(cur_invariants, separators=(',', ':'))}\n\n"
                  + "FAILED CONTRACT/INVARIANT CHECKS:\n" + "\n".join(hints)
                  + "\n\nReturn ONLY JSON with the complete corrected api_contract and/or "
                    "invariants: {\"api_contract\":{...},\"invariants\":[...]}.")
        def repair_valid(o):
            if not isinstance(o, dict):
                return False
            has_contract = isinstance(o.get("api_contract"), (dict, list)) or (
                isinstance(o.get("exports"), list))
            has_inv = isinstance(o.get("invariants"), list) and o.get("invariants")
            return bool(has_contract or has_inv)
        obj, rcalls = _stage_ask(
            chat_fn, [{"role": "system", "content": REPAIR_SYS},
                      {"role": "user", "content": prompt}],
            2400, repair_valid, retries=1,
            shape='{"api_contract":{"exports":[...]},"invariants":[...]}',
            stage="contract repair (contract+invariants)", role="planner")
        stages.setdefault("contract_repair_calls", []).extend(rcalls)
        if obj is None:
            return None
        new_contract = cur_contract
        if isinstance(obj.get("api_contract"), (dict, list)):
            new_contract = _dc.normalize_contract(obj["api_contract"])
        elif isinstance(obj.get("exports"), list):
            new_contract = _dc.normalize_contract(obj)
        new_invariants = list(obj.get("invariants")) \
            if isinstance(obj.get("invariants"), list) and obj.get("invariants") \
            else cur_invariants
        return new_contract, new_invariants

    contract_rounds = 0
    c_fails = [f for f in _dc.contract_check(
        api_contract, contract_invariants, task, ws,
        requirements=reqs_d1, targets=None, required_mods=None)
        if isinstance(f, dict) and f.get("ok") is False]
    while c_fails and contract_rounds < max(1, int(max_rounds)):
        history.append({"round": f"contract{contract_rounds + 1}",
                        "passed": [], "failed": sorted({str(f.get("id")) for f in c_fails})})
        re = contract_repair(api_contract, contract_invariants, c_fails)
        contract_rounds += 1
        if re is None:
            break
        new_contract, new_invariants = re
        if new_contract == api_contract and new_invariants == contract_invariants:
            break
        api_contract, contract_invariants = new_contract, new_invariants
        c_fails = [f for f in _dc.contract_check(
            api_contract, contract_invariants, task, ws,
            requirements=reqs_d1) if isinstance(f, dict) and f.get("ok") is False]
    if c_fails:
        stages["contract"]["ok"] = False
        gap_questions = _dc.questions_from_failures(c_fails)
        partial_design = {"requirements": reqs_d1,
                          "api_contract": api_contract,
                          "invariants": contract_invariants,
                          "tests": [], "phases": []}
        resolved = resolve_questions(gap_questions, "contract specification", partial_design)
        if resolved is not None:
            return resolved
        return finish("needs_contract_spec", partial_design, contract_rounds,
                      "API contract/invariant specification is incomplete",
                      failures=c_fails, contract_gaps=c_fails,
                      questions=gap_questions)
    stages["contract"]["ok"] = True
    stages["contract"]["repair_rounds"] = contract_rounds

    contract_json = json.dumps(api_contract, separators=(",", ":"))
    invariants_json = json.dumps(contract_invariants, separators=(",", ":"))

    # D2 tests
    vis_names = [n for names in visible_test_names(ws, task).values() for n in names]
    d2_valid = lambda o: (isinstance(o.get("tests"), list) and len(o["tests"]) > 0
                          and all(isinstance(t, dict) and t.get("id") and t.get("requirement")
                                  and t.get("target") for t in o["tests"]))
    d2_shape = ('{"tests":[{"id":"W1","kind":"white","requirement":"R1","target":"module:symbol",'
                '"oracle":"relation","assertion":"...","covers":[]}]}')
    d2_subagents = None
    primed = None
    if use_parallel and len(reqs_d1) >= 2:
        groups = _partition(reqs_d1, min(fanout, len(reqs_d1)))

        # Identical system and shared user prefix for every group so one parent
        # prefill can be forked into the parallel slots; the assignment is the tail.
        d2_common = (design_prefix
                     + f"SPEC:\n{spec_text}\n\n"
                     + f"ALL REQUIREMENT IDS (reference only):\n{reqs_json}"
                     + f"\n\nAPI CONTRACT (binding):\n{contract_json}"
                     + f"\n\nINVARIANTS (binding):\n{invariants_json}"
                     + f"\n\nAPI INDEX:\n{api_index}"
                     + ("" if test_blind else f"\n\nVISIBLE TEST NAMES (each must be in covers of a black-box test): {vis_names}")
                     + f"\n\nREQUIRED FILES:\n{required}")

        def run_test_group(group):
            ids = [str(r.get("id")) for r in group]
            sys = TEST_SYS
            grp_json = json.dumps(group, separators=(",", ":"))
            user = (d2_common + f"\n\nREQUIREMENTS ASSIGNED TO THIS SUBAGENT ({', '.join(ids)}):\n{grp_json}"
                    + "\n\nEmit tests only for these requirements and do not duplicate tests for other requirements.")
            obj, cs = _stage_ask(
                chat_fn, [{"role": "system", "content": sys},
                          {"role": "user", "content": user}],
                1800, d2_valid, shape=d2_shape, stage="D2 tests", role="planner",
                extra={"subagent": f"tests:{','.join(ids)}"})
            return {"requirements": ids, "obj": obj, "calls": cs}

        if callable(prime_fn):
            try:
                primed = prime_fn([{"role": "system", "content": TEST_SYS},
                                   {"role": "user", "content": d2_common}], len(groups))
            except Exception as exc:
                primed = {"ok": False, "error": str(exc)[:200]}
            if primed is not None:
                _events.emit("design_prime", stage="D2 tests", info=primed)
        results = _map_parallel(run_test_group, groups, fanout)
        branches = [(r["requirements"], (r["obj"] or {}).get("tests") or [])
                    for r in results if r["obj"] is not None]
        failed_groups = [r["requirements"] for r in results if r["obj"] is None]
        merged = [] if failed_groups else (merge_tests(branches) if branches else [])
        d2 = {"tests": merged} if merged else None
        calls = [c for r in results for c in r["calls"]]
        d2_subagents = [{"requirements": r["requirements"], "ok": r["obj"] is not None,
                         "calls": r["calls"]} for r in results]
    else:
        d2_user = (design_prefix
                   + f"SPEC:\n{spec_text}\n\nREQUIREMENTS:\n{reqs_json}"
                   + f"\n\nAPI CONTRACT (binding):\n{contract_json}"
                   + f"\n\nINVARIANTS (binding):\n{invariants_json}"
                   + f"\n\nAPI INDEX:\n{api_index}"
                   + ("" if test_blind else f"\n\nVISIBLE TEST NAMES (each must be in covers of a black-box test): {vis_names}")
                   + f"\n\nREQUIRED FILES:\n{required}")
        d2, calls = _stage_ask(
            chat_fn, [{"role": "system", "content": TEST_SYS}, {"role": "user", "content": d2_user}],
            1800, d2_valid, shape=d2_shape, stage="D2 tests", role="planner")
    stages["tests"] = {"ok": d2 is not None, "calls": calls}
    if d2_subagents is not None:
        stages["tests"]["subagents"] = d2_subagents
    if primed is not None:
        stages["tests"]["primed"] = primed
    _events.emit("design_stage", stage="tests", ok=d2 is not None,
                 count=len((d2 or {}).get("tests") or []))
    if d2 is None:
        _events.emit("design_result", status="failed", reason="D2 tests could not be parsed")
        return {"status": "failed", "reason": "D2 tests could not be parsed",
                "stages": stages, "clarifications": clarifications,
                "elapsed_s": round(time.time() - t_start, 1)}

    # D3 phases
    tests_json = json.dumps(d2.get("tests"), separators=(",", ":"))
    d3_user = (design_prefix
               + f"SPEC:\n{spec_text}\n\nREQUIREMENTS:\n{reqs_json}"
               + f"\n\nAPI CONTRACT (binding):\n{contract_json}"
               + f"\n\nINVARIANTS (binding):\n{invariants_json}"
               + f"\n\nTESTS:\n{tests_json}"
               + f"\n\nREQUIRED FILES:\n{required}"
               + f"\n\nMODULES:\n{api_index[:3000]}")
    d3, calls = _stage_ask(
        chat_fn, [{"role": "system", "content": PHASE_SYS}, {"role": "user", "content": d3_user}],
        1200, lambda o: (isinstance(o.get("phases"), list) and len(o["phases"]) >= 1
                         and all(isinstance(p, dict) and p.get("id") is not None
                                 and _hashable(p.get("id"))
                                 and isinstance(p.get("goal"), str)
                                 and p.get("goal").strip()
                                 for p in o["phases"])),
        shape='{"phases":[{"id":1,"goal":"...","files":["<pkg>/...py"],"clauses":["R1"],"tests":["W1"],"depends_on":[]}],"invariants":["..."]}',
        stage="D3 phases", role="planner")
    stages["phases"] = {"ok": d3 is not None, "calls": calls}
    _events.emit("design_stage", stage="phases", ok=d3 is not None,
                 count=len((d3 or {}).get("phases") or []))
    if d3 is None:
        _events.emit("design_result", status="failed", reason="D3 phases could not be parsed")
        return {"status": "failed", "reason": "D3 phases could not be parsed",
                "stages": stages, "clarifications": clarifications,
                "elapsed_s": round(time.time() - t_start, 1)}

    raw_d3_inv = d3.get("invariants")
    if isinstance(raw_d3_inv, list):
        d3_invariants = []
        for item in raw_d3_inv:
            if isinstance(item, str) and item.strip().startswith("{"):
                try:
                    parsed = json.loads(item)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict) and (
                        parsed.get("statement") or parsed.get("text")):
                    item = parsed
            d3_invariants.append(item)
    else:
        d3_invariants = contract_invariants
    design = {
        "requirements": d1.get("requirements") or [],
        "api_contract": api_contract,
        "tests": d2.get("tests") or [],
        "phases": d3.get("phases") or [],
        "invariants": d3_invariants,
    }
    for r in design["requirements"]:
        if isinstance(r, dict):
            r["oracle"] = norm_oracle(r.get("oracle"))
    for t in design["tests"]:
        if isinstance(t, dict):
            t["kind"] = norm_kind(t.get("kind"))
            t["oracle"] = norm_oracle(t.get("oracle"))
    for i, p in enumerate(design["phases"]):
        if isinstance(p, dict):
            p.setdefault("id", i + 1)
            p.setdefault("files", [])
            p.setdefault("clauses", [])
            p.setdefault("tests", [])
            p.setdefault("depends_on", [])

    # alignment / supervisor state is initialised near the start so contract
    # questions can use the same stop/answer flow as alignment questions.

    def alignment_turn(d: dict):
        if not supervisor:
            return [], [], {"verdict": "skipped"}
        msg = (design_prefix
               + "SPEC:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(spec_lines))
               + ("" if test_blind else f"\n\nVISIBLE TESTS:\n{visible_text[:5000]}")
               + f"\n\nDESIGN:\n{json.dumps(d, separators=(',', ':'))[:5000]}")
        def align_valid(o):
            if not (isinstance(o.get("issues"), list)
                    or isinstance(o.get("questions"), list)):
                return False
            if "issues" in o and not isinstance(o.get("issues"), list):
                return False
            if "questions" in o and not isinstance(o.get("questions"), list):
                return False
            if "verdict" in o and o.get("verdict") not in (None, ""):
                v = o.get("verdict")
                if not isinstance(v, str) or v.strip().lower() not in (
                        "aligned", "mismatch", "questions"):
                    return False
            return True
        align_shape = ('{"verdict":"aligned|mismatch|questions","issues":[{"item":"W2","quote":"...","why":"..."}],'
                       '"questions":[{"item":"R2","text":"...","options":["..."],"why":"..."}]}')
        align_subagents = None
        if use_parallel:
            critics = ALIGN_CRITICS[:min(fanout, len(ALIGN_CRITICS))]

            def run_critic(item):
                name, focus = item
                raw, calls = _stage_ask(
                    chat_fn,
                    [{"role": "system", "content": SUPERVISOR_SYS + "\n\n" + focus},
                     {"role": "user", "content": msg}],
                    700, align_valid, shape=align_shape,
                    stage="alignment / design supervisor", role="supervisor",
                    extra={"subagent": f"alignment:{name}"})
                return {"name": name, "raw": raw, "calls": calls}

            results = _map_parallel(run_critic, critics, fanout)
            align_stats["calls"] += 1
            align_stats["critic_subagents"] = len(results)
            for r in results:
                align_calls_meta.extend(r["calls"])
            align_subagents = [{"name": r["name"], "ok": r["raw"] is not None,
                                "calls": len(r["calls"])} for r in results]
            outputs = [r["raw"] for r in results if r["raw"] is not None]
            if any(r["raw"] is None for r in results) or not outputs:
                return [], [], {"verdict": "unparsed"}
        else:
            raw, calls = _stage_ask(
                chat_fn, [{"role": "system", "content": SUPERVISOR_SYS},
                          {"role": "user", "content": msg}],
                700, align_valid, shape=align_shape,
                stage="alignment / design supervisor", role="supervisor")
            align_stats["calls"] += 1
            align_calls_meta.extend(calls)
            if raw is None:
                return [], [], {"verdict": "unparsed"}
            outputs = [raw]
        kept_i, kept_q, dropped_i, dropped_q = merge_alignment_outputs(
            outputs, spec_text, visible_text, d, clarifications)
        if kept_q:
            kept_q, resolved_q, check_meta = _cqc.check_questions(
                chat_fn, _stage_ask, d.get("api_contract") or {}, kept_q,
                role="supervisor")
            align_stats.setdefault("clarification_checks", []).append(check_meta)
            if resolved_q:
                dropped_q = list(dropped_q) + [{
                    "reason": "answered by api_contract", "id": r["id"],
                    "text": r["text"], "answer": r["answer"],
                    "evidence": r["evidence"]} for r in resolved_q]
        align_stats["issues_kept"] += len(kept_i)
        align_stats["issues_dropped"] += len(dropped_i)
        align_stats["questions_kept"] += len(kept_q)
        align_stats["questions_dropped"] += len(dropped_q)
        align_stats["kept"] += len(kept_i)
        align_stats["dropped"] += len(dropped_i) + len(dropped_q)
        align_stats["issues"].extend(kept_i)
        align_stats["questions"].extend(kept_q)
        align_stats["dropped_detail"].extend(dropped_i + dropped_q)
        if align_subagents is not None:
            align_stats.setdefault("critics", align_subagents)
        raw_verdict = ""
        if len(outputs) == 1 and isinstance(outputs[0], dict):
            raw_verdict = str(outputs[0].get("verdict") or "").strip().lower()
        verdict = raw_verdict or ("questions" if kept_q else ("mismatch" if kept_i else "aligned"))
        _events.emit("alignment", verdict=verdict, issues=len(kept_i),
                     questions=len(kept_q),
                     issue_items=[k.get("item") for k in kept_i],
                     question_items=[{"id": q.get("id"), "text": q.get("text")} for q in kept_q],
                     dropped=len(dropped_i) + len(dropped_q))
        _agent_log.log_action(
            "supervisor", "Alignment verdict",
            text=(f"verdict={verdict}; kept issues={len(kept_i)}, kept questions={len(kept_q)}; "
                  f"dropped issues={len(dropped_i)}, dropped questions={len(dropped_q)}"),
            data={"verdict": verdict, "kept_issues": kept_i, "kept_questions": kept_q,
                  "dropped_issues": dropped_i, "dropped_questions": dropped_q,
                  **({"subagents": align_subagents} if align_subagents is not None else {})})
        return kept_i, kept_q, {"verdict": verdict, "dropped_questions": dropped_q}

    def model_repair(d: dict, failures: list[dict]):
        hints = []
        for f in failures[:12]:
            fid, item = f.get("id"), f.get("item", "")
            if fid == "requirements_tested":
                hints.append(f"- requirements_tested {item}: add a test for {item}, or merge {item} "
                             f"into a related requirement and remove it from phases")
            elif fid == "visible_coverage":
                hints.append(f"- visible_coverage {item}: add {item} to covers of a black-box test")
            elif fid == "requirements_source":
                hints.append(_blind.requirements_source_hint(
                    item, f.get("evidence", ""), len(spec_lines),
                    test_blind, visible_test_names(ws, task)))
            elif str(fid).startswith(("contract_", "invariant_contract")):
                hints.append(f"- {fid} {item}: {f.get('evidence', '')} "
                             f"(repair api_contract and/or invariants together)")
            elif fid == "alignment" and str(item).startswith(("api_contract", "contract.", "invariant")):
                hints.append(f"- alignment {item}: {f.get('evidence', '')} "
                             f"(repair the referenced api_contract/invariants section and keep all other sections consistent)")
            else:
                hints.append(f"- {fid} {item}: {f.get('evidence', '')}")
        sections = ("requirements", "tests", "phases", "invariants", "api_contract")
        prompt = (design_prefix
                  + f"CURRENT DESIGN:\n{json.dumps(d, separators=(',', ':'))}\n\n"
                  "FAILED CHECKS:\n" + "\n".join(hints)
                  + "\n\nReturn ONLY the sections that must change (JSON object with one or more of "
                    "requirements, tests, phases, invariants, api_contract).")
        def repair_valid(o):
            if not isinstance(o, dict):
                return False
            if not any(k in o for k in sections):
                return False
            for k in sections:
                if k not in o:
                    continue
                if k == "api_contract":
                    if not isinstance(o.get(k), (dict, list)) or not o.get(k):
                        return False
                elif not (isinstance(o.get(k), list) and o.get(k)):
                    return False
            return True

        obj, calls = _stage_ask(
            chat_fn, [{"role": "system", "content": REPAIR_SYS},
                      {"role": "user", "content": prompt}],
            2000, repair_valid,
            retries=1,
            shape='{"tests":[...]} (only the sections that change: requirements, tests, phases, invariants, api_contract)',
            stage="design repair (section-only)", role="planner")
        stages.setdefault("repair_calls", []).extend(calls)
        if obj is None:
            return None
        out = copy.deepcopy(d)
        for k in ("requirements", "tests", "phases", "invariants"):
            if isinstance(obj.get(k), list):
                out[k] = obj[k]
        if "api_contract" in obj and isinstance(obj.get("api_contract"), (dict, list)):
            out["api_contract"] = _dc.normalize_contract(obj["api_contract"])
        for r in out.get("requirements") or []:
            if isinstance(r, dict):
                r["oracle"] = norm_oracle(r.get("oracle"))
        for t in out.get("tests") or []:
            if isinstance(t, dict):
                t["kind"] = norm_kind(t.get("kind"))
                t["oracle"] = norm_oracle(t.get("oracle"))
        for i, p in enumerate(out.get("phases") or []):
            if isinstance(p, dict):
                p.setdefault("id", i + 1)
                p.setdefault("files", [])
                p.setdefault("clauses", [])
                p.setdefault("tests", [])
                p.setdefault("depends_on", [])
        return out

    # deterministic validation / repair first
    det = _or.adversarial_loop(design, [lambda d: design_check(d, task, ws)],
                               model_repair, max_rounds=max_rounds)
    history.extend(det.get("history") or [])
    rounds = contract_rounds + (det.get("rounds") or len(history))
    if det.get("status") != "satisfied":
        failures = det.get("failures") or []
        if failures and all(_dc.is_contract_failure(f) for f in failures):
            return finish("needs_contract_spec", det.get("best_design"), rounds,
                          "API contract/invariant co-design checks remain unresolved",
                          failures, det.get("conflicts"), det.get("options"),
                          questions=_dc.questions_from_failures(failures),
                          contract_gaps=failures)
        return finish("tradeoff", det.get("best_design"), rounds, det.get("reason"),
                      failures, det.get("conflicts"), det.get("options"))
    design = det["design"]
    if not supervisor:
        return finish("satisfied", design, rounds)

    # alignment: issues are repaired; questions stop for the caller
    last_failures: list[dict] = []
    for ar in range(2):
        kept_i, kept_q, meta = alignment_turn(design)
        history.append({
            "round": f"align{ar + 1}",
            "verdict": meta.get("verdict"),
            "passed": ["design_checks"] + ([] if (kept_i or kept_q) else ["alignment"]),
            "failed": [f"issue:{x['item']}" for x in kept_i]
                      + [f"question:{x['id']}" for x in kept_q],
        })
        if meta.get("verdict") == "unparsed":
            parse_failures = [{"id": "alignment_supervisor", "item": "supervisor",
                               "ok": False,
                               "evidence": "the alignment supervisor reply could not be parsed"}]
            return finish("failed", design, rounds + ar + 1,
                          "the alignment supervisor could not be parsed",
                          parse_failures)
        if kept_q:
            resolved = resolve_questions(kept_q, "alignment clarification", design)
            if resolved is not None:
                return resolved
            return finish("needs_clarification", design, rounds + ar + 1,
                          "clarifying questions required", questions=kept_q)
        if not kept_i and meta.get("verdict") == "mismatch":
            mismatch_failures = [{"id": "alignment", "item": "mismatch", "ok": False,
                                  "evidence": "supervisor reported a mismatch but cited no valid issue"}]
            return finish("tradeoff", design, rounds + ar + 1,
                          "the alignment supervisor reported a mismatch with no valid issue",
                          mismatch_failures, [], _or._options(mismatch_failures, []))
        if not kept_q and not kept_i and meta.get("verdict") == "questions":
            dropped_q = meta.get("dropped_questions") or []
            resolved_only = bool(dropped_q) and all(
                d.get("reason") in ("already answered", "duplicate question",
                                    "answered by api_contract")
                for d in dropped_q if isinstance(d, dict))
            if not resolved_only:
                q_failures = [{"id": "alignment_supervisor", "item": "questions",
                               "ok": False,
                               "evidence": "supervisor asked no valid clarifying question"}]
                return finish("failed", design, rounds + ar + 1,
                              "the alignment supervisor returned no valid clarifying question",
                              q_failures)
        if not kept_i:
            return finish("satisfied", design, rounds + ar + 1)
        last_failures = [
            {"id": "alignment", "item": k["item"], "ok": False,
             "evidence": f"{k['why']} [quote: {k['quote']}]"} for k in kept_i]
        new = model_repair(design, last_failures)
        if new is None or new == design:
            return finish("tradeoff", design, rounds + ar + 1,
                          "the alignment repair produced no change",
                          last_failures, [], _or._options(last_failures, []))
        det2 = _or.adversarial_loop(new, [lambda d: design_check(d, task, ws)],
                                    model_repair, max_rounds=1)
        history.extend(det2.get("history") or [])
        if det2.get("status") != "satisfied":
            return finish("tradeoff", det2.get("best_design") or design,
                          rounds + ar + 1 + (det2.get("rounds") or 1),
                          "the alignment repair broke deterministic checks",
                          det2.get("failures"), det2.get("conflicts"), det2.get("options"))
        design = det2["design"]
    return finish("tradeoff", design, rounds + 2, "alignment repair rounds exhausted",
                  last_failures, [], _or._options(last_failures, []))

# --- late-bound compatibility proxies ---
_norm_kind_impl = norm_kind
norm_kind = CallProxy('norm_kind', _norm_kind_impl, legacy_name=LEGACY_MODULE)
_norm_oracle_impl = norm_oracle
norm_oracle = CallProxy('norm_oracle', _norm_oracle_impl, legacy_name=LEGACY_MODULE)
__default_design_fanout_impl = _default_design_fanout
_default_design_fanout = CallProxy('_default_design_fanout', __default_design_fanout_impl, legacy_name=LEGACY_MODULE)
__map_parallel_impl = _map_parallel
_map_parallel = CallProxy('_map_parallel', __map_parallel_impl, legacy_name=LEGACY_MODULE)
__partition_impl = _partition
_partition = CallProxy('_partition', __partition_impl, legacy_name=LEGACY_MODULE)
__next_test_id_impl = _next_test_id
_next_test_id = CallProxy('_next_test_id', __next_test_id_impl, legacy_name=LEGACY_MODULE)
_merge_tests_impl = merge_tests
merge_tests = CallProxy('merge_tests', _merge_tests_impl, legacy_name=LEGACY_MODULE)
_merge_alignment_outputs_impl = merge_alignment_outputs
merge_alignment_outputs = CallProxy('merge_alignment_outputs', _merge_alignment_outputs_impl, legacy_name=LEGACY_MODULE)
__parse_lenient_impl = _parse_lenient
_parse_lenient = CallProxy('_parse_lenient', __parse_lenient_impl, legacy_name=LEGACY_MODULE)
_visible_test_names_impl = visible_test_names
visible_test_names = CallProxy('visible_test_names', _visible_test_names_impl, legacy_name=LEGACY_MODULE)
_collect_symbols_impl = collect_symbols
collect_symbols = CallProxy('collect_symbols', _collect_symbols_impl, legacy_name=LEGACY_MODULE)
__source_problem_impl = _source_problem
_source_problem = CallProxy('_source_problem', __source_problem_impl, legacy_name=LEGACY_MODULE)
__hashable_impl = _hashable
_hashable = CallProxy('_hashable', __hashable_impl, legacy_name=LEGACY_MODULE)
__target_problem_impl = _target_problem
_target_problem = CallProxy('_target_problem', __target_problem_impl, legacy_name=LEGACY_MODULE)
__str_list_impl = _str_list
_str_list = CallProxy('_str_list', __str_list_impl, legacy_name=LEGACY_MODULE)
_design_check_impl = design_check
design_check = CallProxy('design_check', _design_check_impl, legacy_name=LEGACY_MODULE)
__norm_impl = _norm
_norm = CallProxy('_norm', __norm_impl, legacy_name=LEGACY_MODULE)
__question_key_impl = _question_key
_question_key = CallProxy('_question_key', __question_key_impl, legacy_name=LEGACY_MODULE)
_filter_supervisor_issues_impl = filter_supervisor_issues
filter_supervisor_issues = CallProxy('filter_supervisor_issues', _filter_supervisor_issues_impl, legacy_name=LEGACY_MODULE)
_filter_questions_impl = filter_questions
filter_questions = CallProxy('filter_questions', _filter_questions_impl, legacy_name=LEGACY_MODULE)
_load_clarifications_impl = load_clarifications
load_clarifications = CallProxy('load_clarifications', _load_clarifications_impl, legacy_name=LEGACY_MODULE)
_merge_clarifications_impl = merge_clarifications
merge_clarifications = CallProxy('merge_clarifications', _merge_clarifications_impl, legacy_name=LEGACY_MODULE)
__clar_block_impl = _clar_block
_clar_block = CallProxy('_clar_block', __clar_block_impl, legacy_name=LEGACY_MODULE)
__stage_ask_impl = _stage_ask
_stage_ask = CallProxy('_stage_ask', __stage_ask_impl, legacy_name=LEGACY_MODULE)
__visible_source_impl = _visible_source
_visible_source = CallProxy('_visible_source', __visible_source_impl, legacy_name=LEGACY_MODULE)
__api_index_impl = _api_index
_api_index = CallProxy('_api_index', __api_index_impl, legacy_name=LEGACY_MODULE)
__wait_for_live_answers_impl = _wait_for_live_answers
_wait_for_live_answers = CallProxy('_wait_for_live_answers', __wait_for_live_answers_impl, legacy_name=LEGACY_MODULE)
_run_design_stage_impl = run_design_stage
run_design_stage = CallProxy('run_design_stage', _run_design_stage_impl, legacy_name=LEGACY_MODULE)
