"""Source-derived obligation card for invariant test generation (M46).

Extracts deterministic obligations from the target module AST: every raise
site (with enclosing condition), every branch/comparison boundary with literal
hints, and every public function default argument.  No gold tests, gold
mutants, fixture IDs or fixture vocabulary enter the prompt; the card is a
mechanical description of the target source.

Usage in prompt building:
    prompt = build_obligation_prompt(inv, ws, tests_per_invariant=2,
                                     include_source=True)
or
    obligations = extract_obligations(inv, ws)
    card = obligation_card(obligations)
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import invariant_tests as it

MAX_OBLIGATIONS = 18


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _nearest_if(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    cur = node
    while cur in parents:
        cur = parents[cur]
        if isinstance(cur, (ast.If, ast.IfExp)):
            try:
                return ast.unparse(cur.test)
            except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
                return ""
    return ""


def extract_obligations(inv: dict, ws: Path, *,
                        max_items: int = MAX_OBLIGATIONS) -> list[dict]:
    """Extract deterministic source obligations relevant to the invariant."""
    targets = it.target_files(inv, ws)
    if not targets:
        return []
    try:
        src = targets[0].read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
        return []
    parents = _parents(tree)
    raises: list[dict] = []
    branches: list[dict] = []
    defaults: list[dict] = []
    semantic: list[dict] = []
    schema_keys: list[str] = []
    public_classes: list[tuple[str, int]] = []
    public_funcs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            methods = [m.name for m in node.body
                       if isinstance(m, ast.FunctionDef)
                       and not m.name.startswith("_")]
            if len(methods) >= 2:
                public_classes.append((node.name, len(methods)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and not node.name.startswith("_"):
            public_funcs.append(node.name)
    for cname, _nm in public_classes:
        semantic.append({
            "kind": "sequence", "line": 0,
            "text": (f"stateful sequence matrix for class {cname}: run multi-step "
                     "public-operation sequences against an independent reference "
                     "model; assert each return value and all documented observable "
                     "state (bounds, order, counters) after every step; cover "
                     "boundary conditions, repeated-operation cycles, empty states "
                     "and error paths")})
    if len(public_funcs) >= 2:
        semantic.append({
            "kind": "composition", "line": 0,
            "text": ("test every public function (" + ", ".join(public_funcs[:8])
                     + ") and cross-function interactions; feed one function's "
                     "output into another where compatible and assert the "
                     "invariant/ordering/dedupe properties still hold")})
    # Source-derived perturbation triggers (generic, concise, capped).
    src_text = targets[0].read_text(encoding="utf-8", errors="replace")
    pert: list[str] = []
    if re.search(r"\.(startswith|endswith)\(|\b in \b", src_text):
        pert.append("case/whitespace sensitivity: inputs differing only by case "
                    "or leading/trailing whitespace must be tested for both match "
                    "and non-match (do not assume normalization unless source does it)")
    if re.search(r"\.(lower|upper|casefold|strip)\(", src_text):
        pert.append("normalization equivalence: pairs differing only by case/"
                    "whitespace must produce the same normalized key/result, and "
                    "distinct normalized values must stay distinct")
    if re.search(r"\bsorted\(", src_text):
        pert.append("order discriminator: choose input whose insertion order "
                    "differs from required sorted output order and assert exact "
                    "sequence")
    if re.search(r"\b(is None|is not None)\b|,\s*None\s*\)|\.get\(", src_text):
        pert.append("falsy vs None/defaults: distinguish None from '', [], {}, 0; "
                    "test omitted default, explicit same default, and miss/default "
                    "behaviour; verify misses do not mutate documented state")
    if re.search(r"\b(max|min)\(", src_text):
        pert.append("range boundaries: test below-range, exact boundary, above-"
                    "range and far-side values for numeric bounds")
    if re.search(r"isinstance\([^)]*bool|type\([^)]*\)\s*(is|==|!=)", src_text):
        pert.append("type-validation matrix: test bool True/False, float, string, "
                    "None and container inputs with exact exception class")
    if re.search(r"\.(copy|values|keys|items)\(|list\(|\bslice\b|\[:[^\]]*\]", src_text):
        pert.append("copy/alias isolation: mutate returned collections and nested "
                    "containers after reads, then re-check internal state/order/len")
    for k, ptext in enumerate(pert[:6]):
        semantic.append({"kind": "perturbation", "line": 0, "text": ptext})
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            if node.slice.value not in schema_keys:
                schema_keys.append(node.slice.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "get" and node.args:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                if a0.value not in schema_keys:
                    schema_keys.append(a0.value)
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if k.value not in schema_keys:
                        schema_keys.append(k.value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            try:
                exc = ast.unparse(node.exc) if node.exc is not None else "Exception"
            except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
                exc = "Exception"
            cond = _nearest_if(node, parents)
            text = f"raise {exc}" + (f" when {cond}" if cond else "")
            raises.append({"kind": "raise", "line": int(getattr(node, "lineno", 0)),
                           "text": text})
        elif isinstance(node, ast.If):
            try:
                test = ast.unparse(node.test)
            except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
                continue
            lits = []
            for n in ast.walk(node.test):
                if isinstance(n, ast.Constant) and isinstance(
                        n.value, (int, float, str)) and len(str(n.value)) <= 40:
                    lits.append(repr(n.value))
            hint = ""
            if lits:
                hint = " (exercise boundary around " + ", ".join(lits[:4]) + ")"
            branches.append({"kind": "branch", "line": int(getattr(node, "lineno", 0)),
                             "text": f"both True and False outcomes of `{test}`{hint}"})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if str(node.name).startswith("_"):
                continue
            args = node.args
            pos = list(getattr(args, "posonlyargs", [])) + list(args.args)
            paired = list(zip(pos[len(pos) - len(args.defaults):], args.defaults))
            paired += list(zip(args.kwonlyargs, args.kw_defaults))
            for arg, default in paired:
                if default is None:
                    continue
                try:
                    d = ast.unparse(default)
                except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
                    d = "?"
                defaults.append({
                    "kind": "default", "line": int(getattr(node, "lineno", 0)),
                    "text": (f"`{node.name}` called without `{arg.arg}` "
                             f"(default {d}) and with explicit same value")})
    # dedupe identical texts, then prioritise raise > schema/semantic >
    # branch > default and truncate deterministically.
    if schema_keys:
        schema_ob = {
            "kind": "schema", "line": 0,
            "text": "fields/keys referenced in source: "
                    + ", ".join(repr(k) for k in schema_keys[:24])}
        raises = raises + [schema_ob]
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for group in (raises, semantic, branches, defaults):
        uniq = []
        for item in group:
            key = (item["kind"], item["text"])
            if key in seen:
                continue
            seen.add(key)
            uniq.append(item)
        out.extend(sorted(uniq, key=lambda x: x["line"]))
    if len(out) > max_items:
        # keep all raises/schema/sequence/composition/defaults first, fill with branches
        priority = [x for x in out if x["kind"] in ("raise", "schema", "sequence",
                                                    "composition", "perturbation",
                                                    "default")]
        rest = [x for x in out if x["kind"] == "branch"]
        out = (priority + rest)[:max_items]
    return out[:max_items]


def obligation_card(obligations: list[dict]) -> str:
    if not obligations:
        return ""
    lines = [
        "SOURCE OBLIGATIONS (derived mechanically from the target source; cover "
        "every applicable one with a concrete test/assertion):",
    ]
    for i, ob in enumerate(obligations, 1):
        lines.append(f"{i}. [{ob['kind']}] {ob['text']}")
    return "\n".join(lines) + "\n"


def public_callables(inv: dict, ws: Path, *, max_items: int = 12) -> list[str]:
    """Mechanical public function/method names from the target module AST."""
    targets = it.target_files(inv, ws)
    if not targets:
        return []
    try:
        tree = ast.parse(targets[0].read_text(encoding="utf-8", errors="replace"))
    except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
        return []
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and not node.name.startswith("_"):
            out.append(node.name)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and not m.name.startswith("_"):
                    out.append(f"{node.name}.{m.name}")
    seen = []
    for x in out:
        if x not in seen:
            seen.append(x)
    return seen[:max_items]


def public_exception_names(inv: dict, ws: Path, *, max_items: int = 12) -> list[str]:
    """Exception class names raised explicitly in the target module AST."""
    targets = it.target_files(inv, ws)
    if not targets:
        return []
    try:
        tree = ast.parse(targets[0].read_text(encoding="utf-8", errors="replace"))
    except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
        return []
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc
            if isinstance(exc, ast.Call):
                exc = exc.func
            if isinstance(exc, ast.Name):
                name = exc.id
            elif isinstance(exc, ast.Attribute):
                name = exc.attr
            else:
                continue
            if name not in ("Exception", "ValueError", "TypeError", "IndexError",
                            "KeyError", "RuntimeError") and name not in out:
                out.append(name)
    return out[:max_items]


def _test_ast_symbols(tests: list[dict]) -> tuple[set[str], set[str], str]:
    called: set[str] = set()
    loaded: set[str] = set()
    texts: list[str] = []
    for t in tests:
        code = str(t.get("code") or "")
        texts.append(code)
        try:
            tree = ast.parse(code)
        except (ValueError, TypeError, SyntaxError, AttributeError, RecursionError, OSError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name):
                    called.add(n.func.id)
                elif isinstance(n.func, ast.Attribute):
                    called.add(n.func.attr)
            elif isinstance(n, ast.Name):
                loaded.add(n.id)
            elif isinstance(n, ast.Attribute):
                loaded.add(n.attr)
    return called, loaded, "\n".join(texts)


def _invariant_mentions(inv: dict, name: str) -> bool:
    leaf = name.split(".")[-1].lower()
    text = " ".join([str(inv.get("statement") or ""),
                     str(inv.get("target") or ""),
                     " ".join(str(x) for x in (inv.get("covers") or []))]).lower()
    return bool(leaf) and leaf in text


def audit_suite_gaps(inv: dict, ws: Path, tests: list[dict], *,
                     required_only: bool = False) -> list[str]:
    """Deterministic gap audit: untested public callables and unasserted
    custom exception classes from the target source (no gold data)."""
    called, loaded, text = _test_ast_symbols(tests)
    gaps: list[str] = []
    for call in public_callables(inv, ws):
        if required_only and not _invariant_mentions(inv, call):
            continue
        leaf = call.split(".")[-1]
        if leaf not in called and leaf not in loaded:
            gaps.append(f"no test calls public callable `{call}` (add at least "
                        "one concrete positive/negative test for it)")
    for exc in public_exception_names(inv, ws):
        if required_only and not _invariant_mentions(inv, exc):
            continue
        if exc not in loaded and exc not in text:
            gaps.append(f"no test asserts custom exception `{exc}` (use "
                        f"pytest.raises({exc}) or try/except {exc} on a "
                        "documented violating input)")
    return gaps


def build_gap_repair_prompt(inv: dict, tests: list[dict], gaps: list[str],
                            ws: Path, *, synthetic_source: bool = False) -> list[dict]:
    import invariant_checklist_critic as icc
    existing = "\n".join(f"- {t.get('name')}" for t in tests if isinstance(t, dict))
    targets = it.target_files(inv, ws)
    src = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                      for p in targets)
    src_label = ("SYNTHETIC REFERENCE MODULE SOURCE (model-synthesized, NOT "
                 "authoritative; assert only behavior required by the invariant; "
                 "do not assert synthetic-only helper details):"
                 if synthetic_source else "TARGET SOURCE:")
    user = (f"INVARIANT {inv['id']}: {inv['statement']}\n"
            f"TARGET: {inv.get('target') or ''}\n\n"
            f"{src_label}\n{src}\n\n"
            f"EXISTING TESTS (keep unchanged):\n{existing}\n\n"
            "DETERMINISTIC GAPS (not covered by any existing test):\n"
            + "\n".join(f"- {g}" for g in gaps)
            + "\n\nAdd ONLY compact standalone tests that close these gaps, "
              "pass baseline on the source, and use exact source names. "
              "Reply with ONLY JSON tests now.")
    return [{"role": "system", "content": icc.REPAIR_SYS},
            {"role": "user", "content": user}]


def repair_gaps(chat_fn, inv: dict, gen: dict, ws: Path,
                work_root: Path | None = None, *, rounds: int = 1,
                n_predict: int = 2400,
                synthetic_source: bool = False) -> dict:
    """Ask for tests for deterministic gaps; admit only baseline-passing ones."""
    import tempfile
    gen = dict(gen)
    gen["tests"] = list(gen.get("tests") or [])
    initial_n = len(gen["tests"])
    history: list[dict] = []
    root = work_root or Path(tempfile.mkdtemp(prefix="inv_gaprep_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        for k in range(max(0, int(rounds))):
            gaps = audit_suite_gaps(inv, ws, gen["tests"],
                                    required_only=synthetic_source)
            history.append({"round": k, "gaps": len(gaps), "detail": gaps[:8]})
            if not gaps:
                break
            try:
                res = chat_fn(build_gap_repair_prompt(
                    inv, gen["tests"], gaps, ws,
                    synthetic_source=synthetic_source), int(n_predict))
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, TimeoutError, ConnectionError) as exc:  # pragma: no cover
                history[-1]["repair"] = f"error: {str(exc)[:120]}"
                break
            parsed = it.parse_generation(res.get("content") or "")
            if not parsed:
                history[-1]["repair"] = "unparsed"
                break
            cands = [dict(t, code=it.normalize_test_imports(str(t.get("code") or ""), inv, ws))
                     for t in parsed["tests"] if isinstance(t, dict)]
            accepted = []
            for ct in cands:
                if it.ast_problems(ct["code"]):
                    continue
                chk = it._baseline_pass(ws, inv, [ct], root)
                if chk.get("ok") and chk["ok"][0]:
                    accepted.append(ct)
            if accepted:
                gen["tests"].extend(accepted)
                history[-1]["repair"] = f"added {len(accepted)} test(s)"
            else:
                history[-1]["repair"] = "no accepted tests"
                break
        return {"generation": gen, "history": history,
                "n_added": len(gen["tests"]) - initial_n,
                "gaps": audit_suite_gaps(inv, ws, gen["tests"],
                                         required_only=synthetic_source)}
    finally:
        if work_root is None:
            import shutil
            shutil.rmtree(root, ignore_errors=True)


def build_obligation_prompt(inv: dict, ws: Path,
                            tests_per_invariant: int = 2, *,
                            include_source: bool = True,
                            include_api_card: bool = True,
                            include_exemplar: bool = False,
                            synthetic_source: bool = False) -> list[dict]:
    """Standard generation prompt + deterministic source obligation card."""
    msgs = it.build_generation_prompt(
        inv, ws, tests_per_invariant, include_source=include_source,
        include_api_card=include_api_card, include_exemplar=include_exemplar,
        synthetic_source=synthetic_source)
    card = obligation_card(extract_obligations(inv, ws))
    if synthetic_source and card:
        card = card.replace(
            "SOURCE OBLIGATIONS (derived mechanically from the target source; "
            "cover every applicable one with a concrete test/assertion):",
            "SYNTHETIC-SOURCE OBLIGATIONS (derived from the model-synthesized "
            "reference module; cover ONLY obligations that follow from the "
            "invariant/target/covers, ignore obligations that merely reflect "
            "synthetic-only helpers/internal details):")
    if not card:
        return msgs
    calls = public_callables(inv, ws)
    user = msgs[1]["content"]
    marker = "Reply with the tests and counterexample mutations as JSON now."
    extra = card + "\n"
    if calls:
        if synthetic_source:
            extra += ("SYNTHETIC PUBLIC CALLABLES (cover the ones required by "
                      "the invariant/target/covers; ignore synthetic-only "
                      "helpers): " + ", ".join(calls) + "\n")
        else:
            extra += ("REQUIRED PUBLIC CALLABLES (cover every one at least "
                      "once; combine several assertions per compact test if "
                      "needed): " + ", ".join(calls) + "\n")
    if marker in user:
        user = user.replace(marker, extra + "\n" + marker)
    else:
        user += "\n" + extra
    return [msgs[0], {"role": "user", "content": user}]
