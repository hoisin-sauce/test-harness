"""Body-line and branch/arc coverage helpers for invariant target files.

Helpers are standalone and deterministic over supplied source text/ASTs,
executed-line sets/maps, and ``(prev_line, line)`` trace events.  Body-line
coverage counts executable lines inside function/class bodies, excluding
module-level imports/statements, def/class headers, decorators, and docstrings.
Branch/arc coverage derives an approximate static arc model from AST branch
constructs and matches runtime trace arcs when supplied, or falls back to an
executed-line-only approximation explicitly marked ``approximate=True``.
"""
from __future__ import annotations

import ast
import os
import textwrap
import types
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

MAX_SOURCE_CHARS = 1_000_000
MAX_AST_NODES = 100_000
MAX_BRANCH_ARCS = 4_000
MAX_TRACE_EVENTS = 100_000
MAX_EXECUTED_LINES = 200_000
MAX_TARGET_REFS = 5_000

_PARSE_ERRORS = (SyntaxError, ValueError, TypeError, RecursionError, MemoryError)
_FILE_ERRORS = (OSError, UnicodeError, TypeError, ValueError)
_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_TRY_TYPES = (ast.Try,) + (
    (ast.TryStar,) if hasattr(ast, "TryStar") else ())

def _pos_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value) if value > 0 else None

def _single_line(value: int | None) -> list[int]:
    return [value] if value is not None else []

def _line_span(node: ast.AST) -> range:
    start = _pos_int(getattr(node, "lineno", None))
    if start is None:
        return range(0)
    end = _pos_int(getattr(node, "end_lineno", None)) or start
    return range(start, max(start, end) + 1)

def _is_docstring(node: object) -> bool:
    return (isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str))

def _source_text(source: object) -> str | None:
    if isinstance(source, str):
        return source
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8", errors="replace")
    return None

def _code_lines(code: types.CodeType) -> set[int]:
    lines: set[int] = set()
    stack = [code]
    seen = 0
    while stack:
        code_obj = stack.pop()
        seen += 1
        if seen > MAX_AST_NODES:
            break
        try:
            for _, _, lineno in code_obj.co_lines():
                if isinstance(lineno, int) and lineno > 0:
                    lines.add(lineno)
        except AttributeError:  # pragma: no cover - older Python
            pass
        for const in code_obj.co_consts:
            if isinstance(const, types.CodeType):
                stack.append(const)
    return lines

def _parse_source(source: object, filename: str
                  ) -> tuple[ast.AST | None, set[int] | None, str]:
    """Return (tree, compiled executable lines or None for AST input, error)."""
    if isinstance(source, ast.AST):
        return source, None, ""
    text = _source_text(source)
    if text is None:
        return None, None, "invalid source type"
    if len(text) > MAX_SOURCE_CHARS:
        return None, None, "source exceeds size limit"
    dedented = textwrap.dedent(text)
    try:
        tree = compile(dedented, filename, "exec", ast.PyCF_ONLY_AST,
                       dont_inherit=True)
        code = compile(dedented, filename, "exec", dont_inherit=True)
    except _PARSE_ERRORS as exc:
        return None, None, f"source parse error: {type(exc).__name__}"
    if not isinstance(tree, ast.AST):
        return None, None, "source parse error: no AST"
    return tree, _code_lines(code), ""

def parse_target_source(source: object, filename: str = "<target>") -> ast.AST | None:
    """Parse/dedent target source safely; return None when unparseable."""
    tree, _lines, _error = _parse_source(source, filename)
    return tree

# ---------------------------------------------------------------------------
# Body-line coverage
# ---------------------------------------------------------------------------
class _BodyLineCollector:
    def __init__(self) -> None:
        self.lines: set[int] = set()
        self.nodes = 0
        self.truncated = False
    def _bump(self) -> bool:
        self.nodes += 1
        if self.nodes > MAX_AST_NODES:
            self.truncated = True
            return False
        return True
    def visit_def(self, node: ast.AST) -> None:
        body = list(getattr(node, "body", []) or [])
        if body and _is_docstring(body[0]):
            body = body[1:]
        for stmt in body:
            self.visit_node(stmt)
    def visit_node(self, node: ast.AST) -> None:
        if not self._bump():
            return
        if isinstance(node, _DEF_TYPES):
            self.visit_def(node)
            return
        lineno = _pos_int(getattr(node, "lineno", None))
        if lineno is not None:
            self.lines.add(lineno)
        for child in ast.iter_child_nodes(node):
            self.visit_node(child)

def _body_lines_for_tree(tree: ast.AST, exec_lines: set[int] | None
                         ) -> tuple[set[int], bool]:
    collector = _BodyLineCollector()
    for node in getattr(tree, "body", []) or []:
        if isinstance(node, _DEF_TYPES):
            collector.visit_def(node)
    lines = collector.lines
    return (lines & exec_lines if exec_lines is not None else lines,
            collector.truncated)

def body_executable_lines(source: object, filename: str = "<target>") -> set[int]:
    """Executable function/class body lines; empty set for bad source."""
    tree, exec_lines, _error = _parse_source(source, filename)
    if tree is None:
        return set()
    lines, _truncated = _body_lines_for_tree(tree, exec_lines)
    return lines

def _coerce_line_set(values: object) -> set[int] | None:
    """Coerce executed-line values; None means the value is not a line set."""
    if values is None:
        return set()
    if isinstance(values, (str, bytes, bytearray, Mapping)):
        return None
    if not isinstance(values, Iterable):
        return None
    out: set[int] = set()
    try:
        for idx, item in enumerate(values):
            if idx >= MAX_EXECUTED_LINES:
                break
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                if item > 0:
                    out.add(item)
            elif isinstance(item, str) and item.strip().isdigit():
                num = int(item.strip())
                if num > 0:
                    out.add(num)
    except TypeError:
        return None
    return out

def _unsupported_body(error: str) -> dict:
    return {"supported": False, "body_executable": 0, "body_covered": 0,
            "body_ratio": None, "body_target_reached": False,
            "truncated": False, "error": error}

def body_coverage_from_source(source: object, executed_lines: object,
                              filename: str = "<target>") -> dict:
    """Body-line coverage for target source given an executed-line collection."""
    tree, exec_lines, error = _parse_source(source, filename)
    if tree is None:
        return _unsupported_body(error)
    hit = _coerce_line_set(executed_lines)
    if hit is None:
        return _unsupported_body("invalid executed lines")
    lines, truncated = _body_lines_for_tree(tree, exec_lines)
    covered = len(lines & hit)
    return {"supported": True, "body_executable": len(lines),
            "body_covered": covered,
            "body_ratio": round(covered / len(lines), 3) if lines else None,
            "body_target_reached": covered > 0,
            "truncated": truncated, "error": ""}

def _read_source_file(path: object) -> tuple[str | None, str]:
    try:
        resolved = Path(path)  # type: ignore[arg-type]
        if not resolved.is_file():
            return None, "missing target file"
        return resolved.read_text(encoding="utf-8", errors="replace"), ""
    except _FILE_ERRORS as exc:
        return None, f"unreadable target file: {type(exc).__name__}"

def body_coverage_of_file(path: object, executed_lines: object) -> dict:
    """Body-line coverage for a target file path."""
    text, error = _read_source_file(path)
    if text is None:
        return _unsupported_body(error)
    return body_coverage_from_source(text, executed_lines, filename=str(path))

# ---------------------------------------------------------------------------
# Branch/arc static model and runtime trace helpers
# ---------------------------------------------------------------------------
def _event_pair(event: object) -> tuple[int, int] | None:
    if isinstance(event, Mapping):
        prev = event.get("prev_line", event.get("prev"))
        line = event.get("line", event.get("next_line"))
        raw = (prev, line)
    elif isinstance(event, (tuple, list)):
        if len(event) == 2:
            raw = event
        elif len(event) == 3:
            raw = event[1:]
        else:
            return None
    else:
        return None
    prev_i, line_i = _pos_int(raw[0]), _pos_int(raw[1])
    if prev_i is None or line_i is None:
        return None
    return prev_i, line_i

def extract_arcs_from_trace_events(
        events: object, max_events: int = MAX_TRACE_EVENTS) -> list[tuple[int, int]]:
    """Extract unique sorted ``(prev_line, line)`` arcs from trace events.
    Accepts ``(prev_line, line)`` pairs (or ``(file, prev_line, line)`` triples
    / mappings with prev/line fields).  Same-line, non-positive, and malformed
    entries are ignored.  Bounded and deterministic.
    """
    if events is None or isinstance(events, (str, bytes, bytearray, Mapping)):
        return []
    if not isinstance(events, Iterable):
        return []
    limit = max(0, int(max_events))
    arcs: set[tuple[int, int]] = set()
    seen = 0
    try:
        for event in events:
            if seen >= limit or seen >= MAX_TRACE_EVENTS:
                break
            seen += 1
            pair = _event_pair(event)
            if pair is None or pair[0] == pair[1]:
                continue
            arcs.add(pair)
            if len(arcs) >= MAX_BRANCH_ARCS:
                break
    except TypeError:
        return sorted(arcs)
    return sorted(arcs)

def _iter_expr_subnodes(node: ast.AST):
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, _DEF_TYPES):
            continue
        yield current
        stack.extend(reversed(list(ast.iter_child_nodes(current))))

def _collect_node_lines(stmts: Sequence[ast.stmt],
                        exec_lines: set[int] | None) -> set[int]:
    out: set[int] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            lineno = _pos_int(getattr(node, "lineno", None))
            if lineno is not None:
                out.add(lineno)
            if node is not stmt and isinstance(node, _DEF_TYPES):
                continue
    return out & exec_lines if exec_lines is not None else out

def _node_lines(node: ast.AST | None, exec_lines: set[int] | None) -> set[int]:
    if node is None:
        return set()
    out = {
        lineno for sub in _iter_expr_subnodes(node)
        for lineno in (_pos_int(getattr(sub, "lineno", None)),)
        if lineno is not None
    }
    return out & exec_lines if exec_lines is not None else out

class _ArcCollector:
    def __init__(self, exec_lines: set[int] | None) -> None:
        self.exec_lines = exec_lines
        self.arcs: list[dict] = []
        self.seen: set[tuple] = set()
        self.nodes = 0
        self.truncated = False
        self.omitted = {"same_line_boolop": 0, "same_line_ifexp": 0}
    def bump(self, count: int = 1) -> bool:
        self.nodes += count
        if self.nodes > MAX_AST_NODES:
            self.truncated = True
            return False
        return True
    def add_arc(self, kind: str, source: int, target: int | None,
                source_region: Iterable[int],
                target_region: Iterable[int]) -> None:
        if len(self.arcs) >= MAX_BRANCH_ARCS:
            self.truncated = True
            return
        src_region = tuple(sorted({n for n in source_region
                                   if isinstance(n, int) and n > 0}))
        tgt_region = tuple(sorted({n for n in target_region
                                   if isinstance(n, int) and n > 0}))
        if not src_region and _pos_int(source) is not None:
            src_region = (source,)
        if not tgt_region and target is not None:
            tgt_region = (target,)
        key = (kind, int(source), target, src_region, tgt_region)
        if key in self.seen:
            return
        self.seen.add(key)
        self.arcs.append({
            "kind": kind, "source": int(source),
            "target": None if target is None else int(target),
            "source_region": list(src_region),
            "target_region": list(tgt_region)})
    def block_entry(self, stmts: Sequence[ast.stmt]) -> int | None:
        for stmt in stmts:
            if _is_docstring(stmt):
                continue
            lineno = _pos_int(getattr(stmt, "lineno", None))
            if lineno is None:
                continue
            if self.exec_lines is not None:
                span = set(_line_span(stmt)) & self.exec_lines
                if span:
                    return min(span)
            return lineno
        return None
    def collect_defs(self, tree: ast.AST) -> None:
        for stmt in getattr(tree, "body", []) or []:
            if isinstance(stmt, _DEF_TYPES):
                self.visit_def(stmt)
    def visit_def(self, node: ast.AST) -> None:
        body = list(getattr(node, "body", []) or [])
        if body and _is_docstring(body[0]):
            body = body[1:]
        self.collect_block(body, None)
    def collect_block(self, stmts: Sequence[ast.stmt],
                      continuation: int | None) -> None:
        count = len(stmts)
        if not count:
            return
        after: list[int | None] = [continuation] * count
        next_cont = continuation
        for index in range(count - 1, -1, -1):
            after[index] = next_cont
            entry = self.block_entry((stmts[index],))
            if entry is not None:
                next_cont = entry
        for index, stmt in enumerate(stmts):
            self.collect_stmt(stmt, after[index])
    def collect_stmt(self, stmt: ast.stmt, continuation: int | None) -> None:
        if not self.bump():
            return
        if isinstance(stmt, _DEF_TYPES):
            self.visit_def(stmt)
        elif isinstance(stmt, ast.If):
            self._handle_if(stmt, continuation)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._handle_loop(stmt, continuation, "for")
        elif isinstance(stmt, ast.While):
            self._handle_loop(stmt, continuation, "while")
        elif isinstance(stmt, _TRY_TYPES):
            self._handle_try(stmt, continuation)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            self._handle_with(stmt, continuation)
        elif isinstance(stmt, ast.Match):
            self._handle_match(stmt, continuation)
        else:
            self._scan_expr_arcs(stmt)
    def _source_region_for(self, node: ast.AST | None, fallback: int) -> set[int]:
        lines = _node_lines(node, self.exec_lines)
        lines.add(fallback)
        return lines
    def _handle_if(self, node: ast.If, continuation: int | None) -> None:
        src = _pos_int(getattr(node, "lineno", None))
        if src is None:
            return
        source_region = self._source_region_for(node.test, src)
        body_entry = self.block_entry(node.body)
        false_entry = (self.block_entry(node.orelse)
                       if node.orelse else continuation)
        self.add_arc("if_true", src, body_entry, source_region,
                     _single_line(body_entry))
        self.add_arc("if_false", src, false_entry, source_region,
                     _single_line(false_entry))
        self._scan_expr_arcs(node.test)
        self.collect_block(node.body, continuation)
        self.collect_block(node.orelse, continuation)
    def _handle_loop(self, node: ast.stmt, continuation: int | None,
                     kind: str) -> None:
        src = _pos_int(getattr(node, "lineno", None))
        if src is None:
            return
        if kind == "while":
            cond_node = getattr(node, "test", None)
            cond_region = self._source_region_for(cond_node, src)
        else:
            cond_node = getattr(node, "iter", None)
            cond_region = self._source_region_for(cond_node, src)
            target_node = getattr(node, "target", None)
            if target_node is not None:
                cond_region |= _node_lines(target_node, self.exec_lines)
        self._scan_expr_arcs(cond_node)
        body_entry = self.block_entry(node.body)
        exit_entry = (self.block_entry(node.orelse)
                      if node.orelse else continuation)
        self.add_arc(f"{kind}_enter", src, body_entry, cond_region,
                     _single_line(body_entry))
        self.add_arc(f"{kind}_exit", src, exit_entry, cond_region,
                     _single_line(exit_entry))
        self.collect_block(node.body, src)
        if node.orelse:
            self.collect_block(node.orelse, continuation)
    def _handle_try(self, node: ast.stmt, continuation: int | None) -> None:
        src = _pos_int(getattr(node, "lineno", None))
        if src is None:
            return
        final_entry = (self.block_entry(node.finalbody)
                       if node.finalbody else None)
        orelse_entry = (self.block_entry(node.orelse)
                        if node.orelse else None)
        try_lines = _collect_node_lines(node.body, self.exec_lines) or {src}
        if node.orelse:
            self.add_arc("try_else", src, orelse_entry, try_lines,
                         _single_line(orelse_entry))
        handler_lines: set[int] = set()
        for handler in node.handlers:
            handler_line = _pos_int(getattr(handler, "lineno", None))
            h_entry = self.block_entry(handler.body) or handler_line
            target_region = [line for line in (handler_line, h_entry)
                             if line is not None]
            self.add_arc("except", src, h_entry, try_lines, target_region)
            handler_lines |= _collect_node_lines(handler.body, self.exec_lines)
        if node.finalbody:
            final_src = set(try_lines) | handler_lines | {src}
            if node.orelse:
                final_src |= _collect_node_lines(node.orelse, self.exec_lines)
            self.add_arc("finally", src, final_entry, final_src,
                         _single_line(final_entry))
        try_cont = orelse_entry or final_entry or continuation
        handler_cont = final_entry or continuation
        self.collect_block(node.body, try_cont)
        for handler in node.handlers:
            self.collect_block(handler.body, handler_cont)
        if node.orelse:
            self.collect_block(node.orelse, final_entry or continuation)
        if node.finalbody:
            self.collect_block(node.finalbody, continuation)
    def _handle_with(self, node: ast.stmt, continuation: int | None) -> None:
        src = _pos_int(getattr(node, "lineno", None))
        if src is None:
            return
        source_region = {src}
        for item in node.items:
            source_region |= _node_lines(item.context_expr, self.exec_lines)
            self._scan_expr_arcs(item.context_expr)
        body_entry = self.block_entry(node.body)
        self.add_arc("with_enter", src, body_entry, source_region,
                     _single_line(body_entry))
        body_lines = _collect_node_lines(node.body, self.exec_lines)
        if continuation is not None:
            self.add_arc("with_exit", src, continuation,
                         body_lines or {src}, [continuation])
        self.collect_block(node.body, continuation)
    def _handle_match(self, node: ast.Match, continuation: int | None) -> None:
        src = _pos_int(getattr(node, "lineno", None))
        if src is None:
            return
        source_region = self._source_region_for(node.subject, src)
        self._scan_expr_arcs(node.subject)
        for case in node.cases:
            entry = self.block_entry(case.body)
            self.add_arc("match_case", src, entry, source_region,
                         _single_line(entry))
            if case.guard is not None:
                self._scan_expr_arcs(case.guard)
            self.collect_block(case.body, continuation)
    def _scan_expr_arcs(self, node: ast.AST | None) -> None:
        if node is None:
            return
        for sub in _iter_expr_subnodes(node):
            if not self.bump():
                return
            if isinstance(sub, ast.BoolOp):
                anchor = _pos_int(getattr(sub, "lineno", None))
                values = list(getattr(sub, "values", []) or [])
                if anchor is None:
                    continue
                for value in values[1:]:
                    target = _pos_int(getattr(value, "lineno", None))
                    if target is None:
                        continue
                    if target == anchor:
                        self.omitted["same_line_boolop"] += 1
                        continue
                    self.add_arc("boolop_operand", anchor, target,
                                 {anchor}, {target})
            elif isinstance(sub, ast.IfExp):
                anchor = _pos_int(getattr(sub, "lineno", None))
                if anchor is None:
                    continue
                for value, kind in ((sub.body, "ifexp_true"),
                                    (sub.orelse, "ifexp_false")):
                    target = _pos_int(getattr(value, "lineno", None))
                    if target is None:
                        continue
                    if target == anchor:
                        self.omitted["same_line_ifexp"] += 1
                        continue
                    self.add_arc(kind, anchor, target, {anchor}, {target})

def static_branch_arcs(source: object, filename: str = "<target>") -> dict:
    """Approximate static possible branch arcs derived from target source AST."""
    tree, exec_lines, error = _parse_source(source, filename)
    if tree is None:
        return {"supported": False, "approximate": True, "arcs": [],
                "branches_total": 0, "truncated": False, "omitted": {},
                "error": error}
    collector = _ArcCollector(exec_lines)
    collector.collect_defs(tree)
    arcs = sorted(collector.arcs, key=lambda arc: (
        arc["source"], -1 if arc["target"] is None else arc["target"],
        arc["kind"], tuple(arc["source_region"]),
        tuple(arc["target_region"])))
    for index, arc in enumerate(arcs, 1):
        target = "exit" if arc["target"] is None else str(arc["target"])
        arc["id"] = f"B{index}:{arc['kind']}@{arc['source']}->{target}"
    return {"supported": True, "approximate": True, "arcs": arcs,
            "branches_total": len(arcs), "truncated": collector.truncated,
            "omitted": dict(sorted(collector.omitted.items())), "error": ""}

def _arc_covered_by_runtime(arc: dict, by_target: dict[int, set[int]]) -> bool:
    source_region = arc.get("source_region") or []
    for target in arc.get("target_region") or []:
        prevs = by_target.get(target)
        if prevs and any(src in prevs for src in source_region):
            return True
    return False

def _arc_covered_by_lines(arc: dict, executed: set[int]) -> bool:
    source_region = arc.get("source_region") or []
    target_region = arc.get("target_region") or []
    if not target_region:
        return False
    if not any(src in executed for src in source_region):
        return False
    return any(target in executed for target in target_region)

def _unsupported_branch(error: str, *, total: int = 0,
                        mode: str = "unsupported") -> dict:
    return {"supported": False, "approximate": True, "mode": mode,
            "branches_total": total, "branches_covered": 0,
            "branch_ratio": None, "branch_target_reached": False,
            "uncovered": [], "truncated": False, "error": error}

def branch_coverage_from_source(source: object, *,
                                executed_lines: object = None,
                                trace_events: object = None,
                                filename: str = "<target>") -> dict:
    """Branch/arc coverage for target source.
    ``trace_events`` (iterable of ``(prev_line, line)``) selects arc mode.
    If absent, ``executed_lines`` selects an approximate line-only fallback.
    Invalid/unparseable/missing runtime inputs fail via ``supported=False``.
    """
    static = static_branch_arcs(source, filename=filename)
    if not static["supported"]:
        out = _unsupported_branch(static["error"])
        out["truncated"] = bool(static.get("truncated"))
        return out
    arcs = static["arcs"]
    total = len(arcs)
    if trace_events is not None:
        if (isinstance(trace_events, (str, bytes, bytearray, Mapping))
                or not isinstance(trace_events, Iterable)):
            return _unsupported_branch("invalid trace events", total=total)
        runtime_arcs = extract_arcs_from_trace_events(trace_events)
        by_target: dict[int, set[int]] = {}
        for prev, line in runtime_arcs:
            by_target.setdefault(line, set()).add(prev)
        covered_ids = [arc["id"] for arc in arcs
                       if _arc_covered_by_runtime(arc, by_target)]
        mode, approximate = "arc", False
    elif executed_lines is not None:
        executed = _coerce_line_set(executed_lines)
        if executed is None:
            return _unsupported_branch("invalid executed lines", total=total)
        covered_ids = [arc["id"] for arc in arcs
                       if _arc_covered_by_lines(arc, executed)]
        mode, approximate = "line_fallback", True
    else:
        out = _unsupported_branch("no runtime coverage data", total=total,
                                  mode="missing_runtime")
        out["uncovered"] = [arc["id"] for arc in arcs]
        return out
    covered_set = set(covered_ids)
    covered = len(covered_ids)
    return {"supported": True, "approximate": approximate, "mode": mode,
            "branches_total": total, "branches_covered": covered,
            "branch_ratio": round(covered / total, 3) if total else None,
            "branch_target_reached": covered > 0,
            "uncovered": [arc["id"] for arc in arcs
                          if arc["id"] not in covered_set],
            "truncated": bool(static.get("truncated")), "error": ""}

def branch_coverage_of_file(path: object, *,
                            executed_lines: object = None,
                            trace_events: object = None) -> dict:
    """Branch/arc coverage for a target file path."""
    text, error = _read_source_file(path)
    if text is None:
        return _unsupported_branch(error)
    return branch_coverage_from_source(
        text, executed_lines=executed_lines, trace_events=trace_events,
        filename=str(path))

# ---------------------------------------------------------------------------
# Target union collection / executed-line map merging
# ---------------------------------------------------------------------------
def _ref_list(value: object, *, mapping_keys: bool = False) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        if value.strip():
            out.append(value.strip())
    elif isinstance(value, Mapping):
        if mapping_keys:
            for key in sorted(value.keys(), key=str):
                if isinstance(key, str) and key.strip():
                    out.append(key.strip())
        else:
            for key in ("path", "file", "target", "module",
                        "module_path", "source_file"):
                item = value.get(key)
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
    elif isinstance(value, (list, tuple)):
        for item in value:
            out.extend(_ref_list(item, mapping_keys=mapping_keys))
    elif isinstance(value, (set, frozenset)):
        for item in sorted(value, key=str):
            out.extend(_ref_list(item, mapping_keys=mapping_keys))
    return out

def _workspace_root(workspace: object) -> Path | None:
    try:
        root = Path(workspace)  # type: ignore[arg-type]
        if not root.is_dir():
            return None
        return root.resolve()
    except _FILE_ERRORS:
        return None

def _within_workspace(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, ValueError):
        return False

def _target_mod_part(ref: str) -> str:
    raw = ref.strip().replace("\\", "/")
    if not raw:
        return ""
    drive, tail = os.path.splitdrive(raw)
    if ":" in tail:
        tail = tail.split(":", 1)[0]
    return (drive + tail).strip()

def _resolve_target_ref(ref: object, root: Path, *,
                        allow_missing: bool) -> Path | None:
    if not isinstance(ref, str):
        return None
    mod = _target_mod_part(ref)
    if not mod:
        return None
    mod_clean = mod.replace("\\", "/")
    if mod_clean.endswith(".py"):
        candidates = [Path(mod_clean)]
    elif "/" in mod_clean:
        candidates = [Path(mod_clean), Path(mod_clean + ".py")]
    else:
        rel = mod_clean.replace(".", "/")
        candidates = [Path(rel + ".py"), Path(rel) / "__init__.py"]
    resolved_candidates: list[Path] = []
    for candidate in candidates:
        full = candidate if candidate.is_absolute() else root / candidate
        try:
            resolved = full.resolve()
        except OSError:
            continue
        if not _within_workspace(resolved, root):
            continue
        resolved_candidates.append(resolved)
        if resolved.is_file() and resolved.suffix == ".py":
            return resolved
    if not allow_missing or not resolved_candidates:
        return None
    expected = resolved_candidates[0]
    if expected.suffix != ".py":
        expected = expected.with_name(expected.name + ".py")
    return expected if _within_workspace(expected, root) else None

def _contract_refs(contract: object) -> list[str]:
    if not isinstance(contract, Mapping):
        return []
    refs: list[str] = []
    refs.extend(_ref_list(contract.get("required_files"), mapping_keys=True))
    refs.extend(_ref_list(contract.get("files"), mapping_keys=True))
    for key in ("targets", "target", "public_targets", "public_files",
                "impl_files", "modules"):
        refs.extend(_ref_list(contract.get(key)))
    exports = contract.get("exports")
    if isinstance(exports, (list, tuple)):
        for export in exports:
            if isinstance(export, Mapping):
                for key in ("file", "path", "module", "module_path",
                            "source_file", "target"):
                    item = export.get(key)
                    if isinstance(item, str) and item.strip():
                        refs.append(item.strip())
            elif isinstance(export, str):
                refs.extend(_ref_list(export))
    return refs[:MAX_TARGET_REFS]

def _invariant_ref_pairs(invariants: object) -> list[tuple[str, bool]]:
    items: list[Mapping] = []
    if isinstance(invariants, Mapping):
        items = [invariants]
    elif isinstance(invariants, (list, tuple)):
        items = [inv for inv in invariants if isinstance(inv, Mapping)]
    pairs: list[tuple[str, bool]] = []
    for inv in items:
        target = inv.get("target")
        if isinstance(target, str) and target.strip():
            pairs.append((target.strip(), True))
        for key in ("targets", "files", "required_files"):
            pairs.extend((ref, True) for ref in _ref_list(inv.get(key)))
        pairs.extend((ref, False) for ref in _ref_list(inv.get("covers")))
        if len(pairs) >= MAX_TARGET_REFS:
            break
    return pairs[:MAX_TARGET_REFS]

def collect_target_files(*, workspace: object, contract: object = None,
                         invariants: object = None,
                         workspace_paths: object = None,
                         extra_targets: object = None) -> list[Path]:
    """Collect required public target files from generic metadata/paths.
    Sources: explicit ``workspace_paths``/``extra_targets``, contract
    ``required_files``/``files``/``targets``/``exports``/``modules``, and
    invariant ``target``/``targets``/``files``/``required_files`` plus
    existing-file ``covers`` references.  Paths escaping the workspace are
    ignored; explicitly referenced missing files are retained so callers can
    report them fail-closed.  Returned paths are absolute, deduped, sorted.
    """
    root = _workspace_root(workspace)
    if root is None:
        return []
    pairs: list[tuple[str, bool]] = []
    pairs.extend((ref, True) for ref in _ref_list(workspace_paths))
    pairs.extend((ref, True) for ref in _ref_list(extra_targets))
    pairs.extend((ref, True) for ref in _contract_refs(contract))
    pairs.extend(_invariant_ref_pairs(invariants))
    resolved: dict[str, Path] = {}
    for ref, allow_missing in pairs[:MAX_TARGET_REFS]:
        path = _resolve_target_ref(ref, root, allow_missing=allow_missing)
        if path is not None:
            resolved[str(path)] = path
    return sorted(resolved.values(), key=lambda p: _rel_posix(p, root))

def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()

def _normalize_exec_key(fname: object, workspace: Path | None) -> str | None:
    if not isinstance(fname, (str, os.PathLike)):
        return None
    raw = os.fspath(fname)
    if not raw:
        return None
    path = Path(raw)
    if workspace is None:
        if path.is_absolute():
            try:
                return str(path.resolve())
            except OSError:
                return raw
        return raw
    if not path.is_absolute():
        path = workspace / path
    try:
        return str(path.resolve())
    except OSError:
        return str(path)

def merge_executed_maps(maps: object, *,
                        workspace: object = None) -> dict[str, list[int]]:
    """Merge multiple executed-line maps into sorted per-file line lists."""
    if maps is None:
        return {}
    if isinstance(maps, Mapping):
        iterable: list = [maps]
    elif isinstance(maps, Iterable) and not isinstance(
            maps, (str, bytes, bytearray)):
        iterable = list(maps)
    else:
        return {}
    root = None
    if workspace is not None:
        try:
            root = Path(workspace).resolve()  # type: ignore[arg-type]
        except _FILE_ERRORS:
            root = None
    merged: dict[str, set[int]] = {}
    for mapping in iterable:
        if not isinstance(mapping, Mapping):
            continue
        for fname, lines in mapping.items():
            key = _normalize_exec_key(fname, root)
            hit = _coerce_line_set(lines)
            if key is None or hit is None:
                continue
            merged.setdefault(key, set()).update(hit)
    return {key: sorted(merged[key]) for key in sorted(merged)}

def _merge_executed_resolved(executed_maps: object, root: Path
                             ) -> tuple[dict[Path, set[int]], list[str]]:
    errors: list[str] = []
    if executed_maps is None:
        return {}, errors
    if isinstance(executed_maps, Mapping):
        seq: list = [executed_maps]
    elif isinstance(executed_maps, Iterable) and not isinstance(
            executed_maps, (str, bytes, bytearray)):
        seq = list(executed_maps)
    else:
        return {}, ["invalid executed maps"]
    merged: dict[Path, set[int]] = {}
    for mapping in seq:
        if not isinstance(mapping, Mapping):
            errors.append("invalid executed map entry")
            continue
        for fname, lines in mapping.items():
            if not isinstance(fname, (str, os.PathLike)):
                errors.append("invalid executed filename")
                continue
            raw = os.fspath(fname)
            if not raw:
                errors.append("empty executed filename")
                continue
            path = Path(raw)
            if not path.is_absolute():
                path = root / path
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            hit = _coerce_line_set(lines)
            if hit is None:
                errors.append(f"invalid executed lines for {raw}")
                continue
            merged.setdefault(resolved, set()).update(hit)
    return merged, errors

def coverage_union(targets: object, executed_maps: object, *,
                   workspace: object = None) -> dict:
    """Per-target body coverage and union across required target files.
    Merges any number of executed-line maps and computes body-line metrics per
    target.  ``all_targets_reached`` is true only when at least one target was
    collected and every target parsed with executable body lines and nonzero
    covered body lines.  Missing/unparseable targets are surfaced in
    ``missing_targets``/``errors`` and force ``all_targets_reached`` false.
    """
    root = None
    if workspace is not None:
        try:
            candidate = Path(workspace)  # type: ignore[arg-type]
            root = candidate.resolve() if candidate.is_dir() else candidate
        except _FILE_ERRORS:
            root = None
    if root is None:
        root = Path.cwd().resolve()
    raw_targets: list[Path] = []
    if isinstance(targets, (str, os.PathLike)):
        targets = [targets]
    if isinstance(targets, Iterable) and not isinstance(
            targets, (bytes, bytearray)):
        for item in targets:
            if isinstance(item, (str, os.PathLike)):
                path = Path(os.fspath(item))
                if not path.is_absolute():
                    path = root / path
                try:
                    path = path.resolve()
                except OSError:
                    pass
                raw_targets.append(path)
    unique_targets = sorted({path: None for path in raw_targets}.keys(),
                            key=lambda p: _rel_posix(p, root))
    executed, run_errors = _merge_executed_resolved(executed_maps, root)
    files: dict[str, dict] = {}
    missing_targets: list[str] = []
    errors = list(run_errors)
    total_exec = total_cov = targets_measured = targets_reached = 0
    for path in unique_targets:
        rel = _rel_posix(path, root)
        text, error = _read_source_file(path)
        if text is None:
            record = {
                "supported": False, "body_executable": 0, "body_covered": 0,
                "body_ratio": None, "body_target_reached": False,
                "missing": error == "missing target file",
                "executed_line_count": len(executed.get(path, set())),
                "error": error}
            if record["missing"]:
                missing_targets.append(rel)
            errors.append(f"{rel}: {error}")
            files[rel] = record
            continue
        body = body_coverage_from_source(
            text, sorted(executed.get(path, set())), filename=str(path))
        record = {
            "supported": body["supported"],
            "body_executable": body["body_executable"],
            "body_covered": body["body_covered"],
            "body_ratio": body["body_ratio"],
            "body_target_reached": body["body_target_reached"],
            "missing": False,
            "executed_line_count": len(executed.get(path, set())),
            "error": body["error"]}
        if body["supported"]:
            targets_measured += 1
        else:
            errors.append(f"{rel}: {body['error']}")
        if record["body_target_reached"]:
            targets_reached += 1
        total_exec += record["body_executable"]
        total_cov += record["body_covered"]
        files[rel] = record
    union = {
        "body_executable": total_exec, "body_covered": total_cov,
        "body_ratio": round(total_cov / total_exec, 3) if total_exec else None,
        "body_target_reached": total_cov > 0,
        "targets_total": len(unique_targets),
        "targets_measured": targets_measured,
        "targets_reached": targets_reached}
    all_targets_reached = bool(files) and all(
        record["body_target_reached"] for record in files.values())
    return {
        "targets": sorted(files.keys()), "files": files, "union": union,
        "all_targets_reached": all_targets_reached,
        "missing_targets": sorted(missing_targets), "errors": errors}
