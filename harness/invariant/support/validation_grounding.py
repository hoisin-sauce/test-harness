"""Raises/negative-row grounding against typed public validation predicates.
For each concrete contract call inside a pytest.raises/exception context this
module enumerates parametrize and literal-loop rows (reusing the deterministic
semantics resolvers), evaluates the typed predicate domain from
``public_predicates``, and reports:
* grounded rows (the row violates an explicit public predicate) silently;
* blocking ``ungrounded_exception_row`` / ``invented_invalid_input_bound``
  when every supplied argument satisfies a fully modeled public domain and no
  documented rejection clause applies;
* bounded advisory ``ambiguous_validation_contract`` warnings when the domain
  is partially modeled or prose is unparsed (never blocking on guesses).
Dynamic/unresolved rows are skipped.  Findings are deduplicated and sorted.
"""
from __future__ import annotations
import ast
import re
from harness.design import contract_eval as ce
from . import constraint_model as cm
from . import contract_words as cw
from . import format_grammar as fg
from . import predicate_scope as ps
from . import public_predicates as pp
from .public_predicates import make_predicate
MAX_FINDINGS = 20
MAX_WARNINGS = 8
MAX_EVIDENCE = 100
MAX_ROWS_PER_TEST = 200
MAX_CALLS_PER_TEST = 200
MAX_GRAMMAR_CHARS = pp.MAX_GRAMMAR_CHARS
_NUM_WORD = (r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|"
             r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
             r"seventeen|eighteen|nineteen|twenty|thirty)")
_MENTION_SPECIAL = frozenset((
    "a an the is in of or to if as at be by on it no not non and for are all "
    "any can has may its").split())
_EXC_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b")
# ---------------------------------------------------------------------------
# Fixed-format grammar parser (used by public_predicates extraction)
# ---------------------------------------------------------------------------
def parse_grammar_from_text(text: str) -> str | None:
    return fg.parse_grammar_from_text(text)
# ---------------------------------------------------------------------------
# Rejection clause parsing
# ---------------------------------------------------------------------------
def _mentioned_params(text: str, param_names: list[str]) -> list[str]:
    return ps.mentioned_params(text, param_names)
def _strip_exception_prefix(text: str) -> str:
    s = pp._normalize_text(text)
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_ .]*?)\s*:\s*(.+)$", s)
    if m and (re.search(r"(?:Error|Exception|Warning)$", m.group(1))
              or re.fullmatch(r"(?:raises?|error|exception|when|if)",
                              m.group(1).strip(), re.I)):
        return m.group(2).strip()
    return s
def _normalize_aliases(text: str) -> str:
    s = re.sub(r"\blists?\s+or\s+tuples?\b|\btuples?\s+or\s+lists?\b",
               "list/tuple", text, flags=re.I)
    s = re.sub(r"\bints?\s+or\s+floats?\b|\bfloats?\s+or\s+ints?\b",
               "int/float", s, flags=re.I)
    return re.sub(r"\bstrs?\s+or\s+strings?\b", "str", s, flags=re.I)
def _consume(work: str, pattern: str) -> tuple[str, bool]:
    m = re.search(pattern, work, re.I)
    if not m:
        return work, False
    return work[:m.start()] + " " + work[m.end():], True
def _residual_tokens(work: str, param_names: list[str],
                     *, allow_format_words: bool = False) -> list[str]:
    low = str(work or "").lower()
    low = re.sub(r"(?:>=|<=|!=|==|[<>])", " relation ", low)
    return [tok for tok in cw.residual_tokens(
                low, extra_covered=param_names,
                allow_format_words=allow_format_words)
            if tok != "relation"
            and not re.search(r"(?:error|exception|warning)$", tok)]
_GENERIC_SUBJECTS = frozenset({
    "it", "its", "this", "that", "these", "those", "value", "values",
    "input", "inputs", "argument", "arguments", "arg", "args",
    "parameter", "parameters", "param", "params", "result", "results",
    "output", "outputs", "return", "returns", "item", "items",
    "element", "elements", "entry", "entries", "string", "strings",
    "text", "number", "numbers", "int", "integer", "float", "list",
    "tuple", "dict", "set", "container", "collection", "sequence",
})


def _single_param_fallback_ok(work: str, param: str) -> bool:
    p = str(param or "").lower()
    for match in re.finditer(
            r"\b([a-z_][a-z0-9_]*)\s+(?:must|should|is|are|needs?)\b",
            work, re.I):
        subject = match.group(1).lower()
        if subject != p and subject not in _GENERIC_SUBJECTS:
            return False
    return True


def _parse_rejection_subclause(sub: str, param_names: list[str],
                               context: dict):
    clause = pp._normalize_text(sub)[:pp.MAX_CLAUSE_CHARS]
    work = _normalize_aliases(_strip_exception_prefix(clause).lower())
    mentioned = _mentioned_params(work, param_names)
    if not mentioned and len(param_names) == 1 \
            and _single_param_fallback_ok(work, str(param_names[0])):
        mentioned = [str(param_names[0])]
    container_ctx = any(context.get(p, {}).get("container") for p in mentioned)
    element_scope = ""
    for pname in mentioned:
        info = context.get(pname) or {}
        if info.get("pair"):
            element_scope = "pair_endpoint"
            break
        if info.get("rows"):
            element_scope = "row_element"
            break
        if info.get("container"):
            element_scope = "element"
    preds = []
    def add(kind: str, **kw: object) -> None:
        preds.append(make_predicate(kind, clause=clause, **kw))
    def add_type(typ: str) -> None:
        if element_scope and re.search(
                r"\b(?:endpoints?|elements?|items?|values?|entries?|fields?|"
                r"members?)\b", work):
            add("container_element", types=(typ,), scope=element_scope)
        else:
            add("type", types=(typ,), allow_none=False)
    work = re.sub(r"^\s*(?:raises?|raising|when|if|otherwise|or|else)\s+",
                  "", work, count=1)
    for pat, typ in (
            (r"\bnon[-\s]?str(?:ing)?s?\b", "str"),
            (r"\bnot\s+(?:an?\s+)?str(?:ing)?s?\b", "str"),
            (r"\bnon[-\s]?int(?:eger)?s?\b", "int"),
            (r"\bnot\s+(?:an?\s+)?int(?:eger)?\b", "int"),
            (r"\bnon[-\s]?floats?\b", "float"),
            (r"\bnot\s+(?:an?\s+)?float\b", "float")):
        work, found = _consume(work, pat)
        if found:
            add_type(typ)
    work, found = _consume(
        work, r"\b(?:not\s+(?:an?\s+)?(?:a\s+)?|non[-\s]?)(?:a\s+)?"
        r"list/tuple\b")
    if found:
        add("container_outer", types=("list", "tuple"))
    for typ in ("list", "tuple", "dict", "set"):
        for pat in (rf"\bnot\s+(?:an?\s+)?{typ}\b", rf"\bnon[-\s]?{typ}\b"):
            work, found = _consume(work, pat)
            if found:
                add("container_outer", types=(typ,))
                break
    for pat in (r"\(\s*not\s+bool\s*\)", r"\bnot\s+(?:a\s+)?bool\b",
                r"\bbools?\s+(?:are\s+|is\s+)?(?:rejected|excluded|"
                r"disallowed|not\s+allowed|not\s+permitted|invalid)\b",
                r"\bis\s+bool\b", r"\bnon[-\s]?bool\b"):
        work, found = _consume(work, pat)
        if found:
            add("not_bool")
    if re.search(r"\b(?:empty|blank)\b", work) and not re.search(
            r"\b(?:empty|blank)\b[^,;]{0,20}\b(?:allowed|ok|valid|permitted)\b",
            work):
        explicit_container_empty = bool(re.search(
            r"\bnon[-\s]?empty\s+(?:list|tuple|set|dict|container|collection|"
            r"sequence)\b|\b(?:list|tuple|set|dict|container|collection|"
            r"sequence)s?\s+(?:must\s+(?:be\s+)?(?:non-empty|not\s+be\s+empty)|"
            r"(?:is|are)\s+non-empty)\b", work, re.I))
        allow_empty_pred = not container_ctx or explicit_container_empty
        if allow_empty_pred and re.search(r"\bempty\b", work):
            add("non_empty")
        if allow_empty_pred and re.search(r"\bblank\b", work):
            add("non_empty")
            add("not_blank")
        work = re.sub(r"\b(?:non[-\s]?empty|empty|non[-\s]?blank|blank)\b",
                      " ", work)
    length_specs = (
        (rf"\bnot\s+exactly\s+({_NUM_WORD})\s+(?:ascii\s+)?"
         r"(?:characters?|chars?|digits?|letters?)\b", "length_exact"),
        (rf"\b(?:longer|more|greater)\s+than\s+({_NUM_WORD})\s+"
         r"(?:ascii\s+)?(?:characters?|chars?|digits?|letters?)\b",
         "length_max"),
        (rf"\b(?:shorter|less|fewer)\s+than\s+({_NUM_WORD})\s+"
         r"(?:ascii\s+)?(?:characters?|chars?|digits?|letters?)\b",
         "length_min"),
        (rf"\b(?:maximum(?:\s+of)?|at\s+most|no\s+more\s+than)\s+"
         rf"({_NUM_WORD})\s+(?:ascii\s+)?(?:characters?|chars?|digits?|"
         r"letters?)\b", "length_max"),
        (rf"\b(?:minimum(?:\s+of)?|at\s+least|no\s+(?:fewer|less)\s+than)\s+"
         rf"({_NUM_WORD})\s+(?:ascii\s+)?(?:characters?|chars?|digits?|"
         r"letters?)\b", "length_min"))
    for pat, kind in length_specs:
        while True:
            m = re.search(pat, work, re.I)
            if not m:
                break
            num = pp._parse_number_token(m.group(1))
            if num is not None:
                add(kind, value=int(num))
            work = work[:m.start()] + " " + work[m.end():]
    has_grammar = bool(context.get("_has_grammar"))
    for pat, charset in (
            (r"\bnon[-\s]?ascii[-\s]?digit(?:s)?\b", "ascii_digits"),
            (r"\bnon[-\s]?ascii[-\s]?(?:alphanumeric|alnum)\b",
             "ascii_alnum"),
            (r"\bnon[-\s]?ascii[-\s]?letter(?:s)?\b", "ascii_letters"),
            (r"\bnot\s+ascii[-\s]?digit(?:s)?\b", "ascii_digits"),
            (r"\bnot\s+ascii[-\s]?(?:alphanumeric|alnum)\b", "ascii_alnum"),
            (r"\bnot\s+(?:ascii\s+)?digits?\b", "ascii_digits"),
            (r"\bnon[-\s]?digit\b", "ascii_digits")):
        while True:
            m = re.search(pat, work, re.I)
            if not m:
                break
            if not has_grammar:
                add("charset", charset=charset)
            work = work[:m.start()] + " " + work[m.end():]
    if not has_grammar and not any(p.kind == "charset" for p in preds) \
            and cm.charset_flags(work).get("alnum_only"):
        add("charset", charset="ascii_alnum")
    for pat, kind in ((r"\bleading\s+zeros?\b", "no_leading_zero"),
                      (r"\bwhitespace\b", "no_whitespace")):
        while True:
            m = re.search(pat, work, re.I)
            if not m:
                break
            add(kind)
            work = work[:m.start()] + " " + work[m.end():]
    if container_ctx and re.search(r"\bpairs?\b", work, re.I):
        m = re.search(r"\bnot\s+(?:an?\s+)?(" + _NUM_WORD + r")[-\s]element"
                      r"\s+pairs?\b|\bmalformed\s+pairs?\b|\bnot\s+pairs?\b",
                      work, re.I)
        if m:
            add("container_arity", arity=2, scope="pair")
            work = work[:m.start()] + " " + work[m.end():]
    numeric_work = re.sub(
        rf"\b(?:longer|shorter|more|less|fewer|greater)\s+than\s+"
        rf"{_NUM_WORD}\s+(?:characters?|chars?|digits?|letters?)\b", " ",
        work, flags=re.I)
    if not re.search(r"\b(?:characters?|chars?)\b", numeric_work):
        for op, bound in cm.numeric_bounds(numeric_work):
            kind = "numeric_min" if op in (">=", ">") else "numeric_max"
            add(kind, bound=float(bound), inclusive=(op in (">=", "<=")))
        work = re.sub(
            r"\b(?:outside|in|within)?\s*(?:inclusive\s+)?(?:range\s+)?"
            r"-?\d+(?:\.\d+)?\s*(?:\.\.|to)\s*-?\d+(?:\.\d+)?", " ", work)
        work = re.sub(r"\bbetween\s+-?\d+(?:\.\d+)?\s+and\s+-?\d+"
                      r"(?:\.\d+)?\b", " ", work)
        for pat, kind in (
                (r"\b(?:greater|more)\s+than\s+(\d+(?:\.\d+)?)\b",
                 "numeric_max"),
                (r"\babove\s+(\d+(?:\.\d+)?)\b", "numeric_max"),
                (r"\b(?:less|fewer)\s+than\s+(\d+(?:\.\d+)?)\b",
                 "numeric_min"),
                (r"\bbelow\s+(\d+(?:\.\d+)?)\b", "numeric_min")):
            while True:
                m = re.search(pat, work, re.I)
                if not m:
                    break
                add(kind, bound=float(m.group(1)), inclusive=True)
                work = work[:m.start()] + " " + work[m.end():]
        if re.search(r"\bzero\s+or\s+negative\b|\bnegative\s+or\s+zero\b|"
                     r"\bzero\s+and\s+negative\b", work, re.I):
            add("numeric_min", bound=1.0, inclusive=True)
            work = re.sub(r"\bzero\s+or\s+negative\b|\bnegative\s+or\s+zero\b|"
                          r"\bzero\s+and\s+negative\b", " ", work, flags=re.I)
        if re.search(r"\bnegative\b", work, re.I):
            add("numeric_min", bound=0.0, inclusive=True)
            work = re.sub(r"\bnegative\b", " ", work, flags=re.I)
        if re.search(r"\bnon[-\s]?positive\b", work, re.I):
            add("numeric_max", bound=0.0, inclusive=True)
            work = re.sub(r"\bnon[-\s]?positive\b", " ", work, flags=re.I)
        work = re.sub(r"(?:>=|<=|>|<)\s*-?\d+(?:\.\d+)?", " ", work)
    residual = _residual_tokens(
        work, param_names, allow_format_words=has_grammar)
    return preds, bool(residual), tuple(residual), mentioned
def parse_rejection_clause(text: str, param_names: list[str], context: dict,
                           exception_names: tuple[str, ...] = (),
                           source: str = "") -> pp.RejectionClause:
    raw = pp._normalize_text(text)
    if not raw:
        return pp.RejectionClause(text="", exception_names=exception_names,
                                  source=source)
    body = _strip_exception_prefix(raw)
    names = list(exception_names)
    for match in _EXC_RE.finditer(raw):
        if match.group(1) not in names:
            names.append(match.group(1))
    protected = ps.protect_param_coordinators(
        _normalize_aliases(body), param_names)
    parts = [p.strip() for p in re.split(
        r"[,;]+|\s+or\s+", protected) if p.strip()]
    scopes = [scope for part in parts
              for scope in ps.split_parameter_scopes(part, param_names)]
    predicates: list[pp.Predicate] = []
    unparsed = False
    residual: list[str] = []
    for part in scopes:
        preds, bad, res, mentioned = _parse_rejection_subclause(
            part, param_names, context)
        targets = mentioned or ([] if len(param_names) == 1 else [""])
        for pred in preds:
            for target in targets:
                kw = {k: v for k, v in pred.params}
                predicates.append(make_predicate(
                    pred.kind, clause=pred.clause, param=str(target or ""),
                    **kw))
        if bad:
            unparsed = True
            residual.extend(res)
    deduped: list[pp.Predicate] = []
    for pred in predicates:
        if pred not in deduped:
            deduped.append(pred)
    return pp.RejectionClause(
        text=raw[:pp.MAX_CLAUSE_CHARS], exception_names=tuple(names),
        predicates=tuple(deduped), unparsed=unparsed,
        residual=tuple(dict.fromkeys(residual)), source=source)
def _entry_clause_texts(entry: dict,
                        invariants: object) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if not isinstance(entry, dict):
        return out
    for item in entry.get("raises") or []:
        parsed = ce.parse_raises_entry(item)
        if parsed.get("out_of_contract"):
            continue
        text = str(parsed.get("text") or "").strip()
        if text:
            out.append((text, "raises"))
    rej = re.compile(
        r"\b(?:raises?|raising|reject(?:s|ed|ing)?|invalid|forbidden|"
        r"must\s+be|must\s+not|requires?|otherwise|not\s+allowed|"
        r"not\s+permitted|disallow(?:s|ed)?|error|exception)\b", re.I)
    for field in ("behavior", "when", "returns"):
        value = entry.get(field)
        if not value:
            continue
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            for clause in str(item).split(";"):
                clause = clause.strip()
                if clause and rej.search(clause):
                    out.append((clause, field))
    for clause in pp.invariant_clauses_for_entry(entry, invariants):
        has_grammar_cue = bool(pp._GRAMMAR_CUE_RE.search(clause))
        if has_grammar_cue and parse_grammar_from_text(clause):
            out.append((clause, "invariant-grammar"))
        elif has_grammar_cue:
            out.append((clause, "invariant-grammar"))
            if rej.search(clause):
                out.append((clause, "invariant"))
        elif rej.search(clause):
            out.append((clause, "invariant"))
    return out
def _param_context(raw: str) -> dict:
    types, _ = pp._primary_type_info(raw)
    ptype = types[0] if types else ""
    schema = cm.container_schema(raw) if ptype in (
        "list", "tuple", "set", "dict") else {}
    return {"container": ptype in ("list", "tuple", "set", "dict"),
            "pair": bool(schema.get("pair")),
            "rows": bool(schema.get("rows")), "ptype": ptype}
def _pred_key(pred: pp.Predicate) -> tuple: return (pred.kind, pred.params, pred.param)
def _entry_param_formats(entry: dict, param_names: list[str]) -> dict:
    out: dict = {}
    for key in ("parameter_formats", "param_formats", "formats",
                "format_specs", "format", "grammar", "patterns",
                "regexes"):
        value = entry.get(key)
        if isinstance(value, dict):
            for name, spec in value.items():
                if str(name) in param_names:
                    out[str(name)] = spec
    return out
def extract_validation_domain(entry: dict,
                              invariants: object = None) -> pp.ValidationDomain:
    if not isinstance(entry, dict):
        return pp.ValidationDomain(symbol="",
                                   unparsed=("missing contract entry",))
    symbol = str(entry.get("symbol") or "").strip()
    params_raw = entry.get("parameters")
    descriptors: dict = {}
    if isinstance(params_raw, dict):
        descriptors = {str(k): v for k, v in params_raw.items()}
    elif isinstance(params_raw, (list, tuple)):
        for item in params_raw:
            if isinstance(item, dict) and item.get("name"):
                descriptors[str(item["name"])] = item
    param_names = [str(k) for k in descriptors.keys()]
    if not param_names and entry.get("signature"):
        try:
            info = ce.signature_info(str(entry.get("signature")))
            param_names = [
                str(p.get("name")) for p in info.get("params") or []
                if p.get("name") and p.get("kind") in (
                    "positional", "positional-only", "keyword-only")]
        except ValueError:
            param_names = []
    clauses_text = _entry_clause_texts(entry, invariants)
    raw_clauses = [text for text, src in clauses_text
                   if src != "invariant-grammar"]
    invariant_grammar = [text for text, src in clauses_text
                         if src == "invariant-grammar"]
    param_formats = _entry_param_formats(entry, param_names)
    base_domains = [pp.extract_param_domain(
        name, descriptors.get(name, ""),
        format_spec=param_formats.get(name)) for name in param_names]
    context: dict = {"_has_grammar": False}
    for pd in base_domains:
        context[pd.param] = _param_context(
            pp.descriptor_text(descriptors.get(pd.param, "")))
        if any(p.kind == "fixed_format" for p in pd.predicates):
            context["_has_grammar"] = True
    inv_extra: dict[str, list[pp.Predicate]] = {}
    inv_unmodeled: dict[str, list[str]] = {}
    for text in invariant_grammar:
        mentioned = _mentioned_params(text, param_names)
        if not mentioned and len(param_names) == 1 \
                and _single_param_fallback_ok(text.lower(),
                                              str(param_names[0])):
            mentioned = [param_names[0]]
        if len(mentioned) != 1:
            continue
        rx = parse_grammar_from_text(text)
        if rx:
            inv_extra.setdefault(mentioned[0], []).append(make_predicate(
                "fixed_format", clause=text[:pp.MAX_CLAUSE_CHARS],
                param=mentioned[0], pattern=rx,
                bounded=fg.pattern_is_bounded(rx)))
            context["_has_grammar"] = True
        else:
            inv_unmodeled.setdefault(mentioned[0], []).append(
                "unparsed invariant grammar/format phrase")
    rejection_clauses: list[pp.RejectionClause] = []
    exception_names: list[str] = []
    for item in entry.get("raises") or []:
        parsed = ce.parse_raises_entry(item)
        if parsed.get("out_of_contract"):
            continue
        for name in parsed.get("names") or []:
            if str(name) not in exception_names:
                exception_names.append(str(name))
    for text in raw_clauses:
        rc = parse_rejection_clause(text, param_names, context)
        rejection_clauses.append(rc)
        for name in rc.exception_names:
            if name not in exception_names:
                exception_names.append(name)
    for name in param_names:
        for seg in pp._descriptor_segments(
                pp.descriptor_text(descriptors.get(name, ""))):
            for clause in seg.split(","):
                clause = clause.strip()
                if clause and re.search(
                        r"\b(?:raises?|reject(?:s|ed)?|otherwise)\b",
                        clause, re.I):
                    rejection_clauses.append(parse_rejection_clause(
                        clause, [name], context, source="descriptor"))
    deduped_clauses: list[pp.RejectionClause] = []
    seen_clauses: set[tuple] = set()
    for rc in rejection_clauses:
        key = (rc.text, rc.exception_names, rc.unparsed)
        if key not in seen_clauses:
            seen_clauses.add(key)
            deduped_clauses.append(rc)
    shared: list[pp.Predicate] = []
    params_out: list[tuple[str, pp.ParamDomain]] = []
    unparsed_domain: list[str] = []
    for rc in deduped_clauses:
        if rc.unparsed:
            unparsed_domain.append(
                f"unparsed rejection clause {rc.text!r} "
                f"(residual: {', '.join(rc.residual[:4])})")
    for base in base_domains:
        name = base.param
        preds = list(base.predicates)
        seen_preds = {_pred_key(p) for p in preds}
        for extra in inv_extra.get(name, []):
            if _pred_key(extra) not in seen_preds:
                seen_preds.add(_pred_key(extra))
                preds.append(extra)
        for rc in deduped_clauses:
            for pred in rc.predicates:
                if pred.param == name:
                    if _pred_key(pred) not in seen_preds:
                        seen_preds.add(_pred_key(pred))
                        preds.append(pred)
                elif pred.param == "" and all(
                        _pred_key(pred) != _pred_key(p)
                        for p in shared):
                    shared.append(pred)
        descriptor_unmodeled = list(base.unmodeled) + list(
            inv_unmodeled.get(name, []))
        explicit_rejection = any(
            p.param in (name, "")
            for rc in deduped_clauses for p in rc.predicates)
        modeled = bool((any(pp._is_substantive(p) for p in preds)
                        or explicit_rejection) and not descriptor_unmodeled)
        params_out.append((name, pp.ParamDomain(
            param=name, predicates=tuple(preds), modeled=modeled,
            unmodeled=tuple(dict.fromkeys(descriptor_unmodeled)),
            sources=base.sources)))
    return pp.ValidationDomain(
        symbol=symbol, exception_names=tuple(exception_names),
        params=tuple(params_out), shared_predicates=tuple(shared),
        rejection_clauses=tuple(deduped_clauses),
        unparsed=tuple(dict.fromkeys(unparsed_domain)),
        sources=tuple(sorted({src for _t, src in clauses_text}
                             | ({"parameters"} if descriptors else set()))))
def extract_validation_domains(contract: object,
                               invariants: object = None
                               ) -> dict[str, pp.ValidationDomain]:
    out: dict[str, pp.ValidationDomain] = {}
    if not isinstance(contract, dict):
        return out
    entries = contract.get("exports")
    if isinstance(entries, (list, tuple)):
        for entry in entries:
            if isinstance(entry, dict) and entry.get("symbol"):
                out[str(entry["symbol"])] = extract_validation_domain(
                    entry, invariants)
    return out
# ---------------------------------------------------------------------------
# Row enumeration and grounding
# ---------------------------------------------------------------------------
def _safe(value: object) -> object: return pp._json_safe(value)
def _local_literal_assignments(fn: ast.AST) -> dict[str, object]:
    counts: dict[str, int] = {}
    values: dict[str, object] = {}
    for stmt in getattr(fn, "body", []):
        targets: list[tuple[ast.AST, ast.AST | None]] = []
        if isinstance(stmt, ast.Assign):
            targets.extend((t, stmt.value) for t in stmt.targets)
        elif isinstance(stmt, ast.AnnAssign):
            targets.append((stmt.target, stmt.value))
        for target, value in targets:
            if not isinstance(target, ast.Name):
                continue
            counts[target.id] = counts.get(target.id, 0) + 1
            if value is not None:
                try:
                    values[target.id] = ast.literal_eval(value)
                except (ValueError, TypeError, SyntaxError, MemoryError,
                        RecursionError):
                    continue
    return {k: v for k, v in values.items() if counts.get(k) == 1}
def _test_functions(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test_"):
            yield node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and item.name.startswith("test_"):
                    yield item
def _call_source(call: ast.Call) -> str:
    try:
        return ast.unparse(call)[:180]
    except (ValueError, TypeError):
        fn = call.func
        return (fn.id if isinstance(fn, ast.Name) else
                getattr(fn, "attr", "call"))
def _iter_raises_observations(tests: object, contract: dict, stats: dict,
                              max_calls: int, max_rows: int):
    ds_error = False
    try:
        from . import deterministic_semantics as ds
    except ImportError:
        ds_error = True
    if ds_error:
        return
    for test in tests or []:
        if not isinstance(test, dict):
            continue
        stats["tests_scanned"] += 1
        name = str(test.get("name") or "test")
        try:
            tree = ast.parse(str(test.get("code") or ""))
        except SyntaxError:
            stats["parse_errors"] += 1
            continue
        try:
            constants = ds._module_literal_constants(tree)
        except (AttributeError, TypeError):
            stats["resolver_unavailable"] += 1
            continue
        parent_map = ds._parents(tree)
        for fn in _test_functions(tree):
            try:
                mapping, module_alias = ds._import_map(tree, contract, fn)
                if not mapping and not module_alias:
                    continue
                fn_args = [a.arg for a in list(fn.args.posonlyargs)
                           + list(fn.args.args) + list(fn.args.kwonlyargs)]
                if fn.args.vararg:
                    fn_args.append(fn.args.vararg.arg)
                if fn.args.kwarg:
                    fn_args.append(fn.args.kwarg.arg)
                local_bound = set(fn_args)
                for node in ast.walk(fn):
                    if isinstance(node, (ast.FunctionDef,
                                         ast.AsyncFunctionDef,
                                         ast.ClassDef)) and node is not fn:
                        local_bound.add(node.name)
                    elif isinstance(node, ast.Assign):
                        for target in node.targets:
                            local_bound.update(ds._target_names(target))
                    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                        local_bound.update(ds._target_names(node.target))
                    elif isinstance(node, (ast.For, ast.AsyncFor)):
                        local_bound.update(ds._target_names(node.target))
                local_literals = _local_literal_assignments(fn)
                rebound = ds._rebound_names(fn) & set(fn_args)
                param_envs = [
                    {**local_literals,
                     **{k: v for k, v in env.items() if k not in rebound}}
                    for env in ds._parametrize_envs(fn, constants)
                ] or [local_literals]
                loop_env_map = ds._loop_env_map(fn)
            except (AttributeError, TypeError):
                stats["resolver_unavailable"] += 1
                continue
            calls_here = 0
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                if isinstance(func, ast.Name) and func.id in local_bound:
                    continue
                cur = call
                nested = False
                while cur in parent_map:
                    cur = parent_map[cur]
                    if cur is fn:
                        break
                    if isinstance(cur, (ast.FunctionDef,
                                        ast.AsyncFunctionDef, ast.ClassDef)):
                        nested = True
                        break
                if nested:
                    continue
                try:
                    entry = ds._call_entry(call, mapping, module_alias, contract)
                    if entry is None:
                        continue
                    stats["contract_calls"] += 1
                    if not ds._in_raises_context(call, parent_map):
                        stats["non_raises_calls"] += 1
                        continue
                except (AttributeError, TypeError):
                    stats["resolver_unavailable"] += 1
                    continue
                stats["raises_calls"] += 1
                calls_here += 1
                if calls_here > max_calls:
                    stats["calls_truncated"] += 1
                    break
                source = _call_source(call)
                line = int(getattr(call, "lineno", 0) or 0)
                try:
                    envs = ds._envs_for_call(
                        call, fn, parent_map, param_envs, loop_env_map)
                except (AttributeError, TypeError):
                    stats["resolver_unavailable"] += 1
                    continue
                rows_here = 0
                for row_index, env in enumerate(envs):
                    try:
                        if ds._guard_prunes_call(call, fn, parent_map, env):
                            continue
                        bound = ds._bind_values(
                            entry, call.args, call.keywords, env)
                    except (AttributeError, TypeError):
                        stats["resolver_unavailable"] += 1
                        continue
                    rows_here += 1
                    if rows_here > max_rows:
                        stats["rows_truncated"] += 1
                        break
                    yield {"test": name, "call": source, "line": line,
                           "entry": entry, "bound": bound,
                           "row_index": row_index}
def _row_values(bound: dict) -> dict: return {str(k): _safe(v) for k, (v, ok) in bound.items() if ok}
def _row_fingerprint(bound: dict) -> str: return repr(sorted((str(k), repr(_safe(v))) for k, (v, ok) in bound.items() if ok))
def _evaluate_row(domain: pp.ValidationDomain, bound: dict) -> dict:
    violations: list[dict] = []
    undecidable: list[dict] = []
    satisfied: list[dict] = []
    partial: list[str] = []
    for param, (value, ok) in bound.items():
        pd = domain.param(param)
        if pd is None:
            partial.append(f"parameter {param!r} has no public descriptor")
        else:
            if not pd.modeled:
                partial.append(f"parameter {param!r} domain is not fully modeled")
            for reason in pd.unmodeled:
                partial.append(f"parameter {param!r}: {reason}")
        preds = domain.predicates_for(param) if pd is not None else tuple(
            domain.shared_predicates)
        if not preds:
            continue
        try:
            detail = pp.evaluate_value(preds, value)
        except (TypeError, ValueError):
            partial.append(f"parameter {param!r} predicate evaluation failed")
            continue
        for item in detail.get("results") or []:
            record = {"param": param, "value": _safe(value),
                      "predicate": item.get("predicate"),
                      "rendered": item.get("rendered"),
                      "result": item.get("result")}
            if item.get("result") is False:
                violations.append(record)
            elif item.get("result") is None:
                undecidable.append(record)
            else:
                satisfied.append(record)
    for item in domain.unparsed:
        partial.append(item)
    partial = list(dict.fromkeys(partial))
    if violations:
        status = "grounded"
    elif partial or undecidable:
        status = "ambiguous"
    else:
        status = "ungrounded"
    return {"status": status, "violations": violations,
            "undecidable": undecidable, "satisfied": satisfied,
            "partial": partial}
def _invented_bound_case(domain: pp.ValidationDomain, bound: dict) -> bool:
    for param, (value, ok) in bound.items():
        if not ok or not isinstance(value, (str, bytes)):
            continue
        if domain.param(param) is None:
            continue
        preds = domain.predicates_for(param)
        kinds = {p.kind for p in preds}
        if kinds & {"length_max", "length_exact"}:
            continue
        grammar = [p for p in preds if p.kind == "fixed_format"]
        if grammar and any(bool(p.get("bounded")) for p in grammar):
            continue
        if kinds & {"fixed_format", "charset", "non_empty", "not_blank",
                    "length_min", "no_whitespace", "no_leading_zero"}:
            return True
    return False
def _clause_texts(domain: pp.ValidationDomain) -> list[str]:
    return [rc.text for rc in domain.rejection_clauses[:4] if rc.text]
def _evidence_record(obs: dict, domain: pp.ValidationDomain, verdict: dict,
                     status: str) -> dict:
    return {"test": obs["test"], "call": obs["call"], "line": obs["line"],
            "row_index": obs["row_index"], "row": _row_values(obs["bound"]),
            "status": status,
            "violated": verdict.get("violations") or [],
            "undecidable": verdict.get("undecidable") or [],
            "satisfied": verdict.get("satisfied") or [],
            "partial": verdict.get("partial") or [],
            "clauses": _clause_texts(domain)}
def _issue(test: str, rule: str, message: str, obs: dict,
           domain: pp.ValidationDomain, verdict: dict) -> dict:
    return {"test": test, "rule": rule, "message": message,
            "call": obs["call"], "line": obs["line"],
            "row_index": obs["row_index"], "row": _row_values(obs["bound"]),
            "clauses": _clause_texts(domain),
            "predicate_evidence": pp.render_predicate_evidence(
                list(verdict.get("satisfied") or [])),
            "expected_exceptions": list(domain.exception_names)}
def _cap(features: object, key: str, default: int) -> int:
    if isinstance(features, dict):
        value = features.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return default
def validation_grounding_problems(tests: list[dict],
                                  contract: object = None,
                                  invariants: object = None,
                                  features: dict | None = None) -> dict:
    """Ground concrete contract calls in raises contexts against public rules."""
    stats = {"tests_scanned": 0, "contract_calls": 0, "raises_calls": 0,
             "non_raises_calls": 0, "rows_evaluated": 0, "grounded": 0,
             "ungrounded": 0, "ambiguous": 0, "dynamic_skipped": 0,
             "parse_errors": 0, "resolver_unavailable": 0,
             "calls_truncated": 0, "rows_truncated": 0,
             "findings_truncated": 0, "warnings_truncated": 0,
             "evidence_truncated": 0}
    if isinstance(features, dict) and features.get("validation_grounding") is False:
        return {"ok": True, "blocking": [], "warnings": [], "stats": stats,
                "evidence": []}
    if not isinstance(contract, dict) or not tests:
        return {"ok": True, "blocking": [], "warnings": [], "stats": stats,
                "evidence": []}
    max_findings = _cap(features, "validation_grounding_max_findings",
                        MAX_FINDINGS)
    max_warnings = _cap(features, "validation_grounding_max_warnings",
                        MAX_WARNINGS)
    max_evidence = _cap(features, "validation_grounding_max_evidence",
                        MAX_EVIDENCE)
    max_rows = _cap(features, "validation_grounding_max_rows_per_test",
                    MAX_ROWS_PER_TEST)
    max_calls = _cap(features, "validation_grounding_max_calls_per_test",
                     MAX_CALLS_PER_TEST)
    domain_cache: dict[int, pp.ValidationDomain] = {}
    blocking: list[dict] = []
    warnings: list[dict] = []
    evidence: list[dict] = []
    seen: set[str] = set()
    for obs in _iter_raises_observations(tests, contract, stats, max_calls,
                                         max_rows):
        bound = obs["bound"]
        if not bound or any(not ok for _value, ok in bound.values()):
            stats["dynamic_skipped"] += 1
            continue
        key_id = id(obs["entry"])
        domain = domain_cache.get(key_id)
        if domain is None:
            domain = extract_validation_domain(obs["entry"], invariants)
            domain_cache[key_id] = domain
        verdict = _evaluate_row(domain, bound)
        stats["rows_evaluated"] += 1
        status = verdict["status"]
        if status == "grounded":
            stats["grounded"] += 1
        elif status == "ambiguous":
            stats["ambiguous"] += 1
        else:
            stats["ungrounded"] += 1
        record = _evidence_record(obs, domain, verdict, status)
        evidence.append(record)
        if status == "grounded":
            continue
        row_text = pp.render_value(_row_values(bound))
        if status == "ambiguous":
            rule = "ambiguous_validation_contract"
            reasons = list(verdict["partial"])
            reasons.extend(
                f"undecidable predicate {x.get('rendered')}"
                for x in verdict["undecidable"])
            reasons = list(dict.fromkeys(reasons))[:6]
            msg = (f"call {obs['call']!r} inside a pytest.raises/exception "
                   f"context for row {row_text} could not be grounded "
                   f"deterministically: {'; '.join(reasons)}; public clauses: "
                   f"{pp.render_clause_evidence(domain)}")
            dedupe = pp.stable_diagnostic_key(rule, obs["test"], obs["call"],
                                              _row_fingerprint(bound))
            if dedupe not in seen:
                seen.add(dedupe)
                issue = _issue(obs["test"], rule, msg, obs, domain, verdict)
                issue["reasons"] = reasons
                warnings.append(issue)
            continue
        rule = ("invented_invalid_input_bound"
                if _invented_bound_case(domain, bound)
                else "ungrounded_exception_row")
        msg = (f"call {obs['call']!r} inside a pytest.raises/exception context "
               f"passes row {row_text}; every supplied argument satisfies the "
               f"modeled public predicates "
               f"({pp.render_predicate_evidence(verdict['satisfied'])}) and no "
               f"documented public rejection clause authorizes rejection; "
               f"clauses: {pp.render_clause_evidence(domain)}")
        dedupe = pp.stable_diagnostic_key(rule, obs["test"], obs["call"],
                                          _row_fingerprint(bound))
        if dedupe not in seen:
            seen.add(dedupe)
            blocking.append(_issue(obs["test"], rule, msg, obs, domain,
                                   verdict))
    def sort_key(item: dict) -> tuple:
        return (str(item.get("test") or ""), int(item.get("line") or 0),
                str(item.get("call") or ""),
                repr(item.get("row")), str(item.get("rule") or ""),
                str(item.get("message") or ""))
    blocking.sort(key=sort_key)
    warnings.sort(key=sort_key)
    evidence.sort(key=lambda item: (
        str(item.get("test") or ""), int(item.get("line") or 0),
        str(item.get("call") or ""), repr(item.get("row")),
        str(item.get("status") or "")))
    if len(blocking) > max_findings:
        stats["findings_truncated"] = len(blocking) - max_findings
        blocking = blocking[:max_findings]
    if len(warnings) > max_warnings:
        stats["warnings_truncated"] = len(warnings) - max_warnings
        warnings = warnings[:max_warnings]
    if len(evidence) > max_evidence:
        stats["evidence_truncated"] = len(evidence) - max_evidence
        evidence = evidence[:max_evidence]
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings,
            "stats": stats, "evidence": evidence}
