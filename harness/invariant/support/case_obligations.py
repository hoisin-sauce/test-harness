"""Public-only atomic case obligations derived from contract/invariant facts.

Each obligation describes a required *case family* (distinguishing default,
constraint boundary, exception class, branch class, or state transition) that
a generated test suite should exercise.  The module never reads hidden tests,
gold implementations, mutants, or evaluation results.
"""
from __future__ import annotations

import ast
import hashlib
import re

from harness.design import contract_eval as ce
from . import branch_isolation as bi
from . import constraint_model as cm
from . import gate_policy as _gp
from . import invariant_contract as ic
from . import partition_templates as _pt

MAX_OBLIGATIONS = 18


def _text(value: object) -> str:
    return str(value or "").strip()


def _words(value: object) -> str:
    return _text(value).lower()


def _slug(value: object) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _words(value)).strip("_")
    return slug[:48] or "case"


def _clauses(statement: str) -> list[str]:
    text = str(statement or "")
    parts = re.split(r"(?<=[.;])\s+|\n+|;\s*", text)
    return [p.strip() for p in parts if p.strip()]


def _param_snippet(param: str, desc: str, statement: str,
                   *, single_param: bool) -> str:
    desc = _text(desc)
    if len(param) <= 1:
        return desc
    if single_param and statement:
        return (desc + " ; " + statement) if desc else statement
    hits: list[str] = []
    pat = re.compile(rf"\b{re.escape(param)}\b", re.I)
    for clause in _clauses(statement):
        if pat.search(clause):
            hits.append(clause)
    if not hits:
        for m in re.finditer(rf"\b{re.escape(param)}\b", statement, re.I):
            start = max(0, m.start() - 40)
            end = min(len(statement), m.end() + 140)
            hits.append(statement[start:end].strip())
            break
    return (desc + " ; " + " ".join(hits)) if hits else desc


def _default_literal(text: object):
    raw = _text(text)
    if not raw or raw == "?":
        return None, False
    try:
        return ast.literal_eval(raw), True
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None, False


def _relevant_exports(contract: object, invariant: dict | None) -> list[dict]:
    if not isinstance(contract, dict):
        return []
    exports = [e for e in (contract.get("exports") or [])
               if isinstance(e, dict)]
    if not isinstance(invariant, dict):
        return exports[:6]
    target = _text(invariant.get("target"))
    target_sym = target.split(":", 1)[1] if ":" in target else target
    stmt = _text(invariant.get("statement"))
    covers = {_text(x) for x in (invariant.get("covers") or [])}
    selected: list[dict] = []
    for entry in exports:
        symbol = _text(entry.get("symbol"))
        leaf = symbol.rsplit(".", 1)[-1] if symbol else ""
        if not leaf:
            continue
        if symbol == target_sym or leaf == target_sym:
            selected.append(entry)
            continue
        if leaf in covers or symbol in covers:
            selected.append(entry)
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(leaf)}(?![A-Za-z0-9_])",
                     stmt):
            selected.append(entry)
    return selected or exports[:6]


def _entry_formula(entry: dict) -> str:
    rules = entry.get("rules") if isinstance(entry.get("rules"), dict) else {}
    return _text(rules.get("formula") or entry.get("formula") or "")


def _formula_uses_param(formula: str, param: str) -> bool:
    return bool(re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(param)}(?![A-Za-z0-9_])",
        formula or ""))


def _bounds_from(text: str) -> tuple[tuple[float, bool] | None,
                                     tuple[float, bool] | None]:
    lower: tuple[float, bool] | None = None
    upper: tuple[float, bool] | None = None
    for op, val in cm.numeric_bounds(text):
        if op == ">=":
            lower = (val, True) if lower is None else (
                (val, True) if val > lower[0] else lower)
        elif op == ">":
            lower = (val, False) if lower is None else (
                (val, False) if val > lower[0] else lower)
        elif op == "<=":
            upper = (val, True) if upper is None else (
                (val, True) if val < upper[0] else upper)
        elif op == "<":
            upper = (val, False) if upper is None else (
                (val, False) if val < upper[0] else upper)
    return lower, upper


def _add_obligation(out: list[dict], seen: set[tuple], inv_id: str,
                    kind: str, symbol: str, parameter: str,
                    requirement: str, families: list[dict],
                    evidence: str, *, severity: str = "blocking",
                    max_items: int = MAX_OBLIGATIONS) -> None:
    if len(out) >= max(1, int(max_items)):
        return
    key = (kind, symbol, parameter, requirement[:120])
    if key in seen:
        return
    seen.add(key)
    fam_key = "+".join(
        str(f.get("family") or "") for f in families[:2] if isinstance(f, dict))
    full_key = f"{symbol}.{parameter}.{fam_key or requirement}"
    digest = hashlib.sha1(full_key.encode("utf-8")).hexdigest()[:6]
    slug = f"{_slug(full_key)[:40]}_{digest}"
    out.append({
        "id": f"case:{inv_id}:{kind}:{slug}",
        "kind": kind,
        "symbol": symbol,
        "parameter": parameter,
        "requirement": requirement[:260],
        "families": families,
        "evidence": _text(evidence)[:260],
        "severity": severity,
        "hard_blocking": _gp.is_hard_blocker({"severity": severity}),
    })


def derive_case_obligations(contract: object, invariant: dict | None,
                            *, max_items: int = MAX_OBLIGATIONS) -> list[dict]:
    """Derive atomic case obligations from public contract + invariant."""
    inv_id = _text((invariant or {}).get("id")) or "I1"
    statement = _text((invariant or {}).get("statement"))
    exports = _relevant_exports(contract, invariant)
    out: list[dict] = []
    seen: set[tuple] = set()
    cap = max(1, int(max_items))
    for entry in exports:
        if len(out) >= cap:
            break
        symbol = f"{_text(entry.get('module'))}:{_text(entry.get('symbol'))}"
        sig = _text(entry.get("signature"))
        params_raw = entry.get("parameters")
        desc_map: dict[str, str] = {}
        if isinstance(params_raw, dict):
            desc_map = {str(k): _text(v) for k, v in params_raw.items()}
        elif isinstance(params_raw, list):
            for item in params_raw:
                if isinstance(item, dict) and item.get("name"):
                    desc_map[str(item["name"])] = _text(
                        item.get("description") or item.get("desc") or "")
        param_names: list[tuple[str, dict]] = []
        if sig:
            try:
                info = ce.signature_info(sig)
                for p in info.get("params") or []:
                    if p.get("kind") in ("positional", "positional-only",
                                         "keyword-only"):
                        param_names.append((str(p.get("name")),
                                            dict(p)))
            except (ValueError, TypeError, KeyError):
                param_names = []
        if not param_names and desc_map:
            param_names = [(name, {}) for name in desc_map]
        symbol_leaf = symbol.split(":", 1)[-1]
        is_method = "." in symbol_leaf
        single_param = len(param_names) == 1 and not is_method
        formula = _entry_formula(entry)
        raises = entry.get("raises") or []
        declared_raises = ce.declared_raises_names(raises)
        common_raise_authority = any(
            name in ("ValueError", "TypeError") for name in declared_raises)
        for param, pinfo in param_names[:8]:
            if len(out) >= cap:
                break
            desc = desc_map.get(param, "")
            snippet = _param_snippet(param, desc, statement,
                                     single_param=single_param)
            combined = f"{desc} ; {snippet}"
            if cm.is_callable_description(desc):
                ptype = "callable"
            else:
                ptype = cm.primary_type(desc) or cm.primary_type(snippet)
                if not ptype:
                    ptype = cm.primary_type(combined)
            default = pinfo.get("default")
            if default is not None:
                dval, dok = _default_literal(default)
                fam = [{"family": "default_omitted", "param": param,
                        "default": dval if dok else default}]
                if formula and _formula_uses_param(formula, param):
                    fam.append({"family": "default_decisive", "param": param,
                                "default": dval if dok else default,
                                "formula": formula})
                # Only statically literal defaults can be evaluated
                # deterministically; callable/dynamic defaults remain warning
                # obligations rather than guessed cases.
                default_severity = "blocking" if dok else "warning"
                _add_obligation(
                    out, seen, inv_id, "default", symbol, param,
                    (f"call {symbol_leaf} with {param} omitted; include at "
                     f"least one input where the default affects the result"),
                    fam, snippet, severity=default_severity,
                    max_items=cap)
            if len(out) >= cap:
                break
            # Common validation exceptions authorize parameter rejection cases.
            # A custom exception authorizes them only when the parameter text
            # itself states a rejection rule (not merely an unrelated exception).
            raise_authority = common_raise_authority or bool(
                declared_raises and re.search(
                    r"\b(?:invalid|reject(?:s|ed)?|must\s+be|not\s+allowed|"
                    r"forbidden|otherwise\s+raises?)\b", desc, re.I))
            type_negative = bool(
                raise_authority or re.search(
                    r"\b(?:invalid|reject(?:s|ed)?|raises?|otherwise|"
                    r"must\s+be|not\s+allowed|forbidden)\b", desc, re.I))
            if ptype in ("int", "float") and type_negative:
                type_text = desc or snippet
                if re.search(r"\b(?:not\s+bool|bool)\b", type_text, re.I):
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        f"{param}: include a negative case passing bool "
                        f"(True/False) expecting the documented exception",
                        [{"family": "invalid_bool", "param": param,
                          "type": ptype}], snippet, max_items=cap)
                _add_obligation(
                    out, seen, inv_id, "constraint", symbol, param,
                    f"{param}: include a wrong-type negative case "
                    f"({ptype} parameter)",
                    [{"family": "invalid_type", "param": param,
                      "type": ptype}], snippet, max_items=cap)
                bound_text = desc if (
                    cm.numeric_bounds(desc)) else snippet
                lower, upper = _bounds_from(bound_text)
                if lower is not None:
                    val, inclusive = lower
                    valid_val = val if inclusive else val + 1
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include below-bound invalid value "
                         f"{'<' if inclusive else '<='} {val:g} and valid "
                         f"boundary {valid_val:g}"),
                        [{"family": "below_lower", "param": param,
                          "bound": val, "inclusive": inclusive},
                         {"family": "valid_lower", "param": param,
                          "bound": val, "inclusive": inclusive}],
                        snippet, max_items=cap)
                if upper is not None:
                    val, inclusive = upper
                    valid_val = val if inclusive else val - 1
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include above-bound invalid value "
                         f"{'>' if inclusive else '>='} {val:g} and valid "
                         f"boundary {valid_val:g}"),
                        [{"family": "above_upper", "param": param,
                          "bound": val, "inclusive": inclusive},
                         {"family": "valid_upper", "param": param,
                          "bound": val, "inclusive": inclusive}],
                        snippet, max_items=cap)
            elif ptype == "str":
                if type_negative and re.search(
                        r"\b(?:must\s+be\s+(?:a\s+|an\s+|non-empty\s+|"
                        r"nonempty\s+)*str\b|"
                        r"(?:requires?|accepts?)\s+(?:a\s+|an\s+|"
                        r"non-empty\s+|nonempty\s+)*str\b|"
                        r"\b(?:parses|takes|expects)\s+(?:a\s+)?str\b)",
                        combined, re.I):
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        f"{param}: include a negative case passing a non-str "
                        f"type expecting the documented exception",
                        [{"family": "invalid_type", "param": param,
                          "type": "str"}], snippet, max_items=cap)
                flags = cm.charset_flags(combined)
                if flags["ascii_digits_rule"]:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include a negative case with a non-ASCII "
                         f"Unicode decimal digit expecting the documented "
                         f"exception"),
                        [{"family": "non_ascii_digit", "param": param}],
                        snippet, max_items=cap)
                if flags.get("alnum_only"):
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include a negative case containing a "
                         f"disallowed character from outside the stated "
                         f"character class"),
                        [{"family": "disallowed_charset_chars",
                          "param": param}], snippet, max_items=cap)
                lengths = cm.length_constraints(combined)
                if lengths.get("exact"):
                    length = int(lengths["exact"])
                    if length > 0:
                        _add_obligation(
                            out, seen, inv_id, "constraint", symbol, param,
                            (f"{param}: include negative strings of length "
                             f"{length - 1} and {length + 1} around exact "
                             f"length {length}"),
                            [{"family": "exact_length_boundary",
                              "param": param, "length": length}], snippet,
                            max_items=cap)
                elif lengths.get("max"):
                    length = int(lengths["max"])
                    if length > 0:
                        _add_obligation(
                            out, seen, inv_id, "constraint", symbol, param,
                            (f"{param}: include a string longer than "
                             f"{length} characters expecting the documented "
                             f"exception"),
                            [{"family": "above_length", "param": param,
                              "length": length}], snippet, max_items=cap)
                nonempty_required = bool(
                    flags["nonempty_required"] or flags["empty_rejected"])
                if nonempty_required and not flags["empty_allowed"]:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        f"{param}: include an empty-string negative case",
                        [{"family": "non_empty_str", "param": param}],
                        snippet, max_items=cap)
                if flags["whitespace_rejected"]:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include leading/trailing-whitespace "
                         f"negative cases"),
                        [{"family": "whitespace_invalid",
                          "param": param}], snippet, max_items=cap)
                if flags["leading_zero_disallowed"]:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include leading-zero invalid cases "
                         f"alongside a valid zero value"),
                        [{"family": "leading_zero_invalid", "param": param,
                          "scope": "", "component_rule": None}],
                        snippet, max_items=cap)
            elif ptype in ("list", "tuple"):
                txt = desc if re.search(
                    r"\b(?:list|tuple|pair|row|element|item|record|entry|"
                    r"sequence|container)\b", desc, re.I) else combined
                schema = cm.container_schema(txt)
                is_list_only = schema["outer"] == "list" and not \
                    schema["accept_tuple"]
                is_list_or_tuple = schema["outer"] in ("list", "tuple") \
                    and schema["accept_tuple"]
                pair = schema["pair"] and schema["outer"] in (
                    "list", "tuple", "") and bool(re.search(
                    r"\b(?:list|tuple|sequence|entry|entries|rows?|"
                    r"records?|items?)\b", txt, re.I))
                rows = schema["rows"]
                if is_list_only:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include a negative outer-container case "
                         f"when only a list is accepted"),
                        [{"family": "outer_container_invalid",
                          "param": param, "outer": schema["outer"],
                          "accept_tuple": schema["accept_tuple"],
                          "rows": bool(rows),
                          "row_types": list(schema.get("row_types") or [])}],
                        snippet, max_items=cap)
                if pair:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include invalid element-arity cases "
                         f"(element length != required arity)"),
                        [{"family": "pair_arity_invalid", "param": param}],
                        snippet, max_items=cap)
                    for elem_type in schema.get("pair_element_types") or []:
                        if elem_type in ("str", "int", "float", "bool"):
                            _add_obligation(
                                out, seen, inv_id, "constraint", symbol,
                                param,
                                (f"{param}: include a negative pair "
                                 f"containing a non-{elem_type} element"),
                                [{"family": "pair_element_type_invalid",
                                  "param": param,
                                  "element_type": elem_type}],
                                snippet, max_items=cap)
                if is_list_or_tuple or pair:
                    _add_obligation(
                        out, seen, inv_id, "constraint", symbol, param,
                        (f"{param}: include non-list/tuple iterable negative "
                         f"cases when list or tuple is required"),
                        [{"family": "iterable_kind_invalid",
                          "param": param}], snippet, severity="warning",
                        max_items=cap)
                if rows:
                    # Each row-shape requirement is derived independently from
                    # its structured schema flag so a suite cannot satisfy one
                    # requirement while masking another.
                    if schema.get("nonempty_rows"):
                        _add_obligation(
                            out, seen, inv_id, "constraint", symbol, param,
                            (f"{param}: include an all-empty-row negative "
                             f"matrix"),
                            [{"family": "empty_row_invalid",
                              "param": param}], snippet, max_items=cap)
                    if schema.get("equal_length"):
                        _add_obligation(
                            out, seen, inv_id, "constraint", symbol, param,
                            (f"{param}: include an unequal-length row matrix "
                             f"as a negative case"),
                            [{"family": "ragged_rows_invalid",
                              "param": param}], snippet, max_items=cap)
                    row_types = schema.get("row_types") or []
                    if row_types:
                        row_label = "/".join(row_types)
                        _add_obligation(
                            out, seen, inv_id, "constraint", symbol, param,
                            (f"{param}: include an equal-length invalid-row "
                             f"type matrix where rows are not {row_label}"),
                            [{"family": "row_type_invalid", "param": param,
                              "row_types": row_types}], snippet,
                            max_items=cap)
        if len(out) >= cap:
            break

        raises = entry.get("raises") or []
        for parsed in ce.parse_raises_list(raises):
            for exc in parsed.get("names") or []:
                if not exc:
                    continue
                _add_obligation(
                    out, seen, inv_id, "raises", symbol, "",
                    (f"{symbol_leaf}: include at least one documented "
                     f"negative case expecting {exc}"),
                    [{"family": "negative_exception", "exception": exc,
                      "symbol": symbol}], "contract raises",
                    severity="warning", max_items=cap)
                break
    if len(out) < cap:
        target = _text((invariant or {}).get("target"))
        target_sym = target.split(":", 1)[1] if ":" in target else target
        if not target_sym and exports:
            target_sym = (f"{_text(exports[0].get('module'))}:"
                          f"{_text(exports[0].get('symbol'))}")
        try:
            expectations = bi.extract_branch_expectations(
                contract, invariant, max_items=max(1, cap - len(out)))
        except (ValueError, TypeError, KeyError, AttributeError):
            expectations = []
        existing_ids = {str(ob.get("id") or "") for ob in out}
        for ob in bi.branch_obligations(
                expectations, inv_id=inv_id, symbol=target_sym,
                max_items=max(1, cap - len(out))):
            if len(out) >= cap:
                break
            if ob["id"] in existing_ids:
                continue
            existing_ids.add(ob["id"])
            ob = dict(ob)
            ob.setdefault("hard_blocking", _gp.is_hard_blocker(ob))
            out.append(ob)
    if len(out) < cap:
        try:
            part_obs = _pt.derive_partition_obligations(
                contract, invariant=invariant,
                max_items=max(1, cap - len(out)))
        except (ValueError, TypeError, KeyError, AttributeError):
            part_obs = []
        existing_ids = {str(ob.get("id") or "") for ob in out}
        selected_symbols = {
            f"{_text(entry.get('module'))}:{_text(entry.get('symbol'))}"
            for entry in exports}
        numeric_covered = {
            (str(ob.get("symbol") or ""), str(ob.get("parameter") or ""))
            for ob in out for fam in (ob.get("families") or [])
            if isinstance(fam, dict)
            and str(fam.get("family") or "") in (
                "below_lower", "above_upper", "valid_lower", "valid_upper")}
        for ob in part_obs:
            if len(out) >= cap:
                break
            if not isinstance(ob, dict):
                continue
            oid = str(ob.get("id") or "")
            if not oid or oid in existing_ids:
                continue
            if str(ob.get("kind") or "") != "partition":
                continue
            if str(ob.get("family") or "") not in _pt.FAMILIES:
                continue
            if not isinstance(ob.get("spec"), dict) or not ob.get("spec"):
                continue
            if selected_symbols and str(
                    ob.get("symbol") or "") not in selected_symbols:
                continue
            if str(ob.get("family") or "") == "numeric_threshold" and (
                    str(ob.get("symbol") or ""),
                    str(ob.get("parameter") or "")) in numeric_covered:
                continue
            existing_ids.add(oid)
            item = dict(ob)
            item.setdefault("hard_blocking", _gp.is_hard_blocker(item))
            out.append(item)
    return out[:cap]


def render_case_matrix(obligations: list[dict], *,
                       max_chars: int = 2600) -> str:
    """Render obligations as a compact prompt/card block."""
    if not obligations:
        return ""
    lines = [
        "REQUIRED CASE FAMILIES (derived from the public contract/invariant; "
        "cover every applicable one with a concrete distinguishing test row; "
        "consolidate rows into @pytest.mark.parametrize where possible):"
    ]
    if any(str(ob.get("kind") or "") == "branch" for ob in obligations
           if isinstance(ob, dict)):
        lines.append("- branch isolation guidance: " + bi.BRANCH_ISOLATION_GUIDANCE)
    entries: list[tuple[str, str, bool]] = []
    for ob in obligations:
        if not isinstance(ob, dict):
            continue
        oid = _text(ob.get("id"))
        requirement = _text(ob.get("requirement"))
        required = _text(ob.get("severity")).lower() != "warning"
        aliases = [_text(x) for x in (ob.get("aliases") or []) if _text(x)]
        label = oid + (
            " | alias: " + ", ".join(aliases) if aliases else "")
        line = f"- [{label}] {requirement}" if oid else f"- {requirement}"
        entries.append((oid, line, required))
    lines = ic.render_prioritized_obligation_lines(
        lines, entries, max_chars=max_chars,
        manifest_label="REQUIRED CASE OBLIGATION IDS")
    return "\n".join(lines) + "\n"
