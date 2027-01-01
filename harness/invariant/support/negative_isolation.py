"""Masked-negative detection and self-validated single-violation witness synthesis.
Unresolved, subsumed, or unmodeled cases remain advisory (never invented)."""
from __future__ import annotations
import math
import re
from . import public_predicates as pp
from .test_observations import collect_call_observations
MAX_FINDINGS = 40
MAX_WARNINGS = 30
MAX_CANDIDATES = 90
MAX_POSITIVES = 24
MAX_PREDICATE_CHARS = 180
MAX_STRING_LEN = 256
_CHARSET_BAD = {"ascii_digits": ("a", "!"), "ascii_letters": ("1", "-"),
                "ascii_lower": ("A", "1"), "ascii_upper": ("a", "1"),
                "ascii_alnum": ("-", " "), "ascii_printable": ("\n", "\u00e9")}
_CHARSET_GOOD = {"ascii_digits": "1", "ascii_letters": "a",
                 "ascii_lower": "a", "ascii_upper": "A",
                 "ascii_alnum": "a", "ascii_printable": "a"}
_MIN_TYPE_VALUES = {"str": "a", "int": 0, "float": 0.0, "bool": False,
                    "list": [], "tuple": (), "dict": {}, "set": set(),
                    "none": None}
def _cap(features: object, key: str, default: int) -> int:
    value = features.get(key) if isinstance(features, dict) else None
    return value if isinstance(value, int) and value > 0 else default
def _flag(features: object, key: str, default: bool = True) -> bool:
    return features.get(key) if isinstance(features, dict) and isinstance(
        features.get(key), bool) else default
def _safe(value: object) -> object:
    try:
        return pp._json_safe(value)
    except (TypeError, ValueError, RecursionError):
        return repr(value)
def _render(value: object) -> str:
    if isinstance(value, (str, bytes)) or value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_render(v) for v in value) + "]"
    if isinstance(value, tuple):
        body = ", ".join(_render(v) for v in value)
        return "(" + body + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, set):
        items = sorted(_render(v) for v in value)
        return "set()" if not items else "{" + ", ".join(items) + "}"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(
            (_render(k), _render(v)) for k, v in value.items())) + "}"
    return repr(value)
def _render_params(params: dict) -> str:
    return ", ".join(f"{k}={_render(params[k])}" for k in sorted(params))
def _cap_text(text: object, limit: int = MAX_PREDICATE_CHARS) -> str:
    value = str(text or ""); return value if len(value) <= limit else value[:limit - 3] + "..."
def _pred_key(pred: pp.Predicate) -> tuple:
    return (0 if pred.param else 1, str(pred.param or ""), str(pred.clause or ""), pred.kind, repr(pred.params))
def _domain_authoritative(domain: pp.ValidationDomain) -> bool:
    return bool(domain.exception_names) or any(str(rc.text or "").strip() for rc in domain.rejection_clauses)
def _predicate_entries(domain: pp.ValidationDomain) -> list[dict]:
    entries: list[dict] = []
    for param, _pd in domain.params:
        by_sig: dict[tuple, pp.Predicate] = {}
        for pred in domain.predicates_for(param):
            if not isinstance(pred, pp.Predicate):
                continue
            sig = (pred.kind, pred.params)
            if sig not in by_sig or _pred_key(pred) < _pred_key(by_sig[sig]):
                by_sig[sig] = pred
        for sig in sorted(by_sig, key=repr):
            rendered = _cap_text(by_sig[sig].render())
            entries.append({"param": param, "predicate": by_sig[sig],
                            "sig": sig, "render": rendered,
                            "id": f"{param}:{rendered}",
                            "kind": by_sig[sig].kind})
    return sorted(entries, key=lambda item: (item["param"], item["id"]))
def evaluate_domain_values(domain: pp.ValidationDomain, values: dict,
                           unresolved_params: object = ()) -> dict:
    """Evaluate all modeled domain predicates over a concrete parameter map."""
    unresolved = {str(p) for p in unresolved_params or ()}
    unresolved.update(str(p) for p, _pd in domain.params if p not in values)
    results: list[dict] = []
    for entry in _predicate_entries(domain):
        param = entry["param"]
        if param not in values:
            results.append({**entry, "result": None, "unresolved": True})
            continue
        try:
            result = pp.evaluate_predicate(entry["predicate"], values[param])
        except (TypeError, ValueError, OverflowError, RecursionError):
            result = None
        results.append({**entry, "result": result,
                        "unresolved": result is None})
    def ids(value: object) -> list[str]:
        return sorted(e["id"] for e in results if e["result"] is value)
    return {"complete": not unresolved,
            "unresolved_params": sorted(unresolved), "results": results,
            "violated_ids": ids(False), "undecided_ids": ids(None),
            "satisfied_ids": ids(True)}
class _RegexUnsupported(Exception):
    pass
def _rx_combine(left: list[str], right: list[str]) -> list[str]:
    out: list[str] = []
    for a in left:
        for b in right:
            text = a + b
            if len(text) <= MAX_STRING_LEN and text not in out:
                out.append(text)
                if len(out) >= 6:
                    return out
    return out
def _rx_class_samples(content: str) -> list[str]:
    samples = ["1"] if "0-9" in content.replace(" ", "") else []
    samples += ["a"] if "a-z" in content else []
    samples += ["A"] if "A-Z" in content else []
    samples += [ch for ch in content if ch.isalnum() and ch not in samples]
    if not samples:
        raise _RegexUnsupported("empty class")
    return samples[:2]
def _rx_atom(pattern: str, idx: int) -> tuple[list[str], int]:
    ch = pattern[idx]
    if ch in ")^$*+?{":
        raise _RegexUnsupported("anchor/quantifier")
    if ch == "[":
        end = pattern.find("]", idx + 1)
        if end < 0:
            raise _RegexUnsupported("unclosed class")
        return _rx_class_samples(pattern[idx + 1:end]), end + 1
    if ch == "(":
        j = idx + 1
        if j < len(pattern) and pattern[j] == "?":
            if j + 1 < len(pattern) and pattern[j + 1] == ":":
                j += 2
            else:
                raise _RegexUnsupported("group prefix")
        alts, end = _rx_alt(pattern, j, 1)
        if end >= len(pattern) or pattern[end] != ")":
            raise _RegexUnsupported("unclosed group")
        return alts, end + 1
    if ch == "\\":
        if idx + 1 >= len(pattern):
            raise _RegexUnsupported("dangling escape")
        nxt = pattern[idx + 1]
        return [{"d": "1", "w": "a", "s": " "}.get(nxt, nxt)], idx + 2
    return (["a"] if ch == "." else [ch]), idx + 1
def _rx_quantified(pattern: str, idx: int, atom: list[str]) -> tuple[list[str], int]:
    if idx >= len(pattern):
        return atom, idx
    ch, counts, end = pattern[idx], None, idx
    if ch in "*+?":
        counts, end = {"*": [0, 1], "+": [1, 2], "?": [0, 1]}[ch], idx + 1
    elif ch == "{":
        match = re.match(r"\{(\d+)(?:,(\d*))?\}", pattern[idx:])
        if not match:
            return atom, idx
        lo = int(match.group(1))
        if match.group(2) is None:
            counts = [lo]
        elif match.group(2) == "":
            counts = [lo, lo + 1]
        else:
            hi = int(match.group(2))
            counts = [lo] + ([lo + 1] if hi > lo else [])
        end = idx + len(match.group(0))
    if counts is None:
        return atom, idx
    if idx + 1 < len(pattern) and pattern[idx + 1] == "?":
        end += 1
    out: list[str] = []
    for count in counts:
        if count <= MAX_STRING_LEN:
            piece = [""]
            for _ in range(count):
                piece = _rx_combine(piece, atom)
            out.extend(item for item in piece if item not in out)
    return out or [""], end
def _rx_seq(pattern: str, idx: int, depth: int) -> tuple[list[str], int]:
    pieces = [""]
    while idx < len(pattern) and pattern[idx] not in ")|":
        atom, idx = _rx_atom(pattern, idx)
        atom, idx = _rx_quantified(pattern, idx, atom)
        pieces = _rx_combine(pieces, atom)
    return pieces, idx
def _rx_alt(pattern: str, idx: int, depth: int) -> tuple[list[str], int]:
    alts: list[str] = []
    while True:
        seq, idx = _rx_seq(pattern, idx, depth)
        alts.extend(item for item in seq if item not in alts)
        if idx < len(pattern) and pattern[idx] == "|":
            idx += 1
            continue
        return alts, idx
def _regex_sample(pattern: object) -> str | None:
    text = str(pattern or "")[:200]
    if not text or text.count("(") > 12:
        return None
    try:
        samples, end = _rx_alt(text, 0, 0)
    except (_RegexUnsupported, IndexError, RecursionError):
        return None
    compiled = pp._compile_pattern(text)
    if end != len(text) or compiled is None:
        return None
    return next((s for s in sorted(samples, key=lambda s: (len(s), s))
                 if len(s) <= MAX_STRING_LEN and compiled.fullmatch(s)), None)
def _preds_of(preds: list[pp.Predicate], kind: str) -> list[pp.Predicate]:
    return [p for p in preds if p.kind == kind]
def _all_true(preds: list[pp.Predicate], value: object) -> bool:
    for pred in preds:
        try:
            if pp.evaluate_predicate(pred, value) is not True:
                return False
        except (TypeError, ValueError, OverflowError, RecursionError):
            return False
    return True
def _copy_value(value: object) -> object:
    if isinstance(value, list):
        return [_copy_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_value(v) for v in value)
    if isinstance(value, dict):
        return {_copy_value(k): _copy_value(v) for k, v in value.items()}
    if isinstance(value, set):
        try:
            return {_copy_value(v) for v in value}
        except TypeError:
            return set()
    return value
def _minimal_value_for_types(types: tuple) -> object:
    for typ in types:
        if str(typ) in _MIN_TYPE_VALUES:
            return _copy_value(_MIN_TYPE_VALUES[str(typ)])
    return "a"
def _string_info(preds: list[pp.Predicate]) -> dict:
    charset = next((str(p.get("charset")) for p in _preds_of(preds, "charset")
                    if str(p.get("charset")) in _CHARSET_GOOD), "")
    exact = next((int(p.get("value")) for p in
                  _preds_of(preds, "length_exact")), None)
    mins = [int(p.get("value")) for p in _preds_of(preds, "length_min")]
    maxs = [int(p.get("value")) for p in _preds_of(preds, "length_max")]
    min_len = max(mins) if mins else 0
    if _preds_of(preds, "non_empty") or _preds_of(preds, "not_blank"):
        min_len = max(min_len, 1)
    return {"charset": charset, "exact": exact, "min": min_len,
            "max": min(min(maxs), MAX_STRING_LEN) if maxs else MAX_STRING_LEN,
            "no_leading_zero": bool(_preds_of(preds, "no_leading_zero"))}
def _string_candidates(preds: list[pp.Predicate]) -> list[str]:
    info = _string_info(preds)
    if info["exact"] is not None:
        lengths = [info["exact"]] if info["min"] <= info["exact"] \
            <= info["max"] else []
    else:
        lengths = [info["min"]] if info["min"] > 0 else [
            1 if info["max"] > 0 else 0]
    out: list[str] = []
    for length in lengths:
        if 0 <= length <= MAX_STRING_LEN:
            for ch in [_CHARSET_GOOD.get(info["charset"], "a"), "1", "a", "A"]:
                ch = "1" if info["no_leading_zero"] and ch == "0" else ch
                cand = "" if length == 0 else (
                    "1" + ch * (length - 1)
                    if info["no_leading_zero"] and length >= 2 else ch * length)
                if cand not in out:
                    out.append(cand)
    return out
def _numeric_candidates(preds: list[pp.Predicate]) -> list[object]:
    types = tuple(next((p.get("types") for p in _preds_of(preds, "type")),
                       ()) or ())
    integral = bool(_preds_of(preds, "numeric_integral")) or (
        "int" in types and "float" not in types)
    lows, highs = _preds_of(preds, "numeric_min"), _preds_of(preds, "numeric_max")
    low = max((float(p.get("bound")) for p in lows), default=None)
    high = min((float(p.get("bound")) for p in highs), default=None)
    low_inc = all(bool(p.get("inclusive", True)) for p in lows if
                  low is not None and float(p.get("bound")) == low)
    high_inc = all(bool(p.get("inclusive", True)) for p in highs if
                   high is not None and float(p.get("bound")) == high)
    out: list[object] = []
    if low is not None:
        out.append(int(math.ceil(low) if low_inc else math.floor(low) + 1)
                   if integral else float(low if low_inc else low + 1.0))
    if high is not None:
        out.append(int(math.floor(high) if high_inc else math.ceil(high) - 1)
                   if integral else float(high if high_inc else high - 1.0))
    if low is None and high is None:
        out.append(0 if integral else 0.0)
    if not integral:
        out.extend([0.0, 1.0, 0.5, 0])
    if "bool" in types:
        out.extend([False, True])
    return out
def _valid_container_candidates(preds: list[pp.Predicate]) -> list[object]:
    outer: list[str] = []
    for pred in _preds_of(preds, "container_outer") + _preds_of(preds, "type"):
        for typ in pred.get("types") or ():
            if str(typ) in ("list", "tuple", "set", "dict") and \
                    str(typ) not in outer:
                outer.append(str(typ))
    outer = outer or ["list"]
    arity = next((int(p.get("arity")) for p in
                  _preds_of(preds, "container_arity")), None)
    elems = _preds_of(preds, "container_element")
    scalar = _minimal_value_for_types(
        tuple(elems[0].get("types") or ()) if elems else ())
    shapes: list[object] = []
    if arity:
        row = tuple(_copy_value(scalar) for _ in range(max(1, arity)))
        shapes.extend([row, list(row)])
    elif elems:
        scope = str(elems[0].get("scope") or "element")
        if scope in ("dict_key", "dict_value"):
            shapes.append({"k": _copy_value(scalar)})
        elif scope in ("pair_endpoint", "row_element"):
            shapes.extend([[(scalar, scalar)], [(scalar,)]])
        elif scope == "row":
            shapes.extend([[(scalar,)], [(scalar)]])
        else:
            shapes.append([_copy_value(scalar)])
    else:
        shapes.extend([[()], []])
    out: list[object] = []
    for items in shapes:
        for typ in outer + ["list", "tuple", "set"]:
            try:
                if typ == "list":
                    value: object = list(items) if isinstance(
                        items, (list, tuple, set)) else [items]
                elif typ == "tuple":
                    value = tuple(items) if isinstance(
                        items, (list, tuple, set)) else (items,)
                elif typ == "set":
                    value = set(items) if isinstance(
                        items, (list, tuple, set)) else {items}
                elif typ == "dict":
                    value = dict(items) if isinstance(items, dict) else {}
                else:
                    continue
            except TypeError:
                continue
            if value not in out:
                out.append(value)
    return out + [empty for empty in ([], (), set(), {}) if empty not in out]
def _synth_valid_value(preds: list[pp.Predicate],
                       positives: list[object]) -> object | None:
    for value in positives[:MAX_POSITIVES]:
        if _all_true(preds, value):
            return _copy_value(value)
    candidates = [s for p in _preds_of(preds, "fixed_format")
                  if (s := _regex_sample(p.get("pattern"))) is not None]
    types = tuple(next((p.get("types") for p in _preds_of(preds, "type")),
                       ()) or ())
    if any(p.kind in ("container_outer", "container_arity",
                      "container_element") for p in preds) or any(
            t in ("list", "tuple", "set", "dict") for t in types):
        candidates.extend(_valid_container_candidates(preds))
    if any(p.kind in ("numeric_min", "numeric_max", "numeric_integral")
           for p in preds):
        candidates.extend(_numeric_candidates(preds))
    if any(p.kind in ("type", "length_min", "length_max", "length_exact",
                      "charset", "no_whitespace", "no_leading_zero",
                      "non_empty", "not_blank", "fixed_format") for p in preds):
        candidates.extend(_string_candidates(preds))
    candidates.extend(_copy_value(_MIN_TYPE_VALUES[str(t)]) for t in types
                      if str(t) in _MIN_TYPE_VALUES)
    if "bool" in types:
        candidates.extend([False, True])
    candidates.extend([None, False, True, 0, 1, -1, 0.5, "", "1", "a",
                       [], [0], (), (0,), {}, set()])
    return next((_copy_value(v) for v in candidates[:MAX_CANDIDATES]
                 if _all_true(preds, v)), None)
def _positive_candidates(entry: dict) -> list[dict]:
    rules = entry.get("rules")
    sources = (entry.get("examples"),
               rules.get("examples") if isinstance(rules, dict) else None)
    examples = [ex for source in sources
                if isinstance(source, (list, tuple)) for ex in source]
    try:
        from harness.design import contract_eval as ce
        info = ce.signature_info(str(entry.get("signature") or ""))
        params = [str(p.get("name")) for p in info.get("params") or []
                  if p.get("kind") in ("positional", "positional-only",
                                       "keyword-only")]
    except (ValueError, TypeError, KeyError):
        params = []
    out: list[dict] = []
    for example in examples[:MAX_POSITIVES]:
        if not isinstance(example, dict):
            continue
        values: dict = {}
        args, kwargs = example.get("args"), example.get("kwargs")
        if isinstance(args, (list, tuple)):
            for idx, value in enumerate(args[:len(params)]):
                values[params[idx]] = value
        if isinstance(kwargs, dict):
            for key, value in kwargs.items():
                values[str(key)] = value
        if values:
            out.append(values)
    return out
def _type_violators(types: tuple, base: object) -> list[object]:
    out: list[object] = []
    extra = {
        "str": [[], {}, 0, True, b"x"], "int": ["0", 0.5, None, True, [], {}],
        "float": ["0", None, True, [], {}], "bool": [0, 1, "x", None],
        "list": [(), "", 0, {}, [0]], "tuple": [[], "", 0, {}, (0,)],
        "dict": [[], (), "", 0], "set": [[], (), "", 0],
    }
    for typ in types:
        out.extend(extra.get(str(typ), []))
    out.extend([None, True, False, 0, 1, -1, 0.5, "", "x", "1", b"x",
                [], [0], {}, (), (0,), base])
    return out
def _equal_width_variants(row: object, types: tuple) -> list[object]:
    width = max(1, len(row) if isinstance(row, (list, tuple, str, bytes))
                else 1)
    out: list[object] = ["x" * width, "1" * width,
                         ("x" * width).encode("ascii"),
                         ("1" * width).encode("ascii")]
    if isinstance(row, (list, tuple)):
        out.extend([tuple(_copy_value(v) for v in row),
                    [_copy_value(v) for v in row]])
    out.append(list(row) if "tuple" in types and isinstance(
        row, (list, tuple)) else (tuple(row) if isinstance(
            row, (list, tuple)) and "tuple" not in types else []))
    out.extend([0, ""])
    return out
def _replace_outer(base: object, items: list) -> list[object]:
    out: list[object] = []
    for factory in (list, tuple, set):
        try:
            value = factory(_copy_value(items))
        except TypeError:
            continue
        if value not in out:
            out.append(value)
    if isinstance(items, list) and all(
            isinstance(item, (list, tuple)) and len(item) == 2
            for item in items):
        try:
            value = {item[0]: item[1] for item in items}
            if value not in out:
                out.append(value)
        except TypeError:
            pass
    return out
def _container_items(value: object) -> list | None:
    if isinstance(value, dict):
        return list(value.items())
    return list(value) if isinstance(value, (list, tuple, set)) else None
def _mutate_container_outer(pred: pp.Predicate, base: object) -> list[object]:
    items = _container_items(base)
    if items is None:
        return []
    return _replace_outer(base, items) + _type_violators(
        tuple(pred.get("types") or ()), base)
def _mutate_container_element(pred: pp.Predicate, base: object,
                              preds: list[pp.Predicate]) -> list[object]:
    scope = str(pred.get("scope") or "element")
    types = tuple(pred.get("types") or ())
    pos, items = pred.get("position"), _container_items(base) or []
    if scope in ("dict_key", "dict_value"):
        if not isinstance(base, dict) or not base:
            return []
        key, out = next(iter(sorted(base, key=repr))), []
        for bad in _type_violators(types, base[key]):
            candidate = dict(base)
            if scope == "dict_key":
                candidate.pop(key)
                try:
                    candidate[bad] = base[key]
                except TypeError:
                    continue
            else:
                candidate[key] = bad
            out.append(candidate)
        return out
    if not items:
        return []
    bads, out = _type_violators(types, items[0]), []
    if scope in ("element", "row"):
        limit = 3 if scope == "element" else 2
        for idx in range(min(limit, len(items))):
            options = bads if scope == "element" else \
                bads[:8] + _equal_width_variants(items[idx], types)
            for bad in options:
                vals = _copy_value(items)
                vals[idx] = _copy_value(bad)
                out.extend(_replace_outer(base, vals))
    elif scope in ("row_element", "pair_endpoint"):
        for idx in range(min(2, len(items))):
            row = items[idx]
            if not isinstance(row, (list, tuple)) or not row:
                continue
            positions = list(range(min(2, len(row))))
            if scope == "pair_endpoint" and pos is not None and int(pos) < len(row):
                positions = [int(pos)]
            for endpoint in positions:
                for bad in bads:
                    new_row = list(_copy_value(row))
                    new_row[endpoint] = _copy_value(bad)
                    if isinstance(row, tuple):
                        new_row = tuple(new_row)
                    vals = _copy_value(items)
                    vals[idx] = new_row
                    out.extend(_replace_outer(base, vals))
    return out
def _mutate_container_arity(pred: pp.Predicate, base: object) -> list[object]:
    arity = int(pred.get("arity") or 0)
    items, out = _container_items(base) or [], []
    for length in (max(0, arity - 1), arity + 1):
        if items and isinstance(items[0], (list, tuple)):
            row = list(items[0])
            unit = row[-1] if row else 0
            body = row[:length] if length < len(row) else \
                row + [unit] * (length - len(row))
            new_row = tuple(body) if isinstance(items[0], tuple) else body
            vals = _copy_value(items)
            vals[0] = new_row
            out.extend(_replace_outer(base, vals))
        row = tuple(_minimal_value_for_types(("str",))
                    for _ in range(length))
        out.extend(_replace_outer(base, [row] + _copy_value(items)))
    return out
def _resize_like(value: object, length: int,
                 preds: list[pp.Predicate]) -> object | None:
    if length < 0 or length > MAX_STRING_LEN:
        return None
    if isinstance(value, (str, bytes)):
        info = _string_info(preds) if isinstance(value, str) else {}
        unit = value[-1:] if value else (
            _CHARSET_GOOD.get(info.get("charset", ""), "a") if isinstance(
                value, str) else b"a")
        if isinstance(value, str):
            unit = unit[-1]
            if info.get("no_leading_zero") and unit == "0":
                unit = "1"
        text = value[:length] if length <= len(value) else \
            value + unit * (length - len(value))
        if isinstance(value, str) and info.get("no_leading_zero") and \
                len(text) > 1 and text.startswith("0"):
            text = "1" + text[1:]
        return text
    if isinstance(value, (list, tuple)):
        unit = _copy_value(value[0]) if value else 0
        items = list(_copy_value(value[:length]))
        items.extend(_copy_value(unit) for _ in range(max(0, length - len(items))))
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, set):
        items = list(value)
        out, base, idx = set(items[:length]), (items[0] if items else 0), 0
        while len(out) < length and idx < MAX_STRING_LEN:
            try:
                out.add(_copy_value(base) if idx == 0 else idx)
            except TypeError:
                return None
            idx += 1
        return out if len(out) == length else None
    if isinstance(value, dict):
        items = list(value.items())[:length]
        out = dict(items)
        for idx in range(max(0, length - len(out))):
            out[f"k{idx}"] = _copy_value(items[0][1]) if items else 0
        return out if len(out) == length else None
    return None
def _mutate_length(pred: pp.Predicate, base: object,
                   preds: list[pp.Predicate]) -> list[object]:
    bound = int(pred.get("value"))
    if pred.kind == "length_min":
        targets = [bound - 1] if bound > 0 else []
    elif pred.kind == "length_max":
        targets = [bound + 1]
    else:
        targets = ([] if bound <= 0 else [bound - 1]) + [bound + 1]
    return [v for target in targets
            if (v := _resize_like(base, target, preds)) is not None]
def _mutate_charset(pred: pp.Predicate, base: object,
                    preds: list[pp.Predicate]) -> list[object]:
    bads = _CHARSET_BAD.get(str(pred.get("charset") or ""))
    if not bads:
        return []
    info = _string_info(preds)
    length = info["exact"] if info["exact"] is not None else max(
        len(base) if isinstance(base, str) else 0, info["min"],
        1 if info["max"] > 0 else 0)
    if length <= 0 or length > MAX_STRING_LEN:
        return []
    text = _resize_like(base, length, preds) if isinstance(base, str) else None
    if not isinstance(text, str) or len(text) != length:
        text = "a" * length
    out: list[object] = []
    for bad in bads:
        out.append(bad * length)
        for idx in (length - 1, 0, length // 2):
            mutated = text[:idx] + bad + text[idx + 1:]
            if mutated not in out:
                out.append(mutated)
    return out
def _mutate_no_whitespace(pred: pp.Predicate, base: object,
                          preds: list[pp.Predicate]) -> list[object]:
    info = _string_info(preds)
    length = info["exact"] if info["exact"] is not None else max(
        len(base) if isinstance(base, (str, bytes)) else 0, info["min"], 1)
    if length <= 0 or length > MAX_STRING_LEN:
        return []
    if isinstance(base, bytes):
        text = base[:length] + b"a" * max(0, length - len(base))
        out_b: list[object] = [b" " * length]
        if len(text) == length and length >= 2:
            out_b.extend([text[:-1] + b" ", b" " + text[1:]])
        return out_b
    if not isinstance(base, str):
        return []
    text = _resize_like(base, length, preds)
    if not isinstance(text, str) or len(text) != length:
        text = "a" * length
    out: list[object] = [" " * length]
    if length >= 2:
        out.extend([text[:-1] + " ", " " + text[1:],
                    text[:length // 2] + " " + text[length // 2 + 1:]])
    return [x for i, x in enumerate(out) if x not in out[:i]]
def _mutate_no_leading_zero(pred: pp.Predicate, base: object,
                            preds: list[pp.Predicate]) -> list[object]:
    info = _string_info(preds)
    length = info["exact"] if info["exact"] is not None else max(
        len(base) if isinstance(base, str) else 0, info["min"], 2)
    if length < 2 or length > MAX_STRING_LEN:
        return []
    text = base if isinstance(base, str) and len(base) == length else \
        "1" * length
    out = ["01" + text[2:]]
    if length > 2:
        out.append("0" + text[1:])
    return out
def _mutate_numeric(pred: pp.Predicate,
                    preds: list[pp.Predicate]) -> list[object]:
    types = tuple(next((p.get("types") for p in _preds_of(preds, "type")),
                       ()) or ())
    integral = bool(_preds_of(preds, "numeric_integral")) or (
        "int" in types and "float" not in types)
    bound = float(pred.get("bound"))
    inclusive = bool(pred.get("inclusive", True))
    if pred.kind == "numeric_min":
        vals: list[object] = [
            int(math.ceil(bound) if inclusive else math.floor(bound) + 1),
            int(math.ceil(bound)) - 1, int(math.floor(bound))] if integral \
            else [bound if not inclusive else bound - 1.0,
                  bound - 0.5 if inclusive else bound,
                  int(bound) if not inclusive else int(bound) - 1]
    else:
        vals = [int(math.floor(bound) if inclusive
                    else math.ceil(bound) - 1),
                int(math.floor(bound)) + 1, int(math.ceil(bound))] \
            if integral else [bound if not inclusive else bound + 1.0,
                              bound + 0.5 if inclusive else bound,
                              int(bound) if not inclusive else int(bound) + 1]
    return [v for i, v in enumerate(vals) if v not in vals[:i]]
def _mutate_numeric_integral(preds: list[pp.Predicate]) -> list[object]:
    out = [float(p.get("bound")) + 0.5
           for p in _preds_of(preds, "numeric_min")]
    out += [float(p.get("bound")) - 0.5
            for p in _preds_of(preds, "numeric_max")]
    out.extend([0.5, 1.5, -0.5, 2.5])
    return [x for i, x in enumerate(out) if x not in out[:i]]
def _mutate_fixed_format(pred: pp.Predicate, base: object,
                         preds: list[pp.Predicate]) -> list[object]:
    pattern = str(pred.get("pattern") or "")
    compiled = pp._compile_pattern(pattern)
    sample = base if isinstance(base, str) and compiled is not None and \
        compiled.fullmatch(base) else _regex_sample(pattern)
    if not isinstance(sample, str):
        return []
    info = _string_info(preds)
    if info["exact"] is not None and len(sample) != info["exact"]:
        return []
    out: list[object] = []
    alts = ["0", "1", "a", "A", "-", ".", "_", ":", "/", " ", "!"]
    indices = [i for i, ch in enumerate(sample) if not ch.isalnum()]
    indices += [i for i, ch in enumerate(sample) if ch.isalnum()]
    for idx in indices[:12]:
        out.extend(sample[:idx] + alt + sample[idx + 1:] for alt in alts
                   if alt != sample[idx])
    out.extend(sample[:i] + sample[i + 1:] for i in range(min(len(sample), 8)))
    for idx in range(min(len(sample) + 1, 10)):
        out.extend(sample[:idx] + alt + sample[idx:] for alt in
                   (".", "-", "1", "a", "0")
                   if len(sample) + 1 <= MAX_STRING_LEN)
    for idx in range(min(len(sample) - 1, 8)):
        out.append(sample[:idx] + sample[idx + 1] + sample[idx]
                   + sample[idx + 2:])
    return list(dict.fromkeys(out))[:MAX_CANDIDATES]
def _mutation_candidates(entry: dict, base: object,
                         preds: list[pp.Predicate]) -> list[object]:
    pred = entry["predicate"]
    kind = pred.kind
    simple = {
        "not_bool": lambda: [True, False],
        "container_outer": lambda: _mutate_container_outer(pred, base),
        "container_element": lambda: _mutate_container_element(
            pred, base, preds),
        "container_arity": lambda: _mutate_container_arity(pred, base),
        "length_min": lambda: _mutate_length(pred, base, preds),
        "length_max": lambda: _mutate_length(pred, base, preds),
        "length_exact": lambda: _mutate_length(pred, base, preds),
        "charset": lambda: _mutate_charset(pred, base, preds),
        "no_whitespace": lambda: _mutate_no_whitespace(pred, base, preds),
        "no_leading_zero": lambda: _mutate_no_leading_zero(
            pred, base, preds),
        "numeric_min": lambda: _mutate_numeric(pred, preds),
        "numeric_max": lambda: _mutate_numeric(pred, preds),
        "numeric_integral": lambda: _mutate_numeric_integral(preds),
        "fixed_format": lambda: _mutate_fixed_format(pred, base, preds),
    }
    if kind == "type":
        return _type_violators(tuple(pred.get("types") or ()), base)
    if kind in simple:
        return simple[kind]()
    if kind == "non_empty":
        out: list[object] = ["", b"", [], (), {}, set()]
        if isinstance(base, (list, tuple, set, dict, str, bytes)):
            try:
                out.insert(0, type(base)())
            except TypeError:
                pass
        return out
    if kind == "not_blank":
        info = _string_info(preds)
        length = info["exact"] if info["exact"] is not None else max(
            len(base) if isinstance(base, str) else 0, info["min"], 1)
        if length <= 0 or length > MAX_STRING_LEN:
            return []
        out = [" " * length, "\t" * length]
        if isinstance(base, str) and len(base) == length and base:
            out.extend([base[:-1] + " ",
                        " " + base[1:] if length >= 2 else " "])
        return out
    return []
def _param_preds(entries: list[dict], param: str) -> list[pp.Predicate]:  # used by synthesis
    return [e["predicate"] for e in entries if e["param"] == param]
def _positive_param_values(domain: pp.ValidationDomain, observations: list,
                           entry: dict | None) -> dict[str, list[object]]:
    out: dict[str, list[object]] = {p: [] for p, _pd in domain.params}
    for example in _positive_candidates(entry or {}):
        for param, values in out.items():
            if param in example and example[param] not in values:
                values.append(example[param])
    for obs in observations:
        if obs.negative or not isinstance(obs.params, dict):
            continue
        for param in out:
            if param in obs.unresolved_params:
                continue
            if param in obs.params and obs.params[param] not in out[param]:
                out[param].append(obs.params[param])
    return out
def synthesize_isolation_witness(
        domain: pp.ValidationDomain, entries: list[dict], target_entry: dict,
        positive_values: dict[str, list[object]] | None = None,
        max_candidates: int = MAX_CANDIDATES) -> dict | None:
    """Synthesize and self-validate a value violating only target predicate."""
    baseline: dict = {}
    for param, _pd in domain.params:
        value = _synth_valid_value(
            _param_preds(entries, param),
            (positive_values or {}).get(param) or [])
        if value is None:
            return None
        baseline[param] = value
    target_param, target_id = target_entry["param"], target_entry["id"]
    seen: set[str] = set()
    for candidate in _mutation_candidates(
            target_entry, baseline[target_param],
            _param_preds(entries, target_param))[:max_candidates]:
        key = repr(_safe(candidate))
        if key in seen:
            continue
        seen.add(key)
        trial = {k: _copy_value(v) for k, v in baseline.items()}
        trial[target_param] = _copy_value(candidate)
        evaluation = evaluate_domain_values(domain, trial)
        if not evaluation["complete"] or evaluation["undecided_ids"]:
            continue
        if set(evaluation["violated_ids"]) != {target_id}:
            continue
        return {"parameter": target_param, "value": candidate,
                "params": trial, "violated_ids": [target_id],
                "target": target_entry["render"],
                "template": target_entry["kind"], "baseline": baseline}
    return None
def _witness_diag(witness: dict) -> dict:
    value, param = witness["value"], witness["parameter"]
    params = witness.get("params") or {}
    return {
        "parameter": param, "value": _safe(value), "render": _render(value),
        "expression": f"{param} = {_render(value)}",
        "parameters": _safe(params),
        "parameters_source": {k: _render(v) for k, v in sorted(params.items())},
        "violated_predicate_ids": list(witness.get("violated_ids") or []),
        "preserves_other_predicates": True, "validated": True, "template": str(witness.get("template") or ""),
    }
def _diagnostic(rule: str, test: str, symbol: str, entry: dict,
                message: str, extra: dict | None = None) -> dict:
    out = {"rule": rule, "test": test, "symbol": symbol,
           "parameter": entry["param"],
           "target_predicate": entry["render"],
           "target_predicate_id": entry["id"],
           "target_kind": entry["predicate"].kind, "message": message}
    if extra:
        out.update(extra)
    return out
def _diagnostic_key(item: dict) -> tuple:
    return (str(item.get("rule") or ""), str(item.get("symbol") or ""),
            str(item.get("target_predicate_id") or ""),
            str(item.get("test") or ""), int(item.get("line") or 0),
            repr(item.get("row")), str(item.get("message") or ""))
def negative_isolation_problems(tests: list[dict], contract: object = None,
                                invariants: object = None,
                                features: dict | None = None) -> dict:
    """Report masked/missing public-predicate negatives with witnesses."""
    stats = {key: 0 for key in (
        "domains", "domains_with_observations", "authoritative_predicates",
        "advisory_predicates", "observations", "positive_observations",
        "negative_observations", "concrete_negatives", "unresolved_negatives",
        "undecided_evaluations", "isolated_predicates", "masked_predicates",
        "missing_predicates", "subsumed_predicates", "witnesses_synthesized",
        "findings_truncated", "warnings_truncated")}
    empty = {"ok": True, "blocking": [], "warnings": [],
             "stats": stats, "predicates": []}
    if not _flag(features, "negative_isolation", True) or not isinstance(contract, dict) or not isinstance(tests, (list, tuple)):
        return empty
    try:
        domains = pp.extract_validation_domains(contract, invariants)
    except (TypeError, ValueError, KeyError, AttributeError):
        stats["domain_extraction_error"] = 1
        return empty
    stats["domains"] = len(domains)
    if not domains:
        return empty
    caps = {k: _cap(features, f"negative_isolation_{k}", d) for k, d in (
        ("max_findings", MAX_FINDINGS), ("max_warnings", MAX_WARNINGS),
        ("max_candidates", MAX_CANDIDATES))}
    emit_missing = _flag(features, "negative_isolation_missing", True)
    obs_stats: dict = {}
    observations = collect_call_observations(
        tests, contract, invariants, features, stats=obs_stats)
    stats["observation_stats"] = obs_stats
    stats["observations"] = len(observations)
    for obs in observations:
        stats["negative_observations" if obs.negative else "positive_observations"] += 1
    entry_by_symbol = {str(e["symbol"]): e for e in contract.get("exports") or []
                       if isinstance(e, dict) and e.get("symbol")}
    by_symbol: dict[str, list] = {}
    for obs in observations:
        symbol = str(obs.entry.get("symbol") or "")
        if symbol in domains:
            by_symbol.setdefault(symbol, []).append(obs)
    blocking, warnings, predicates = [], [], []
    for symbol in sorted(by_symbol):
        domain, domain_obs = domains[symbol], by_symbol[symbol]
        stats["domains_with_observations"] += 1
        entries, authoritative = _predicate_entries(domain), \
            _domain_authoritative(domain)
        positive_values = _positive_param_values(
            domain, domain_obs, entry_by_symbol.get(symbol))
        recs, unresolved_obs, undecided_warning = [], [], False
        for obs in domain_obs:
            if not obs.negative:
                continue
            if not obs.concrete or obs.unresolved_params:
                stats["unresolved_negatives"] += 1
                unresolved_obs.append(obs)
                continue
            values = {p: obs.params[p] for p, _pd in domain.params if p in obs.params}
            evaluation = evaluate_domain_values(domain, values, obs.unresolved_params)
            if not evaluation["complete"]:
                stats["unresolved_negatives"] += 1
                unresolved_obs.append(obs)
                continue
            stats["concrete_negatives"] += 1
            if evaluation["undecided_ids"]:
                stats["undecided_evaluations"] += 1
                undecided_warning = True
                unresolved_obs.append(obs)
                recs.append({"obs": obs, "evaluation": evaluation, "undecided": True})
                continue
            recs.append({"obs": obs, "evaluation": evaluation, "undecided": False})
        if undecided_warning:
            warnings.append({"rule": "unresolved_negative_evaluation",
                             "test": sorted(o.test for o in domain_obs)[0] if domain_obs else "",
                             "symbol": symbol,
                             "message": "negative observation has undecidable predicate evaluation; isolation status is unknown"})
        for obs in unresolved_obs[:4]:
            warnings.append({"rule": "unresolved_negative_observation", "test": obs.test,
                             "symbol": symbol, "line": obs.line, "call": obs.call_source,
                             "unresolved": list(obs.unresolved),
                             "message": f"negative observation at line {obs.line} could not be evaluated deterministically; skipped"})
        if len(unresolved_obs) > 4:
            warnings.append({"rule": "unresolved_negative_observation", "test": "",
                             "symbol": symbol,
                             "message": f"{len(unresolved_obs) - 4} additional unresolved negative observation(s) skipped"})
        isolated_ids: dict[str, list[dict]] = {}
        masked_by_id: dict[str, list[dict]] = {}
        for rec in recs:
            false_ids = rec["evaluation"]["violated_ids"]
            if len(false_ids) == 1 and not rec.get("undecided"):
                isolated_ids.setdefault(false_ids[0], []).append(rec)
            if len(false_ids) > 1:
                for pred_id in false_ids:
                    masked_by_id.setdefault(pred_id, []).append(rec)
        has_unresolved = bool(unresolved_obs)
        tests_for_symbol = sorted({o.test for o in domain_obs})
        default_test = tests_for_symbol[0] if tests_for_symbol else ""
        for entry in entries:
            target_id = entry["id"]
            stats["authoritative_predicates" if authoritative else "advisory_predicates"] += 1
            record = {"symbol": symbol, "parameter": entry["param"],
                      "predicate": entry["render"], "predicate_id": target_id,
                      "kind": entry["kind"], "authoritative": bool(authoritative)}
            if not authoritative:
                record["status"] = ("advisory_masked" if masked_by_id.get(target_id)
                                    else "advisory_isolated" if isolated_ids.get(target_id) else "advisory")
                predicates.append(record)
                continue
            if isolated_ids.get(target_id):
                iso_obs = sorted(isolated_ids[target_id], key=lambda r: (
                    r["obs"].test, r["obs"].line, r["obs"].call_source))[0]["obs"]
                record.update(status="isolated", test=iso_obs.test, line=iso_obs.line)
                stats["isolated_predicates"] += 1
                predicates.append(record)
                continue
            masked_recs = masked_by_id.get(target_id) or []
            if masked_recs:
                masked_recs.sort(key=lambda r: (r["obs"].test, r["obs"].line,
                                                r["obs"].call_source,
                                                repr(_safe(r["obs"].params))))
                first, first_obs = masked_recs[0], masked_recs[0]["obs"]
                concurrent = sorted(x for x in first["evaluation"]["violated_ids"] if x != target_id)
                labels = sorted(_cap_text(e["render"]) for e in entries if e["id"] in concurrent)
                witness = synthesize_isolation_witness(domain, entries, entry,
                                                       positive_values, caps["max_candidates"])
                extra = {"test": first_obs.test,
                         "tests": sorted({r["obs"].test for r in masked_recs}),
                         "line": first_obs.line, "call": first_obs.call_source,
                         "row": _safe({p: first_obs.params[p] for p in sorted(first_obs.params)}),
                         "concurrent_predicates": labels,
                         "concurrent_predicate_ids": concurrent,
                         "evidence": f"negative row {_render_params(first_obs.params)} violates {len(concurrent) + 1} predicates: {', '.join([entry['render']] + labels)}"}
                if witness is not None:
                    stats["witnesses_synthesized"] += 1
                    stats["masked_predicates"] += 1
                    record.update(status="masked", witness=_safe(witness["value"]))
                    extra["suggested_mutation"] = _witness_diag(witness)
                    blocking.append(_diagnostic(
                        "masked_negative", first_obs.test, symbol, entry,
                        f"negative call {first_obs.call_source!r} for {symbol} violates predicate {entry['render']} only jointly with {', '.join(labels)}; isolate it with {_render_params(witness['params'])} (violates only {entry['render']})",
                        extra))
                else:
                    stats["subsumed_predicates"] += 1
                    record.update(status="masked_unwitnessed", witness_failure="no_isolating_witness")
                    extra["witness_failure"] = "no_isolating_witness"
                    warnings.append(_diagnostic(
                        "masked_negative_unwitnessed", first_obs.test, symbol, entry,
                        f"negative call {first_obs.call_source!r} for {symbol} violates {entry['render']} only jointly with {', '.join(labels)} and no single-violation witness could be synthesized; advisory only",
                        extra))
                predicates.append(record)
                continue
            if has_unresolved or not emit_missing:
                record["status"] = "unknown" if has_unresolved else "missing_disabled"
                predicates.append(record)
                continue
            witness = synthesize_isolation_witness(domain, entries, entry,
                                                   positive_values, caps["max_candidates"])
            if witness is None:
                stats["subsumed_predicates"] += 1
                record.update(status="subsumed", witness_failure="no_isolating_witness")
                warnings.append(_diagnostic(
                    "predicate_negative_unwitnessed", default_test, symbol, entry,
                    f"predicate {entry['render']} for {symbol} has no observed negative and no single-violation witness could be synthesized (subsumed/unresolved); advisory only",
                    {"tests": tests_for_symbol, "witness_failure": "no_isolating_witness"}))
                predicates.append(record)
                continue
            stats["witnesses_synthesized"] += 1
            stats["missing_predicates"] += 1
            record.update(status="missing", witness=_safe(witness["value"]))
            blocking.append(_diagnostic(
                "missing_predicate_negative", default_test, symbol, entry,
                f"predicate {entry['render']} for {symbol} is never violated by a negative observation; add an isolating negative such as {_render_params(witness['params'])}",
                {"tests": tests_for_symbol,
                 "suggested_mutation": _witness_diag(witness),
                 "witness": _safe(witness["value"])}))
            predicates.append(record)
    blocking.sort(key=_diagnostic_key)
    warnings.sort(key=_diagnostic_key)
    predicates.sort(key=lambda item: (str(item.get("symbol") or ""),
                                      str(item.get("parameter") or ""),
                                      str(item.get("predicate_id") or "")))
    if len(blocking) > caps["max_findings"]:
        stats["findings_truncated"] = len(blocking) - caps["max_findings"]
        blocking = blocking[:caps["max_findings"]]
    if len(warnings) > caps["max_warnings"]:
        stats["warnings_truncated"] = len(warnings) - caps["max_warnings"]
        warnings = warnings[:caps["max_warnings"]]
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings,
            "stats": stats, "predicates": predicates}
