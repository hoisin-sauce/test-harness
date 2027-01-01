"""Deterministic public-contract API card for test-blind prompt grounding.

The card is rendered exclusively from an already-normalized public API contract
and the public invariant metadata.  It never inspects a workspace, source file,
held-out fixture, gold test, mutant, or evaluation result.
"""
from __future__ import annotations

import json
from collections import OrderedDict

from harness.design import contract_eval as ce
from . import case_obligations as _case_obs

_MAX_VALUE_CHARS = 240
_MAX_BEHAVIOR_ITEMS = 12
_MAX_RAISES_ITEMS = 12


def _text(value: object) -> str:
    return str(value or "").strip()


def _as_list(value: object) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        return [value] if value.strip() else []
    return []


def _short(value: object, limit: int = _MAX_VALUE_CHARS) -> str:
    if isinstance(value, (dict, list, tuple, set, frozenset, bool, int, float)) \
            or value is None:
        try:
            shown = json.dumps(value, ensure_ascii=False, sort_keys=True,
                               default=repr)
        except (TypeError, ValueError):
            shown = repr(value)
    else:
        shown = str(value)
    shown = " ".join(shown.split())
    if len(shown) > limit:
        return shown[:max(1, limit - 3)] + "..."
    return shown


def _params_lines(entry: dict) -> list[str]:
    params = entry.get("parameters")
    lines: list[str] = []
    if isinstance(params, dict):
        for name, desc in params.items():
            label = _text(name)
            if not label:
                continue
            detail = _text(desc)
            lines.append(
                f"    parameter {label}: {detail}" if detail
                else f"    parameter {label}")
    elif isinstance(params, list):
        for item in params:
            if isinstance(item, dict):
                name = _text(item.get("name"))
                kind = _text(item.get("kind"))
                default = item.get("default")
                bits = [x for x in (kind, name) if x]
                line = "    parameter " + " ".join(bits)
                if default is not None:
                    line += f" (default={_short(default, 80)})"
                if _text(item.get("description")):
                    line += ": " + _text(item.get("description"))
                lines.append(line)
            elif _text(item):
                lines.append(f"    parameter {_text(item)}")
    return lines


def _entry_lines(entry: dict, invariant: dict | None) -> list[str]:
    symbol = _text(entry.get("symbol"))
    kind = _text(entry.get("kind")) or "export"
    signature = _text(entry.get("signature"))
    target = _text((invariant or {}).get("target"))
    target_symbol = target.split(":", 1)[1] if ":" in target else target
    covers = []
    for cover in _as_list((invariant or {}).get("covers")):
        name = _text(cover).split("(", 1)[0]
        for part in name.split("."):
            if part:
                covers.append(part)
    relevant = bool(
        target_symbol and (symbol == target_symbol
                           or symbol.split(".")[-1] == target_symbol.split(".")[-1])
    ) or bool(symbol and symbol in covers)

    header = f"  {kind} {symbol}" if symbol else f"  {kind}"
    if relevant:
        header += "  [referenced by invariant]"
    lines = [header]
    if signature:
        lines.append(f"    signature: {signature}")
    lines.extend(_params_lines(entry))

    if "value_kind" in entry and entry.get("value_kind") is not None:
        lines.append(f"    value_kind: {_short(entry.get('value_kind'), 80)}")
    if entry.get("rules") is not None:
        lines.append(f"    rules: {_short(entry.get('rules'), 240)}")
    formula = entry.get("formula")
    if formula is None and isinstance(entry.get("rules"), dict):
        formula = entry["rules"].get("formula")
    if formula is not None and str(formula).strip():
        lines.append(f"    public formula: {_short(formula, 240)}")
    if entry.get("formula") is not None:
        lines.append(f"    formula: {_short(entry.get('formula'), 240)}")
    examples = entry.get("examples")
    if examples is None and isinstance(entry.get("rules"), dict):
        examples = entry["rules"].get("examples")
    if examples is not None:
        lines.append(f"    examples: {_short(examples, 500)}")
        if isinstance(examples, (list, tuple)):
            for ex in examples[:6]:
                if not isinstance(ex, dict) or "expected" not in ex:
                    continue
                lines.append(
                    "    example check: args="
                    + _short(ex.get("args") or [], 120)
                    + " kwargs=" + _short(ex.get("kwargs") or {}, 120)
                    + " -> expected=" + _short(ex.get("expected"), 120))
        if formula is not None and str(formula).strip():
            lines.append(
                "    assertion guidance: derive expected values from the public "
                "formula over the test inputs; examples are additional fixed "
                "checks, not permission to hardcode values derivable from the "
                "formula")
        else:
            lines.append(
                "    assertion guidance: use exact literal expected values only "
                "for explicitly stated examples/values; prefer stated relations "
                "or dynamically derived expectations where available")
    if "value" in entry:
        lines.append(f"    value: {_short(entry.get('value'))}")
    if entry.get("defaults") is not None:
        lines.append(f"    defaults: {_short(entry.get('defaults'))}")
    if entry.get("keyword_only") is not None:
        lines.append(f"    keyword_only: {_short(entry.get('keyword_only'))}")
    if entry.get("bases") is not None:
        lines.append(f"    bases: {_short(entry.get('bases'))}")
    if entry.get("when") is not None:
        lines.append(f"    when: {_short(entry.get('when'))}")
    if entry.get("methods") is not None:
        lines.append(f"    methods: {_short(entry.get('methods'))}")
    if entry.get("attributes") is not None:
        lines.append(f"    attributes: {_short(entry.get('attributes'))}")
    if entry.get("out_of_scope") is not None:
        lines.append(f"    out_of_scope: {_short(entry.get('out_of_scope'))}")

    returns = _text(entry.get("returns"))
    if returns:
        lines.append(f"    returns: {returns}")

    raises = entry.get("raises")
    if raises:
        parsed = ce.parse_raises_list(raises)
        if not parsed:
            for item in _as_list(raises)[:_MAX_RAISES_ITEMS]:
                if _text(item):
                    lines.append(f"    raises: {_text(item)}")
        else:
            for item in parsed[:_MAX_RAISES_ITEMS]:
                if item.get("text"):
                    lines.append(f"    raises: {item['text']}")
    behavior = _as_list(entry.get("behavior"))[:_MAX_BEHAVIOR_ITEMS]
    for item in behavior:
        if _text(item):
            lines.append(f"    behavior: {_text(item)}")
    return lines


def render_contract_api_card(contract: object,
                             invariant: dict | None = None) -> str:
    """Render only public normalized contract metadata for blind prompts."""
    if not isinstance(contract, dict):
        contract = {}
    exports = [e for e in (contract.get("exports") or [])
               if isinstance(e, dict)]
    lines = [
        "BINDING PUBLIC API CONTRACT (binding public contract metadata only; "
        "no source or hidden implementation is provided):",
        "Use only the modules, symbols, signatures, parameters, defaults, "
        "keywords, constants, exceptions, and behavior listed here or in the "
        "invariant. Do not invent unstated exports, attributes, validation, "
        "return values, or exception classes.",
    ]
    if not exports:
        lines.append("(no contract exports declared)")
        return "\n".join(lines) + "\n"

    by_module: "OrderedDict[str, list[dict]]" = OrderedDict()
    for entry in exports:
        module = _text(entry.get("module")) or "(unspecified module)"
        by_module.setdefault(module, []).append(entry)

    for module in sorted(by_module):
        lines.append(f"module {module}:")
        entries = sorted(by_module[module],
                         key=lambda e: (_text(e.get("symbol")),
                                        _text(e.get("kind"))))
        for entry in entries:
            lines.extend(_entry_lines(entry, invariant))
    testability = _as_list(contract.get("testability"))
    if testability:
        lines.append("testability: " + "; ".join(
            _text(x) for x in testability if _text(x)))
    try:
        obligations = _case_obs.derive_case_obligations(contract, invariant)
        matrix = _case_obs.render_case_matrix(obligations)
    except (ValueError, TypeError, KeyError, AttributeError):
        matrix = ""
    if matrix.strip():
        lines.append("")
        lines.append(matrix.strip())
    return "\n".join(lines) + "\n"


def contract_api_card_stats(contract: object, invariant: dict | None = None) -> dict:
    """Small deterministic metadata summary for reports/tests."""
    if not isinstance(contract, dict):
        contract = {}
    exports = [e for e in (contract.get("exports") or [])
               if isinstance(e, dict)]
    modules = sorted({_text(e.get("module")) for e in exports if _text(e.get("module"))})
    card = render_contract_api_card(contract, invariant)
    return {
        "exports": len(exports),
        "modules": modules,
        "card_chars": len(card),
        "card_lines": len(card.splitlines()),
    }
