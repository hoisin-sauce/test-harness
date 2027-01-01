"""Additional generic public case-family checks."""
from __future__ import annotations

import re


def has_leading_zero(value: object, rule: object = None) -> bool:
    if not isinstance(value, str) or not value:
        return False
    return bool(re.search(r"(?<!\d)0\d", value))


def check_extra_family(fam: str, observations: list[dict],
                       obligation: dict, symbol: str,
                       param: str) -> tuple[bool, str | None]:
    """Return (handled, missing_detail) for the extra family name."""
    if fam == "leading_zero_invalid":
        ok = any(
            item.get("symbol") == symbol and item.get("negative")
            and has_leading_zero(
                (item.get("param_values") or {}).get(param))
            for item in observations or [])
        if ok:
            return True, None
        return True, f"add a leading-zero invalid case for {param}"
    return False, None
