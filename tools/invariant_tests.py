"""Compatibility facade for the migrated invariant generator package."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from harness.invariant import config as _config
from harness.invariant import execution as _execution
from harness.invariant import prompts as _prompts


def _reexport(namespace: dict) -> None:
    for _mod in (_config, _prompts, _execution):
        for _name, _val in vars(_mod).items():
            if _name.startswith("__"):
                continue
            namespace[_name] = _val


_reexport(globals())
__all__ = sorted(
    k for k in globals()
    if not k.startswith("_") and k not in {"Path", "json", "os", "re", "ast",
                                            "shutil", "subprocess", "sys",
                                            "tempfile", "time", "argparse",
                                            "urllib"}
)


if __name__ == "__main__":
    raise SystemExit(main())
