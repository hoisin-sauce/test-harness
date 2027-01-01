"""Central CLI for running and restoring longscope tasks.

Examples:
    python tools/run_tasks.py list
    python tools/run_tasks.py invariants
    python tools/run_tasks.py invariants --with-core -k guard
    python tools/run_tasks.py run --kernel build-hip-kvc-opt --tasks all
    python tools/run_tasks.py resume --restore-from <run-dir-or-journal> \
        --tasks <task-id> --restore-at phase:1:gate
"""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
_ROOT = _TOOLS.parent
for _path in (_ROOT, _TOOLS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from harness.runner.batch_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
