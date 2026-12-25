import os
import subprocess
import sys
from pathlib import Path

import harness_paths as _hp

WHACK_PY = _hp.default_repo_root() / ".venv" / "Scripts" / "python.exe"


def run(cmd, cwd, env):
    p = subprocess.run(cmd, cwd=str(cwd), env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = [line for line in p.stdout.splitlines() if line.strip()][-1:]
    return p.returncode, (tail[0] if tail else "")


def main():
    if len(sys.argv) < 2:
        print("usage: gate_workspace.py <workspace> [log]")
        return 2
    ws = Path(sys.argv[1])
    log = Path(sys.argv[2]) if len(sys.argv) > 2 else ws / "gate.txt"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ws)
    env["WHACK26_LLM_PROVIDER"] = "mock"
    env["WHACK26_EMBED_PROVIDER"] = "mock"
    env["WHACK26_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("test_task_visible.py", "test_task_hidden.py"):
        (ws / "tests" / name).unlink(missing_ok=True)
    cmds = [
        ("main", [str(WHACK_PY), "-m", "pytest", "-q", "-m",
                  "not ui and not live", "-k", "not scrape_fetch",
                  "-p", "no:cacheprovider"]),
        ("scrape_fetch", [str(WHACK_PY), "-m", "pytest", "-q",
                          "tests/test_scrape_fetch.py", "-p", "no:cacheprovider"]),
        ("security", [str(WHACK_PY), "-m", "pytest", "-q",
                      "tests/test_scrape_fetch_security.py",
                      "-p", "no:cacheprovider"]),
        ("config", [str(WHACK_PY), "-m", "pytest", "-q", "tests/test_config.py",
                    "-k", "scrape_fetch", "-p", "no:cacheprovider"]),
    ]
    lines = []
    codes = {}
    for name, cmd in cmds:
        attempts = 6 if name == "scrape_fetch" else 1
        for attempt in range(1, attempts + 1):
            rc, tail = run(cmd, ws, env)
            if rc == 0:
                break
        codes[name] = rc
        lines.append(f"### {name}\n{tail}\nEXIT {rc}")
        print(f"{name}: {tail} (exit {rc})", flush=True)
        if name == "main" and rc != 0:
            break
    log.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", log)
    return 0 if all(c == 0 for c in codes.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
