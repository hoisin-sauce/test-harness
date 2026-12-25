import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")
sys.path.insert(0, str(ROOT / "tools"))
import longscope_twoagent as ta

EXE = Path(os.environ.get("MISTRAL5_EXE") or (ROOT / "buildchain" / "build-hip-mistral5" / "bin" / "llama-server.exe"))
LOG = Path(os.environ.get("MISTRAL5_LOG") or (ROOT / "buildchain" / "mistral5" / "server.log"))
LOG.parent.mkdir(parents=True, exist_ok=True)
args = [str(EXE)] + sys.argv[1:]
line = " ".join(args)
print("LAUNCH", line, flush=True)
with open(LOG, "a", encoding="utf-8", errors="replace") as fh:
    fh.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} ===\n{line}\n")
    fh.flush()
    p = subprocess.Popen(args, cwd=str(EXE.parent), env=ta._env(), stdout=fh, stderr=subprocess.STDOUT)
    pidfile = LOG.with_suffix(".child.pid")
    try:
        pidfile.write_text(str(p.pid), encoding="ascii")
        rc = p.wait()
    except KeyboardInterrupt:
        p.terminate()
        rc = p.wait()
    finally:
        try:
            pidfile.unlink()
        except OSError:
            pass
print("EXIT", rc, flush=True)
sys.exit(rc)
