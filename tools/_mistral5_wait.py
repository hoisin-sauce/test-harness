import sys
import time
import urllib.request
from pathlib import Path

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8095
timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
log = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\mistral5\server.log")
t0 = time.time()
last_size = -1
while time.time() - t0 < timeout:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                print("HEALTHY after", round(time.time() - t0, 1), "s", flush=True)
                sys.exit(0)
    except Exception as e:
        pass
    if log.exists():
        size = log.stat().st_size
        if size != last_size:
            last_size = size
    time.sleep(2)
print("TIMEOUT waiting for health after", round(time.time() - t0, 1), "s", flush=True)
sys.exit(2)
