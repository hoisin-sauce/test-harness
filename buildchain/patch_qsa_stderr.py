"""QSA diagnostics must bypass the llama log filter (INFO from the library is
suppressed in server mode), so print straight to stderr."""
import sys
from pathlib import Path

g = Path(sys.argv[1]) / "src" / "llama-graph.cpp"
s = g.read_text(encoding="utf-8")
n = 0
for old, new in (
    ('LLAMA_LOG_INFO("%s: QSA_DIAG fused_kv_rows', 'fprintf(stderr, "%s: QSA_DIAG fused_kv_rows'),
    ('LLAMA_LOG_INFO("%s: QSA_DIAG kv_rows', 'fprintf(stderr, "%s: QSA_DIAG kv_rows'),
):
    if old in s:
        s = s.replace(old, new)
        n += 1
g.write_text(s, encoding="utf-8")
print("replaced", n)
