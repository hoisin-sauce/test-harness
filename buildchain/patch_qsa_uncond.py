"""Temporary: emit the QSA diagnostics unconditionally (once per process) to
determine whether the code path runs at all, independent of env propagation."""
import sys
from pathlib import Path

g = Path(sys.argv[1]) / "src" / "llama-graph.cpp"
s = g.read_text(encoding="utf-8")
n = s.count('if (getenv("GGML_LOG_QSA")) { // QSA_DIAG')
s = s.replace('if (getenv("GGML_LOG_QSA")) { // QSA_DIAG', 'if (true) { // QSA_DIAG')
g.write_text(s, encoding="utf-8")
print("unguarded", n)
