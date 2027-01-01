"""Instrument the QSA decision points.

Logs, once per process with GGML_LOG_QSA=1:
  - in build_attn_inp_attn_mask: fused_kv_rows, kv_unified, n_kv_rows, n_kv
  - in build_attn_mha: whether kv_rows was passed and n_kv_max (the sparse list
    length), so we can tell which mechanism Qwen4 is actually using.
"""
import sys
from pathlib import Path

g = Path(sys.argv[1]) / "src" / "llama-graph.cpp"
s = g.read_text(encoding="utf-8")

if "QSA_DIAG" in s:
    print("already patched")
    raise SystemExit(0)

A1 = """    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {"""
B1 = """    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (getenv("GGML_LOG_QSA")) { // QSA_DIAG
        static bool qsa_logged = false;
        if (!qsa_logged) {
            qsa_logged = true;
            LLAMA_LOG_INFO("%s: QSA_DIAG fused_kv_rows=%d kv_unified=%d n_kv_rows=%u n_kv=%u n_tokens=%u\\n",
                           __func__, (int) cparams.fused_kv_rows, (int) cparams.kv_unified,
                           n_kv_rows, (unsigned) attn_mask.n_kv, (unsigned) ubatch.n_tokens);
        }
    }

    if (n_kv_rows == 0) {"""
if A1 not in s:
    print("anchor1 missing")
    raise SystemExit(2)
s = s.replace(A1, B1, 1)

A2 = "    ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));"
B2 = ("    if (getenv(\"GGML_LOG_QSA\")) { // QSA_DIAG\n"
      "        static bool qsa_mha_logged = false;\n"
      "        if (!qsa_mha_logged) {\n"
      "            qsa_mha_logged = true;\n"
      "            LLAMA_LOG_INFO(\"%s: QSA_DIAG kv_rows=%d n_kv_max=%d n_kv=%lld\\n\",\n"
      "                           __func__, kv_rows ? 1 : 0, (int) n_kv_max, (long long) k->ne[1]);\n"
      "        }\n"
      "    }\n"
      + A2)
if A2 not in s:
    print("anchor2 missing")
    raise SystemExit(3)
s = s.replace(A2, B2, 1)

g.write_text(s, encoding="utf-8")
print("instrumented", g)
