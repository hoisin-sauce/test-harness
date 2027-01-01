"""Add a host-side MMQ config trace so we can prove which tile entry is used.

Wrap ggml_cuda_mmq_get_config (host overload in mmq.cuh) and print the selected
config once per distinct (type, J, fallback) at server runtime when
GGML_MMQ_TRACE is set. Diagnostic-only: must be reverted before any timing.
"""
import re
import shutil
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "mmq.cuh"
bak = p.with_suffix(".cuh.bak")
if not bak.exists():
    shutil.copy2(p, bak)

s = p.read_text(encoding="utf-8")
if "MMQ_TRACE" in s:
    print("already patched")
    raise SystemExit(0)

OLD = ("static __host__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(const ggml_type type, "
       "const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {")
NEW = '''static __host__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config_impl(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {'''

WRAP = '''static __host__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(const ggml_type type, const int J, const bool fallback, const int cc, const ggml_prec prec_src1) {
    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config_impl(type, J, fallback, cc, prec_src1);
    if (getenv("GGML_MMQ_TRACE")) {
        static int seen_type[512]  = {0};
        static int seen_j[512][256] = {{0}};
        static int total = 0;
        total++;
        const int t = (int) type;
        const int seen = (t >= 0 && t < 512 && J >= 0 && J < 256) ? seen_j[t][J] : 1;
        if (t >= 0 && t < 512 && J >= 0 && J < 256) {
            seen_j[t][J] = 1;
        }
        if (!seen) {
            fprintf(stderr, "MMQ_TRACE type=%d J=%d fb=%d nthreads=%d occ=%d I=%d Jcfg=%d k_vram=%d\\n",
                    t, J, (int) fallback, cfg.nthreads, cfg.occupancy, cfg.I, cfg.J, cfg.K_vram);
        }
        if (total % 4096 == 0) {
            fprintf(stderr, "MMQ_TRACE_CALLS %d\\n", total);
        }
        (void) seen_type;
    }
    return cfg;
}

'''

if OLD not in s:
    print("anchor missing")
    raise SystemExit(2)
s = s.replace(OLD, WRAP + NEW, 1)
p.write_text(s, encoding="utf-8")
print("patched", p)
print("backup", bak)
