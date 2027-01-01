from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda\fattn.cu")
s = p.read_text(encoding="utf-8")

anchor = "    if (GGML_CUDA_CC_IS_RDNA(cc) && Q->ne[1] != 1) {"
dbg = '''    {
        static int dbg = 0;
        if (Q->ne[1] == 1 && dbg < 4) {
            dbg++;
            fprintf(stderr, "QSA_SHALL ne1=%lld n_kv=%lld max=%d mask0=%lld mask1=%lld mask2=%lld kvrows=%d bias=%g\\n",
                    (long long) Q->ne[1], (long long) n_kv, n_kv_max,
                    mask ? (long long) mask->ne[0] : -1, mask ? (long long) mask->ne[1] : -1,
                    mask ? (long long) mask->ne[2] : -1, dst->src[5] ? 1 : 0, max_bias);
        }
    }

'''
if anchor not in s:
    raise SystemExit("anchor missing")
s = s.replace(anchor, dbg + anchor, 1)
p.write_text(s, encoding="utf-8")
print("shall_use_sparse debug added")
