from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda\fattn-tile.cuh")
s = p.read_text(encoding="utf-8")

if "QSA_NCOLS2" in s:
    print("already patched")
    raise SystemExit(0)

anchor = "    const ggml_tensor * Q = dst->src[0];\n\n    const int id        = ggml_cuda_get_device();"
probe = '''    const ggml_tensor * Q = dst->src[0];

    {
        static int n2dbg = 0;
        if (n2dbg < 4) {
            n2dbg++;
            fprintf(stderr, "QSA_NCOLS2 ncols2=%d ne1=%lld dkq=%d dv=%d\\n",
                    ncols2, (long long) dst->src[0]->ne[1], DKQ, DV);
        }
    }

    const int id        = ggml_cuda_get_device();'''
if anchor not in s:
    print("anchor missing")
    raise SystemExit(2)
s = s.replace(anchor, probe, 1)
p.write_text(s, encoding="utf-8")
print("ncols2 probe inserted")
