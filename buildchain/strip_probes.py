from pathlib import Path

base = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda")
tile = base / "fattn-tile.cuh"
cu = base / "fattn.cu"

s = tile.read_text(encoding="utf-8")
# remove QSA_SPN block
start = s.index("            {\n                static int64_t sp_n = 0;")
end = s.index("            }\n", s.index("if (sp_n <= 40)", start)) + len("            }\n")
s = s[:start] + s[end:]
# remove QSA_NCOLS2 block
start = s.index("    {\n        static int n2dbg = 0;")
end = s.index("    }\n", s.index("QSA_NCOLS2", start)) + len("    }\n")
s = s[:start] + s[end:]
tile.write_text(s, encoding="utf-8")

s = cu.read_text(encoding="utf-8")
# remove QSA_SHALL block
start = s.index("    {\n        static int dbg = 0;\n        if (Q->ne[1] == 1 && dbg < 4) {")
end = s.index("    }\n", s.index("QSA_SHALL", start)) + len("    }\n")
s = s[:start] + s[end:]
# restore the picker: drop the wrapper and the _impl name
start = s.index("static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst);")
end = s.index("static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst) {", start)
s = s[:start] + s[end:]
s = s.replace("static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst) {",
              "static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {", 1)
cu.write_text(s, encoding="utf-8")

print("probes stripped; remaining QSA_ markers:")
for f in (tile, cu):
    t = f.read_text(encoding="utf-8")
    print(f.name, sum(t.count(k) for k in ("QSA_SPN", "QSA_NCOLS2", "QSA_SHALL", "QSA_KERNEL_PICK")))
