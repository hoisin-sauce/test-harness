from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda\fattn.cu")
s = p.read_text(encoding="utf-8")

old = "static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {"
new = '''static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst);

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    const best_fattn_kernel k = ggml_cuda_get_best_fattn_kernel_impl(device, dst);
    {
        static int dbg = 0;
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * M = dst->src[3];
        if (Q != nullptr && Q->ne[1] == 1 && dbg < 4) {
            dbg++;
            fprintf(stderr, "QSA_KERNEL_PICK k=%d n_kv=%lld n_kv_max=%d mask=%lldx%lldx%lld kvrows=%d bias_idx=%d\\n",
                    (int) k, (long long) K->ne[1], ggml_get_op_params_i32(dst, 4),
                    M ? (long long) M->ne[0] : -1, M ? (long long) M->ne[1] : -1, M ? (long long) M->ne[2] : -1,
                    dst->src[5] ? 1 : 0, (int) ggml_flash_attn_ext_bias_is_indexed(dst));
        }
    }
    return k;
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel_impl(const int device, const ggml_tensor * dst) {'''

if old not in s:
    raise SystemExit("anchor missing")
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("kernel-pick instrumentation added")
