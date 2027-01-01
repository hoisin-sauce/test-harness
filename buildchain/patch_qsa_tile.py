"""Step 2: route kv_rows to VEC (decode) and TILE (prefill) on AMD.

Both kernels implement use_kv_rows at runtime; the selector previously forced
MMA_F16, whose RDNA instantiation does not exist (runtime error: no device code
for the arch). On AMD we now return:
  - VEC  when the vec_rows conditions hold (Q->ne[1] == 1, quantized K/V)
  - TILE otherwise (prefill), which needs the q8_0 instances from step 1
NVIDIA keeps the Turing MMA path.
"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml" / "src" / "ggml-cuda" / "fattn.cu"
s = p.read_text(encoding="utf-8")

if "kv_rows_amd_tile" in s:
    print("already patched")
    raise SystemExit(0)

OLD = """    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        const bool kv_rows_mma_ok =
            (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) ||
            (GGML_CUDA_CC_IS_AMD(cc) && (amd_wmma_available(cc) || amd_mfma_available(cc)));
        if (!(kv_rows_mma_ok && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }"""

NEW = """    // with kv_rows the kernel iterates over the mask columns; VEC (decode) and
    // TILE (prefill) both implement the row gather, MMA only on NVIDIA Turing+
    if (kv_rows) {
        if (!mask) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        const bool kv_rows_amd_tile = GGML_CUDA_CC_IS_AMD(cc);
        if (kv_rows_amd_tile) {
            return BEST_FATTN_KERNEL_TILE;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) &&
                Q->ne[0] != 40 && Q->ne[0] != 72) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        return BEST_FATTN_KERNEL_NONE;
    }"""

if OLD not in s:
    print("anchor missing")
    raise SystemExit(2)
p.write_text(s.replace(OLD, NEW, 1), encoding="utf-8")
print("selector patched:", p)
