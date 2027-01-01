from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda\fattn.cu")
s = p.read_text(encoding="utf-8")

# 1. drop the QSA_REJ diagnostic (restore the plain early return)
start = s.index("    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||")
end = s.index("        return false;\n    }", start) + len("        return false;\n    }")
s = s[:start] + """    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }""" + s[end:]

# 2. drop the QSA_KERNEL log + QSA_PREFILL override, keep the plain decode-only guard
start = s.index("    if (GGML_CUDA_CC_IS_RDNA(cc) && Q->ne[1] != 1) {")
end = s.index("    if (GGML_CUDA_CC_IS_AMD(cc)) {", start)
s = s[:start] + """    if (GGML_CUDA_CC_IS_RDNA(cc) && Q->ne[1] != 1) {
        return false; // sparse is 1 query/block; prefill stays dense
    }

""" + s[end:]

# 3. drop the QSA_PREFILL_GATE branch
start = s.index("            static const bool qsa_prefill_gate = getenv(\"QSA_PREFILL_GATE\") != nullptr;")
end = s.index("            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);", start)
s = s[:start] + s[end:]

# 4. drop the dense-switch log (keep the switch itself for A/B)
old = '''    if (GGML_CUDA_CC_IS_AMD(cc)) { // QSA_RDNA: allow sparse on RDNA; tile_may_use_sparse already validates the RDNA config
        static const bool qsa_force_dense = getenv("GGML_QSA_DENSE") != nullptr;
        if (qsa_force_dense) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                fprintf(stderr, "QSA_KERNEL: sparse disabled by GGML_QSA_DENSE\\n");
            }
            return false;
        }'''
new = '''    if (GGML_CUDA_CC_IS_AMD(cc)) { // QSA_RDNA: allow sparse on RDNA; tile_may_use_sparse already validates the RDNA config
        static const bool qsa_force_dense = getenv("GGML_QSA_DENSE") != nullptr;
        if (qsa_force_dense) {
            return false;
        }'''
if old in s:
    s = s.replace(old, new, 1)

# 5. drop the QSA_STATS block in the compaction wrapper
start = s.index("    // QSA_STATS: union-list size per query group")
end = s.index("}", s.index("per_q=%.1f", start)) + 1
s = s[:start] + s[end:]

# 6. revert the compaction ncols1=4 instantiation to upstream 1/8
old_c = '''    GGML_ASSERT(ncols1 == 1 || ncols1 == 4 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        ncols1 == 4       ? (n_queries % 4 != 0 ? flash_attn_mask_to_sparse_indices<4, true>
                                                                 : flash_attn_mask_to_sparse_indices<4, false>) :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;'''
new_c = '''    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;'''
if old_c in s:
    s = s.replace(old_c, new_c, 1)

p.write_text(s, encoding="utf-8")
print("fattn.cu cleaned; markers left:", s.count("QSA_") + s.count("qsa_"))
