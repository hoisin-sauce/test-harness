from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\llama.cpp-9b2\ggml\src\ggml-cuda\fattn-tile.cuh")
s = p.read_text(encoding="utf-8")

start = s.index("    if constexpr (!bias_indexed && !use_kv_rows && ggml_cuda_flash_attn_ext_tile_may_use_sparse")
end = s.index("    // Limit indexed bias tile widths", start)
new = '''    if constexpr (!bias_indexed && !use_kv_rows && ggml_cuda_flash_attn_ext_tile_may_use_sparse(DKQ, DV, ncols2, use_logit_softcap)) {
        if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV)) {
            const int nwarps = ggml_cuda_fattn_tile_get_nthreads(DKQ, DV, ncols2, cc) / warp_size;
            const int nbatch_fa = ggml_cuda_fattn_tile_get_nbatch_fa(DKQ, DV, ncols2, cc);
            fattn_kernel_t fattn_kernel = flash_attn_tile<DKQ, DV, 1, ncols2, use_logit_softcap, false, type_K, type_V, false, true>;
            launch_fattn<DV, 1, ncols2, T_K, T_V>
                (ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, true, true, false, true, warp_size);
            return;
        }
    }

'''
s = s[:start] + new + s[end:]

old_assert = 'static_assert(!use_sparse || (!bias_indexed && !use_kv_rows), "bad sparse configuration");'
new_assert = 'static_assert(!use_sparse || (ncols1 == 1 && !bias_indexed && !use_kv_rows), "bad sparse configuration");'
if old_assert in s:
    s = s.replace(old_assert, new_assert, 1)

p.write_text(s, encoding="utf-8")
print("sparse branch cleaned")
print("QSA/qsa markers left in file:", s.count("QSA_") + s.count("qsa_"))
