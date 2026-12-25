"""GPU (ROCm torch) port of ggml's IQ2_XXS quantizer (quantize_row_iq2_xxs_impl).

Mirrors ggml-quants.c quantize_row_iq2_xxs_impl + make_qp_quants + the grid
lookup (kmap) / neighbour fallback (tables from gpu_iq2_tables.py).
Batched over (rows x blocks); torch float32 elementwise ops in the same
accumulation order as the C code for near bit-parity.

Usage (standalone check):
  python tools/gpu_iq2_quantize.py --selftest
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "buildchain" / "stq_bench" / "iq2_tables.npz"
GROUP_MAX_EPS = 1e-15


def load_tables(torch, device, kind: str = "iq2_xxs"):
    d = np.load(TABLES)
    grid = torch.from_numpy(d[f"{kind}_grid"].astype(np.int32)).to(device)      # [G,8]
    kmap = torch.from_numpy(d[f"{kind}_kmap"].astype(np.int64)).to(device)      # [43692]
    nb_pad = torch.from_numpy(d[f"{kind}_nb_pad"].astype(np.int64)).to(device)  # [43692,maxnb]
    nb_cnt = torch.from_numpy(d[f"{kind}_nb_count"].astype(np.int64)).to(device)
    return {"grid": grid, "grid_f": grid.float(), "kmap": kmap, "nb_pad": nb_pad, "nb_cnt": nb_cnt}


def make_qp_quants(torch, x, nmax: int, w):
    """Batched make_qp_quants: x, w [B, n] f32 -> L int32 [B,n], scale f32 [B]."""
    n = x.shape[1]
    maxv = x.max(dim=1).values
    zero = maxv < GROUP_MAX_EPS
    max_safe = torch.where(zero, torch.ones_like(maxv), maxv)
    iscale = nmax / max_safe
    L = torch.round(iscale[:, None] * x).to(torch.int32)
    scale = 1.0 / iscale
    diff = x - scale[:, None] * L.to(torch.float32)
    best_mse = (w * diff * diff).sum(dim=1)
    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        iscale_is = (0.1 * is_ + nmax) / max_safe
        scale_is = 1.0 / iscale_is
        l = torch.round(iscale_is[:, None] * x).to(torch.int32)
        l = torch.clamp(l, max=nmax)
        diff = x - scale_is[:, None] * l.to(torch.float32)
        mse = (w * diff * diff).sum(dim=1)
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        iscale = torch.where(better, iscale_is, iscale)
    sumlx = torch.zeros_like(maxv)
    suml2 = torch.zeros_like(maxv)
    L = torch.clamp(torch.round(iscale[:, None] * x).to(torch.int32), max=nmax)
    for i in range(n):
        wi = w[:, i]
        sumlx = sumlx + wi * x[:, i] * L[:, i].to(torch.float32)
        suml2 = suml2 + wi * L[:, i].to(torch.float32) * L[:, i].to(torch.float32)
    for _ in range(5):
        n_changed = torch.zeros_like(maxv, dtype=torch.int32)
        for i in range(n):
            wi = w[:, i]
            xi = x[:, i]
            Li = L[:, i].to(torch.float32)
            slx = sumlx - wi * xi * Li
            sl2 = suml2 - wi * Li * Li
            ok = (slx > 0) & (sl2 > 0)
            new_l = torch.clamp(torch.round(xi * sl2 / torch.where(ok, slx, torch.ones_like(slx))).to(torch.int32), max=nmax)
            slx2 = slx + wi * xi * new_l.to(torch.float32)
            sl2_2 = sl2 + wi * new_l.to(torch.float32) * new_l.to(torch.float32)
            accept = ok & (new_l != L[:, i]) & (slx2 * slx2 * suml2 > sumlx * sumlx * sl2_2)
            L[:, i] = torch.where(accept, new_l, L[:, i])
            sumlx = torch.where(accept, slx2, sumlx)
            suml2 = torch.where(accept, sl2_2, suml2)
            n_changed = n_changed + accept.to(torch.int32)
        if int(n_changed.max().item()) == 0:
            break
    scale_out = torch.where(suml2 > 0, sumlx / torch.where(suml2 > 0, suml2, torch.ones_like(suml2)), torch.zeros_like(suml2))
    scale_out = torch.where(zero, torch.zeros_like(scale_out), scale_out)
    L = torch.where(zero[:, None], torch.zeros_like(L), L)
    return L, scale_out


def nearest_grid(miss_u, xval8, waux8, scale, tables, torch):
    """For off-grid 8-patterns: pick best neighbour by weighted distance; return grid indices and L."""
    nb_pad = tables["nb_pad"]
    cnt = tables["nb_cnt"][miss_u]                      # [M]
    cand = nb_pad[miss_u]                                # [M, maxnb]
    valid = torch.arange(cand.shape[1], device=cand.device)[None, :] < cnt[:, None]
    idx = torch.clamp(cand, min=0)
    pg = tables["grid_f"][idx]                           # [M, maxnb, 8]  q values 1,3,5,7
    diff = scale[:, None, None] * pg - xval8[:, None, :]  # [M, maxnb, 8]
    d2 = (waux8[:, None, :] * diff * diff).sum(dim=2)    # [M, maxnb]
    d2 = torch.where(valid, d2, torch.full_like(d2, float("inf")))
    best = d2.argmin(dim=1)                               # [M]
    grid_index = cand[torch.arange(len(miss_u), device=cand.device), best]
    pg_best = tables["grid_f"][grid_index]               # [M,8]
    L = ((pg_best - 1) / 2).to(torch.int32)
    return grid_index, L


def quantize_iq2_xxs(torch, x, qw, tables, device, chunk_rows: int = 4096):
    """x [R, N] f32, qw [R, N] (or [1, N]) f32, N % 256 == 0.
    Returns uint8 bytes [R, N/256*66] of block_iq2_xxs (d fp16 + qs[16] u32)."""
    R, N = x.shape
    nbl = N // 256
    kmap = tables["kmap"]
    grid_f = tables["grid_f"]
    G = grid_f.shape[0]
    out = torch.empty((R, nbl * 66), dtype=torch.uint8, device=device)
    kMaxQ = 3
    # u bit weights for 8 positions: sum L[i] << 2i
    shift8 = (1 << (2 * torch.arange(8, device=device))).to(torch.int64)

    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        xc = x[r0:r1].reshape(-1, 256)                                # [B, 256]
        B = xc.shape[0]
        qwc = qw[r0:r1] if qw.shape[0] > 1 else qw.expand(r1 - r0, N)
        qwc = qwc.expand(r1 - r0, N).reshape(-1, 256)
        # sum of squares in C loop order
        sumx2 = torch.zeros(B, device=device, dtype=torch.float32)
        for i in range(256):
            xi = xc[:, i]
            sumx2 = sumx2 + xi * xi
        sigma2 = sumx2 / 256.0

        # per block we accumulate q2 [B, 16] uint32 and scales [B, 8]
        q2 = torch.zeros((B, 16), dtype=torch.int64, device=device)
        scales8 = torch.zeros((B, 8), dtype=torch.float32, device=device)
        max_scale = torch.zeros(B, dtype=torch.float32, device=device)

        for g in range(8):  # groups of 32 (QK_K/32)
            xb = xc[:, 32 * g: 32 * g + 32]                            # [B, 32]
            qg = qwc[:, 32 * g: 32 * g + 32]
            wt = qg * torch.sqrt(sigma2[:, None] + xb * xb)           # [B,32]
            waux = torch.sqrt(wt)
            # signs per 8-subblock k=0..3
            xval = torch.empty_like(xb)
            block_signs = torch.zeros((B, 4), dtype=torch.int64, device=device)
            for k in range(4):
                x8 = xb[:, 8 * k: 8 * k + 8]
                s = (x8 < 0)
                xval8 = torch.where(s, -x8, x8)
                sgn = (s.to(torch.int64) * (1 << torch.arange(8, device=device))).sum(dim=1)
                nflip_odd = (s.sum(dim=1) % 2) == 1
                ax = wt[:, 8 * k: 8 * k + 8] * x8 * x8
                imin = ax.argmin(dim=1)
                sel_mask = torch.zeros((B, 8), dtype=torch.bool, device=device)
                sel_mask[torch.arange(B, device=device), imin] = True
                flip = nflip_odd[:, None] & sel_mask
                xval8 = torch.where(flip, -xval8, xval8)
                sgn = torch.where(nflip_odd, sgn ^ (1 << imin), sgn)
                block_signs[:, k] = sgn & 127
                xval[:, 8 * k: 8 * k + 8] = xval8

            maxv = xval.max(dim=1).values
            zero_g = maxv < GROUP_MAX_EPS
            # default zero group
            L = torch.zeros((B, 32), dtype=torch.int32, device=device)
            scale_g = torch.zeros(B, dtype=torch.float32, device=device)
            # make_qp_quants over 32
            Lqp, scale = make_qp_quants(torch, xval, kMaxQ + 1, wt)
            scale = torch.where(zero_g, torch.zeros_like(scale), scale)
            L = torch.where(zero_g[:, None], L, Lqp)
            eff_max = scale * kMaxQ
            active = (eff_max > 0)

            best = torch.zeros(B, device=device, dtype=torch.float32)
            # per-subblock state
            Lbest = L.clone()
            bestscale = scale.clone()
            # candidate sweep is=-6..6
            for is_ in range(-6, 7):
                id_ = (2 * kMaxQ - 1 + is_ * 0.1) / torch.where(active, eff_max, torch.ones_like(eff_max))
                this_scale = 1.0 / id_
                Laux = torch.empty_like(xval, dtype=torch.int32)
                on_grid = torch.ones((B, 4), dtype=torch.bool, device=device)
                for k in range(4):
                    xv8 = xval[:, 8 * k: 8 * k + 8]
                    l = torch.round(0.5 * (id_[:, None] * xv8 - 1)).to(torch.int32)
                    l = torch.clamp(l, 0, kMaxQ - 1)
                    Laux[:, 8 * k: 8 * k + 8] = l
                    u = (l.to(torch.int64) * shift8[None, :]).sum(dim=1)  # [B]
                    gi = kmap[u]
                    miss = gi < 0
                    on_grid[:, k] = ~miss
                    if bool(miss.any()):
                        mi = torch.nonzero(miss, as_tuple=False).squeeze(1)
                        w8 = waux[:, 8 * k: 8 * k + 8][mi]
                        sc8 = this_scale[mi]
                        _, Lfix = nearest_grid(u[mi], xv8[mi], w8, sc8, tables, torch)
                        Laux[mi, 8 * k: 8 * k + 8] = Lfix
                q = (2 * Laux + 1).to(torch.float32)
                sumqx = (wt * xval * q).sum(dim=1)
                sumq2 = (wt * q * q).sum(dim=1)
                cand = (sumq2 > 0) & (sumqx * sumqx > best * sumq2)
                scale_new = sumqx / torch.where(sumq2 > 0, sumq2, torch.ones_like(sumq2))
                cand = cand & active
                best = torch.where(cand, scale_new * sumqx, best)
                bestscale = torch.where(cand, scale_new, bestscale)
                Lbest = torch.where(cand[:, None], Laux, Lbest)

            # final refinement pass if scale > 0
            pos = bestscale > 0
            Lfin = Lbest.clone()
            # reconstruct from grid at id = 1/scale
            idf = 1.0 / torch.where(pos, bestscale, torch.ones_like(bestscale))
            for k in range(4):
                xv8 = xval[:, 8 * k: 8 * k + 8]
                l = torch.round(0.5 * (idf[:, None] * xv8 - 1)).to(torch.int32)
                l = torch.clamp(l, 0, kMaxQ - 1)
                u = (l.to(torch.int64) * shift8[None, :]).sum(dim=1)
                gi = kmap[u]
                miss = gi < 0
                Lk = l.clone()
                if bool(miss.any()):
                    mi = torch.nonzero(miss, as_tuple=False).squeeze(1)
                    w8 = waux[:, 8 * k: 8 * k + 8][mi]
                    sc8 = bestscale[mi]
                    _, Lfix = nearest_grid(u[mi], xv8[mi], w8, sc8, tables, torch)
                    Lk[mi] = Lfix
                Lfin[:, 8 * k: 8 * k + 8] = torch.where(pos[:, None], Lk, Lfin[:, 8 * k: 8 * k + 8])
            q = (2 * Lfin + 1).to(torch.float32)
            sumqx = (wt * xval * q).sum(dim=1)
            sumq2 = (wt * q * q).sum(dim=1)
            scale_fin = sumqx / torch.where(sumq2 > 0, sumq2, torch.ones_like(sumq2))
            use_fin = pos & (sumq2 > 0)
            bestscale = torch.where(use_fin, scale_fin, bestscale)
            Lfin = torch.where(use_fin[:, None], Lfin, Lbest)
            # zero groups
            bestscale = torch.where(zero_g, torch.zeros_like(bestscale), bestscale)
            Lfin = torch.where(zero_g[:, None], torch.zeros_like(Lfin), Lfin)

            # negative scale flip
            neg = bestscale < 0
            bestscale = torch.abs(bestscale)
            block_signs = torch.where(neg[:, None], (~block_signs) & 127, block_signs)
            Lfin = torch.where(neg[:, None] & zero_g[:, None], Lfin, Lfin)  # (L unaffected; signs flipped)

            # pack q2 for this g: uint32 idx 2g, 2g+1
            for k in range(4):
                L8 = Lfin[:, 8 * k: 8 * k + 8].to(torch.int64)
                u = (L8 * shift8[None, :]).sum(dim=1)
                gi = kmap[u]
                gi = torch.clamp(gi, min=0)  # must be on grid (Lfin came from grid)
                q2[:, 2 * g] |= gi << (8 * k)
                q2[:, 2 * g + 1] |= block_signs[:, k] << (7 * k)
            scales8[:, g] = bestscale
            max_scale = torch.maximum(max_scale, bestscale)

        # pack scales + d
        has_any = max_scale > 0
        d32 = torch.where(has_any, max_scale / 31.0, torch.zeros_like(max_scale))
        d16 = d32.to(torch.float16)
        d32r = d16.float()
        id_ = 1.0 / torch.where(has_any, d32r, torch.ones_like(d32r))
        for g in range(8):
            l = torch.round(0.5 * (id_ * scales8[:, g] - 1)).to(torch.int64)
            l = torch.clamp(l, 0, 15)
            q2[:, 2 * g + 1] |= l << 28
        zero_block = ~has_any
        q2 = torch.where(zero_block[:, None], torch.zeros_like(q2), q2)
        # bytes: block = fp16 d + 64 bytes q2 (little endian)
        q2_32 = q2.to(torch.int64) & 0xFFFFFFFF
        out_u32 = out.view(torch.int32) if out.dtype != torch.uint8 else None
        # build per-block 66-byte rows: d16 bytes + q2 bytes
        q2_bytes = q2_32.to(torch.int32).view(torch.uint8).reshape(B, 64)  # little-endian on x86/GPU
        d_bytes = d16.view(torch.uint8).reshape(B, 2)
        blk = torch.cat([d_bytes, q2_bytes], dim=1)                      # [B, 66]
        out[r0:r1] = blk.reshape(r1 - r0, nbl * 66)
    return out


def selftest(torch, device):
    tables = load_tables(torch, device, "iq2_xxs")
    x = torch.randn(64, 2048, device=device)
    qw = torch.rand(64, 2048, device=device)
    t0 = time.time()
    out = quantize_iq2_xxs(torch, x, qw, tables, device)
    torch.cuda.synchronize() if device == "cuda" else None
    dt = time.time() - t0
    print(f"selftest: 64 rows x 2048 in {dt:.2f}s, out {tuple(out.shape)} dtype {out.dtype}")
    # sanity: finite structure
    print("first block bytes:", out[0, :16].cpu().numpy().tolist())


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu"
    if torch.cuda.is_available() and args.device == "cuda":
        print("using", torch.cuda.get_device_name(0))
    if args.selftest:
        selftest(torch, dev)
