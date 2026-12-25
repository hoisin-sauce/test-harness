"""Extract the IQ2 static grids from ggml-quants.c and port iq2xs_init_impl
to build grid/map/neighbour tables for IQ2_XXS and IQ2_XS in numpy.

These tables are the input to the GPU IQ2 quantizer (tools/gpu_iq2_quantize.py).
Saves buildchain/stq_bench/iq2_tables.npz and prints consistency checks.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "buildchain" / "llama.cpp-basalt" / "ggml" / "src" / "ggml-quants.c"
OUT = ROOT / "buildchain" / "stq_bench" / "iq2_tables.npz"
KMAP_SIZE = 43692
NWANT = 2


def extract_array(text: str, decl: str) -> np.ndarray:
    """Parse a C numeric array declaration like 'static const uint16_t name[...] = { ... };'."""
    m = re.search(re.escape(decl) + r"\s*\[[^\]]*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise ValueError(decl)
    nums = re.findall(r"\d+", re.sub(r"//[^\n]*", "", m.group(1)))
    return np.array([int(x) for x in nums], dtype=np.int64)


def build_tables(kgrid: np.ndarray) -> dict:
    G = len(kgrid)
    grid = np.zeros((G, 8), np.int8)
    for k in range(G):
        for i in range(8):
            grid[k, i] = 2 * ((kgrid[k] >> (2 * i)) & 3) + 1

    kmap = np.full(KMAP_SIZE, -1, np.int32)
    for i in range(G):
        index = 0
        for k in range(8):
            q = (int(grid[i, k]) - 1) // 2
            index |= q << (2 * k)
        kmap[index] = i

    # neighbour lists: for each pattern not on the grid, keep the grid points
    # within the NWANT-th smallest distance level (matches the C loop)
    nb_list: list[list[int]] = []
    nb_counts = np.zeros(KMAP_SIZE, np.int32)
    pos_all = np.zeros((KMAP_SIZE, 8), np.int32)
    for k in range(8):
        pos_all[:, k] = 2 * ((np.arange(KMAP_SIZE) >> (2 * k)) & 3) + 1
    not_on_grid = np.where(kmap < 0)[0]
    g = grid.astype(np.int32)  # [G, 8]
    for i in not_on_grid:
        pos = pos_all[i]
        d2 = ((g - pos) ** 2).sum(1)  # [G]
        order = np.lexsort((np.arange(G), d2))
        d2s = d2[order]
        # keep all j with distance <= the NWANT-th distinct distance value
        # C loop: nhave starts 1 at d2[0]; when a strictly larger distance is
        # hit and nhave == NWANT -> break; else nhave += 1 and include.
        uniq = np.unique(d2s)
        limit = uniq[min(NWANT, len(uniq)) - 1]
        keep = order[d2s <= limit]
        nb_list.append([int(x) for x in keep])
        nb_counts[i] = len(keep)

    max_nb = int(nb_counts.max())
    nb_pad = np.full((KMAP_SIZE, max_nb), -1, np.int32)
    for idx, i in enumerate(not_on_grid):
        lst = nb_list[idx]
        nb_pad[i, :len(lst)] = lst
    return {"grid": grid, "kmap": kmap, "nb_count": nb_counts, "nb_pad": nb_pad}


def main() -> None:
    text = SRC.read_text(encoding="utf-8", errors="replace")
    kgrid256 = extract_array(text, "static const uint16_t kgrid_2bit_256")
    kgrid512 = extract_array(text, "static const uint16_t kgrid_2bit_512")
    print("kgrid_2bit_256:", len(kgrid256), "kgrid_2bit_512:", len(kgrid512))
    assert len(kgrid256) == 256 and len(kgrid512) == 512

    out = {}
    for name, kg in (("iq2_xxs", kgrid256), ("iq2_xs", kgrid512)):
        t = build_tables(kg)
        # checks: every grid point maps back to itself; every off-grid pattern has neighbours
        ok_grid = True
        for i in range(len(kg)):
            index = 0
            for k in range(8):
                q = (int(t["grid"][i, k]) - 1) // 2
                index |= q << (2 * k)
            ok_grid &= int(t["kmap"][index]) == i
        offgrid = t["kmap"] < 0
        ok_nb = bool((t["nb_count"][offgrid] > 0).all() and (t["nb_count"][~offgrid] == 0).all())
        print(f"{name}: grid {len(kg)} on_grid {int((t['kmap'] >= 0).sum())} off_grid {int(offgrid.sum())} "
              f"max_nb {int(t['nb_count'].max())} mean_nb {t['nb_count'][offgrid].mean():.1f} "
              f"grid_map_ok={ok_grid} nb_ok={ok_nb}")
        out[f"{name}_grid"] = t["grid"]
        out[f"{name}_kmap"] = t["kmap"]
        out[f"{name}_nb_count"] = t["nb_count"]
        out[f"{name}_nb_pad"] = t["nb_pad"]
    np.savez_compressed(OUT, **out)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
