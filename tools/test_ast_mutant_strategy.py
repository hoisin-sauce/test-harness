"""CPU-only tests for the AST mutant strategies in invariant_capability_bench.

Run: python -m pytest tools/test_ast_mutant_strategy.py -q
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import test_invariant_gold as gold

HERE = Path(__file__).resolve().parent


def _load_bench():
    path = HERE.parent / "buildchain" / "invariant_capability_bench.py"
    spec = importlib.util.spec_from_file_location("cap_bench", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BENCH = _load_bench()
SRC = gold.NORMALIZE_SRC


def _top_level_map(src: str) -> dict[str, str]:
    tree = ast.parse(src)
    out: dict[str, str] = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = ast.dump(n)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.dump(n)
    return out


def test_whole_module_variants_parse_and_are_distinct():
    variants = BENCH._ast_variants(SRC)
    assert len(variants) >= 4
    mutated = [m for _, m in variants]
    assert len(set(mutated)) == len(mutated)
    for _, m in variants:
        ast.parse(m)  # must stay valid Python


def test_targeted_variants_are_confined_to_the_scope():
    original = _top_level_map(SRC)
    variants = BENCH._ast_variants(SRC, scope="dedupe")
    assert variants, "expected at least one targeted mutant"
    for desc, m in variants:
        mutated = _top_level_map(m)
        for name, dump in original.items():
            if name == "dedupe":
                continue
            assert mutated.get(name) == dump, (
                f"targeted mutant {desc!r} changed {name} outside the scope")


def test_targeted_and_whole_module_differ():
    whole = {m for _, m in BENCH._ast_variants(SRC)}
    targeted = {m for _, m in BENCH._ast_variants(SRC, scope="dedupe")}
    assert targeted - whole, "targeted strategy must explore mutants the whole-module one misses"
