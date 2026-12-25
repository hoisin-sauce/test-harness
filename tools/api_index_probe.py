"""Prototype: build a compact API index from the packed files (ast, no hand-writing)."""
import ast
import sys
from pathlib import Path


def api_index(ws: Path, files: list[str], max_defs_per_file: int = 60) -> str:
    out = []
    for rel in files:
        p = ws / rel
        if not p.exists() or p.suffix != ".py":
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        lines = [f"  {rel}:"]
        n = 0
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and n < max_defs_per_file:
                doc = (ast.get_docstring(node) or "").strip().splitlines()
                sig = ast.unparse(node.args) if hasattr(ast, "unparse") else ""
                lines.append(f"    def {node.name}({sig})" + (f"  # {doc[0][:70]}" if doc else ""))
                n += 1
            elif isinstance(node, ast.ClassDef) and n < max_defs_per_file:
                doc = (ast.get_docstring(node) or "").strip().splitlines()
                lines.append(f"    class {node.name}" + (f"  # {doc[0][:70]}" if doc else ""))
                n += 1
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and n < max_defs_per_file:
                        doc2 = (ast.get_docstring(sub) or "").strip().splitlines()
                        sig = ast.unparse(sub.args) if hasattr(ast, "unparse") else ""
                        lines.append(f"      def {sub.name}({sig})" + (f"  # {doc2[0][:60]}" if doc2 else ""))
                        n += 1
        if len(lines) > 1:
            out.append("\n".join(lines))
    if not out:
        return ""
    return "API INDEX (signatures from the current files):\n" + "\n".join(out) + "\n\n"


if __name__ == "__main__":
    ws = Path(sys.argv[1])
    files = sys.argv[2:]
    text = api_index(ws, files)
    print(f"chars {len(text)}  ~tokens {len(text)//4}")
    print(text[:2000])
