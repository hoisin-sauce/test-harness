from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\tools\longscope_twoagent.py")
s = p.read_text(encoding="utf-8")

# 1) rebuild the prefix per phase so survey and act in the same phase share a
#    freshly-read snapshot; each phase boundary pays one prefill.
old = '''        for ph in phases:
            base = (f"You are working in a Python repository. The context below is the current source.\\n"
                    f"{prefix}\\n\\nTASK:\\n{spec}\\n\\nPHASE {ph.get('id')}: {ph.get('goal')}\\n")'''
new = '''        for ph in phases:
            # fresh snapshot for this phase: no stale copy to anchor against
            prefix = pack(ws, task.get("required_files", []))
            base = (f"You are working in a Python repository. The context below is the current source.\\n"
                    f"{prefix}\\n\\nTASK:\\n{spec}\\n\\nPHASE {ph.get('id')}: {ph.get('goal')}\\n")'''
assert old in s
s = s.replace(old, new)

# 2) drop the (now redundant) fresh block and add an in-phase retry when edits
#    are rejected, quoting the rejection reasons.
old2 = '''            cur_files = ph.get("files") or task.get("required_files", [])
            fresh = pack(ws, cur_files, 60000)
            act_msg = (base + "\\nCURRENT FILE CONTENTS (authoritative - use these exact strings for \\"find\\"):\\n"
                       + fresh + f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\nJSON:")'''
new2 = '''            act_msg = base + f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\nJSON:"'''
assert old2 in s
s = s.replace(old2, new2)

old3 = '''            applied, rejected = apply_edits(ws, patch.get("edits") or [])
            g = gate(ws) if gate else None'''
new3 = '''            applied, rejected = apply_edits(ws, patch.get("edits") or [])
            if rejected:
                rej = "; ".join(f"{r.get('path')}: {r.get('why')}" for r in rejected[:4])
                r4 = chat(EXEC_PORT, [{"role": "system", "content": EXECUTOR_SYS},
                                      {"role": "user", "content": base +
                                       f"\\nDIRECTIVES:\\n{dirs_txt}\\n\\n"
                                       f"YOUR PREVIOUS EDITS WERE REJECTED: {rej}\\n"
                                       "The \\"find\\" text must exist EXACTLY ONCE in the current contents above. "
                                       "Return corrected JSON edits:"}],
                          max(1200, n_act // 2))
                p4 = json_obj(r4.get("content") or "") or {"edits": salvage_edits(r4.get("content") or "")}
                a2, r2 = apply_edits(ws, p4.get("edits") or [])
                applied = applied + a2
                rejected = r2 if a2 else rejected
                out["calls"].append({"stage": f"phase{ph.get('id')}-retry", "role": "executor",
                                     "prompt_n": (r4.get("timings") or {}).get("prompt_n"),
                                     "predicted_n": (r4.get("timings") or {}).get("predicted_n"),
                                     "applied": a2, "rejected": r2})
            g = gate(ws) if gate else None'''
assert old3 in s
s = s.replace(old3, new3)

p.write_text(s, encoding="utf-8")
print("per-phase prefix rebuild + in-phase rejection retry")
