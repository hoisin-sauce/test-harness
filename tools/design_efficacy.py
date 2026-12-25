"""Summarise design-mode efficacy from longscope result JSON files.

Usage:
    python tools/design_efficacy.py results/<run-a>.json results/<run-b>.json
    python tools/design_efficacy.py --json <files...>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def summarise(path: str | Path) -> dict:
    """Extract the comparable efficacy metrics from one longscope result file."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ta = d.get("two_agent") or {}
    des = ta.get("design") or {}
    calls = ta.get("calls") or []
    phases = ta.get("phases") or []
    ophases = ta.get("oracle_phases") or []
    gate = d.get("oracle_gate") or {}
    muts = ta.get("mutation") or []
    atests = ta.get("agent_tests") or []
    design_obj = des.get("design") if isinstance(des.get("design"), dict) else {}
    contract = design_obj.get("api_contract") if isinstance(
        design_obj.get("api_contract"), dict) else {}
    exports = [e for e in (contract.get("exports") or [])
               if isinstance(e, dict)]
    symbols = {str(e.get("symbol") or "") for e in exports}
    module_symbols = {(str(e.get("module") or ""),
                       str(e.get("symbol") or "")) for e in exports}
    invariants = design_obj.get("invariants") if isinstance(
        design_obj.get("invariants"), list) else []
    inv_with_refs = sum(
        1 for inv in invariants
        if (isinstance(inv, dict) and (inv.get("contract_refs") or inv.get("covers")))
        or (isinstance(inv, str)
            and any(s and s in inv for s in symbols)))
    design_tests = design_obj.get("tests") if isinstance(
        design_obj.get("tests"), list) else []
    targets_in = 0
    for t in design_tests:
        if not isinstance(t, dict) or ":" not in str(t.get("target") or ""):
            continue
        mod, sym = str(t["target"]).split(":", 1)
        if (mod.strip(), sym.strip()) in module_symbols \
                or sym.strip() in symbols:
            targets_in += 1
    d_stages = des.get("stages") if isinstance(des.get("stages"), dict) else {}
    c_stage = d_stages.get("contract") if isinstance(
        d_stages.get("contract"), dict) else {}
    return {
        "file": Path(path).name,
        "protocol": ta.get("protocol") or d.get("protocol"),
        "ok": d.get("ok"),
        "oracle_ok": d.get("oracle_ok"),
        "corpus_ok": d.get("corpus_ok"),
        "outcome": d.get("outcome"),
        "integrity_ok": (d.get("integrity") or {}).get("ok"),
        "visible_exit": (d.get("gates") or {}).get("visible", {}).get("exit"),
        "hidden_exit": ((d.get("gates") or {}).get("hidden") or {}).get("exit"),
        "elapsed_s": d.get("elapsed_s"),
        "design": {
            "present": bool(des),
            "status": des.get("status"),
            "rounds": des.get("rounds"),
            "reason": des.get("reason"),
            "elapsed_s": des.get("elapsed_s"),
            "requirements": len((des.get("design") or {}).get("requirements") or []),
            "tests": len((des.get("design") or {}).get("tests") or []),
            "phases": len((des.get("design") or {}).get("phases") or []),
            "supervisor_calls": (des.get("supervisor") or {}).get("calls"),
            "supervisor_kept": (des.get("supervisor") or {}).get("kept"),
            "supervisor_dropped": (des.get("supervisor") or {}).get("dropped"),
            "repair_calls": len(des.get("repair_calls") or []),
            "failures": len(des.get("failures") or []),
            "conflicts": len(des.get("conflicts") or []),
            "questions": len(des.get("questions") or []),
            "clarifications": len(des.get("clarifications") or []),
            "clarification_rounds": len(des.get("clarification_rounds") or []),
            "needs_clarification": des.get("status") == "needs_clarification",
            "needs_contract_spec": des.get("status") == "needs_contract_spec",
            "contract_exports": len(exports),
            "contract_invariants": len(invariants),
            "invariants_with_contract_refs": inv_with_refs,
            "test_targets_in_contract": targets_in,
            "test_targets_total": len(design_tests),
            "contract_stage_ok": c_stage.get("ok"),
            "contract_repair_rounds": c_stage.get("repair_rounds"),
            "contract_repair_calls": len(d_stages.get("contract_repair_calls") or []),
            "contract_gaps": len(des.get("contract_gaps") or []),
        },
        "oracle": {
            "gate_counts": gate.get("counts"),
            "gate_mismatches": gate.get("mismatches"),
            "final_ok": (d.get("oracle") or {}).get("final", {}).get("ok"),
            "final_invariant_failures": len(
                (d.get("oracle") or {}).get("final", {}).get("invariant_failures") or []),
        },
        "phases": {
            "count": len(phases),
            "gate_pass": sum(1 for p in phases if (p.get("gate") or {}).get("exit") == 0),
            "oracle_invariant_failures": [
                len(p.get("invariant_failures") or []) for p in ophases],
            "oracle_pending_deltas": [len(p.get("pending_deltas") or []) for p in ophases],
        },
        "repairs": {
            "repair_calls": sum(1 for c in calls if "-repair" in str(c.get("stage", ""))),
            "applied": sum(len(c.get("applied") or []) for c in calls
                           if "-repair" in str(c.get("stage", ""))),
            "rejected": sum(len(c.get("rejected") or []) for c in calls
                            if "-repair" in str(c.get("stage", ""))),
        },
        "agent_tests": {
            "files": len(atests),
            "kept": sum(1 for a in atests if a.get("written") and not a.get("discarded")
                        and not a.get("vacuous")),
            "designed_present": sum(1 for a in atests for x in (a.get("designed") or [])
                                    if x.get("present")),
            "designed_total": sum(len(a.get("designed") or []) for a in atests),
        },
        "mutation": {
            "total": sum(m.get("total") or 0 for m in muts),
            "killed": sum(m.get("killed") or 0 for m in muts),
            "survived": sum(len(m.get("survived") or []) for m in muts),
            "uncovered": sum(len(m.get("uncovered") or []) for m in muts),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Print a compact JSON list of summaries (or a readable table)."""
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    files = [a for a in args if a != "--json"]
    if not files:
        print(__doc__)
        return 2
    rows = [summarise(f) for f in files]
    if as_json:
        print(json.dumps(rows, indent=1))
        return 0
    for r in rows:
        d, o, ph, rp, at, mu = r["design"], r["oracle"], r["phases"], r["repairs"], r["agent_tests"], r["mutation"]
        print(f"== {r['file']}  protocol={r['protocol']}  ok={r['ok']}  "
              f"outcome={r['outcome']}  oracle_ok={r['oracle_ok']}  corpus_ok={r['corpus_ok']}  "
              f"integrity_ok={r['integrity_ok']}  elapsed={r['elapsed_s']}s")
        if d["present"]:
            print(f"   design: status={d['status']} rounds={d['rounds']} "
                  f"reqs={d['requirements']} tests={d['tests']} phases={d['phases']} "
                  f"design_s={d['elapsed_s']} supervisor={d['supervisor_calls']} calls/"
                  f"{d['supervisor_kept']} kept/{d['supervisor_dropped']} dropped "
                  f"questions={d['questions']} clarifications={d['clarifications']} "
                  f"repair_calls={d['repair_calls']}")
            print(f"   contract: exports={d['contract_exports']} "
                  f"invariants={d['contract_invariants']} "
                  f"with_refs={d['invariants_with_contract_refs']} "
                  f"test_targets={d['test_targets_in_contract']}/{d['test_targets_total']} "
                  f"stage_ok={d['contract_stage_ok']} "
                  f"repair_rounds={d['contract_repair_rounds']} "
                  f"gaps={d['contract_gaps']} "
                  f"clarification_rounds={d['clarification_rounds']}")
        print(f"   oracle: gate={o['gate_counts']} final_ok={o['final_ok']} "
              f"inv_fail={o['final_invariant_failures']}")
        print(f"   phases: {ph['count']} gate_pass={ph['gate_pass']} "
              f"oracle_inv_fail={ph['oracle_invariant_failures']} "
              f"pending={ph['oracle_pending_deltas']}")
        print(f"   repairs: calls={rp['repair_calls']} applied={rp['applied']} rejected={rp['rejected']}")
        print(f"   agent_tests: {at['kept']}/{at['files']} kept, "
              f"designed_present={at['designed_present']}/{at['designed_total']}")
        print(f"   mutation: killed={mu['killed']}/{mu['total']} survived={mu['survived']} "
              f"uncovered={mu['uncovered']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
