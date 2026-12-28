"""Initial repair debug round: reasoning + tool calls -> repair plan.

Enabled by ``HARNESS_REPAIR_DEBUG_PLAN=1`` (debug round on attempt 1) or by
``HARNESS_REPAIR_ESCALATE=1`` (guarded ladder: raw JSON -> small thinking ->
debug+plan -> raw with plan).  Once per phase repair loop, the debug turn is
thinking-enabled, may issue multiple source-inspection tool requests, and
returns a repair plan (diagnosis, ordered steps, concrete edits) that the
harness executes through the current repair attempt and carries into later
attempts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import agent_log as _agent_log
from harness.config import HarnessConfig
from harness.prompting.parsing import (_edits_from_reply, _json_dict,
                                        _safe_model_reply)
from harness.prompting.reasoning import repair_reasoning_enabled

DEFAULT_REPAIR_DEBUG_REASONING_MESSAGE = (
    "Stop reasoning now and return the final repair plan JSON exactly as "
    "requested; no prose or markdown.")
DEFAULT_REPAIR_DEBUG_JSON_INSTRUCTION = (
    "Return ONE JSON object now with keys diagnosis (root cause), plan "
    "(ordered list of concrete repair steps), and edits (list of edit objects "
    "for CURRENT source). The harness executes these edits immediately; "
    "no prose or markdown.")


def _attempt_applied(rec: dict) -> bool:
    return bool(rec.get("applied")
                or rec.get("applied_before_auto_revert")
                or rec.get("applied_before_retry_revert"))


def _retry_exhausted(rec: dict) -> bool:
    return bool(rec.get("retry_attempted")
                or rec.get("retry_cycle_exhausted")
                or rec.get("retry_error"))


def _escalation_decision(rec: dict | None) -> tuple[bool, str]:
    """Guard escalation on real progress or an exhausted retry cycle.

    A pure edit-anchor/no-op rejection defers escalation while the attempt's
    own corrected retry can still handle it; once retry has run/exhausted or
    an edit was applied and the gate still fails, escalation is allowed.
    """
    if not isinstance(rec, dict):
        return False, "guard:no_previous_attempt"
    if _attempt_applied(rec):
        return True, "previous_attempt_applied_edits"
    if _retry_exhausted(rec):
        return True, "previous_attempt_retry_cycle_exhausted"
    return False, "guard:previous_attempt_retry_not_exhausted"


@dataclass
class RepairDebugState:
    enabled: bool = False
    n_predict: int = 2500
    budget_tokens: int = 4096
    budget_message: str = DEFAULT_REPAIR_DEBUG_REASONING_MESSAGE
    rounds: int = 4
    escalation: bool = False
    raw_attempts: int = 1
    thinking_attempts: int = 1
    raw_run: int = 0
    thinking_run: int = 0
    debug_run: int = 0
    current_attempt: int = 0
    current_tier: str = "normal"
    escalation_log: list[dict] = field(default_factory=list)
    done: bool = False
    block: str = ""
    info: dict | None = None

    @classmethod
    def from_env(cls, env=None) -> "RepairDebugState":
        cfg = HarnessConfig.from_env(env)
        ex = cfg.execution
        msg = (str(ex.repair_debug_reasoning_message or "").strip()
               or DEFAULT_REPAIR_DEBUG_REASONING_MESSAGE)
        escalate = bool(ex.repair_escalate)
        return cls(enabled=bool(ex.repair_debug_plan or escalate),
                   n_predict=max(1, int(ex.repair_debug_n)),
                   budget_tokens=max(0, int(ex.repair_debug_reasoning_budget)),
                   budget_message=msg,
                   rounds=max(0, int(ex.repair_debug_rounds)),
                   escalation=escalate,
                   raw_attempts=max(0, int(ex.repair_escalate_raw_attempts)),
                   thinking_attempts=max(0, int(
                       ex.repair_escalate_thinking_attempts)))

    def hint_prefix(self) -> str:
        return (self.block + "\n\n") if self.block else ""

    def begin_attempt(self, attempt: int, records: list[dict]) -> bool:
        """Select this attempt's tier and return whether normal turns reason.

        Escalation ladder: raw JSON attempts -> small-thinking JSON attempts ->
        one debug+plan round (guarded) -> raw JSON attempts with the plan.
        Without escalation, the original per-env reasoning/debug flags apply.
        """
        self.current_attempt = int(attempt)
        prev = (records[-2] if len(records) >= 2
                and isinstance(records[-2], dict) else None)
        curr = (records[-1] if records
                and isinstance(records[-1], dict) else None)
        if not self.escalation:
            tier = "debug" if (self.enabled and not self.done) else "normal"
            reasoning = bool(repair_reasoning_enabled())
            self.current_tier = tier
            if curr is not None:
                curr["repair_tier"] = "debug" if tier == "debug" else "raw"
                curr["repair_reasoning"] = reasoning
            return reasoning
        tier = "raw"
        trigger = ""
        if self.raw_run < self.raw_attempts:
            trigger = "raw_initial"
        elif self.thinking_run < self.thinking_attempts:
            allowed, trigger = _escalation_decision(prev)
            tier = "thinking" if allowed else "raw"
        elif self.enabled and not self.done:
            allowed, trigger = _escalation_decision(prev)
            tier = "debug" if allowed else "raw"
        else:
            trigger = "post_debug_raw"
        if tier == "raw":
            self.raw_run += 1
        elif tier == "thinking":
            self.thinking_run += 1
        else:
            self.debug_run += 1
        self.current_tier = tier
        reasoning = tier == "thinking"
        if curr is not None:
            curr["repair_tier"] = tier
            curr["repair_reasoning"] = reasoning
            curr["escalation_trigger"] = trigger
        self.escalation_log.append({
            "attempt": int(attempt), "tier": tier, "trigger": trigger,
            "prev_applied": bool(prev and _attempt_applied(prev)),
            "prev_retry_exhausted": bool(prev and _retry_exhausted(prev)),
        })
        return reasoning

    def escalation_summary(self) -> dict:
        return {"enabled": self.escalation,
                "raw_attempts": self.raw_attempts,
                "thinking_attempts": self.thinking_attempts,
                "raw_run": self.raw_run,
                "thinking_run": self.thinking_run,
                "debug_run": self.debug_run,
                "tiers": list(self.escalation_log)}


def _debug_message(prefix_actual: str, hint: str, extra_live: str,
                   diff_txt: str, small_guidance: str, rounds: int) -> str:
    return (
        prefix_actual
        + f"\n{hint}\n\n"
        + (small_guidance + "\n\n" if small_guidance else "")
        + (diff_txt + "\n\n" if diff_txt else "")
        + (extra_live + "\n\n" if extra_live else "")
        + "DEBUG ROUND: diagnose the failure before making edits. You may "
          f"ask for more source with up to {int(rounds)} read/grep/docs/"
          "find_symbol/read_range tool requests. When ready, return ONE JSON "
          "object with diagnosis, ordered plan steps, and concrete edits that "
          "the harness will execute as the repair plan. Use real repository "
          "paths and exact CURRENT text; no prose or markdown."
    )


def _normalise_plan_steps(raw) -> list[str]:
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    out: list[str] = []
    for item in items[:8]:
        text = str(item or "").strip()
        if text:
            out.append(text[:300])
    return out


def parse_debug_reply(reply: dict, wall_s: float = 0.0) -> tuple[dict, str, bool]:
    """Return ``(info, plan_block, executable)`` for a debug-round reply."""
    content = reply.get("content") or ""
    err = reply.get("error")
    obj = _json_dict(content)
    diagnosis = str(obj.get("diagnosis") or obj.get("cause") or "").strip()[:500]
    plan = _normalise_plan_steps(obj.get("plan") or obj.get("steps"))
    edits = [] if err else _edits_from_reply(content)
    lines: list[str] = []
    if diagnosis or plan:
        lines.append("DEBUG PLAN (from the initial reasoning round):")
        if diagnosis:
            lines.append(f"- diagnosis: {diagnosis}")
        for idx, step in enumerate(plan, 1):
            lines.append(f"- step {idx}: {step}")
        if edits:
            lines.append(f"- planned edits: {len(edits)}")
    block = "\n".join(lines)
    info = {
        "enabled": True,
        "error": str(err)[:200] if err else None,
        "diagnosis": diagnosis,
        "plan": plan,
        "edits": len(edits),
        "executable": bool(edits),
        "reasoning_chars": len(reply.get("reasoning") or ""),
        "timings": reply.get("timings") if isinstance(reply.get("timings"), dict) else {},
        "finish_reason": reply.get("finish_reason"),
        "wall_s": round(float(wall_s), 2),
    }
    return info, block, bool(edits)


def run_repair_debug_round(
        state: RepairDebugState, chat_fn, *, ws, port: int, system: str,
        prefix_actual: str, repair_msg: str, hint: str, extra_live: str,
        diff_txt: str, small_guidance: str, stage: str, phase, slot,
) -> dict:
    """Run the once-per-phase debug round; return executable reply or fallback."""
    if not state.enabled or state.done:
        return {"reply": None, "repair_msg": repair_msg}
    if state.escalation and state.current_tier != "debug":
        return {"reply": None, "repair_msg": repair_msg}
    state.done = True
    t0 = time.time()
    msg = _debug_message(prefix_actual, hint, extra_live, diff_txt,
                         small_guidance, state.rounds)
    reply = _safe_model_reply(
        chat_fn, ws, port, system, msg, state.n_predict,
        rounds=state.rounds, stage=stage, phase=phase, slot=slot,
        final_instruction=DEFAULT_REPAIR_DEBUG_JSON_INSTRUCTION,
        reasoning=True, reasoning_budget_tokens=state.budget_tokens,
        reasoning_budget_message=state.budget_message)
    info, block, executable = parse_debug_reply(
        reply, wall_s=time.time() - t0)
    info["attempt"] = state.current_attempt
    info["tier"] = state.current_tier
    state.block = block
    state.info = info
    _agent_log.log_action(
        "validator", f"Phase {phase} debug plan result",
        text=(f"diagnosis={info.get('diagnosis') or ''}\n"
              f"plan={info.get('plan') or []}\n"
              f"edits={info.get('edits')} executable={executable}\n"
              f"reasoning_chars={info.get('reasoning_chars')} "
              f"wall_s={info.get('wall_s')}\n"
              f"error={info.get('error')}"),
        phase=phase, data=info)
    updated_msg = repair_msg
    if not executable and block:
        updated_msg = repair_msg + "\n\n" + block
    return {"reply": reply if executable else None, "repair_msg": updated_msg}
