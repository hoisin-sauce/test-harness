"""Rejection accounting, find0 policy and repeated-error strategy state."""
from __future__ import annotations

import workspace_guard as _wg
from harness.phase.recovery import is_find_policy_rejection

HARD_REJECTION_CATEGORIES = {
    "find0", "stale", "syntax", "duplicate_def",
    "missing_symbol", "wrong_target", "doc",
}


class RejectionState:
    """Mutable rejection counters/strategy state shared across repair attempts."""

    def __init__(self, *, strategy: str = "normal", bad_path_limit: int = 6,
                 find0_limit: int = 1):
        self.reasons: list[str] = []
        self.categories: list[str] = []
        self.cat_counts: dict[str, int] = {}
        self.file_cat_counts: dict[str, dict[str, int]] = {}
        self.find0_by_path: dict[str, int] = {}
        self.find0_policy_by_path: dict[str, int] = {}
        self.find0_limit = max(1, int(find0_limit))
        self.bad_path_limit = max(1, int(bad_path_limit))
        self.bad_path_seen = False
        self.bad_path_bad_turns: set[str] = set()
        self.bad_path_invalid_paths: set[str] = set()
        self.bad_path_declared_paths: set[str] = set()
        self.consec_find0 = 0
        self.aborted: str | None = None
        self.strategy_state: dict = {
            "strategy": strategy, "switched": [],
            "switched_at_attempt": {}, "switched_paths": {},
        }

    def record_batch(self, rejs: list[dict], attempt_no: int, stage_name: str,
                     *, classify, small_path, strategy_by_category,
                     declared_paths) -> list[str]:
        cats: list[str] = []
        find0_seen_this_batch: set[str] = set()
        had_invalid_bad_path = False
        for r in rejs or []:
            why = str(r.get("why", ""))
            cat = classify(why)
            relp = str(r.get("path") or "").replace("\\", "/").lstrip("/")
            if cat == "bad_path":
                self.bad_path_seen = True
                norm_path = _wg.normalize_rel_path(r.get("path") or relp)
                if norm_path and norm_path in (declared_paths or ()):
                    # A task-declared target is never an invented path; keep
                    # it out of the abort counter and let the creation hint
                    # guide the next turn.
                    self.bad_path_declared_paths.add(norm_path)
                else:
                    had_invalid_bad_path = True
                    self.bad_path_invalid_paths.add(
                        norm_path or f"<{stage_name}:{attempt_no}>")
            cats.append(cat)
            self.reasons.append(why)
            self.categories.append(cat)
            self.cat_counts[cat] = self.cat_counts.get(cat, 0) + 1
            if relp:
                fc = self.file_cat_counts.setdefault(relp, {})
                fc[cat] = fc.get(cat, 0) + 1
            if cat == "find0":
                if is_find_policy_rejection(why):
                    # Policy-disabled find/replace is not a new anchor miss and
                    # must never exhaust the per-file find0 budget.
                    if relp:
                        self.find0_policy_by_path[relp] = (
                            self.find0_policy_by_path.get(relp, 0) + 1)
                    continue
                self.consec_find0 += 1
                if relp and relp not in find0_seen_this_batch:
                    find0_seen_this_batch.add(relp)
                    self.find0_by_path[relp] = (
                        self.find0_by_path.get(relp, 0) + 1)
                    # Reaching the limit requires symbol/whole_file/line-range
                    # edits on later turns (prior_find0 forbids find/replace),
                    # but never aborts the phase: the repair budget keeps
                    # running and the file stays restricted.
        if had_invalid_bad_path and not self.aborted:
            # Count failed turns (not individual edits in one reply): a single
            # batch with several rejected variants must get its corrected retry.
            self.bad_path_bad_turns.add(f"{stage_name}:{attempt_no}")
            if len(self.bad_path_bad_turns) >= self.bad_path_limit:
                self.aborted = (
                    f"bad_path limit {self.bad_path_limit} exceeded in phase over "
                    f"{len(self.bad_path_bad_turns)} turns; rejected invalid paths "
                    "outside the declared target list")
        if cats and not self.aborted:
            switched_at = self.strategy_state.setdefault("switched_at_attempt", {})
            switched_paths = self.strategy_state.setdefault("switched_paths", {})
            for r in rejs or []:
                why = str(r.get("why", ""))
                cat = classify(why)
                if cat not in HARD_REJECTION_CATEGORIES:
                    continue
                if cat == "find0" and is_find_policy_rejection(why):
                    continue
                relp = _wg.normalize_rel_path(r.get("path") or "")
                if (stage_name == "retry"
                        and cat in self.strategy_state["switched"]
                        and switched_at.get(cat, 0) < attempt_no):
                    prev_paths = switched_paths.get(cat) or set()
                    # Repeated hard rejections on the same file mean the
                    # switched strategy itself is failing. Give the switched
                    # strategy one corrected-retry turn after the first repeat
                    # before aborting.
                    repeat_key = f"{cat}|{relp}"
                    repeat_counts = self.strategy_state.setdefault(
                        "switched_repeats", {})
                    repeat_counts[repeat_key] = (
                        repeat_counts.get(repeat_key, 0) + 1)
                    if (not relp or not prev_paths
                            or relp in prev_paths) and repeat_counts[repeat_key] >= 2:
                        self.aborted = (
                            f"repeated {cat} rejection after switched "
                            f"strategy {self.strategy_state['strategy']}")
                        break
            if not self.aborted:
                if "bad_path" in cats:
                    target = "path_fix"
                elif "find0" in cats and any(
                        small_path(str(r.get("path") or ""))
                        for r in (rejs or [])
                        if classify(str(r.get("why", ""))) == "find0"):
                    target = "small_whole_file"
                elif "stale" in cats:
                    target = "stale"
                else:
                    target = strategy_by_category.get(cats[0], "minimal")
                self.strategy_state["strategy"] = target
                for r in rejs or []:
                    why = str(r.get("why", ""))
                    cat = classify(why)
                    if cat not in HARD_REJECTION_CATEGORIES:
                        continue
                    if cat == "find0" and is_find_policy_rejection(why):
                        continue
                    relp = _wg.normalize_rel_path(r.get("path") or "")
                    if cat not in self.strategy_state["switched"]:
                        self.strategy_state["switched"].append(cat)
                        switched_at[cat] = attempt_no
                    if relp:
                        switched_paths.setdefault(cat, set()).add(relp)
        elif stage_name == "retry":
            self.consec_find0 = 0
        return cats
