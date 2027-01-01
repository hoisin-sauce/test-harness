"""Design mode: requirements -> contract+invariants -> tests -> phases, validated before any code runs.

The model produces small JSON documents in sequence:

    D1  requirements, each with a source (spec line / visible test) and oracle
    D1C paired public API contract and invariants, cross-audited in both
        directions before tests/code exist
    D2  white-box and black-box tests, each mapped to a requirement and target
        drawn from the frozen contract
    D3  phases, each naming its clauses (requirements) and tests

Each stage is shape-checked before the next is requested.  The combined design
is validated deterministically (including contract completeness and
contract<->invariant co-design); an alignment turn on the same design model
then reviews it against the spec and visible tests.  That turn can return
cited mismatches (repaired narrowly through ``oracle.adversarial_loop``) or
clarifying questions when the requirement is ambiguous.

Contract gaps are a first-class fail-closed stop:

- explicit open questions stop with ``needs_clarification``;
- deterministic gaps that cannot be repaired in the bounded contract loop stop
  with ``needs_contract_spec`` and structured ``contract_gaps``/questions;
- answered questions are persisted to the standard test-environment lookup
  file (``<task_dir>/answers.json`` and ``<workspace>/tests/answers.json``) and
  injected as binding ``RESOLVED CLARIFICATIONS`` into every later design,
  repair and alignment prompt and are not asked again.

Nothing here talks to a server directly: callers pass ``chat_fn(messages, n)``.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

import agent_log as _agent_log
import design_contract as _dc
import events as _events
import oracle as _or
import workspace_guard as _wg
from prompt_context import planned_changes_block

ALLOWED_ORACLES = ("relation", "corpus", "naive", "contract", "example", "human")
KINDS = ("white", "black")






DESIGN_TOOL_HINT = (
    " If you need repository source first, reply with ONE JSON tool request: "
    '{"read":["relative/path.py"]}, {"grep":"pattern"}, {"docs":["relative/path.py"]}, '
    '{"find_symbol":["Class.method"]}, or {"read_range":[["relative/path.py",1,60]]}; '
    "the source is returned and you are asked again."
)

REQ_SYS = (
    "You are designing a Python change before any code is written. "
    "Extract the requirements from the task spec and the visible tests. "
    'Every requirement cites its source as "spec:<n>" (nth spec line) or "test:<test name>". '
    "Choose one oracle per requirement from: relation, corpus, naive, contract, example, human. "
    "Reply with ONLY JSON: "
    '{"requirements":[{"id":"R1","text":"short requirement","source":"spec:0","oracle":"contract"}]} '
    "Use ids R1, R2, ...; cover every spec line and every visible test. "
    "Keep requirements coarse: one per spec line or visible test, aim for 4-8 total, "
    "and do not split a spec line into micro-requirements."
    + DESIGN_TOOL_HINT
)

CONTRACT_SYS = (
    "You are co-designing the PUBLIC API CONTRACT and INVARIANTS before tests "
    "or code are written. The contract and invariants constrain each other: "
    "every invariant clause must be observable/testable through the contract's "
    "public API, and every contract parameter, default, keyword-only marker, "
    "constant, exception and dependency-injection protocol must have stated "
    "behavior. Derive the contract from the task spec, requirements, visible "
    "tests and API INDEX; never invent hidden implementation details or rename "
    "existing public APIs. For any external I/O, time, or environment-dependent "
    "behavior, require an injected protocol/callable dependency and forbid real "
    "network, disk, time or external I/O access. "
    "If an exact value, signature, protocol or edge behavior is required but "
    "the spec is ambiguous, put a concise question in open_questions instead "
    "of guessing; record explicit greenfield decisions as assumptions. Reply "
    "with ONLY JSON: "
    '{"api_contract":{"exports":[{"module":"pkg.mod","symbol":"name",'
    '"kind":"function|class|method|constant|exception|protocol",'
    '"signature":"name(a, b=1, *, c=None)","parameters":{"a":"purpose",'
    '"b":"purpose","c":"purpose"},"returns":"...","raises":[],'
    '"behavior":["observable rule"],"contract_refs":["R1"],'
    '"testability":"how to inject/fake dependencies"}],'
    '"testability":["global testability rules"],"open_questions":[]},'
    '"invariants":[{"id":"I1","statement":"...","contract_refs":["name"],'
    '"covers":["name"],"target":"pkg.mod:name","oracle":"relation"}]} '
    "Include every callable constant and exception that is part of the public "
    "surface required by the spec, tests or invariants (names defined by the "
    "task's own package/module); do not list built-in exceptions such as "
    "ValueError, TypeError or KeyError as separate exports - record them in "
    "the relevant export's raises list instead. Do not declare module-level "
    "helper constants, classes or functions as public exports unless the task "
    "spec, requirements, invariants or public test surface name them as public "
    "API; keep internal helper constants private. For constant, attribute or "
    "module exports, signature may be the bare symbol name or a NAME: type "
    "annotation; for exception exports it may be the bare symbol name or "
    "constructor syntax such as ErrorType(*args, **kwargs). Do not invent "
    "CONSTANT() call signatures for non-callable values. Even when D1 requirements or "
    "API INDEX are provided, the binding API CONTRACT and INVARIANTS you emit "
    "must restate every callable constant and exception required by the spec, "
    "tests or invariants, with its full signature, parameters, return value, "
    "raises and observable behavior. The invariants must collectively cover "
    "every observable contract behavior and transformation step (validation "
    "rules, each transformation, normalization, ordering or formatting step, "
    "defaults, bounds, edge cases and error paths) as falsifiable "
    "statements; never omit a behavior or cover it only with a concrete example. "
    "Each export needs at least one contract_refs requirement id; each invariant "
    "must reference only contract symbols. Export kind rules: a constant must "
    "include the exact JSON 'value'; an exception must include 'when' (when it "
    "is raised) and 'bases' (e.g. [\"Exception\"]). Declare an injected "
    "dependency protocol export ONLY when the spec defines a method-bearing "
    "interface on an injected parameter; use kind 'protocol', put the interface "
    "method as the symbol '<parameter>.<method>' in the module that uses it, "
    "with signature '<method>(args...)', parameter purposes, returns and "
    "behavior. Simple injected callables are function parameters and must not "
    "be added as extra protocol exports; do not invent extra protocol class "
    "names that the spec does not name. For a set-like constant, encode 'value' "
    "as a JSON array of its members (never as a JSON object) preserving set "
    "semantics; for a sequence or tuple constant encode an ordered JSON array. "
    "The raises list must contain only exception types that are part of the "
    "API contract; do not list incidental or out-of-contract errors (for "
    "example natural runtime errors from inputs that the spec places outside "
    "the contract). Where the public spec defines a deterministic closed-form "
    "rule for an export, you may attach optional public metadata 'rules': "
    "{'formula':'tiny pure arithmetic expression over signature parameter names'} "
    "and/or 'examples':[{'args':[...],'kwargs':{},'expected':...}]. Only include "
    "rules/examples explicitly grounded in the public spec, use signature "
    "parameter names and JSON literals, and never put arbitrary code, imports or "
    "unstated behavior in them. "
    "Planner quality rules: every invariant must name the contract export(s) "
    "it constrains and state a falsifiable, observable predicate over a stated "
    "input domain; state boundary conditions, return shape, defaults, "
    "keyword-only rules and exact exception classes/triggering conditions only "
    "when the spec supports them. Avoid vague wording such as 'works "
    "correctly', 'reasonable', 'appropriate', 'properly' or 'handles well' "
    "without an observable check; avoid duplicate or overlapping invariants "
    "(merge related clauses into one concise semicolon-separated statement); "
    "never assert private attributes, synthetic helper APIs or unstated "
    "validation. Keep each contract behavior statement concrete and "
    "observable, and make rules/examples consistent with behavior and "
    "signature parameter names. "
    + DESIGN_TOOL_HINT
)

TEST_SYS = (
    "You are designing white-box and black-box tests for the requirements using "
    "the binding API CONTRACT and INVARIANTS. "
    "White-box tests call internal functions/classes directly; black-box tests go through the public API. "
    'Each test maps to one requirement id and names its target as "module:symbol" '
    '(for example "<package>.module:Class.method"); targets must exist in the API CONTRACT. '
    "Every visible test must be listed in covers by at least one black-box test. "
    "oracle is one of: relation, corpus, naive, contract, example, human. "
    "Reply with ONLY JSON: "
    '{"tests":[{"id":"W1","kind":"white","requirement":"R1","target":"module:symbol",'
    '"oracle":"naive","assertion":"what the test asserts","covers":[]}]} '
    "Reference the requirement ids exactly as given; every requirement id must have at least one "
    "test. Include at least one white-box and one black-box test; keep ids W1.. for white, B1.. for black. "
    "Tests must cover every invariant through the APIs named in it."
    + DESIGN_TOOL_HINT
)

PHASE_SYS = (
    "You are planning the phases that implement the requirements and tests. "
    "Create at least 3 phases. Each phase lists the files it touches, requirement ids in clauses, "
    "test ids in tests, and earlier phase ids in depends_on. Every required file, requirement and "
    "test must appear in at least one phase. Aim for 3-4 phases. Keep the API CONTRACT and "
    "INVARIANTS consistent and binding; never drop or contradict a contract symbol/constant/"
    "exception/default or an invariant clause. Return the binding INVARIANTS list from the "
    "prompt unchanged (same ids, statements, contract_refs, covers, targets and oracles); do not "
    "summarize, merge, shorten or replace it. "
    "Reply with ONLY JSON: "
    '{"phases":[{"id":1,"goal":"short goal","files":["relative/path.py"],'
    '"clauses":["R1"],"tests":["W1"],"depends_on":[]}],"invariants":[{"id":"I1",'
    '"statement":"...","contract_refs":["name"],"covers":["name"],'
    '"target":"pkg.mod:name","oracle":"relation"}]}'
    + DESIGN_TOOL_HINT
)

# Role-focused alignment subagents.  They review the same validated design
# independently and their cited issues/questions are merged deterministically.
ALIGN_CRITICS = (
    ("coverage", "Focus on requirement/test/visible-test coverage and contradictions "
                 "between requirements, the API contract and designed tests."),
    ("phases", "Focus on phase ordering, depends_on dependencies, file ownership/scope, "
               "clause/test mapping and invariants."),
    ("questions", "Focus on genuine ambiguities in the specification, API contract or "
                  "invariants that warrant a clarifying question; respect RESOLVED CLARIFICATIONS."),
    ("contract", "Focus on contract+invariant co-design: every invariant must "
                 "be falsifiable and observable through contract APIs, every "
                 "contract parameter/default/constant/exception/protocol must "
                 "have defined behavior, and external I/O, time or environment "
                 "dependencies must be injectable. Flag vague/unfalsifiable "
                 "invariant wording, duplicate or overlapping invariants, "
                 "missing failure/boundary/default behavior, and any "
                 "inconsistent rules/formula/examples. Ask questions when a "
                 "required detail is unspecified."),
)














REPAIR_SYS = (
    "You are repairing a design so it passes validation. Return ONLY the sections that must change, "
    "as a JSON object containing one or more complete corrected lists: requirements, tests, phases "
    "or invariants, or the complete corrected api_contract object. Omit every unchanged section; "
    "never rewrite a section that does not need to change. Keep every passing item and keep the "
    "contract and invariants consistent. Fix only reported validation evidence, including "
    "falsifiability/precision of invariants, duplicate invariant statements, and inconsistent "
    "rules/formula/examples; preserve unaffected items. Reply with ONLY JSON."
    + DESIGN_TOOL_HINT
)

SUPERVISOR_SYS = (
    "You are reviewing a design against the task specification and visible tests. "
    "Return two optional lists. "
    "issues: a genuine mismatch, ONLY if you quote the exact specification or visible-test text "
    "that the design violates. "
    "questions: a clarifying question when the spec/visible tests/API contract are ambiguous or "
    "the design could satisfy them in materially different ways; state the ambiguity and offer "
    "concise options. Never ask a question that is already answered in RESOLVED CLARIFICATIONS, "
    "even if reworded, and never contradict a resolved answer in the design. "
    "Also flag contract/invariant inconsistencies (an invariant not testable through the public "
    "contract, or a contract parameter/default/constant/exception/protocol without defined "
    "behavior or injection), vague or unfalsifiable invariant wording, duplicate/overlapping "
    "invariants, and rules/formula/examples that contradict contract behavior. No style issues. "
    "If the design is aligned and unambiguous, return "
    "empty lists. Reply with ONLY JSON: "
    '{"verdict":"aligned|mismatch|questions",'
    '"issues":[{"item":"W2","quote":"exact text","why":"what the design gets wrong"}],'
    '"questions":[{"item":"R2","text":"question","options":["option a","option b"],'
    '"why":"the ambiguity","quote":"optional exact ambiguous text"}]}'
    + DESIGN_TOOL_HINT
)




# ---------------------------------------------------------------------------
# workspace facts used by the validator
# ---------------------------------------------------------------------------











# ---------------------------------------------------------------------------
# deterministic design validator
# ---------------------------------------------------------------------------





# Public helpers for the contract co-design gate and standard answer lookup.
normalize_contract = _dc.normalize_contract
signature_info = _dc.signature_info
contract_check = _dc.contract_check
questions_from_contract_gaps = _dc.questions_from_failures
standard_answer_paths = _dc.standard_answer_paths
load_standard_answers = _dc.load_standard_answers
persist_standard_answers = _dc.persist_standard_answers


# ---------------------------------------------------------------------------
# supervisor / alignment filtering (citation rule + clarifying questions)
# ---------------------------------------------------------------------------















# ---------------------------------------------------------------------------
# staged generation, alignment and the adversarial loop
# ---------------------------------------------------------------------------

# --- compatibility facades (implementation lives in harness) ---
import harness.design.stage as _new_mod

def _legacy_facade(name, target):
    impl = getattr(target, 'impl', target)
    def _facade(*args, **kwargs):
        return impl(*args, **kwargs)
    _facade.__name__ = name
    _facade.__qualname__ = name
    _facade.__doc__ = getattr(impl, '__doc__', None)
    _facade.__wrapped__ = impl
    _facade.__harness_impl__ = target
    return _facade

_sync_design_globals = _legacy_facade('_sync_design_globals', _new_mod._sync_design_globals)
current_stage_metadata = _legacy_facade('current_stage_metadata',
                                        _new_mod.current_stage_metadata)
norm_kind = _legacy_facade('norm_kind', _new_mod.norm_kind)
norm_oracle = _legacy_facade('norm_oracle', _new_mod.norm_oracle)
_default_design_fanout = _legacy_facade('_default_design_fanout', _new_mod._default_design_fanout)
_map_parallel = _legacy_facade('_map_parallel', _new_mod._map_parallel)
_partition = _legacy_facade('_partition', _new_mod._partition)
_next_test_id = _legacy_facade('_next_test_id', _new_mod._next_test_id)
merge_tests = _legacy_facade('merge_tests', _new_mod.merge_tests)
merge_alignment_outputs = _legacy_facade('merge_alignment_outputs', _new_mod.merge_alignment_outputs)
_parse_lenient = _legacy_facade('_parse_lenient', _new_mod._parse_lenient)
visible_test_names = _legacy_facade('visible_test_names', _new_mod.visible_test_names)
collect_symbols = _legacy_facade('collect_symbols', _new_mod.collect_symbols)
_source_problem = _legacy_facade('_source_problem', _new_mod._source_problem)
_hashable = _legacy_facade('_hashable', _new_mod._hashable)
_target_problem = _legacy_facade('_target_problem', _new_mod._target_problem)
_str_list = _legacy_facade('_str_list', _new_mod._str_list)
design_check = _legacy_facade('design_check', _new_mod.design_check)
_norm = _legacy_facade('_norm', _new_mod._norm)
_question_key = _legacy_facade('_question_key', _new_mod._question_key)
filter_supervisor_issues = _legacy_facade('filter_supervisor_issues', _new_mod.filter_supervisor_issues)
filter_questions = _legacy_facade('filter_questions', _new_mod.filter_questions)
load_clarifications = _legacy_facade('load_clarifications', _new_mod.load_clarifications)
merge_clarifications = _legacy_facade('merge_clarifications', _new_mod.merge_clarifications)
_clar_block = _legacy_facade('_clar_block', _new_mod._clar_block)
_stage_ask = _legacy_facade('_stage_ask', _new_mod._stage_ask)
_visible_source = _legacy_facade('_visible_source', _new_mod._visible_source)
_api_index = _legacy_facade('_api_index', _new_mod._api_index)
_wait_for_live_answers = _legacy_facade('_wait_for_live_answers', _new_mod._wait_for_live_answers)
run_design_stage = _legacy_facade('run_design_stage', _new_mod.run_design_stage)
