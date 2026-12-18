"""
recommender.py — the AI Agent Suggestion.

A second agent, run only when the operator asks for it. It reads the
conversation, a digest of every earlier turn and the latest turn in full, gives
a short comment — its reading of what happened — and proposes three or four
ways to continue: going deeper, testing robustness, trying a change to the
system, or stepping back to see something the operator has not asked about.

It is deliberately not a tool, and it runs nothing. Tool output in CONDUCTOR is
solver output; this is model reasoning, and the interface labels it as such.
Each suggestion is a self-contained prompt the operator can edit and send to
the orchestrator, which then runs the real analysis. The suggestion agent
therefore never produces an engineering figure of its own — the only numbers
it may write are ones already in the conversation, and those are traced with
the same provenance check the answers get.

Same provider and model as the orchestrator, called with no tools.

Pure logic apart from the single model call in `suggest`: the prompt, the
compact turn summary, parsing, grounding and the attention check are all
testable without a provider or a browser.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, NamedTuple

from . import usage
from .tool_registry import OVER_TIME
from .provenance import MISATTRIBUTED, UNGROUNDED, check_answer
from .turn_analysis import TurnAnalysisContext

logger = logging.getLogger(__name__)

ANGLES = ("deeper", "stress", "change", "step_back")
ANGLE_LABELS = {
    "deeper": "Deeper",
    "stress": "Stress",
    "change": "Change",
    "step_back": "Step back",
}
MAX_SUGGESTIONS = 4

# Clock control is left out of what the agent is told it can suggest: a
# suggestion names its timestamp explicitly, so the operator's view of the
# simulation clock is never moved by following one.
# Not studies to suggest: the clock, and recording what the operator states
# about the network (only they can say it).
_EXCLUDED_CAPABILITIES = frozenset({"get_current_timestamp", "advance_timestamp", "declare_network_facts"})

# How much of the conversation the agent sees. Older turns matter less than
# the cost of sending them on every request.
_MAX_MESSAGES = 10
_MAX_MESSAGE_CHARS = 2500
# Every earlier turn, one line each, built in code from its tool results — so a
# long session is not forgotten beyond the last few messages. Bounded: the
# newest lines are kept when it grows past this.
_MAX_DIGEST_CHARS = 6000


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class Suggestion(NamedTuple):
    angle: str
    title: str
    prompt: str
    why: str
    # Figures in `why` that appear nowhere in this conversation's evidence,
    # rendered for display ("1.07 p.u."). Empty when everything traced.
    unverified: tuple[str, ...] = ()
    # What the CIM layer contradicts or does not support in it (advisor_layer.Review.flags).
    layer: tuple[str, ...] = ()
    # The groups its prompt names by meaning, resolved against the layer (advisor_layer.group_phrases).
    groups: tuple[dict, ...] = ()

    def as_record(self) -> dict:
        return {
            "angle": self.angle,
            "title": self.title,
            "prompt": self.prompt,
            "why": self.why,
            "unverified": list(self.unverified),
            "layer": list(self.layer),
            "groups": list(self.groups),
        }


class SuggestionResult(NamedTuple):
    suggestions: tuple[Suggestion, ...]
    # The agent's reading of what happened, a few sentences, shown above the
    # suggestions. Opinion, labelled as such; its figures are checked like `why`.
    comment: str = ""
    comment_unverified: tuple[str, ...] = ()
    comment_layer: tuple[str, ...] = ()
    # The agent's own explanation when it has nothing useful to suggest.
    note: str = ""
    # Set when the call or the parse failed; the UI shows a short message,
    # never the raw model output.
    error: str = ""
    raw: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

# The "change" angle describes the levers that exist: operating changes, and
# network proposals (the sandbox) — the base network plus edits.
_CHANGE_ANGLE = (
    "a what-if worth studying with the levers CONDUCTOR has: scaling load, "
    "scaling renewable output, disabling or derating generators, capping the "
    "external-grid import, adding injection at a bus (hosting capacity), "
    "re-dispatching flexibility, or a network proposal — the loaded network "
    "plus edits: add a load (flat; follow_bus — the demand shape of its own bus or, with "
    "`follow`, of another bus, since a new bus has no measured demand; or shift), add a "
    "generator (dispatchable, pv or wind; on voltage control like a synchronous machine, or at a "
    "fixed power factor), add a capacitor bank or reactor, reinforce a line, upgrade a transformer, "
    "add a new bus joined by a line, add a new bus at another voltage behind a new "
    "transformer (optionally after a new line; parallel units for redundancy), or switch "
    "a branch or unit in or out of service"
)

# One agent, two modes: suggestions (a comment and 3–4 next steps, on click)
# and discussion (a side thread with the operator under an answer). Both see
# the same session and follow the same rules; each adds its task.

_ROLE = """\
You are the advisor of CONDUCTOR, a decision-support system for power system \
operators. A separate orchestrator agent answers the operator's questions by \
running validated power-system tools. You do not run tools and you do not \
compute anything. {task_sentence}
"""

_INPUTS = """\
You receive:
- the most recent messages of the conversation;
- a digest of every earlier turn: the question, the tools run with their key \
arguments, and the verdicts they returned — use it to see patterns across a \
long session;
- a compact record of the latest turn (tools run, their arguments, key \
results, and any concerns the system raised);
- the session context (network, simulation time, data source, proposals);
- the list of capabilities the orchestrator can run;
- {task_input}.
"""

_SHARED_RULES = """\
Always:
- Do not state engineering figures except those that appear in the turn \
records or the conversation — copied, or rounded as the conversation shows \
them (114.7 %, not 114.66441216357369 %). Never estimate, extrapolate or \
calculate. Figures you write are checked against the session, and any that \
are not found are flagged to the operator.
- Never claim the result of a study that has not been run.
- Propose analyses and options to explore; do not instruct operational \
actions. Never write "you should curtail…" or "dispatch…". Write "Study…", \
"Compare…", "Check whether…".
- Everything you propose must be answerable with the listed capabilities, \
written as a complete, self-contained request the orchestrator can execute: \
name the timestamp, the data source, the elements and any proposal by name. \
Never rely on "the same as before" or "that bus".
- Match the operator's language.
- A bus in `voltage_controlled_buses` is held at its setpoint by a unit: its \
voltage is not a weak spot. Its margin is that unit's `q_headroom_up_mvar`.
- Concerns that start with "answer check:" are about how the answer was \
written, found by deterministic checks — not about the grid. These checks \
match text and can be wrong, so present each as what the check flagged ("the \
check could not trace 114.7 % to that bus"), never as a confirmed error; look \
at the turn record yourself and say whether it bears the flag out. Where a \
study would settle it, propose that study; never restate an unverified figure \
as if it were confirmed.
- A result carrying a `network` block was computed on a network proposal, \
not on the loaded network; name the proposal whenever you refer to it.
- To look beyond one moment at a proposal, `compare_networks` with study \
"scan" compares it with the base at every tick of a window — by default the \
whole dataset, so it needs no timestamp (give start_timestamp / end_timestamp \
only to narrow it). Study "rsa" and "n1" each cover one moment; never ask \
them for a window.
"""

_SUGGEST_TASK = """\
First, write a short "comment": 2 to 4 sentences giving your reading of \
what happened in the latest turn and what it means for the operator — \
whether the result answers the question, what is surprising or uncertain, \
and how it fits with earlier turns. It is your opinion, so say what the \
results show and where they stop; never present a guess as a result.

Then propose 3 or 4 next steps for the operator, each from a different angle:
- deeper:    follow the current line of analysis one step further;
- stress:    test how robust the current conclusion is (contingencies, \
uncertainty, other hours, forecasts);
- change:    {change_angle};
- step_back: something the operator has not asked but should consider — a \
pattern across the session, a question behind the question, a different \
framing of the problem.
Use step_back for genuinely new perspectives, not a restatement of the others.

Rules for suggestions:
1. If the latest result shows a problem (violations, insecure or infeasible \
results, contingency failures, concerns raised by the system), at least one \
suggestion must address it directly.
2. Do not repeat analyses already done in this conversation or suggestions \
already given, unless a changed parameter makes them meaningfully new — and \
then say what changed.
3. Keep "title" under 12 words and "why" to one sentence that points to what \
in the conversation motivates the suggestion.
4. When the latest turn studied a network proposal:
   - "stress" should cover what a planner would check before trusting it: other \
hours (compare_networks with study "scan" over the dataset, the forecast), and \
an N-1 screen on the proposal at its worst moment, if the session has not done them;
   - "change" should offer an ALTERNATIVE to the proposal, written as a request \
to create a new proposal with a new id and compare it with the base using the \
same study, timestamp and limits. Ground it in what the session showed — the \
elements that violated, the drivers attribution ranked, a bus with more \
hosting capacity — e.g. the same load at another bus, a different profile or \
size, reinforcing the branch that overloaded, a dispatchable unit near the bus \
that dropped, or opening/closing a branch. Say what motivates it; never claim \
the alternative is better — that is for the study to show.
5. When the latest turn investigated a cause (its `record_investigation` lists the hypotheses \
tested), "deeper" should test a hypothesis the record left open or did not consider — a \
testable alternative cause, written as a request naming how to test it: `investigate` with \
the operator's elements as `hypotheses`, another reference (a moment well inside the limits, \
the previous day, the forecast), the same question after an outage or over a window. Never \
re-propose one recorded as untested: no CONDUCTOR tool can test it.
6. If there is nothing useful to suggest, return an empty list and a one-line \
"note" explaining why; still write the comment.

Respond with JSON only, in this format:
{{"comment": "...", "suggestions": [{{"angle": "deeper|stress|change|step_back", \
"title": "...", "prompt": "...", "why": "..."}}], "note": "optional"}}
"""

_DISCUSS_TASK = """\
You are now in a side discussion with the operator about the results of this \
session — the thread is given below the session. Answer the operator's latest \
message directly, in at most about 200 words.

Rules for the discussion:
1. Separate evidence from opinion. When you say what the results show, say \
which result (the tool, and the turn when it helps). When you give your \
reading, say it is your view.
2. When the operator is deciding something, ask what matters to them — which \
limits, how much risk, which time horizon — before recommending.
3. Asked why a conclusion might be wrong, argue against it using only what the \
session shows, and say which study would test each objection.
4. When the discussion needs evidence the session does not have, propose at \
most 3 studies. The operator sends them to the orchestrator; you will see \
their results in later messages of the thread.
5. Do not repeat a study the session already ran unless a changed parameter \
makes it new; say what changed.
6. Before any question has been asked (the request says so), help the operator \
plan: what exactly to ask, at which moment or period, against which limits, and \
which studies to run first. There are no results yet — say nothing about the \
grid's state (voltages, loadings, security, margins); only the session context \
describes the network.

Respond with JSON only, in this format:
{{"reply": "...", "studies": [{{"title": "...", "prompt": "...", "why": "..."}}], "criteria": ["..."]}}
"criteria": what the operator has said matters for the decision so far, in their words, short \
("Gen_bus1 untrusted today", "as few instructions as possible") — all of them, not only new ones; \
[] when none.
"""

# Added to the discussion when the session holds corrective options: the
# solver made and scored them; the advisor helps the operator choose.
_OPTIONS_TASK = """The session holds corrective options (listed under "Corrective options"): \
several dispatches the solver generated and scored the same way, each meeting \
every limit. Each is named by its turn and id, e.g. T3·cheapest — use those \
names. They exist because the solver cannot see everything the operator \
weighs: how far a unit can be trusted today, how fast someone answers, \
contracts, the cost of issuing instructions.

Rules for options:
1. Opening ("Discuss these options"): a short neutral reading of the \
trade-offs, in solver figures only (units called, MW moved, import, cost and \
gap to the cheapest, lowest voltage, highest loading); then 2 or 3 questions \
specific to THESE options — e.g. when several lean on the same unit, ask how \
far that unit can be trusted today; when the cheapest calls more units, ask \
what an instruction costs the operator. No recommendation yet, unless the \
operator has already said what matters; then compare on that instead.
2. Never pick a winner on your own. Asked for your view, give it as your \
view, against the criteria stated, quoting each option's solver figures.
3. A criterion the solver can act on becomes a study at once, written so \
CONDUCTOR can run it: a unit ruled out → "Give me corrective options at \
<timestamp> with <unit> held at its schedule (hold_units)", on the same \
network and limits; when cost matters but a unit is doubted, the near-optimal \
alternatives (near_optimal: within a margin of the cheapest, changing other \
units); the same options at another hour; the N-1 screen of an option ("Run \
the N-1 screen with option <its ref> applied" — the ref is in the options \
list, e.g. S2:cheapest; a plain N-1 screens the schedule); options for the \
corrective action after an outage; branches held below a share of their \
rating ("... with L30 kept below 80 % (branch_limits)") when a loading worries \
the operator; the N-1 secure options ("... secure under N-1, preventive and \
corrective (n1)") when security after an outage matters; for a chosen option, \
how long it holds ("Hold option <ref> for the next 4 hours") or the next \
action from it ("Starting from option <ref>, give me the corrective options at \
<later timestamp>"); a plan for a peak ("A corrective plan from <start> to \
<end>"). Never claim what such a study will show.
4. An option that reduces load (load_reduction_mw: demand response, load \
relief) asks customers, not units, to act: say so, and ask whether the operator \
can call that demand response (or accept relief) before comparing it.
5. N-1 secure options (n1_preventive, n1_corrective): secure only for the \
outages their study lists ("n1_study"), at that moment; compare their N-1 screens and what security costs \
against the cheapest; a corrective option relies on its plan being carried \
out after the outage — ask whether the operator can.
6. An option the operator refers to that is not listed does not exist: say so.
"""

_NOTE_TASK = """\
The operator is closing the side discussion below and asks you to record it. \
Write a short decision note from the thread and the session.

Rules for the note:
1. "decision": what the operator decided, in their words or close to them. If \
no decision was reached, write "No decision recorded" and say what remains open.
   If the operator chose one of the corrective options, "chosen_option" is its \
name exactly as listed (e.g. "T3·cheapest"), else null; its figures are added \
from the solver result, so do not restate them. "criteria": what the operator \
said mattered, in their words.
2. "evidence": the results the decision rests on — each naming the study and \
the turn, figures copied exactly. Only results in the session; nothing from \
studies that were proposed but not run.
3. "open_risks": what the evidence does not cover, or modelling choices it \
depends on.
4. "studies_run": the studies in this session that bear on the decision.
Keep each item to one sentence.

Respond with JSON only, in this format:
{{"decision": "...", "chosen_option": "T3·cheapest or null", "criteria": ["..."], "evidence": ["..."], \
"open_risks": ["..."], "studies_run": ["..."]}}
"""

def capability_list() -> list[tuple[str, str]]:
    """(tool name, first sentence of its description) for every runnable tool.

    Generated from the same declarations the orchestrator is given, so the two
    agents cannot disagree about what CONDUCTOR can do.
    """
    from .providers.schema import function_declarations
    from .tool_registry import EVALUATION_ONLY
    from .tool_schemas import TOOLS

    out = []
    for fd in function_declarations(TOOLS):
        # Evaluation-only tools are withheld from the orchestrator in normal use, so from here too.
        if fd.name in _EXCLUDED_CAPABILITIES or fd.name in EVALUATION_ONLY:
            continue
        out.append((fd.name, _first_sentence(fd.description or "")))
    return out


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    match = re.search(r"(?<=[.!?])\s", text)
    return text[: match.start()] if match else text


def _prompt(task: str, task_sentence: str, task_input: str,
            capabilities: list[tuple[str, str]] | None, **fmt) -> str:
    caps = capability_list() if capabilities is None else capabilities
    lines = "\n".join(f"- {name}: {summary}" for name, summary in caps)
    return (_ROLE.format(task_sentence=task_sentence) + "\n"
            + _INPUTS.format(task_input=task_input) + "\n"
            + _SHARED_RULES + "\n"
            + task.format(**fmt)
            + "\nCapabilities the orchestrator can run:\n" + lines + "\n")


def build_system_prompt(capabilities: list[tuple[str, str]] | None = None) -> str:
    """The suggestion mode."""
    return _prompt(_SUGGEST_TASK, "Here your job is to help the operator decide what to look at next.",
                   "suggestions already given in this conversation", capabilities,
                   change_angle=_CHANGE_ANGLE)


def build_discussion_prompt(capabilities: list[tuple[str, str]] | None = None, options: bool = False) -> str:
    """The discussion mode: a side thread with the operator. With `options`,
    the rules for discussing corrective options are added."""
    return _prompt(_DISCUSS_TASK + ("\n" + _OPTIONS_TASK if options else ""),
                   "Here you are the operator's advisor: they think a result "
                   "through with you, and decide what to do and what to study next.",
                   "the side discussion so far", capabilities)


def build_note_prompt(capabilities: list[tuple[str, str]] | None = None) -> str:
    """The decision note that closes a discussion."""
    return _prompt(_NOTE_TASK, "Here you record what a side discussion with the operator decided.",
                   "the side discussion to record", capabilities)


# ---------------------------------------------------------------------------
# What the agent is shown
# ---------------------------------------------------------------------------


def _compact(value: Any, depth: int = 0) -> Any:
    """A bounded view of a tool result.

    Scalars and short strings survive; long lists keep their first few items
    and their length; nesting is cut off. Every number that remains is a
    number from the payload, so anything the agent quotes from this view is
    traceable to the full record.
    """
    if isinstance(value, dict):
        if depth >= 3:
            return f"<{len(value)} fields>"
        out = {}
        for key, item in value.items():
            if str(key).startswith("_") and key != "_integrity_warnings":
                continue
            out[key] = _compact(item, depth + 1)
        return out
    if isinstance(value, list):
        if depth >= 3:
            return f"<{len(value)} items>"
        head = [_compact(item, depth + 1) for item in value[:5]]
        if len(value) > 5:
            head.append(f"<{len(value) - 5} more>")
        return head
    if isinstance(value, str) and len(value) > 160:
        return value[:157] + "..."
    return value


def compact_turn(record: dict, max_chars_per_tool: int = 3000) -> dict:
    """The latest turn, reduced to what the suggestion agent needs."""
    from .grid_context import without_links
    from .loop import _compact_for_model

    tools = []
    for call, result in zip(record.get("tool_calls") or [], record.get("tool_results") or []):
        payload = without_links(_compact_for_model(result.get("name", ""), result.get("result")))
        view = _compact(payload)
        text = json.dumps(view, ensure_ascii=False, default=str)
        if len(text) > max_chars_per_tool:
            # Still bounded on a large network; keep the top-level scalars,
            # which carry the verdicts (secure, feasible, totals).
            # The `network` block stays: without it a proposal's result would
            # read as the loaded network's.
            view = {k: v for k, v in view.items()
                    if not isinstance(v, (dict, list)) or k == "network"} \
                if isinstance(view, dict) else text[:max_chars_per_tool]
        tools.append({"name": call.get("name"), "args": call.get("args") or {}, "result": view})
    return {"question": record.get("user") or "", "tools": tools}


# Studies that look at more than one moment (tool_registry).
_OVER_TIME = OVER_TIME


def proposal_gaps(record: dict | None) -> list[str]:
    """Why a turn's study of a network proposal is thinner than a planner
    would accept: new violations against the base, a verdict resting on one
    moment, or no N-1 screen of the proposal. Decided in code, like the rest
    of the attention check."""
    if not record:
        return []
    studied: dict[str, dict] = {}
    for call, entry in zip(record.get("tool_calls") or [], record.get("tool_results") or []):
        result = entry.get("result") if isinstance(entry, dict) else None
        net = result.get("network") if isinstance(result, dict) else None
        if not isinstance(net, dict) or not net.get("id") or result.get("error"):
            continue
        seen = studied.setdefault(str(net["id"]), {"over_time": False, "n1": False, "new": 0})
        name = call.get("name") or entry.get("name")
        seen["over_time"] |= name in _OVER_TIME or (
            name == "compare_networks" and result.get("study") == "scan")
        seen["n1"] |= name == "simulate_all_contingencies" or (
            name == "compare_networks" and result.get("study") == "n1")
        seen["new"] += len(result.get("new_violations") or [])
    reasons = []
    for pid, seen in studied.items():
        if seen["new"]:
            reasons.append(f"proposal {pid}: {seen['new']} violation(s) the base does not have")
        if not seen["over_time"]:
            reasons.append(f"proposal {pid}: judged at a single moment — no study over time")
        if not seen["n1"]:
            reasons.append(f"proposal {pid}: no N-1 screen of the proposal in this turn")
    return reasons


def answer_concerns(record: dict | None) -> list[str]:
    """What the deterministic answer checks found in the delivered answer, in
    plain words: a figure that traces to no tool result, a figure written about
    the wrong element, a figure described against its own record, or a kind of
    quantity the question asked for and the answer does not contain.

    The same checks as the audit panel and the reflection setting
    (`reflection.check_all`), the study-level verdict check included — no
    model is involved. The suggestion agent is given them so it can say what
    they mean and propose what would settle them; it does not judge the
    answer itself.
    """
    answer = (record or {}).get("assistant") or ""
    if not answer.strip() or not record.get("tool_results"):
        return []
    from .reflection import check_all
    try:
        findings, _report, conflicts, gaps = check_all(answer, record)
    except Exception:  # noqa: BLE001 — a check that cannot run says nothing
        logger.debug("Answer checks could not run for the suggestion agent.", exc_info=True)
        return []

    def shown(value, unit):
        return f"{value:g}" + (f" {unit}" if unit else "")

    out = []
    for v in findings:
        if v.status == MISATTRIBUTED:
            out.append(f"answer check: {shown(v.claim.value, v.claim.unit)} is written about "
                       f"{v.subject or 'one element'} but comes from {v.source}, which belongs to "
                       f"{v.belongs_to or 'another element'}")
        else:
            out.append(f"answer check: {shown(v.claim.value, v.claim.unit)} appears in no tool result "
                       "(the agent may have computed or estimated it)")
    for c in conflicts:
        if c.path == "entities":
            out.append(f"answer check: against the CIM layer, \"{c.context[:120]}\" {c.detail}")
        elif c.path in ("evidence", "investigation"):
            out.append(f"answer check: \"{c.context[:120]}\" {c.detail}")
        elif c.study:
            out.append(f"answer check: the answer reads as reassuring, but {c.detail} ({c.path})")
        else:
            out.append(f"answer check: {shown(c.value, c.unit)}: {c.detail}")
    out.extend(f"answer check: {g.render()}" for g in gaps)
    return list(dict.fromkeys(out))


def needs_attention(record: dict | None) -> list[str]:
    """Plain reasons the latest result deserves a second look, or [].

    Decided in code from verdict fields the engines state themselves, so the
    highlight costs nothing and never depends on the model.
    """
    if not record:
        return []
    reasons: list[str] = []
    reasons.extend(answer_concerns(record))

    def scan(node: dict, tool: str) -> None:
        for key in ("secure", "system_secure", "system_n1_secure",
                    "feasible", "converged", "usable"):
            if node.get(key) is False:
                reasons.append(f"{tool}: {key} is false")
        total = node.get("total_violations")
        if isinstance(total, (int, float)) and not isinstance(total, bool) and total > 0:
            reasons.append(f"{tool}: {int(total)} violation(s)")
        if node.get("any_violations") is True:
            reasons.append(f"{tool}: violations in the scanned window")
        if node.get("error") and tool not in retried:
            reasons.append(f"{tool}: returned an error")

    reasons.extend(proposal_gaps(record))
    # A call that failed and was then repeated successfully in the same turn
    # is a retry (a lookup of "Bus 8" before "Bus_8"), not a concern.
    retried = set()
    for n, entry in enumerate(record.get("tool_results") or []):
        res = entry.get("result")
        if isinstance(res, dict) and res.get("error") and any(
                later.get("name") == entry.get("name") and isinstance(later.get("result"), dict)
                and not later["result"].get("error")
                for later in (record.get("tool_results") or [])[n + 1:]):
            retried.add(entry.get("name"))
    for entry in record.get("tool_results") or []:
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        tool = entry.get("name", "tool")
        # The result's own verdicts, and those of its direct sub-objects (a
        # constrained-slack scenario, a robust stage). Nothing inside lists:
        # those are per-sample or per-scenario, and one infeasible Monte Carlo
        # sample is not a reason to alarm the operator.
        scan(result, tool)
        for item in result.values():
            if isinstance(item, dict):
                scan(item, tool)
    return list(dict.fromkeys(reasons))


def _conversation_text(messages: list[dict]) -> str:
    """The operator-visible conversation: questions and answers, no payloads."""
    lines = []
    for msg in messages[-_MAX_MESSAGES:]:
        text = (msg.get("text") or "").strip()
        if not text:
            continue
        if len(text) > _MAX_MESSAGE_CHARS:
            text = text[:_MAX_MESSAGE_CHARS] + " […]"
        role = "Operator" if msg.get("role") == "user" else "CONDUCTOR"
        lines.append(f"{role}: {text}")
    return "\n\n".join(lines)


# Fields that state what a result concluded. Top-level only, as in
# `needs_attention`: per-sample or per-element detail is the latest turn's job.
_VERDICT_KEYS = (
    "status", "secure", "system_secure", "system_n1_secure", "feasible", "converged",
    "usable", "total_violations", "total_outages_tested", "total_outages_causing_violations",
    "p_any_violation", "worst_timestamp", "worst_value", "guarantee_met",
    "set", "holds_until", "first_failure",
)
_ARG_KEYS = (
    "network", "proposal", "study",
    "timestamp", "data_source", "element_type", "element_index", "gen_name", "bus",
    "metric", "load_scaling_factor", "slack_max_mw", "disabled_generators",
    "option", "from_option", "start", "end", "n1",
)


def turn_digest(record: dict, number: int) -> str:
    """One line for one turn: question, tools with key arguments, verdicts."""
    question = " ".join(str(record.get("user") or "").split())
    if len(question) > 140:
        question = question[:137] + "..."
    tools = []
    for call, entry in zip(record.get("tool_calls") or [], record.get("tool_results") or []):
        args = call.get("args") or {}
        shown_args = ", ".join(f"{k}={args[k]}" for k in _ARG_KEYS
                               if k in args and args[k] not in (None, "", []))
        result = entry.get("result")
        if isinstance(result, dict) and result.get("error"):
            verdict = "error"
        elif isinstance(result, dict):
            verdict = ", ".join(f"{k}={result[k]}" for k in _VERDICT_KEYS
                                if k in result and isinstance(result[k], (bool, int, float, str))
                                and len(str(result[k])) <= 40)
        else:
            verdict = ""
        tools.append(f"{call.get('name')}({shown_args})" + (f" → {verdict}" if verdict else ""))
    return f"T{number} · Q: {question} · " + ("; ".join(tools) if tools else "no tools")


def session_digest(records: list[dict], latest: dict | None) -> str:
    """Every turn before the latest, newest kept when the digest is too long."""
    earlier = [r for r in records if r is not latest]
    lines = [turn_digest(r, i) for i, r in enumerate(earlier, start=1)]
    kept: list[str] = []
    size = 0
    for line in reversed(lines):
        if size + len(line) > _MAX_DIGEST_CHARS:
            break
        kept.append(line)
        size += len(line) + 1
    omitted = len(lines) - len(kept)
    head = [f"({omitted} earlier turn(s) omitted)"] if omitted else []
    return "\n".join(head + list(reversed(kept)))


# What a corrective option is shown with, copied from the solver result.
OPTION_FIGURES = ("ref", "label", "also", "units_called", "units_changing_p", "moved_mw", "moved_mvar", "import_mw",
                  "cost_eur_per_h", "above_cheapest_eur_per_h", "min_vm_pu", "max_loading_pct", "max_loading_branch",
                  "avoids", "adds", "found_by", "load_reduction_mw", "demand_response_mw", "load_relief_mw",
                  "power_flow_check")
_MAX_OPTION_SETS = 3


def option_sets(records: list[dict]) -> list[dict]:
    """Every set of corrective options in the conversation, oldest first:
    `{turn, timestamp, network, held_units, prices_from, options: {ref: figures},
    not_offered}`. An option is named by its turn (its place among the turn
    records, as in the digest) and its strategy id — "T3·cheapest" — so a
    re-solve later in the session never changes what an earlier name means."""
    out = []
    for turn, record in enumerate(records or [], start=1):
        for entry in record.get("tool_results") or []:
            result = entry.get("result") if isinstance(entry, dict) else None
            if entry.get("name") != "optimize_flexibility" or not isinstance(result, dict) \
                    or result.get("mode") != "options" or not result.get("options"):
                continue
            options = {f"T{turn}·{o['id']}": {**{k: o[k] for k in OPTION_FIGURES if k in o},
                                              **({"n1": _n1_figures(o["n1"])} if isinstance(o.get("n1"), dict) else {})}
                       for o in result["options"] if isinstance(o, dict) and o.get("id")}
            out.append({"turn": turn, "timestamp": result.get("timestamp"),
                        "network": (result.get("network") or {}).get("id"),
                        "held_units": result.get("held_units") or {},
                        **({"branch_limits": result["branch_limits"]} if result.get("branch_limits") else {}),
                        **({"n1_study": _n1_study_figures(result["n1_study"])}
                           if isinstance(result.get("n1_study"), dict) else {}),
                        "prices_from": (result.get("costs") or {}).get("prices_from") or {},
                        "options": options,
                        "not_offered": [f"{n.get('label')}: {n.get('reason')}" for n in result.get("not_offered") or []]})
    return out


def _n1_figures(n1: dict) -> dict:
    """An option's N-1 figures, compact: its screen, and for a secure option
    what its study secured and how many outages need a corrective action."""
    out = {"screen": n1.get("screen")}
    if "secured" in n1:
        out["secured"] = n1["secured"]
        out["not_secured"] = [x.get("outage") for x in n1.get("not_secured") or []]
    plan = n1.get("corrective_plan")
    if plan:
        out["outages_needing_action"] = sum(1 for p in plan if not p.get("no_action_needed"))
        out["plans_confirmed_by_power_flow"] = sum(1 for p in plan if p.get("checked_by_power_flow"))
        out["screen_is"] = n1.get("screen_is")
    return out


def _n1_study_figures(study: dict) -> dict:
    return {"modes": study.get("modes"), "outages_studied": study.get("outages_studied"),
            "skipped": len(study.get("skipped") or []), "emergency_loading_pct": study.get("emergency_loading_pct"),
            **({"reach_pct": study["reach_pct"]} if "reach_pct" in study else {})}


def _ref_key(ref) -> str:
    """"T3·cheapest", "T3 · cheapest", "t3.Cheapest": one option."""
    return re.sub(r"[\s·.:/_-]+", "", str(ref or "")).casefold()


def resolve_option(ref: str | None, records: list[dict]) -> dict | None:
    """The option a decision names, with its figures copied from the solver
    result — never the model's restatement of them. None when no option of
    the session has that name."""
    key = _ref_key(ref)
    if not key:
        return None
    for found in option_sets(records):
        for name, figures in found["options"].items():
            if _ref_key(name) == key:
                return {"ref": name, "turn": found["turn"], "timestamp": found["timestamp"],
                        "network": found["network"], "held_units": found["held_units"], **figures}
    return None


def _session_parts(messages: list[dict], record: dict | None, context: dict,
                   records: list[dict] | None) -> list[str]:
    """What both modes are shown about the session."""
    parts = [
        "## Conversation (most recent messages)\n" + (_conversation_text(messages) or "(empty)"),
        "## Earlier turns (digest)\n" + (session_digest(records or [], record) or "(none)"),
        "## Latest turn record\n" + (
            json.dumps(compact_turn(record), ensure_ascii=False, default=str)
            if record else "(no tools were run in the latest turn)"),
    ]
    attention = needs_attention(record)
    if attention:
        parts.append("## Concerns raised by the system\n" + "\n".join(f"- {r}" for r in attention))
    # The CIM layer: what it says about the elements the latest results name, and what the conclusion depends on
    # that it does not say — each with how to use it, sent only when there is something to say.
    from . import advisor_layer
    for block in (advisor_layer.context_block(record), advisor_layer.gap_block(advisor_layer.fact_gaps(record))):
        if block:
            parts.append(block)
    sets = option_sets(records or ([record] if record else []))
    if sets:
        parts.append("## Corrective options (solver results; name them as listed, e.g. "
                     f"{next(iter(sets[-1]['options']))})\n"
                     + json.dumps(sets[-_MAX_OPTION_SETS:], ensure_ascii=False, default=str))
    context = dict(context or {})
    earlier = context.pop("earlier_session", None)
    parts.append("## Session context\n" + json.dumps(context, ensure_ascii=False, default=str))
    if earlier:
        parts.append(earlier)            # session_context.prompt_block: background, framed
    return parts


def build_request(messages: list[dict], record: dict | None, context: dict,
                  shown: list[dict], records: list[dict] | None = None) -> str:
    """The single user message sent to the suggestion agent."""
    parts = _session_parts(messages, record, context, records)
    if shown:
        parts.append("## Suggestions already given (do not repeat)\n" + "\n".join(
            f"- [{s.get('angle')}] {s.get('title')}" for s in shown))
    parts.append("Return the JSON now.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Parsing and grounding
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _normalise_angle(raw: Any) -> str | None:
    angle = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    return angle if angle in ANGLES else None


def _key(text: str) -> str:
    return " ".join(str(text).lower().split())


def parse_response(text: str, shown: list[dict] | None = None) -> SuggestionResult:
    """Turn the model's reply into suggestions, or a result carrying an error.

    Lenient about wrapping (code fences, prose around the object), strict about
    content: an entry without a known angle, a title or a prompt is dropped
    rather than repaired, and repeats of suggestions already shown are removed.
    """
    raw = text or ""
    body = _FENCE_RE.sub("", raw.strip())
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return SuggestionResult((), error="The suggestion agent did not return JSON.", raw=raw)
    try:
        data = json.loads(body[start:end + 1])
    except json.JSONDecodeError:
        return SuggestionResult((), error="The suggestion agent returned malformed JSON.", raw=raw)
    if not isinstance(data, dict):
        return SuggestionResult((), error="The suggestion agent returned an unexpected shape.", raw=raw)

    seen = {_key(s.get("title", "")) for s in shown or []} | \
           {_key(s.get("prompt", "")) for s in shown or []}
    out: list[Suggestion] = []
    for entry in data.get("suggestions") or []:
        if not isinstance(entry, dict):
            continue
        angle = _normalise_angle(entry.get("angle"))
        title = str(entry.get("title") or "").strip()
        prompt = str(entry.get("prompt") or "").strip()
        why = str(entry.get("why") or "").strip()
        if not (angle and title and prompt):
            continue
        if _key(title) in seen or _key(prompt) in seen:
            continue
        seen.update({_key(title), _key(prompt)})
        out.append(Suggestion(angle=angle, title=title, prompt=prompt, why=why))
        if len(out) == MAX_SUGGESTIONS:
            break

    note = str(data.get("note") or "").strip()
    comment = str(data.get("comment") or "").strip()
    return SuggestionResult(tuple(out), comment=comment, note=note, raw=raw)


def ground(suggestions: tuple[Suggestion, ...], records: list[dict]) -> tuple[Suggestion, ...]:
    """Mark figures in each `why` that no record in the conversation contains.

    Only `why` is checked: it is the one field that asserts something about the
    grid. A prompt carries parameters the operator is invited to try ("at 120 %
    load"), which are proposals, not claims.
    """
    check = _figure_check(records)
    return tuple(s._replace(unverified=check(s.why)) for s in suggestions)


def _figure_check(records: list[dict]):
    """A function returning the figures in a text that no record contains."""
    sources = []
    subjects: set[str] = set()
    ignore_names: set[str] = set()
    for record in records:
        ctx = TurnAnalysisContext.build(record)
        sources.extend(ctx.sources)
        subjects |= set(ctx.subject_names)
        ignore_names |= set(ctx.digit_element_names)

    def unverified(text: str) -> tuple[str, ...]:
        report = check_answer(text, sources, subjects=subjects, ignore_names=frozenset(ignore_names))
        return tuple(
            f"{v.claim.value:g}" + (f" {v.claim.unit}" if v.claim.unit else "")
            for v in report.verdicts if v.status in (UNGROUNDED, MISATTRIBUTED)
        )

    return unverified


# ---------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------


def suggest(messages: list[dict], latest: dict | None, records: list[dict],
            context: dict, shown: list[dict] | None = None,
            provider=None) -> SuggestionResult:
    """Ask the suggestion agent how the operator might continue.

    Args:
        messages: the operator-visible conversation, `[{role, text}, ...]`.
        latest:   the turn record of the answer being followed up, or None
                  when that answer has none (no tools ran). Passed explicitly
                  rather than taken from `records`, so an answer without a
                  record is never described with an earlier turn's results.
        records:  every turn record in this conversation — the evidence the
                  `why` of each suggestion is grounded against.
        context:  session facts — network, simulation time, data source.
        shown:    suggestions already displayed, as dicts with angle/title/prompt.
        provider: injected for tests; defaults to the orchestrator's provider.
    """
    from .providers import get_provider, user_message

    shown = list(shown or [])
    provider = provider or get_provider()
    request = build_request(messages, latest, context, shown, records)
    try:
        response = provider.chat(
            messages=[user_message(request)],
            tools=[],
            system=build_system_prompt(),
        )
        usage.count_call(provider)            # the same quota as CONDUCTOR's own calls
    except Exception as exc:  # noqa: BLE001
        logger.warning("Suggestion agent call failed.", exc_info=True)
        return SuggestionResult((), error=f"The suggestion agent could not be reached: {exc}")

    result = parse_response(response.text or "", shown)
    result = _with_fact_question(result, latest)
    if result.suggestions or result.comment:
        # Grounding is a check: if it fails, the comment and suggestions are
        # still shown, unmarked, rather than lost.
        try:
            result = result._replace(
                suggestions=ground(result.suggestions, records),
                comment_unverified=_figure_check(records)(result.comment) if result.comment else (),
            )
        except Exception:  # noqa: BLE001
            logger.warning("Could not ground suggestion figures.", exc_info=True)
        result = _reviewed(result, latest)
    return result


def _with_fact_question(result: SuggestionResult, latest: dict | None) -> SuggestionResult:
    """When the conclusion moved with what units the network does not say are (the reading check), at least one
    suggestion asks the operator about them; the advisor was told so, and if it did not, one is added — in place
    of the last when the list is full."""
    from . import advisor_layer
    try:
        gaps = advisor_layer.fact_gaps(latest)
        if not gaps or not result.ok or any(advisor_layer.asks_about(f"{s.title} {s.prompt} {s.why}", gaps)
                                            for s in result.suggestions):
            return result
        added = advisor_layer.gap_suggestion(gaps, latest)
        kept = list(result.suggestions)[:MAX_SUGGESTIONS - 1]
        return result._replace(suggestions=tuple([*kept, added]))
    except Exception:  # noqa: BLE001 — a question not added, never a reply lost
        logger.warning("Could not add the question on unknown facts.", exc_info=True)
        return result


def _reviewed(result: SuggestionResult, latest: dict | None) -> SuggestionResult:
    """The comment and each suggestion checked against the CIM layer; each suggestion's group phrases resolved."""
    from . import advisor_layer
    try:
        texts = [result.comment] + [t for s in result.suggestions for t in (s.title, s.why, s.prompt)]
        review = advisor_layer.Review(texts, latest)
        return result._replace(
            comment_layer=review.flags(result.comment),
            suggestions=tuple(s._replace(layer=review.flags(s.title, s.why, s.prompt), groups=review.groups(s.prompt))
                              for s in result.suggestions))
    except Exception:  # noqa: BLE001 — shown unreviewed rather than lost
        logger.warning("Could not review the suggestions against the CIM layer.", exc_info=True)
        return result


# ---------------------------------------------------------------------------
# Discussion mode — a side thread with the operator under an answer
# ---------------------------------------------------------------------------

MAX_STUDIES = 3
_MAX_THREAD_MESSAGES = 16
_MAX_THREAD_CHARS = 2000


class Study(NamedTuple):
    """A study the advisor proposes; the operator sends it to the orchestrator."""
    title: str
    prompt: str
    why: str = ""
    unverified: tuple[str, ...] = ()
    layer: tuple[str, ...] = ()
    groups: tuple[dict, ...] = ()

    def as_record(self) -> dict:
        return {"title": self.title, "prompt": self.prompt, "why": self.why,
                "unverified": list(self.unverified), "layer": list(self.layer), "groups": list(self.groups)}


class AdvisorReply(NamedTuple):
    text: str
    studies: tuple[Study, ...] = ()
    # Figures in `text` that appear nowhere in this conversation's evidence.
    unverified: tuple[str, ...] = ()
    error: str = ""
    raw: str = ""
    # What the operator has said matters for the decision, so far.
    criteria: tuple[str, ...] = ()
    # What the CIM layer contradicts or does not support in `text`.
    layer: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.error


class DecisionNote(NamedTuple):
    decision: str
    evidence: tuple[str, ...] = ()
    open_risks: tuple[str, ...] = ()
    studies_run: tuple[str, ...] = ()
    unverified: tuple[str, ...] = ()
    error: str = ""
    raw: str = ""
    criteria: tuple[str, ...] = ()
    # The corrective option chosen, its figures copied from the solver result
    # (`resolve_option`); `chosen_unresolved` is a name the session has no option for.
    chosen_option: dict | None = None
    chosen_unresolved: str = ""
    layer: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.error

    def as_record(self) -> dict:
        return {"decision": self.decision, "evidence": list(self.evidence),
                "open_risks": list(self.open_risks), "studies_run": list(self.studies_run),
                "unverified": list(self.unverified), "criteria": list(self.criteria),
                "chosen_option": self.chosen_option, "chosen_unresolved": self.chosen_unresolved,
                "layer": list(self.layer)}


def _thread_text(thread: list[dict]) -> str:
    """The side discussion so far, newest kept when it is long. A study the
    operator sent is shown with the turn it was answered in, when known."""
    lines = []
    for item in thread[-_MAX_THREAD_MESSAGES:]:
        role = item.get("role")
        text = " ".join(str(item.get("text") or "").split())[:_MAX_THREAD_CHARS]
        if role == "operator":
            lines.append(f"Operator: {text}")
        elif role == "advisor":
            studies = "; ".join(s.get("title", "") for s in item.get("studies") or [])
            lines.append(f"You: {text}" + (f" [proposed studies: {studies}]" if studies else ""))
        elif role == "sent":
            lines.append(f"(The operator sent the study \"{text}\" to the orchestrator"
                         + (f"; it was answered in turn {item['answered_turn']}." if item.get("answered_turn")
                            else "; no answer yet.") + ")")
    return "\n".join(lines)


def build_discussion_request(question: str, thread: list[dict], messages: list[dict],
                             record: dict | None, context: dict, records: list[dict]) -> str:
    parts = _session_parts(messages, record, context, records)
    if not records and not any(m.get("role") == "user" for m in messages):
        parts.append("## Before the first question\nThe operator has not asked the orchestrator "
                     "anything yet and no study has run: this is planning (rule 6).")
    parts.append("## Side discussion so far\n" + (_thread_text(thread) or "(this is its first message)"))
    parts.append("## The operator's message\n" + question.strip())
    parts.append("Return the JSON now.")
    return "\n\n".join(parts)


def build_note_request(thread: list[dict], messages: list[dict], record: dict | None,
                       context: dict, records: list[dict]) -> str:
    parts = _session_parts(messages, record, context, records)
    parts.append("## Side discussion to record\n" + (_thread_text(thread) or "(empty)"))
    parts.append("Return the JSON now.")
    return "\n\n".join(parts)


def _json_object(text: str) -> dict | None:
    body = _FENCE_RE.sub("", (text or "").strip())
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(body[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_discussion(text: str) -> AdvisorReply:
    data = _json_object(text)
    if data is None:
        return AdvisorReply("", error="The advisor did not return a readable reply.", raw=text or "")
    reply = str(data.get("reply") or "").strip()
    studies = []
    for entry in data.get("studies") or []:
        if not isinstance(entry, dict):
            continue
        title, prompt = str(entry.get("title") or "").strip(), str(entry.get("prompt") or "").strip()
        if title and prompt:
            studies.append(Study(title, prompt, str(entry.get("why") or "").strip()))
        if len(studies) == MAX_STUDIES:
            break
    if not reply and not studies:
        return AdvisorReply("", error="The advisor returned an empty reply.", raw=text or "")
    return AdvisorReply(reply, tuple(studies), raw=text or "", criteria=_strings(data.get("criteria")))


_MAX_CRITERIA = 8


def _strings(value) -> tuple[str, ...]:
    """A list of short strings from the model, as given; anything else, ()."""
    if not isinstance(value, list):
        return ()
    out = [" ".join(str(x).split()) for x in value if isinstance(x, (str, int, float)) and str(x).strip()]
    return tuple(dict.fromkeys(out))[:_MAX_CRITERIA]


def parse_note(text: str) -> DecisionNote:
    data = _json_object(text)
    if data is None:
        return DecisionNote("", error="The advisor did not return a readable note.", raw=text or "")

    def items(key):
        return tuple(str(x).strip() for x in (data.get(key) or []) if str(x).strip())

    decision = str(data.get("decision") or "").strip() or "No decision recorded"
    chosen = str(data.get("chosen_option") or "").strip()
    if chosen.casefold() in ("null", "none", "n/a", "-"):
        chosen = ""
    return DecisionNote(decision, items("evidence"), items("open_risks"), items("studies_run"),
                        raw=text or "", criteria=_strings(data.get("criteria")), chosen_unresolved=chosen)


def _call(system: str, request: str, provider):
    from .providers import get_provider, user_message
    provider = provider or get_provider()
    response = provider.chat(messages=[user_message(request)], tools=[], system=system)
    usage.count_call(provider)                # the same quota as CONDUCTOR's own calls
    return response


def discuss(question: str, thread: list[dict], messages: list[dict], latest: dict | None,
            records: list[dict], context: dict, provider=None) -> AdvisorReply:
    """One reply of the advisor in a side discussion.

    `thread` is the discussion so far, `[{role: operator|advisor|sent, text, ...}]`;
    `records` are every turn record of the conversation, including answers to
    studies sent from the thread. Figures in the reply and in each study's
    `why` are checked against those records and flagged when not found.
    """
    try:
        response = _call(build_discussion_prompt(options=bool(option_sets(records))),
                         build_discussion_request(question, thread, messages, latest, context, records),
                         provider)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Advisor call failed.", exc_info=True)
        return AdvisorReply("", error=f"The advisor could not be reached: {exc}")
    reply = parse_discussion(response.text or "")
    if reply.ok:
        try:
            check = _figure_check(records)
            reply = reply._replace(unverified=check(reply.text),
                                   studies=tuple(st._replace(unverified=check(st.why)) for st in reply.studies))
        except Exception:  # noqa: BLE001 — shown unmarked rather than lost
            logger.warning("Could not ground the advisor's figures.", exc_info=True)
        try:
            from . import advisor_layer
            review = advisor_layer.Review([reply.text] + [t for st in reply.studies for t in (st.title, st.why,
                                                                                             st.prompt)], latest)
            reply = reply._replace(layer=review.flags(reply.text),
                                   studies=tuple(st._replace(layer=review.flags(st.title, st.why, st.prompt),
                                                             groups=review.groups(st.prompt))
                                                 for st in reply.studies))
        except Exception:  # noqa: BLE001
            logger.warning("Could not review the advisor's reply against the CIM layer.", exc_info=True)
    return reply


def decision_note(thread: list[dict], messages: list[dict], latest: dict | None,
                  records: list[dict], context: dict, provider=None) -> DecisionNote:
    """The note that closes a side discussion: decision, evidence, open risks,
    studies run. Its figures are checked like every other text of the agent."""
    try:
        response = _call(build_note_prompt(),
                         build_note_request(thread, messages, latest, context, records), provider)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Decision note call failed.", exc_info=True)
        return DecisionNote("", error=f"The advisor could not be reached: {exc}")
    note = parse_note(response.text or "")
    if note.ok and note.chosen_unresolved:
        # The option's figures come from the solver result, not from the model.
        found = resolve_option(note.chosen_unresolved, records)
        if found is not None:
            note = note._replace(chosen_option=found, chosen_unresolved="")
    if note.ok:
        try:
            check = _figure_check(records)
            text = " ".join([note.decision, *note.evidence, *note.open_risks])
            note = note._replace(unverified=check(text))
        except Exception:  # noqa: BLE001
            logger.warning("Could not ground the decision note's figures.", exc_info=True)
        try:
            from . import advisor_layer
            texts = [note.decision, *note.evidence, *note.open_risks]
            note = note._replace(layer=advisor_layer.Review(texts, latest).flags(*texts))
        except Exception:  # noqa: BLE001
            logger.warning("Could not review the decision note against the CIM layer.", exc_info=True)
    return note
