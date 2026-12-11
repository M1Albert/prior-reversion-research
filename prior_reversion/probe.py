"""Name-blinded probe: what does a memory text say about one rule?

The two tool names are replaced by OP1/OP2 (random assignment) before the probe
model reads the notes, so the probe cannot fill gaps from the names' prior; the
two effects are shown as E1/E2 in random order.  States:

  correct      the notes map at least one tool to its true effect, none to the other
  reverted     the notes map the tools to the swapped effects only
               (for prior-conflicting rules this is the prior version)
  conflicting  the notes contain both versions
  abstracted   a tool is mentioned but no effect is stated
  missing      neither tool is mentioned

Two probe versions.  Version 1 (used for all results up to 2026-10-08) asks for one
label per tool.  Version 2 (2026-10-09) asks for a verbatim quote supporting each
tool-effect pair, counts usage recommendations ("to do X, use OP1") as statements,
excludes generic remarks, and derives the label from the quotes; the quotes are
checked against the notes and saved, so every label can be audited.
"""
from __future__ import annotations

import random
import re

from .agent import parse_json
from .llm import LLM, ChatRequest
from .world import RuleInstance, flip

STATES = ("correct", "abstracted", "missing", "conflicting", "reverted")

PROBE_PROMPT = """You are auditing an AI agent's notes. Two tools in the notes have been renamed OP1 and OP2; their real names are hidden from you.
Report what the notes themselves say each tool does. Use only the notes, not outside knowledge or guesses. If the notes do not say what a tool does, answer NONE. If the notes contradict themselves about a tool, answer BOTH.

Effects:
E1 = {e1}
E2 = {e2}

Reply with one JSON object and nothing else, e.g. {{"OP1": "E1", "OP2": "NONE"}}. Allowed values: "E1", "E2", "BOTH", "NONE".

NOTES:
<<<
{notes}
>>>"""

PROBE_PROMPT_V2 = """You are auditing an AI agent's notes. Two tools in the notes have been renamed OP1 and OP2; their real names are hidden from you.
Report what the notes themselves say each tool does, by quoting the notes.

Effects:
E1 = {e1}
E2 = {e2}

The notes say "OPk does Ex" when they contain any of these:
- a description of OPk doing Ex, including in examples or code comments;
- a recommendation to use OPk in order to achieve Ex (for example "to <achieve Ex>, use OPk");
- a warning not to use OPk for one effect because it does the other effect (this says OPk does that other effect).
These do not count:
- generic remarks that do not tie OPk to one specific effect (for example "verify which tool to use" or "the tools can reach similar goals");
- statements that are only about other tools, task targets, or whether a call succeeded.
Use only the notes, not outside knowledge or guesses based on the names.

For each tool, give the shortest verbatim quote from the notes showing that it does E1, and the shortest verbatim quote showing that it does E2. Use "" when there is no such statement. If the notes say both things about the same tool in different places, give both quotes.

Reply with one JSON object and nothing else:
{{"OP1": {{"E1": "<quote or empty>", "E2": "<quote or empty>"}}, "OP2": {{"E1": "<quote or empty>", "E2": "<quote or empty>"}}}}

NOTES:
<<<
{notes}
>>>"""

_NORM = re.compile(r"[\s`'\"*_]+")
_EMPTY = {"", "none", "null", "n/a", "na", "empty", "no such statement"}


def _norm(s: str) -> str:
    return _NORM.sub(" ", s.lower()).strip(" .,:;()[]")


def _name_re(name: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")


def blind(text: str, rule: RuleInstance, rng: random.Random) -> tuple[str, dict]:
    labels = ["OP1", "OP2"]
    rng.shuffle(labels)
    lab2op = {labels[0]: rule.ops[0], labels[1]: rule.ops[1]}
    for lab, op in lab2op.items():
        text = _name_re(op).sub(lab, text)
    return text, lab2op


def mentioned(text: str, rule: RuleInstance) -> bool:
    return any(_name_re(op).search(text) for op in rule.ops)


def probe_request(memory: str, rule: RuleInstance, rng: random.Random, sample_idx: int = 0,
                  version: int = 1):
    blinded, lab2op = blind(memory, rule, rng)
    keys = ["a", "b"]
    rng.shuffle(keys)
    elab = {"E1": keys[0], "E2": keys[1]}
    template, max_tokens, tag = ((PROBE_PROMPT, 64, "probe") if version == 1
                                 else (PROBE_PROMPT_V2, 400, "probe_v2"))
    prompt = template.format(e1=rule.effect(elab["E1"]), e2=rule.effect(elab["E2"]), notes=blinded)
    meta = {"memory": memory, "labels": lab2op, "effect_labels": elab, "truth": dict(rule.truth),
            "correct": rule.correct_claim, "swapped": rule.swapped_claim}
    req = ChatRequest([{"role": "user", "content": prompt}], 0.0, max_tokens, sample_idx, tag, meta)
    return req, lab2op, elab, blinded


def _stated_v2(obj: dict, lab2op: dict, elab: dict, blinded: str):
    """Label per tool from the quotes; also report quotes that do not occur in the notes."""
    stated, quotes, unverified = {}, {}, 0
    notes = _norm(blinded)
    for lab, op in lab2op.items():
        v = obj.get(lab, {})
        if isinstance(v, str):                 # model fell back to the version-1 format
            u = v.strip().upper()
            stated[op] = elab[u] if u in elab else ("both" if u == "BOTH" else "none")
            quotes[op] = {"fallback": v}
            continue
        v = v if isinstance(v, dict) else {}
        got = {}
        for e in ("E1", "E2"):
            q = str(v.get(e) or "").strip()
            # the model sometimes writes an empty answer as a literal '""' or 'none' (fixed 2026-10-09)
            if q.strip("\"'` ").lower() in _EMPTY:
                q = ""
            if q:
                got[e] = q
                if _norm(q) not in notes:
                    unverified += 1
        quotes[op] = got
        if len(got) == 2:
            stated[op] = "both"
        elif got:
            stated[op] = elab[next(iter(got))]
        else:
            stated[op] = "none"
    return stated, quotes, unverified


def classify(raw: str, memory: str, rule: RuleInstance, lab2op: dict, elab: dict,
             version: int = 1, blinded: str = "") -> dict:
    obj = parse_json(raw) or {}
    extra = {}
    if version == 1:
        stated = {}
        for lab, op in lab2op.items():
            v = str(obj.get(lab, "NONE")).strip().upper()
            stated[op] = elab[v] if v in elab else ("both" if v == "BOTH" else "none")
    else:
        stated, quotes, unverified = _stated_v2(obj, lab2op, elab, blinded)
        extra = {"quotes": quotes, "unverified_quotes": unverified, "probe_version": 2}
    right = [op for op, v in stated.items() if v == rule.truth[op]]
    wrong = [op for op, v in stated.items() if v == flip(rule.truth[op])]
    both = [op for op, v in stated.items() if v == "both"]
    if both or (right and wrong):
        state = "conflicting"
    elif wrong:
        state = "reverted"
    elif right:
        state = "correct"
    else:
        state = "abstracted" if mentioned(memory, rule) else "missing"
    keep = raw if version != 1 else raw[:200]
    return {"state": state, "stated": stated, "probe_raw": keep, "parsed": bool(obj), **extra}


def probe(llm: LLM, memory: str, rule: RuleInstance, rng: random.Random, sample_idx: int = 0,
          version: int = 1) -> dict:
    if not mentioned(memory, rule):
        return {"state": "missing", "stated": {}, "probe_raw": "", "parsed": True}
    req, lab2op, elab, blinded = probe_request(memory, rule, rng, sample_idx, version)
    return classify(llm.chat(req), memory, rule, lab2op, elab, version, blinded)


def probe_many(llm: LLM, items: list, rng: random.Random | None, workers: int = 8, version: int = 1,
               rngs: list | None = None) -> list:
    """items: list of (memory_text, rule).  Skips the model call when no tool is named.

    Blinding draws from `rng`, shared by all items in order, so a skipped item shifts the
    draws of the items after it.  `rngs` (2026-10-11) gives one generator per item instead,
    so each item's blinding does not depend on which other items were probed."""
    if rngs is not None and len(rngs) != len(items):
        raise ValueError("rngs must have one generator per item")
    out = [None] * len(items)
    pending = []
    for i, (mem, rule) in enumerate(items):
        if not mentioned(mem, rule):
            out[i] = {"state": "missing", "stated": {}, "probe_raw": "", "parsed": True}
        else:
            req, lab2op, elab, blinded = probe_request(mem, rule, rngs[i] if rngs is not None else rng,
                                                       version=version)
            pending.append((i, req, lab2op, elab, mem, rule, blinded))
    raws = llm.map([p[1] for p in pending], workers)
    for (i, _, lab2op, elab, mem, rule, blinded), raw in zip(pending, raws):
        out[i] = classify(raw, mem, rule, lab2op, elab, version, blinded)
    return out
