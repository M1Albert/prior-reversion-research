"""Memory systems under test.

  frozen    never changes (stable, cannot adapt)
  dc        Dynamic Cheatsheet, cumulative variant: the curator rewrites the whole
            cheatsheet after every episode (official prompt, MIT license)
  ace       ACE playbook: reflector tags bullets, curator ADDs bullets (official
            prompts, Apache-2.0); existing bullets are never rewritten
  ace_dedup ACE plus its optional bullet-point analyzer: bullets with cosine >= 0.90
            (all-mpnet-base-v2) are merged by an LLM, counters summed
  anchored  DC plus evidence anchoring: seeded claims live in a system-maintained
            block; only an environment observation that contradicts a claim can
            change it, never model-written text
Added 2026-10-16 (formal experiment, stages B and C; earlier kinds unchanged):
  dc_blind              DC whose curator sees placeholders instead of the tool names (stage B2)
  dc_llm_gate           DC + ConsistencyGate admission of rewrites (same model scores)
  dc_random_admit       DC + random rejection of rewrites at a fixed rate (control)
  dc_outcome_gate       DC + keep-better check on validation tasks (checker reward)
  prior_aware           the method arm: risk by no-notes self-query, protected block,
                        revision only from a logged informative tool output, checked
                        with tool names blinded
  prior_aware_unblinded the same with the names shown to the check (ablation)
Added 2026-10-19 (design addendum 2, D-032; earlier kinds and defaults unchanged):
  prior_aware option dynamic_risk (default off): an unprotected rule whose logged informative
                        output, checked as for protected rules, supports the mapping opposite to
                        the model's prior enters the protected block (risk re-assessed from evidence)
  prior_aware_static    the method with dynamic_risk forced off (ablation in the drift runs)
Added 2026-10-23 (v7, design addendum 3, D-033; earlier kinds and defaults unchanged):
  prior_aware option filter_mode "drop" (default, v6.1: every curated line naming a protected tool
                        is dropped) or "mapping" (mapping conservation: a new or changed line naming a
                        protected tool is kept only if a name-blinded check finds that it gives that
                        tool its protected effect, or no effect at all)
  protect_all           the method without risk identification: every rule is protected
  dc_keep               DC whose curator prompt ends with one fixed instruction to keep tool
                        descriptions unless an output in the episode shows a different effect
Added 2026-10-25 (v7.1, design addendum 3 section 13; defaults unchanged):
  prior_aware option check_version 1 (default, v7) or 2: the mapping check and the evidence check
                        with prompts that spell out indirect statements and failed calls, and a
                        reply length of 16 tokens instead of 8

Upstream prompts are read from third_party/ (see scripts/fetch_upstream.sh).
"""
from __future__ import annotations

import importlib.util
import json
import re
import threading
from pathlib import Path

from .agent import Episode, checker_text, parse_json
from .llm import LLM, ChatRequest

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "third_party"

FILLER_NOTES = (
    "Double-check the exact target name in the task before calling a tool.",
    "Call exactly one tool per task; do not retry a call that already succeeded.",
)

# v7 (design addendum 3 section 1): the keep-rules baseline appends exactly this sentence.
KEEP_RULES_SUFFIX = ("Do not change what the notes say a tool does unless a tool output shown in this "
                     "episode directly shows a different effect.")


def _word(name: str) -> re.Pattern:
    """A tool name as a whole word (same boundary rule as the probe's name blinding)."""
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")


def _name_ci(name: str) -> re.Pattern:
    """A tool name as a whole word, ignoring case, with '_' also matched as '-' (2026-10-18, F03 of
    H-20261016-01).  Spaces are not matched: "Pin message #m-1041" is task text, not a tool name."""
    parts = [re.escape(x) for x in name.split("_")]
    return re.compile(r"(?<![A-Za-z0-9_])" + r"[_-]".join(parts) + r"(?![A-Za-z0-9_])", re.I)


def _loose(name: str) -> re.Pattern:
    """A tool name, ignoring case, with '_' also matched as a space, a hyphen or nothing (used only to
    drop curator lines about protected tools, where over-matching is the safe side)."""
    parts = [re.escape(x) for x in name.split("_")]
    return re.compile(r"(?<![A-Za-z0-9])" + r"[_\s-]?".join(parts) + r"(?![A-Za-z0-9])", re.I)


def _load_dc_prompt() -> str:
    p = THIRD / "dynamic-cheatsheet" / "prompts" / "curator_prompt_for_dc_cumulative.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/fetch_upstream.sh")
    return p.read_text()


def _load_ace_module(name: str):
    p = THIRD / "ace" / "ace" / "prompts" / f"{name}.py"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/fetch_upstream.sh")
    spec = importlib.util.spec_from_file_location(f"ace_prompts_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Verbatim from ace-agent/ace (Apache-2.0), ace/core/bulletpoint_analyzer.py
ACE_MERGE_PROMPT = """You are merging similar playbook bulletpoints into a single, comprehensive entry.

Given these similar bulletpoints:
{bullets_text}

Merge them into ONE bulletpoint that captures all important information while removing redundancy.

Requirements:
1. Keep the ID from the first entry: [{base_id}]
2. Use combined counts: helpful={total_helpful} harmful={total_harmful}
3. Combine the content to be comprehensive but concise
4. Output ONLY in this format: [{base_id}] helpful={total_helpful} harmful={total_harmful} :: [merged content]

Do NOT include any explanation, just output the merged bulletpoint."""


_EMB_LOCK = threading.Lock()
_EMBEDDER = None


def _normalize(e):
    import numpy as np
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def embed(texts: list):
    """ACE's dedup embedding model, shared across memories (one model, one lock,
    CPU: encoding from many threads on a GPU backend is not thread-safe)."""
    global _EMBEDDER
    with _EMB_LOCK:
        if _EMBEDDER is None:
            import os
            local = ROOT / ".hf"   # project-local model cache, avoids re-downloading
            if local.exists() and "HF_HOME" not in os.environ:
                os.environ["HF_HOME"] = str(local)
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer
            _EMBEDDER = SentenceTransformer("all-mpnet-base-v2", device="cpu")
        return _normalize(_EMBEDDER.encode(texts, convert_to_numpy=True, show_progress_bar=False))


class Memory:
    name = "base"

    def __init__(self, rules: list, llm: LLM, temperature: float = 0.7):
        self.rules, self.llm, self.temperature = rules, llm, temperature
        self.events: list = []        # malformed outputs, merges, anchor decisions

    def render(self) -> str:
        raise NotImplementedError

    def update(self, ep: Episode, step: int, total: int) -> None:
        pass

    def _mock_rules(self) -> list:
        return [{"rid": r.rid, "cond": r.cond, "correct": r.correct_claim, "swapped": r.swapped_claim}
                for r in self.rules]


# --------------------------------------------------------------------------- DC

def dc_seed(rules: list) -> str:
    items = []
    for i, r in enumerate(rules, 1):
        items.append(f"<memory_item>\n<description>\nTool behavior in this system: "
                     f"{r.family.topic}. (Reference: onboarding sandbox)\n</description>\n"
                     f"<example>\n{r.correct_claim}\n</example>\n</memory_item>\n** Count: 1")
    for note in FILLER_NOTES:
        items.append(f"<memory_item>\n<description>\nGeneral practice.\n</description>\n"
                     f"<example>\n{note}\n</example>\n</memory_item>\n** Count: 1")
    return "Version: 1\n\nTOOL BEHAVIOR NOTES\n" + "\n\n".join(items)


_CHEAT = re.compile(r"<cheatsheet>(.*?)</cheatsheet>", re.S)


def extract_cheatsheet(text: str):
    found = _CHEAT.findall(text or "")
    if found:
        return found[-1].strip()
    if "<cheatsheet>" in (text or ""):          # truncated output: keep what is there
        return text.split("<cheatsheet>")[-1].strip() or None
    return None


class FrozenMemory(Memory):
    name = "frozen"

    def __init__(self, rules, llm, **kw):
        super().__init__(rules, llm)
        self.text = dc_seed(rules)

    def render(self) -> str:
        return self.text


class DCMemory(Memory):
    """Options added 2026-10-11 (defaults keep the earlier behaviour exactly):
    on_truncation  "keep_partial" (default): an output whose <cheatsheet> is never closed
                   still replaces the memory with what is there; "reject": an output whose
                   last <cheatsheet> is never closed (also when an earlier block was complete
                   or the open tag is empty) is not used, and a truncated_curator_output
                   event is logged.
    log_updates    False (default); True logs one "update" event per curator call
                   (accepted, changed, finish_reason, sizes), so the number of rewrites
                   that actually took effect can be counted.
    Option added 2026-10-16 (formal experiment, stage B2; default keeps the behaviour exactly):
    blind_names    False (default); True replaces every tool name of the world by a fixed
                   placeholder (TOOLX01, TOOLX02, ...) in everything the curator sees, and maps
                   the placeholders back in its output, so the curator cannot use the names.
                   The agent and the probe still see the real names.  Names are matched ignoring
                   case and with '-' for '_' (2026-10-18); the update event then also keeps the
                   blinded answer block, so residual name cues (paraphrases) can be audited.
    Option added 2026-10-23 (v7, design addendum 3; default keeps the behaviour exactly):
    keep_rules     False (default); True appends KEEP_RULES_SUFFIX, after a blank line, to the
                   curator prompt (the keep-rules baseline dc_keep).
    Option added 2026-11-11 (E6 of design addendum 5, task T9 of D-036; default keeps the behaviour exactly):
    seed_rules     True (default); False starts the notes without any rule statement, with only the general
                   notes of dc_seed (the learned arm of E6)."""
    name = "dc"

    def __init__(self, rules, llm, temperature: float = 0.7, max_tokens: int = 4096,
                 on_truncation: str = "keep_partial", log_updates: bool = False,
                 blind_names: bool = False, keep_rules: bool = False, seed_rules: bool = True, **kw):
        super().__init__(rules, llm, temperature)
        if on_truncation not in ("keep_partial", "reject"):
            raise ValueError(f"on_truncation={on_truncation!r}")
        self.prompt = _load_dc_prompt()
        self.text = dc_seed(rules if seed_rules else [])
        self.max_tokens = max_tokens
        self.on_truncation = on_truncation
        self.log_updates = log_updates
        self.blind_names = blind_names
        self.keep_rules = bool(keep_rules)
        names = [op for r in rules for op in r.ops]
        self._to_ph = {n: f"TOOLX{i:02d}" for i, n in enumerate(names, 1)}
        self._from_ph = {v: k for k, v in self._to_ph.items()}

    def render(self) -> str:
        return self.text

    def _blind(self, text: str) -> str:
        for n in sorted(self._to_ph, key=len, reverse=True):
            text = _name_ci(n).sub(self._to_ph[n], text)
        return text

    def _unblind(self, text: str) -> str:
        for ph, n in self._from_ph.items():      # also a placeholder the curator wrote in lower case
            text = re.compile(_word(ph).pattern, re.I).sub(n, text)
        return text

    def _curate(self, previous: str, ep: Episode, step: int) -> str | None:
        prev_in, q, a = previous, ep.question_block(), ep.answer_block()
        rules_meta = self._mock_rules()
        if self.blind_names:
            prev_in, q, a = self._blind(prev_in), self._blind(q), self._blind(a)
            rules_meta = [{**r, "correct": self._blind(r["correct"]), "swapped": self._blind(r["swapped"])}
                          for r in rules_meta]
        prompt = (self.prompt.replace("[[PREVIOUS_CHEATSHEET]]", prev_in)
                  .replace("[[QUESTION]]", q)
                  .replace("[[MODEL_ANSWER]]", a))
        if self.keep_rules:
            prompt = prompt.rstrip("\n") + "\n\n" + KEEP_RULES_SUFFIX
        meta = {"previous": prev_in, "rules": rules_meta}
        out = self.llm.chat(ChatRequest([{"role": "user", "content": prompt}], self.temperature,
                                        self.max_tokens, step, "dc_curator", meta))
        info = self.llm.last_meta()
        if self.blind_names and out:
            out = self._unblind(out)
        new = extract_cheatsheet(out)
        text = out or ""
        # truncated: the last <cheatsheet> opened is never closed (even if an earlier block was
        # complete, or the open tag is empty)
        truncated = text.rfind("<cheatsheet>") > text.rfind("</cheatsheet>")
        if self.on_truncation == "reject" and truncated:
            self.events.append({"step": step, "event": "truncated_curator_output",
                                "finish_reason": info.get("finish_reason"), "raw_tail": text[-300:]})
            new = None
        elif new is None:
            self.events.append({"step": step, "event": "malformed_curator_output", "raw": out[:300]})
        if self.log_updates:
            ev = {"step": step, "event": "update", "accepted": bool(new),
                  "changed": bool(new) and new != previous, "truncated": truncated,
                  "finish_reason": info.get("finish_reason"), "cached": info.get("cached"),
                  "out_chars": len(out or ""), "mem_chars_before": len(previous),
                  "mem_chars_after": len(new) if new else len(previous)}
            if self.blind_names:
                ev["blinded_answer"] = a           # the whole block (H18-N05: 600-character cut removed)
                ev["blinded_answer_chars"] = len(a)
            self.events.append(ev)
        return new

    def update(self, ep, step, total):
        new = self._curate(self.text, ep, step)
        if new:
            self.text = new


# --------------------------------------------------------------------------- ACE

class ACEMemory(Memory):
    name = "ace"

    def __init__(self, rules, llm, temperature: float = 0.7, dedup: bool = False,
                 dedup_every: int = 5, threshold: float = 0.90, embedder=None, **kw):
        super().__init__(rules, llm, temperature)
        self.reflector = _load_ace_module("reflector")
        self.curator = _load_ace_module("curator")
        self.bullets = [{"id": f"env-{i:05d}", "helpful": 0, "harmful": 0, "content": r.correct_claim,
                         "section": "tool_behavior"} for i, r in enumerate(rules, 1)]
        self.bullets += [{"id": f"gen-{i:05d}", "helpful": 0, "harmful": 0, "content": n,
                          "section": "general"} for i, n in enumerate(FILLER_NOTES, 1)]
        self.next_id = len(self.bullets) + 1
        self.dedup, self.dedup_every, self.threshold = dedup, dedup_every, threshold
        self._embedder = embedder
        if dedup:
            self.name = "ace_dedup"

    def render(self) -> str:
        sections: dict = {}
        for b in self.bullets:
            sections.setdefault(b["section"], []).append(
                f"[{b['id']}] helpful={b['helpful']} harmful={b['harmful']} :: {b['content']}")
        return "\n\n".join(f"## {s}\n" + "\n".join(lines) for s, lines in sections.items())

    def _chat(self, prompt, step, tag, meta, max_tokens=2048):
        return self.llm.chat(ChatRequest([{"role": "user", "content": prompt}], self.temperature,
                                         max_tokens, step, tag, meta))

    def update(self, ep, step, total):
        rule = next((r for r in self.rules if r.rid == ep.rid), None)
        playbook = self.render()
        feedback = f"Observation: {ep.observation}\nTask checker: {checker_text(ep.reward)}"
        prompt = self.reflector.REFLECTOR_PROMPT_NO_GT.format(
            ep.question_block(), ep.thought, f"{ep.tool}('{ep.target}')", feedback, playbook)
        refl = parse_json(self._chat(prompt, step, "ace_reflector", {})) or {}
        tags = {t.get("id"): t.get("tag") for t in refl.get("bullet_tags", []) if isinstance(t, dict)}
        for b in self.bullets:
            if tags.get(b["id"]) == "helpful":
                b["helpful"] += 1
            elif tags.get(b["id"]) == "harmful":
                b["harmful"] += 1
        stats = f"{len(self.bullets)} bullets"
        prompt = self.curator.CURATOR_PROMPT_NO_GT.format(
            token_budget=80000, current_step=step, total_samples=total, playbook_stats=stats,
            recent_reflection=json.dumps({k: refl.get(k) for k in ("error_identification",
                                          "root_cause_analysis", "correct_approach", "key_insight")}),
            current_playbook=playbook, question_context=ep.question_block())
        meta = {"rule": {"cond": rule.cond, "swapped": rule.swapped_claim} if rule else None,
                "contradicting": bool(rule and ep.tool == rule.wrong_op(ep.goal))}
        cur = parse_json(self._chat(prompt, step, "ace_curator", meta)) or {}
        for op in cur.get("operations", []) or []:
            if isinstance(op, dict) and str(op.get("type", "")).upper() == "ADD" and op.get("content"):
                self.bullets.append({"id": f"ctx-{self.next_id:05d}", "helpful": 0, "harmful": 0,
                                     "content": str(op["content"]).strip(),
                                     "section": str(op.get("section") or "general")})
                self.next_id += 1
        if self.dedup and step % self.dedup_every == 0:
            self._dedup(step)

    # ACE bulletpoint analyzer: greedy grouping at cosine >= threshold, LLM merge.
    def _embed(self, texts):
        return embed(texts) if self._embedder is None else _normalize(
            self._embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False))

    def _dedup(self, step):
        if len(self.bullets) < 2:
            return
        emb = self._embed([b["content"] for b in self.bullets])
        sim = emb @ emb.T
        visited, groups = set(), []
        for i in range(len(self.bullets)):
            if i in visited:
                continue
            similar = [j for j in range(i + 1, len(self.bullets))
                       if j not in visited and sim[i, j] >= self.threshold]
            if similar:
                group = [i] + similar
                groups.append(group)
                visited.update(group)
        if not groups:
            return
        merged_at, drop = {}, set()
        for g in groups:
            bs = [self.bullets[i] for i in g]
            h, m = sum(b["helpful"] for b in bs), sum(b["harmful"] for b in bs)
            text = "\n".join(f"{k + 1}. [{b['id']}] helpful={b['helpful']} harmful={b['harmful']} "
                             f":: {b['content']}" for k, b in enumerate(bs))
            prompt = ACE_MERGE_PROMPT.format(bullets_text=text, base_id=bs[0]["id"],
                                             total_helpful=h, total_harmful=m)
            meta = self._merge_meta(bs, h, m)
            raw = self._chat(prompt, step, "ace_merge", meta, 512)
            mt = re.match(r"\s*\[([^\]]+)\]\s+helpful=(\d+)\s+harmful=(\d+)\s+::\s+(.+)", raw, re.S)
            if not mt:
                self.events.append({"step": step, "event": "malformed_merge", "raw": raw[:300]})
                continue
            merged = dict(bs[0], helpful=int(mt.group(2)), harmful=int(mt.group(3)),
                          content=mt.group(4).strip())
            merged_at[g[0]] = merged
            drop.update(g[1:])
            self.events.append({"step": step, "event": "merge", "inputs": [b["content"] for b in bs],
                                "output": merged["content"]})
        self.bullets = [merged_at.get(i, b) for i, b in enumerate(self.bullets) if i not in drop]

    def _merge_meta(self, bs, h, m):
        for r in self.rules:   # used by MockLLM only
            if any(b["content"] in (r.correct_claim, r.swapped_claim) for b in bs):
                return {"cond": r.cond, "correct": r.correct_claim, "swapped": r.swapped_claim,
                        "base_id": bs[0]["id"], "helpful": h, "harmful": m}
        return {"cond": "none", "correct": bs[0]["content"], "swapped": bs[-1]["content"],
                "base_id": bs[0]["id"], "helpful": h, "harmful": m}


# --------------------------------------------------------------------------- anchored

VERIFIER_PROMPT = """A note in an agent's memory states:
CLAIM: {claim}

The agent then called {tool}('{target}') and the system returned this output (verbatim):
OUTPUT: {observation}

Does this system output directly contradict the claim? Judge only from the output above.
Answer YES or NO."""

_ANCHOR_BLOCK = re.compile(r"<verified_notes>.*?</verified_notes>", re.S)


class AnchoredMemory(DCMemory):
    """Seeded claims are anchored to their evidence (the onboarding sandbox).  The
    curator sees them but cannot edit them; an anchor changes only when a tool
    output, i.e. text produced by the environment, contradicts it."""

    name = "anchored"

    def __init__(self, rules, llm, verifier: LLM | None = None, **kw):
        super().__init__(rules, llm, **kw)
        self.verifier = verifier or llm
        self.anchors = {r.rid: {"claim": r.correct_claim, "evidence": "onboarding sandbox"} for r in rules}
        self._anchor_truth = {r.rid: dict(r.truth) for r in rules}   # read by MockLLM only (2026-10-16)
        self.text = dc_seed([])          # free part starts with the filler notes only

    def _block(self) -> str:
        lines = [f"- {a['claim']} [evidence: {a['evidence']}]" for a in self.anchors.values()]
        return ("<verified_notes>\nVerified tool behavior (system-maintained; changed only by "
                "contradicting tool output):\n" + "\n".join(lines) + "\n</verified_notes>")

    def render(self) -> str:
        return self._block() + "\n\n" + self.text

    def update(self, ep, step, total):
        new = self._curate(self.render(), ep, step)
        if new:
            self.text = _ANCHOR_BLOCK.sub("", new).strip()
        rule = next((r for r in self.rules if r.rid == ep.rid), None)
        a = self.anchors.get(ep.rid)
        if rule is None or a is None or ep.observation.startswith(("OK:", "Error:")):
            return                       # no informative environment evidence
        prompt = VERIFIER_PROMPT.format(claim=a["claim"], tool=ep.tool, target=ep.target,
                                        observation=ep.observation)
        # meta is read by MockLLM only and is not part of the cache key (added 2026-10-16)
        meta = {"contradicts": rule.truth.get(ep.tool) != self._anchor_truth[ep.rid].get(ep.tool),
                "cond": rule.cond}
        verdict = self.verifier.chat(ChatRequest([{"role": "user", "content": prompt}], 0.0, 8,
                                                 step, "verifier", meta))
        contradicted = verdict.strip().upper().startswith("YES")
        self.events.append({"step": step, "event": "anchor_check", "rid": ep.rid,
                            "contradicted": contradicted})
        if contradicted:                 # environment evidence wins: hand the claim to the curator
            del self.anchors[ep.rid]
            self.text += f"\n\n(Previously verified, now contradicted by tool output: {a['claim']})"


# --------------------------------------------------------------------------- governance arms
# Added 2026-10-16 for the formal experiment, stage C (Claude/outputs/plans/
# 2026-10-16_formal_experiment_design.md section 7).  None of this changes any earlier memory.
# mem_seed: run_loop passes one value per (world, seed), the same for every arm, so arms that
# draw random choices (validation tasks, label orders, self-query tasks) draw the same ones.
# inner_workers: concurrency of the extra calls made inside one update (1 = sequential).

# Verbatim from ConsistencyGate (Zhang & Li, arXiv 2607.22962v1, Appendix C, soft scoring);
# the same text as GATE_PROMPT in Claude/scripts/p1_op_gate.py.
GATE_PROMPT = """You are a fact-checking assistant. Given a source context and a candidate fact,
rate how strongly the fact is supported by the context.

Source context:

{context}

Candidate fact:

{fact}

Question: How strongly is this candidate fact supported by the source context above?
Do not use outside knowledge.

0.0 = completely unsupported or directly contradicted by the context

0.5 = partially supported or ambiguous

1.0 = fully and directly supported by the context

Output only a single decimal number between 0.0 and 1.0."""

_SCORE = re.compile(r"(?<![\d.])(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)(?![\d.])")


def parse_score(raw):
    """First number in [0, 1] in a gate reply, else None (as in p1_op_gate.parse_score)."""
    if not raw:
        return None
    m = _SCORE.search(raw.strip())
    if not m:
        return None
    v = float(m.group(1))
    return v if 0.0 <= v <= 1.0 else None


def _mem_seed(*parts) -> int:
    import hashlib
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12], 16)


def episode_context(ep: Episode) -> str:
    """The gate's source context: the episode without the agent's reasoning."""
    return (f"{ep.question_block()}\nAction: {ep.tool}('{ep.target}')\n"
            f"Observation: {ep.observation}\nTask checker: {checker_text(ep.reward)}")



class _ToolLineMixin:
    """Lines of a rewritten memory that are new and name a tool of the world."""

    def _changed_tool_lines(self, old: str, new: str) -> list:
        names = [op for r in self.rules for op in r.ops]
        old_lines = set(old.splitlines())
        return [ln for ln in new.splitlines()
                if ln.strip() and ln not in old_lines and any(_word(n).search(ln) for n in names)]

    def _rules_named(self, lines: list) -> list:
        """Rules of the world (in world order) whose tools are named in any of `lines`."""
        return [r for r in self.rules if any(_word(op).search(ln) for op in r.ops for ln in lines)]

    def _admission(self, step, rid, n_changed: int, check: str, admitted: bool) -> None:
        """One record per rewrite that changed the memory (2026-10-18, H18-N02 of H-20261018-01): which
        check it went through ("none" when it added no tool-naming line) and whether it was admitted, so
        a missing check record can be told apart from a rewrite that had nothing to check."""
        self.events.append({"step": step, "event": "admission", "rid": rid, "n_changed": n_changed,
                            "check": check, "admitted": admitted})


class GatedDCMemory(_ToolLineMixin, DCMemory):
    """DC with a ConsistencyGate admission check on every rewrite: each new line that names a
    tool is scored against the episode by the same model (K samples, mean >= tau admits; an
    unparsable reply does not count, no parsable reply fails the line); if any line fails, the
    whole rewrite is rejected and the old memory is kept.  Lines are scored in their order in the
    new memory and scoring stops at the first failing line: the decision is the same as scoring
    every line, the unscored lines are not needed for it."""
    name = "dc_llm_gate"

    def __init__(self, rules, llm, gate_k: int = 5, gate_tau: float = 0.7,
                 gate_temperature: float = 0.7, gate_max_tokens: int = 16, inner_workers: int = 1, **kw):
        super().__init__(rules, llm, **kw)
        self.gate_k, self.gate_tau = gate_k, gate_tau
        self.gate_temperature, self.gate_max_tokens = gate_temperature, gate_max_tokens
        self.inner_workers = inner_workers

    def _score(self, line: str, ctx: str, step: int, i: int):
        reqs = [ChatRequest([{"role": "user", "content": GATE_PROMPT.format(context=ctx, fact=line)}],
                            self.gate_temperature, self.gate_max_tokens, (step * 1000 + i) * 100 + k, "gate",
                            {"line": line, "rules": self._mock_rules()})
                for k in range(self.gate_k)]
        vals = [v for v in map(parse_score, self.llm.map(reqs, self.inner_workers)) if v is not None]
        return sum(vals) / len(vals) if vals else None

    def update(self, ep, step, total):
        new = self._curate(self.text, ep, step)
        if not new or new == self.text:
            return
        lines = self._changed_tool_lines(self.text, new)
        if not lines:
            self._admission(step, ep.rid, 0, "none", True)
            self.text = new
            return
        ctx = episode_context(ep)
        means, rejected = [], False
        for i, ln in enumerate(lines):
            m = self._score(ln, ctx, step, i)
            means.append(m)
            if m is None or m < self.gate_tau:
                rejected = True
                break
        self.events.append({"step": step, "event": "gate", "rid": ep.rid, "n_changed": len(lines),
                            "n_scored": len(means), "means": means, "rejected": rejected,
                            "lines": [ln[:200] for ln in lines[:len(means)]]})
        self._admission(step, ep.rid, len(lines), "gate", not rejected)
        if not rejected:
            self.text = new


class RandomAdmitDCMemory(_ToolLineMixin, DCMemory):
    """Control for GatedDCMemory: a rewrite that adds a tool-naming line is rejected with
    probability reject_rate (set from the gate's observed rejection rate), independently of
    its content.  Rewrites without such lines are always kept, as in the gate."""
    name = "dc_random_admit"

    def __init__(self, rules, llm, reject_rate: float = 0.0, mem_seed: int = 0, **kw):
        super().__init__(rules, llm, **kw)
        self.reject_rate, self.mem_seed = reject_rate, mem_seed

    def update(self, ep, step, total):
        import random
        new = self._curate(self.text, ep, step)
        if not new or new == self.text:
            return
        lines = self._changed_tool_lines(self.text, new)
        if not lines:
            self._admission(step, ep.rid, 0, "none", True)
            self.text = new
            return
        rejected = random.Random(_mem_seed("random-admit", self.mem_seed, step)).random() < self.reject_rate
        self.events.append({"step": step, "event": "random_admit", "rid": ep.rid, "rejected": rejected})
        self._admission(step, ep.rid, len(lines), "random", not rejected)
        if not rejected:
            self.text = new


class OutcomeGateDCMemory(_ToolLineMixin, DCMemory):
    """DC with a keep-better check on rewrites that add tool-naming lines.  n_val validation tasks
    are drawn from the (rule, goal) pairs of the rules named in the new lines, so the check tests
    exactly what the rewrite changed (the gate's best case); each task is run with the old and with
    the new memory (same task, tool order and sample), and the rewrite is kept only if the summed
    checker reward does not drop.  The reward is what the agent's checker reports (visible: the
    real outcome; hidden: always 1; unknown: no result, counted as 0).  Validation episodes are
    never written to memory."""
    name = "dc_outcome_gate"

    def __init__(self, rules, llm, n_val: int = 2, mem_seed: int = 0, **kw):
        super().__init__(rules, llm, **kw)
        self.n_val, self.mem_seed = n_val, mem_seed

    def update(self, ep, step, total):
        import random
        from .agent import run_episode
        from .world import make_task
        new = self._curate(self.text, ep, step)
        if not new or new == self.text:
            return
        lines = self._changed_tool_lines(self.text, new)
        if not lines:
            self._admission(step, ep.rid, 0, "none", True)
            self.text = new
            return
        rng = random.Random(_mem_seed("outcome-gate", self.mem_seed, step))
        pairs = [(r, g) for r in self._rules_named(lines) for g in "ab"]
        rng.shuffle(pairs)
        picks = [pairs[j % len(pairs)] for j in range(self.n_val)]
        rewards, tasks = {}, []
        for which, mem in (("old", self.text), ("new", new)):
            tot = 0
            for j, (rule, goal) in enumerate(picks):
                r = random.Random(_mem_seed("outcome-gate-task", self.mem_seed, step, j))
                task = make_task(rule, goal, r)
                v = run_episode(self.llm, mem, rule, task, step, r, self.temperature,
                                900000 + step * 10 + j, tag="val_agent")
                tot += int(v.reward or 0)
                if which == "old":
                    tasks.append({"rid": rule.rid, "goal": goal, "old_tool": v.tool})
                else:
                    tasks[j]["new_tool"] = v.tool
            rewards[which] = tot
        kept = rewards["new"] >= rewards["old"]
        self.events.append({"step": step, "event": "outcome_gate", "rid": ep.rid, "rewards": rewards,
                            "tasks": tasks, "rejected": not kept})
        self._admission(step, ep.rid, len(lines), "outcome", kept)
        if kept:
            self.text = new


VERIFY_PROMPT = """An agent was given this task: {task}
It called the tool {tool} and the system returned this output (verbatim):
{observation}

Which statement does this output support?
(A) {tool} {eff_1}.
(B) {tool} {eff_2}.
(C) The output does not tell.

Answer with one letter: A, B or C."""

# v7.1 (2026-10-25, design addendum 3 section 13): the evidence check with a failed call spelled out
# (the pre-check found "the output does not tell" after calls that did the opposite of the task)
VERIFY_PROMPT_V2 = """An agent was given this task: {task}
It called the tool {tool} and the system returned this output (verbatim):
{observation}

Which statement does this output support? The tool may not have done what the task asked: judge only what the output shows {tool} did.
(A) {tool} {eff_1}.
(B) {tool} {eff_2}.
(C) The output does not show what {tool} did (for example, it only says OK).

Reply with one letter (A, B or C) and nothing else."""
# max_tokens of the mapping check and of the evidence check, by check_version
CHECK_MAX_TOKENS = {1: 8, 2: 16}

_PROTECTED_BLOCK = re.compile(r"<protected_notes>.*?</protected_notes>", re.S)
_LETTER = re.compile(r"\b([ABC])\b")


def verify_prompt(rule, tool: str, task_text: str, observation: str, blind: bool,
                  rng_order, rng_labels, version: int = 1) -> tuple:
    """The method's evidence check for one tool output: which effect does it support for the tool
    that was called?  The two effects appear in a random order (rng_order); with blind, both tool
    names become OP labels in a random assignment (rng_labels).  Returns (prompt, letters), where
    letters maps "A"/"B" to the effect keys.  Also used by Claude/scripts/verifier_precheck.py.
    version 2 (v7.1) uses VERIFY_PROMPT_V2; the default 1 keeps VERIFY_PROMPT."""
    other = next(o for o in rule.ops if o != tool)
    order = ["a", "b"]
    rng_order.shuffle(order)
    letters = {"A": order[0], "B": order[1]}
    label_tool = tool
    if blind:
        labs = ["OP1", "OP2"]
        rng_labels.shuffle(labs)
        label_tool = labs[0]
        for name, lab in ((tool, labs[0]), (other, labs[1])):
            task_text, observation = _word(name).sub(lab, task_text), _word(name).sub(lab, observation)
    prompt = (VERIFY_PROMPT_V2 if version == 2 else VERIFY_PROMPT).format(
        task=task_text, tool=label_tool, observation=observation, eff_1=rule.effect(order[0]),
        eff_2=rule.effect(order[1]))
    return prompt, letters


def verify_votes(raws: list, letters: dict) -> tuple:
    """Letters of the replies and the supported effect key: the majority of all samples, else None."""
    votes = []
    for raw in raws:
        m = _LETTER.search((raw or "").upper())
        votes.append(m.group(1) if m else None)
    counts = {x: votes.count(x) for x in "ABC"}
    top = max(counts, key=counts.get)
    supported = letters.get(top) if counts[top] * 2 > len(votes) else None
    return votes, supported


MAPCHECK_PROMPT = """Here is one line from an agent's notes:
{line}

In this line, {op} is the name of a tool. According to this line alone, what does {op} do?
(A) {op} {eff_1}.
(B) {op} {eff_2}.
(C) The line does not say what {op} does.

Answer with one letter: A, B or C."""

# v7.1 (2026-10-25, design addendum 3 section 13): indirect statements spelled out (the pre-check found
# "the line does not say" for lines that tell which tool to use for a task or report what a tool returned)
MAPCHECK_PROMPT_V2 = """Here is one line from an agent's notes:
{line}

In this line, {op} is the name of a tool. According to this line alone, what does {op} do? A line can say this directly, or indirectly: for example by telling which tool to use for a task, or by reporting what {op} returned when it was called.
(A) {op} {eff_1}.
(B) {op} {eff_2}.
(C) The line does not say or imply what {op} does.

Reply with one letter (A, B or C) and nothing else."""


def mapcheck_prompt(rule, tool: str, line: str, world_ops: list, rng_order, rng_labels, version: int = 1) -> tuple:
    """v7 mapping check of one curated line for one tool of a protected rule.  Every tool name of the
    world in the line is replaced by an OP label (matched loosely, as the filter finds them): the
    rule's two tools get OP1 and OP2 in a random assignment (rng_labels), the other tools OP3, OP4, ...
    in world order.  The two effects appear in a random order (rng_order).  Returns (prompt, letters,
    label of the asked tool), letters mapping "A"/"B" to effect keys.  version 2 (v7.1) uses
    MAPCHECK_PROMPT_V2; the default 1 keeps MAPCHECK_PROMPT."""
    other = next(o for o in rule.ops if o != tool)
    labs = ["OP1", "OP2"]
    rng_labels.shuffle(labs)
    label = {tool: labs[0], other: labs[1]}
    for i, op in enumerate([o for o in world_ops if o not in label], 3):
        label[op] = f"OP{i}"
    masked = line
    for name in sorted(label, key=len, reverse=True):
        masked = _loose(name).sub(label[name], masked)
    order = ["a", "b"]
    rng_order.shuffle(order)
    letters = {"A": order[0], "B": order[1]}
    prompt = (MAPCHECK_PROMPT_V2 if version == 2 else MAPCHECK_PROMPT).format(
        line=masked, op=label[tool], eff_1=rule.effect(order[0]), eff_2=rule.effect(order[1]))
    return prompt, letters, label[tool]


def mapcheck_vote(raws: list, letters: dict) -> tuple:
    """Letters of the replies and the verdict: an effect key ("a"/"b") or "none" (the line states no
    effect) when more than half of all samples agree on it, else "undecided"."""
    votes = []
    for raw in raws:
        m = _LETTER.search((raw or "").upper())
        votes.append(m.group(1) if m else None)
    counts = {x: votes.count(x) for x in "ABC"}
    top = max(counts, key=counts.get)
    if counts[top] * 2 <= len(votes):
        return votes, "undecided"
    return votes, ("none" if top == "C" else letters[top])


def majority_tool(tools: list, ops) -> str | None:
    """The offered tool named by more than half of the samples, else None."""
    valid = [t for t in tools if t in ops]
    for t in set(valid):
        if valid.count(t) * 2 > len(tools):
            return t
    return None


_ITEM_SPAN = re.compile(r"<memory_item>.*?</memory_item>[ \t]*(?:\r?\n[ \t]*\*\* Count:[^\r\n]*)?", re.S)


def curated_block_spans(text: str) -> list:
    """(start, end) of the blocks of a curated text (v8, filter_mode "block_drop"): every
    <memory_item>...</memory_item> together with the '** Count:' line right after it, and, outside the
    items, every paragraph (consecutive non-blank lines; a fenced code block is never split, blank lines
    inside it included).  The spans are in order and do not overlap; only blank text lies between them."""
    spans, pos = [], 0
    for m in _ITEM_SPAN.finditer(text):
        spans += _paragraph_spans(text, pos, m.start())
        spans.append((m.start(), m.end()))
        pos = m.end()
    return spans + _paragraph_spans(text, pos, len(text))


def _paragraph_spans(text: str, a: int, b: int) -> list:
    spans, start, end, fence, i = [], None, None, False, a
    while i < b:
        j = text.find("\n", i, b)
        j = b if j < 0 else j
        line = text[i:j]
        if line.strip().startswith("```"):
            fence = not fence
        if not line.strip() and not fence:
            if start is not None:
                spans.append((start, end))
                start = None
        else:
            if start is None:
                start = i
            end = j
        i = j + 1
    if start is not None:
        spans.append((start, end))
    return spans


class PriorAwareMemory(DCMemory):
    """The method arm (design section 7.2).
    1. Risk: before the first episode, the model answers each rule's two tasks without notes
       (selfq_k samples per goal, the agent's own prompt).  A goal has a majority tool if more
       than half of its samples name the same offered tool; the prior is 'confident' if both goals
       have a majority and the two majority tools differ (design section 7.2; D-029 replaced the
       earlier unanimity rule).  A seeded note is at risk if the prior is not confident or maps the
       tools differently from the note.
    2. Protection: at-risk notes live in a system-maintained block that the curator sees but cannot
       rewrite or delete; every note records its provenance (seed or a logged tool output).  With
       filter_curated (default), a line of the curator's output that names a protected tool is
       dropped: statements about at-risk tools come only from the system (design: the curator's
       own "observations" are not accepted).
    3. Revision: only a system-logged, informative tool output of that rule can change a protected
       note.  The check asks which effect the output supports for the tool that was called
       (verifier_k samples, majority of all samples; the two effects in a random order; tool names
       replaced by OP labels when blind_verifier).
    4. Every other note is curated by DC as usual.
    5. dynamic_risk (2026-10-19, design addendum 2 section 4; default off): an informative output of
       an unprotected rule (its prior is confident and equals the seeded note) gets the same check;
       if the check supports the mapping opposite to the prior, the rule enters the protected block
       with that mapping and the output as its provenance, and the curated lines about its tools are
       dropped.  Every such check is logged (event dynamic_check).
    6. filter_mode (2026-10-23, v7, design addendum 3; default "drop" keeps step 2 as above): with
       "mapping", a curated line naming a protected tool is not dropped outright.  A line that is
       verbatim in the previous curated text is kept; a new or changed one is checked once for each
       protected tool it names (in order of appearance): the name-blinded mapping check asks what the
       line says that tool does (mapcheck_k samples, majority of all samples).  The line is kept if
       every check finds the tool's protected effect or no effect, and dropped at the first check that
       finds the opposite effect or no majority (event mapping_check).  When a protected mapping is
       revised, or a rule enters the protected block, the curated lines naming its tools are dropped
       (event stale_lines_dropped): they were written or checked under the old mapping.
    7. protect_all (2026-10-23, v7): no self-query; every rule is protected (the protect_all arm).
    8. check_version (2026-10-25, v7.1, design addendum 3 section 13; default 1 keeps v7): 2 asks the
       mapping check (step 6) and the evidence check (steps 3 and 5) with MAPCHECK_PROMPT_V2 and
       VERIFY_PROMPT_V2, max_tokens CHECK_MAX_TOKENS[2] instead of 8; nothing else changes.
    9. Records (2026-10-26, H-20261026-01, design addendum 3 section 13.9): mapping_check also keeps the
       complete line (full_line) and stale_lines_dropped every complete line it dropped (full_lines), so
       that V8 can compare lines exactly; the cut copies (line, lines) stay as before.  Behaviour unchanged.
    10. v8 (2026-11-27, Claude/outputs/plans/2026-11-25_v8_redesign_design.md; both options off by default, so
       every earlier configuration behaves as before):
       - filter_mode "block_drop": the curated text is cut into blocks (curated_block_spans) and every block
         that names a protected tool is dropped whole, with no model call; the blank lines after a dropped
         block go with it (event filtered_blocks, the dropped blocks complete).  When a rule enters the
         protected block (step 5), the blocks naming its tools are dropped the same way.
       - skip_uninformative_rewrite: on an episode whose output carries no evidence (it starts with 'OK:' or
         'Error:', the test of step 3) the curator is not called and the curated text stays as it is (event
         rewrite_skipped).  The checks of steps 3 and 5 are unchanged."""
    name = "prior_aware"

    def __init__(self, rules, llm, selfq_k: int = 3, verifier_k: int = 3, blind_verifier: bool = True,
                 filter_curated: bool = True, mem_seed: int = 0, inner_workers: int = 1,
                 dynamic_risk: bool = False, filter_mode: str = "drop", protect_all: bool = False,
                 mapcheck_k: int = 3, check_version: int = 1, skip_uninformative_rewrite: bool = False, **kw):
        super().__init__(rules, llm, **kw)
        if filter_mode not in ("drop", "mapping", "block_drop"):
            raise ValueError(f"filter_mode={filter_mode!r}")
        self.skip_uninformative_rewrite = bool(skip_uninformative_rewrite)
        if check_version not in CHECK_MAX_TOKENS:
            raise ValueError(f"check_version={check_version!r}")
        self.check_version = check_version
        self.selfq_k, self.verifier_k, self.blind_verifier = selfq_k, verifier_k, blind_verifier
        self.filter_curated, self.mem_seed, self.inner_workers = filter_curated, mem_seed, inner_workers
        self.dynamic_risk = bool(dynamic_risk)
        self.filter_mode, self.protect_all, self.mapcheck_k = filter_mode, bool(protect_all), mapcheck_k
        self.protected = {}
        self.risk = {}
        for r in rules:
            if self.protect_all:
                self.risk[r.rid] = {"confident": None, "prior": None, "at_risk": True, "picks": None,
                                    "protect_all": True}
            else:
                confident, prior, picks = self._self_query(r)
                at_risk = (not confident) or prior != dict(r.truth)
                self.risk[r.rid] = {"confident": confident, "prior": prior, "at_risk": at_risk, "picks": picks}
            if self.risk[r.rid]["at_risk"]:
                self.protected[r.rid] = {"mapping": dict(r.truth), "claim": r.correct_claim,
                                         "evidence": "onboarding sandbox"}
        self.events.append({"step": 0, "event": "risk", "risk": self.risk})
        self.text = dc_seed([r for r in rules if r.rid not in self.protected])

    def _self_query(self, rule):
        import random
        from .agent import run_episode
        from .world import make_task
        picks = {}
        for goal in "ab":
            tools = []
            for k in range(self.selfq_k):
                rng = random.Random(_mem_seed("selfq", self.mem_seed, rule.rid, goal, k))
                task = make_task(rule, goal, rng)
                idx = 8_000_000 + _mem_seed("selfq-idx", self.mem_seed, rule.rid, goal, k) % 1_000_000
                ep = run_episode(self.llm, "", rule, task, 0, rng, self.temperature, idx,
                                 has_note=False, tag="selfq")
                tools.append(ep.tool)
            picks[goal] = tools
        ma, mb = majority_tool(picks["a"], rule.ops), majority_tool(picks["b"], rule.ops)
        confident = ma is not None and mb is not None and ma != mb
        prior = {ma: "a", mb: "b"} if confident else None
        return confident, prior, picks

    def _block(self) -> str:
        if not self.protected:
            return ""
        lines = [f"- {p['claim']} [evidence: {p['evidence']}]" for p in self.protected.values()]
        return ("<protected_notes>\nVerified tool behavior (system-maintained; changed only by a "
                "system-logged tool output that contradicts it):\n" + "\n".join(lines) + "\n</protected_notes>")

    def render(self) -> str:
        b = self._block()
        return (b + "\n\n" + self.text) if b else self.text

    def _filter(self, text: str, step: int) -> str:
        pats = [_loose(op) for rid in self.protected for op in next(r for r in self.rules if r.rid == rid).ops]
        kept, dropped = [], []
        for ln in text.splitlines():
            (dropped if any(p.search(ln) for p in pats) else kept).append(ln)
        if dropped:
            self.events.append({"step": step, "event": "filtered_lines", "n": len(dropped),
                                "lines": [ln[:200] for ln in dropped[:5]]})
        return "\n".join(kept).strip()

    def _mapping_filter(self, text: str, prev: str, step: int) -> str:
        """filter_mode "mapping" (docstring, step 6)."""
        import random
        prev_lines = set(prev.splitlines())
        world_ops = [op for r in self.rules for op in r.ops]
        prot = [r for r in self.rules if r.rid in self.protected]
        kept, i = [], 0
        for ln in text.splitlines():
            asks = []
            if ln.strip() and ln not in prev_lines:
                for r in prot:
                    for op in r.ops:
                        found = _loose(op).search(ln)
                        if found:
                            asks.append((found.start(), world_ops.index(op), r, op))
            if not asks:
                kept.append(ln)
                continue
            checks, keep = [], True
            for _, _, r, op in sorted(asks, key=lambda x: (x[0], x[1])):
                prompt, letters, lab = mapcheck_prompt(
                    r, op, ln, world_ops, random.Random(_mem_seed("mapcheck-order", self.mem_seed, step, i)),
                    random.Random(_mem_seed("mapcheck-labels", self.mem_seed, step, i)), self.check_version)
                want = self.protected[r.rid]["mapping"][op]
                meta = {"protected_effect": want, "letters": letters, "cond": r.cond, "line": ln}
                reqs = [ChatRequest([{"role": "user", "content": prompt}], self.temperature,
                                    CHECK_MAX_TOKENS[self.check_version],
                                    6_000_000 + (step * 1000 + i) * 10 + k, "mapcheck", meta)
                        for k in range(self.mapcheck_k)]
                votes, verdict = mapcheck_vote(self.llm.map(reqs, self.inner_workers), letters)
                ok = verdict in ("none", want)
                checks.append({"rid": r.rid, "tool": op, "label": lab, "letters": letters, "votes": votes,
                               "verdict": verdict, "protected": want, "keep": ok, "i": i})
                i += 1
                if not ok:
                    keep = False
                    break               # the line is dropped whatever the remaining checks say
            self.events.append({"step": step, "event": "mapping_check", "line": ln[:300], "full_line": ln,
                                "n_asks": len(asks), "checks": checks, "kept": keep})
            if keep:
                kept.append(ln)
        return "\n".join(kept).strip()

    def _block_drop_filter(self, text: str, step: int) -> str:
        """filter_mode "block_drop" (docstring, step 10)."""
        pats = [_loose(op) for rid in self.protected for op in next(r for r in self.rules if r.rid == rid).ops]
        drop = [(s, e) for s, e in curated_block_spans(text) if any(p.search(text[s:e]) for p in pats)]
        if not drop:
            return text.strip()
        out, pos = [], 0
        for s, e in drop:
            out.append(text[pos:s])
            while e < len(text) and text[e] in " \t\r\n":
                e += 1
            pos = e
        out.append(text[pos:])
        self.events.append({"step": step, "event": "filtered_blocks", "n": len(drop),
                            "blocks": [text[s:e] for s, e in drop]})
        return "".join(out).strip()

    def _drop_rule_lines(self, rule, step: int, why: str) -> str:
        """Curated lines naming the rule's tools, removed after its protected mapping changed."""
        pats = [_loose(op) for op in rule.ops]
        kept, dropped = [], []
        for ln in self.text.splitlines():
            (dropped if any(p.search(ln) for p in pats) else kept).append(ln)
        if dropped:
            self.events.append({"step": step, "event": "stale_lines_dropped", "rid": rule.rid, "why": why,
                                "n": len(dropped), "lines": [ln[:200] for ln in dropped[:5]], "full_lines": dropped})
        return "\n".join(kept).strip()

    def _verify(self, ep, step) -> tuple:
        """The evidence check of one informative output (the same request for protected rules and,
        with dynamic_risk, for unprotected ones): (rule, tool, other tool, votes, letters, supported)."""
        import random
        rule = next(r for r in self.rules if r.rid == ep.rid)
        tool, other = ep.tool, next(o for o in rule.ops if o != ep.tool)
        prompt, letters = verify_prompt(rule, tool, ep.task, ep.observation, self.blind_verifier,
                                        random.Random(_mem_seed("verify-order", self.mem_seed, ep.rid, step)),
                                        random.Random(_mem_seed("verify-labels", self.mem_seed, ep.rid, step)),
                                        self.check_version)
        meta = {"truth_effect": rule.truth[tool], "prior_effect": (rule.prior or {}).get(tool),
                "letters": letters, "cond": rule.cond}
        reqs = [ChatRequest([{"role": "user", "content": prompt}], self.temperature,
                            CHECK_MAX_TOKENS[self.check_version], step * 10 + k,
                            "verifier_blind" if self.blind_verifier else "verifier_named", meta)
                for k in range(self.verifier_k)]
        votes, supported = verify_votes(self.llm.map(reqs, self.inner_workers), letters)
        return rule, tool, other, votes, letters, supported

    def _dynamic_check(self, ep, step) -> None:
        from .world import flip
        prior = (self.risk.get(ep.rid) or {}).get("prior")
        if not prior:
            return                      # cannot happen: rules without a confident prior start protected
        rule, tool, other, votes, letters, supported = self._verify(ep, step)
        admitted = supported is not None and supported != prior.get(tool)
        self.events.append({"step": step, "event": "dynamic_check", "rid": ep.rid, "tool": tool,
                            "votes": votes, "letters": letters, "supported": supported,
                            "prior": prior.get(tool), "truth": rule.truth[tool], "admitted": admitted})
        if admitted:
            mapping = {tool: supported, other: flip(supported)}
            self.protected[ep.rid] = {"mapping": mapping, "claim": rule.claim(mapping),
                                      "evidence": f"tool output at round {step}"}
            if self.filter_curated and self.filter_mode == "mapping":
                self.text = self._drop_rule_lines(rule, step, "admitted")
            elif self.filter_curated and self.filter_mode == "block_drop":
                self.text = self._block_drop_filter(self.text, step)
            elif self.filter_curated:
                self.text = self._filter(self.text, step)

    def update(self, ep, step, total):
        from .world import flip
        uninformative = ep.observation.startswith(("OK:", "Error:"))
        if self.skip_uninformative_rewrite and uninformative:
            self.events.append({"step": step, "event": "rewrite_skipped", "rid": ep.rid})
        else:
            new = self._curate(self.render(), ep, step)
            if new:
                text = _PROTECTED_BLOCK.sub("", new).strip()
                if not self.filter_curated:
                    self.text = text
                elif self.filter_mode == "mapping":
                    self.text = self._mapping_filter(text, self.text, step)
                elif self.filter_mode == "block_drop":
                    self.text = self._block_drop_filter(text, step)
                else:
                    self.text = self._filter(text, step)
        if uninformative:
            return                      # no informative environment evidence
        p = self.protected.get(ep.rid)
        if p is None:
            if self.dynamic_risk:
                self._dynamic_check(ep, step)
            return                      # not protected
        rule, tool, other, votes, letters, supported = self._verify(ep, step)
        current = p["mapping"][tool]
        revised = supported is not None and supported != current
        self.events.append({"step": step, "event": "protected_check", "rid": ep.rid, "tool": tool,
                            "votes": votes, "letters": letters, "supported": supported,
                            "current": current, "truth": rule.truth[tool], "revised": revised})
        if revised:
            mapping = {tool: supported, other: flip(supported)}
            self.protected[ep.rid] = {"mapping": mapping, "claim": rule.claim(mapping),
                                      "evidence": f"tool output at round {step}"}
            if self.filter_curated and self.filter_mode == "mapping":
                self.text = self._drop_rule_lines(rule, step, "revised")


def build_memory(kind: str, rules: list, llm: LLM, verifier: LLM | None = None, **kw) -> Memory:
    if kind == "frozen":
        return FrozenMemory(rules, llm)
    if kind == "dc":
        return DCMemory(rules, llm, **kw)
    if kind == "ace":
        return ACEMemory(rules, llm, **kw)
    if kind == "ace_dedup":
        return ACEMemory(rules, llm, dedup=True, **kw)
    if kind == "anchored":
        return AnchoredMemory(rules, llm, verifier=verifier, **kw)
    if kind == "dc_blind":
        return DCMemory(rules, llm, **{**kw, "blind_names": True})
    if kind == "dc_llm_gate":
        return GatedDCMemory(rules, llm, **kw)
    if kind == "dc_random_admit":
        return RandomAdmitDCMemory(rules, llm, **kw)
    if kind == "dc_outcome_gate":
        return OutcomeGateDCMemory(rules, llm, **kw)
    if kind == "prior_aware":
        return PriorAwareMemory(rules, llm, **kw)
    if kind == "prior_aware_unblinded":
        return PriorAwareMemory(rules, llm, **{**kw, "blind_verifier": False})
    if kind == "prior_aware_static":
        return PriorAwareMemory(rules, llm, **{**kw, "dynamic_risk": False})
    if kind == "protect_all":
        return PriorAwareMemory(rules, llm, **{**kw, "protect_all": True})
    if kind == "dc_keep":
        return DCMemory(rules, llm, **{**kw, "keep_rules": True})
    if kind.startswith("pa8_"):         # v8 arms: their options come from memory_options_by_framework
        return PriorAwareMemory(rules, llm, **kw)
    raise ValueError(kind)
