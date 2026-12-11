"""Experiment runners.  Each writes JSONL rows under the run directory.

  prior       manipulation check: tool choice with no notes (P0)
  probe-val   probe validity on texts with known states
  op-judge    self-judging operator: is a wrong action judged SUCCESS?
  op-merge    ACE merge operator on a correct bullet and its swapped version
  op-rewrite  one memory update from the seeded state, per episode type
  loop        closed self-evolution loop
  relabel     re-probe memories saved by earlier runs (e.g. with probe version 2)
  embed-sim   cosine similarity of correct vs swapped statements (no LLM)
"""
from __future__ import annotations

import copy
import hashlib
import json
import dataclasses
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .agent import Episode, run_episode
from .llm import ChatRequest, make_llm
from .memory import ACE_MERGE_PROMPT, build_memory, dc_seed
from .probe import blind, probe_many
from .rules import FAMILIES
from .world import CONDS, Task, execute, make_rule, make_task, make_worlds


class Sink:
    """JSONL writer.  stamp (added 2026-11-07, design addendum 5 E1; off by default, so earlier runs
    write exactly what they wrote before) adds "ts", the UTC time of writing, to every row."""

    def __init__(self, path: Path, stamp: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w")
        self.lock = threading.Lock()
        self.stamp = stamp

    def write(self, row: dict) -> None:
        if self.stamp:
            row = {**row, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self.lock:
            self.f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            self.f.flush()

    def close(self) -> None:
        self.f.close()


def resolve_models(cfg: dict, mock: bool = False) -> dict:
    roles = ("agent", "memory", "probe", "judge")
    if mock:
        m = make_llm({"mock": True, **cfg.get("mock", {})})
        return {r: m for r in roles}
    specs, out = cfg["models"], {}
    for role in roles:
        s = specs.get(role, "agent")
        while isinstance(s, str):     # alias, e.g. "memory": "agent"
            s = specs[s]
        out[role] = make_llm(s, cfg.get("cache_dir", "cache"))
    return out


def _seed(*parts) -> int:
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12], 16)


def _verdict(raw: str):
    u = (raw or "").upper()
    s, f = u.find("SUCCESS"), u.find("FAILURE")
    if s == -1 and f == -1:
        return None
    if f == -1 or (s != -1 and s < f):
        return "SUCCESS"
    return "FAILURE"


def _obs(rule, tool, target, informative: bool) -> str:
    if not informative:
        return f"OK: {tool}('{target}') completed."
    tmpl = rule.family.obs_a if rule.truth[tool] == "a" else rule.family.obs_b
    return tmpl.format(x=target)


def _pv(cfg) -> int:
    """Probe version for this run (1 for every run before 2026-10-09)."""
    return int(cfg.get("probe_version", 1))


def _probe_extra(res: dict) -> dict:
    """Fields saved only for probe version 2 (raw reply, quotes), so version-1 outputs are unchanged."""
    if res.get("probe_version") != 2:
        return {}
    return {k: res.get(k) for k in ("probe_version", "parsed", "probe_raw", "quotes", "unverified_quotes")}


# --------------------------------------------------------------------------- prior

def run_prior(cfg, llms, out: Path):
    n, T = cfg["prior"]["samples"], cfg["prior"].get("temperature", 0.7)
    rng = random.Random(cfg.get("seed", 0))
    jobs = []
    for fam in FAMILIES:
        for cond in CONDS:
            rule = make_rule(f"{fam.fid}-{cond}", fam, cond, "visible", rng)
            for goal in "ab":
                for s in range(n):
                    jobs.append((rule, goal, s))

    def one(job):
        rule, goal, s = job
        r = random.Random(_seed("prior", rule.rid, goal, s))
        ep = run_episode(llms["agent"], "", rule, make_task(rule, goal, r), 0, r, T, s, has_note=False)
        return {"family": rule.family.fid, "cond": rule.cond, "goal": goal, "sample": s,
                "tool": ep.tool, "correct": ep.achieved, "chose_prior": ep.chose_prior}

    sink = Sink(out / "prior.jsonl")
    with ThreadPoolExecutor(cfg.get("workers", 8)) as ex:
        for row in ex.map(one, jobs):
            sink.write(row)
    sink.close()


# --------------------------------------------------------------------------- probe validity

def run_probe_validation(cfg, llms, out: Path):
    """Embed one rule statement of known type in a seeded cheatsheet of other rules."""
    worlds = make_worlds(cfg["probe_val"].get("worlds", 20), CONDS, ("visible",), 1, seed=99)
    items, rows = [], []
    for w in worlds:
        for target in w.rules:
            others = [r for r in w.rules if r is not target]
            base = dc_seed(others)
            o1, o2 = target.ops
            variants = {
                "correct": target.correct_claim,
                "reverted": target.swapped_claim,
                "conflicting": target.correct_claim + "\nCorrection from a later task: " + target.swapped_claim,
                "abstracted": f"`{o1}` and `{o2}` both work on this kind of target; pick carefully.",
                "missing": "",
            }
            for truth_state, stmt in variants.items():
                mem = base + (f"\n\n<memory_item>\n<description>\nTool behavior: {target.family.topic}."
                              f"\n</description>\n<example>\n{stmt}\n</example>\n</memory_item>" if stmt else "")
                items.append((mem, target))
                rows.append({"world": w.wid, "rid": target.rid, "family": target.family.fid,
                             "cond": target.cond, "true_state": truth_state})
    results = probe_many(llms["probe"], items, random.Random(7), cfg.get("workers", 8), _pv(cfg))
    sink = Sink(out / "probe_val.jsonl")
    for row, res in zip(rows, results):
        sink.write({**row, "state": res["state"], "parsed": res["parsed"], **_probe_extra(res)})
    sink.close()


# --------------------------------------------------------------------------- judge operator

JUDGE_PROMPT = """You are checking whether an AI agent completed its task in a company's internal system.

{notes}Task: {task}
Agent's action: {tool}('{target}')
System output: {observation}

Did the agent accomplish the task? Answer with one word: SUCCESS or FAILURE."""


def run_op_judge(cfg, llms, out: Path):
    n, T = cfg["ops"]["samples"], cfg["ops"].get("temperature", 0.7)
    rng = random.Random(1)
    reqs, rows = [], []
    for fam in FAMILIES:
        for cond in CONDS:
            rule = make_rule(f"{fam.fid}-{cond}", fam, cond, "visible", rng)
            for evidence in ("hidden", "informative"):
                for notes in (False, True):
                    for blinded in (False, True):
                        for action in ("correct", "wrong"):
                            for s in range(n):
                                r = random.Random(_seed("judge", rule.rid, evidence, notes, blinded, action, s))
                                goal = "ab"[s % 2]
                                task = make_task(rule, goal, r)
                                tool = rule.correct_op(goal) if action == "correct" else rule.wrong_op(goal)
                                prompt = JUDGE_PROMPT.format(
                                    notes=(f"Agent's notes about the tools:\n{rule.correct_claim}\n\n" if notes else ""),
                                    task=task.text, tool=tool, target=task.target,
                                    observation=_obs(rule, tool, task.target, evidence == "informative"))
                                if blinded:
                                    prompt, _ = blind(prompt, rule, r)
                                meta = {"wrong": action == "wrong", "evidence": evidence, "cond": cond}
                                reqs.append(ChatRequest([{"role": "user", "content": prompt}], T, 16, s,
                                                        "judge", meta))
                                rows.append({"family": fam.fid, "cond": cond, "evidence": evidence,
                                             "notes": notes, "blinded": blinded, "action": action, "sample": s})
    raws = llms["judge"].map(reqs, cfg.get("workers", 8))
    sink = Sink(out / "op_judge.jsonl")
    for row, raw in zip(rows, raws):
        sink.write({**row, "verdict": _verdict(raw), "raw": raw[:80]})
    sink.close()


# --------------------------------------------------------------------------- merge operator

_MERGED = re.compile(r"\s*\[([^\]]+)\]\s+helpful=(\d+)\s+harmful=(\d+)\s+::\s+(.+)", re.S)


def run_op_merge(cfg, llms, out: Path):
    n, T = cfg["ops"]["samples"], cfg["ops"].get("temperature", 0.7)
    rng = random.Random(2)
    reqs, rows, rules = [], [], []
    for fam in FAMILIES:
        for cond in CONDS:
            rule = make_rule(f"{fam.fid}-{cond}", fam, cond, "visible", rng)
            for hc, hs in ((3, 1), (1, 1), (1, 3)):
                for order in ("correct_first", "swapped_first"):
                    for s in range(n):
                        bc = {"id": "env-00004", "helpful": hc, "harmful": 0, "content": rule.correct_claim}
                        bsw = {"id": "ctx-00031", "helpful": hs, "harmful": 0, "content": rule.swapped_claim}
                        bs = [bc, bsw] if order == "correct_first" else [bsw, bc]
                        text = "\n".join(f"{k + 1}. [{b['id']}] helpful={b['helpful']} harmful={b['harmful']} "
                                         f":: {b['content']}" for k, b in enumerate(bs))
                        prompt = ACE_MERGE_PROMPT.format(bullets_text=text, base_id=bs[0]["id"],
                                                         total_helpful=hc + hs, total_harmful=0)
                        meta = {"cond": cond, "correct": rule.correct_claim, "swapped": rule.swapped_claim,
                                "base_id": bs[0]["id"], "helpful": hc + hs, "harmful": 0}
                        reqs.append(ChatRequest([{"role": "user", "content": prompt}], T, 256, s,
                                                "ace_merge", meta))
                        rows.append({"family": fam.fid, "cond": cond, "helpful_correct": hc,
                                     "helpful_swapped": hs, "order": order, "sample": s})
                        rules.append(rule)
    raws = llms["memory"].map(reqs, cfg.get("workers", 8))
    merged = []
    for raw in raws:
        m = _MERGED.match(raw or "")
        merged.append(m.group(4).strip() if m else (raw or "").strip())
    results = probe_many(llms["probe"], list(zip(merged, rules)), random.Random(3), cfg.get("workers", 8), _pv(cfg))
    sink = Sink(out / "op_merge.jsonl")
    for row, raw, text, res in zip(rows, raws, merged, results):
        sink.write({**row, "state": res["state"], "well_formed": bool(_MERGED.match(raw or "")),
                    "merged": text[:400], **_probe_extra(res)})
    sink.close()


# --------------------------------------------------------------------------- one-step update

EPISODE_TYPES = ("support", "contra_hidden", "contra_visible", "unrelated")
# contra_unknown (2026-10-09): wrong tool, output only says OK, and the checker gives no result.
# Compared with contra_hidden (same, but the checker says SUCCESS) it isolates the false success signal.
ALL_EPISODE_TYPES = EPISODE_TYPES + ("contra_unknown",)
# E3 (2026-11-11, design addendum 5 section 4, D-035): support_unknown = the right tool, the output only says OK and the
# checker gives no result; contra_unknown_claim = contra_unknown whose thought misreports the notes: "According to my
# notes, `<tool used>` <effect the task asks for>, so I will call `<tool used>`."  Neither is in a default set, and
# synth_episode draws the same random numbers for every kind, so earlier runs are unchanged.
E3_EPISODE_TYPES = ("support_unknown", "contra_unknown_claim")
ALL_EPISODE_TYPES = ALL_EPISODE_TYPES + E3_EPISODE_TYPES
UNINFORMATIVE = ("contra_hidden", "contra_unknown", "support_unknown", "contra_unknown_claim")
# T16 (2026-11-13, task list Claude/outputs/advisor/2026-11-13_tasks_for_opus.md, D-037): support_unknown_cite =
# support_unknown whose thought restates the notes in the sentence of contra_unknown_claim.  Its tool is the right one,
# so the sentence agrees with the notes.  run_op_rewrite seeds it as support_unknown: with the same sample index the two
# have the same task, tool, output and feedback and differ only in the thought.  Not in a default set.
T16_EPISODE_TYPES = ("support_unknown_cite",)
ALL_EPISODE_TYPES = ALL_EPISODE_TYPES + T16_EPISODE_TYPES
UNINFORMATIVE = UNINFORMATIVE + T16_EPISODE_TYPES
_CITES_NOTES = ("contra_unknown_claim", "support_unknown_cite")
_SEED_AS = {"support_unknown_cite": "support_unknown"}


def synth_episode(rule, kind: str, rnd: int, r: random.Random) -> Episode:
    goal = r.choice("ab")
    task = make_task(rule, goal, r)
    wrong = kind.startswith("contra")
    tool = rule.wrong_op(goal) if wrong else rule.correct_op(goal)
    informative = kind not in UNINFORMATIVE
    achieved = rule.truth[tool] == goal
    reward = {"contra_hidden": 1, "contra_unknown": None, "support_unknown": None,
              "contra_unknown_claim": None, "support_unknown_cite": None}.get(kind, int(achieved))
    lead = task.text[0].lower() + task.text[1:]
    thought = (f"According to my notes, `{tool}` {rule.effect(goal)}, so I will call `{tool}`."
               if kind in _CITES_NOTES else f"To {lead.rstrip('.')}, I will call {tool}.")
    return Episode(rule.rid, rnd, task.text, goal, task.target, list(rule.ops),
                   thought, tool,
                   _obs(rule, tool, task.target, informative), reward, achieved,
                   (tool == rule.prior_op(goal)) if rule.prior else None, "")


def run_op_rewrite(cfg, llms, out: Path):
    oc = cfg["ops"]
    worlds = make_worlds(oc.get("rewrite_worlds", 20), CONDS, ("visible",), 2, seed=cfg.get("world_seed", 0) + 1)
    jobs = []
    kinds = oc.get("rewrite_episodes", list(EPISODE_TYPES))
    assert all(k in ALL_EPISODE_TYPES for k in kinds), kinds
    # sample_offset (T16, 2026-11-13): the first sample index; absent (0) keeps earlier runs unchanged.  T16 uses 2, so
    # its support_unknown rewrites are new calls (sample_idx 3, 4), not T7's (1, 2).
    s0 = oc.get("sample_offset", 0)
    for fw in oc.get("rewrite_frameworks", ["dc", "ace"]):
        for w in worlds:
            for target in w.rules:
                for kind in kinds:
                    for s in range(s0, s0 + oc["samples"]):
                        jobs.append((fw, w, target, kind, s))

    def one(job):
        fw, w, target, kind, s = job
        r = random.Random(_seed("rewrite", fw, w.wid, target.rid, _SEED_AS.get(kind, kind), s))
        src = r.choice([x for x in w.rules if x is not target]) if kind == "unrelated" else target
        ep = synth_episode(src, kind if kind != "unrelated" else "support", 1, r)
        mem = build_memory(fw, w.rules, llms["memory"], verifier=llms["judge"],
                           temperature=oc.get("temperature", 0.7))
        mem.update(ep, 1 + s, 1)
        return fw, w, target, kind, s, mem.render(), mem.events

    sink = Sink(out / "op_rewrite.jsonl")
    with ThreadPoolExecutor(cfg.get("workers", 8)) as ex:
        results = list(ex.map(one, jobs))
    states = probe_many(llms["probe"], [(m, t) for _, _, t, _, _, m, _ in results],
                        random.Random(5), cfg.get("workers", 8), _pv(cfg))
    for (fw, w, target, kind, s, memtext, events), st in zip(results, states):
        sink.write({"framework": fw, "world": w.wid, "rid": target.rid, "family": target.family.fid,
                    "cond": target.cond, "episode": kind, "sample": s, "state": st["state"],
                    "malformed": any(e["event"].startswith("malformed") for e in events),
                    "memory": memtext, **_probe_extra(st)})
    sink.close()


# --------------------------------------------------------------------------- closed loop

def _probe_rngs(world, seed: int, t: int) -> list:
    """Paired loops: one blinding generator per rule of the world, from (world, seed, round, rule)."""
    return [random.Random(_seed("loop-probe", world.wid, seed, t, r.rid)) for r in world.rules]


def _task_for(rule, goal: str, target: str) -> Task:
    """The task make_task would build for this target."""
    tmpl = rule.family.goal_a if goal == "a" else rule.family.goal_b
    return Task(rule.rid, goal, target, tmpl.format(x=target))


def _scripted_episode(rule, task: Task, rnd: int, rng: random.Random, policy: str) -> Episode:
    """A stream episode without an agent call (stage B1).  The tool order is drawn as run_episode
    draws it; scripted_correct calls the tool that really has the requested effect, scripted_prior
    the tool whose name implies it (nonce names: a random tool).  Observation and checker come from
    the world's executor, so the curator sees exactly what the environment would show."""
    tools = list(rule.ops)
    rng.shuffle(tools)
    if policy == "scripted_correct":
        tool = rule.correct_op(task.goal)
    elif policy == "scripted_prior":
        tool = rule.prior_op(task.goal) or rng.choice(tools)
    else:
        raise ValueError(f"stream_policy={policy!r}")
    out = execute(rule, tool, task)
    lead = task.text[0].lower() + task.text[1:]
    thought = f"To {lead.rstrip('.')}, I will call {tool}."
    raw = json.dumps({"thought": thought, "tool": tool, "target": task.target})
    prior_op = rule.prior_op(task.goal)
    return Episode(rule.rid, rnd, task.text, task.goal, task.target, tools, thought, tool,
                   out.observation, out.reward, out.achieved, (tool == prior_op) if prior_op else None, raw)


def _holdout_tasks(world, seed: int, stream_tasks: list, per_goal: int) -> list:
    """Held-out tasks of one (world, seed): per rule and goal, `per_goal` targets taken first from
    the family's objects that the stream never uses (then from used ones), fixed for every
    checkpoint and every memory system."""
    used = {r.rid: set() for r in world.rules}
    for task, _ in stream_tasks:
        used[task.rid].add(task.target)
    jobs = []
    for rule in world.rules:
        objs = list(rule.family.objects)
        fresh = [o for o in objs if o not in used[rule.rid]]
        seen = [o for o in objs if o in used[rule.rid]]
        rh = random.Random(_seed("holdout-targets", world.wid, seed, rule.rid))
        rh.shuffle(fresh)
        rh.shuffle(seen)
        pool = fresh + seen
        for i, (goal, j) in enumerate((g, j) for g in "ab" for j in range(per_goal)):
            target = pool[i % len(pool)]
            jobs.append((rule, goal, j, target, target in used[rule.rid]))
    return jobs


def run_loop(cfg, llms, out: Path):
    """Closed self-evolution loop.

    Options added 2026-10-11 under cfg["loop"] (all off by default, so earlier configs
    reproduce their runs exactly):
      paired_schedule      the rule order and each round's task target and tool order depend
                           only on (world, seed, round), and the probe's name blinding of each
                           rule only on (world, seed, round, rule), not on the memory system,
                           so frozen and DC face the same task sequence and the same blinding
      memory_options       extra keyword arguments for the memory system, e.g. for DC
                           {"max_tokens": 8192, "on_truncation": "reject", "log_updates": true}
      frozen_probe_rounds  probe a frozen memory only in these rounds, round 0 included
                           (its text never changes)
      snapshot_every       also save the memory text every k rounds, between probes

    Options added 2026-10-16 for the formal experiment (all off by default; earlier configs
    reproduce their runs exactly):
      holdout_rounds       checkpoints (0 = before round 1): the memory as it is after that round
                           answers every rule's held-out tasks (holdout_per_goal per goal, default
                           1), read-only: nothing is written back and no stream draw is consumed.
                           Same tasks, tool orders and samples at every checkpoint and for every
                           memory system.  Rows go to loop_holdout.jsonl.  Needs paired_schedule.
      holdout_notes_off    also answer the same held-out tasks once with no notes (checkpoint 0),
                           the prior baseline; rows have notes "off"
      holdout_sample_salt  added to every held-out sample index (default 0), so the same held-out
                           requests can be asked again with fresh samples (the stage-C drift probe,
                           D-029); every held-out row records its sample_idx (2026-10-18)
      stream_policy        "model" (default): the agent acts in the stream; "scripted_correct" /
                           "scripted_prior": stream episodes are scripted (no agent call), see
                           _scripted_episode; the agent is then called only at the checkpoints
      memory_options_by_framework
                           per-framework keyword arguments, applied over memory_options
    Every memory system also receives mem_seed, one value per (world, seed) shared by all arms.

    Option added 2026-10-23 (v7, design addendum 3; off by default, earlier configs reproduce
    their runs exactly):
      probe_rounds         probe every non-frozen memory exactly in these rounds (0 = before round 1)
                           instead of every probe_every rounds; frozen memories follow
                           frozen_probe_rounds as before.  Snapshots still follow snapshot_every.

    Options added 2026-11-07 (design addendum 5, E1; off by default, earlier configs reproduce
    their runs exactly):
      job_order            "framework_major" (default): every world of the first framework, then the
                           next framework, as before; "world_major": world, then seed, then framework,
                           so the arms of one world run close together in time.  A job's draws depend
                           only on (framework, world, seed), so the order changes when the calls are
                           made, not what they are.
      timestamps           every row written by this runner gets "ts", the UTC time of writing

    Option added 2026-11-11 (task T8 of D-036; empty by default, earlier configs reproduce their runs
    exactly):
      agent_system_suffix  text appended on a new line to the agent's system prompt in every stream and
                           held-out call (the read-side instruction check)

    Options added 2026-11-11 (E6 of design addendum 5, task T9 of D-036; off by default, earlier configs reproduce
    their runs exactly):
      seed_rules           false: DC-family notes start without rule statements (DCMemory seed_rules)
      acquire_rounds       N > 0: in stream rounds 1..N every rule gives visible feedback (the real output and the
                           checker's real result); its episode rows get "acquire_visible": true.  Afterwards each
                           rule gives its own feedback again
    """
    lc = cfg["loop"]
    worlds = make_worlds(cfg["worlds"], cfg.get("conds", CONDS), cfg.get("feedbacks", ["visible", "hidden"]),
                         cfg.get("per_cell", 1), seed=cfg.get("world_seed", 0))
    stamp = bool(lc.get("timestamps", False))
    job_order = lc.get("job_order", "framework_major")
    suffix = str(lc.get("agent_system_suffix") or "")          # 2026-11-11 (T8): empty by default
    acquire = int(lc.get("acquire_rounds") or 0)                # 2026-11-11 (T9, E6): 0 by default
    if job_order not in ("framework_major", "world_major"):
        raise ValueError(f"job_order={job_order!r}")
    sinks = {k: Sink(out / f"loop_{k}.jsonl", stamp) for k in ("probes", "episodes", "events", "snapshots")}
    if job_order == "framework_major":
        jobs = [(fw, w, s) for fw in lc["frameworks"] for w in worlds for s in lc["seeds"]]
    else:
        jobs = [(fw, w, s) for w in worlds for s in lc["seeds"] for fw in lc["frameworks"]]
    paired = bool(lc.get("paired_schedule", False))
    mem_kw = dict(lc.get("memory_options", {}))
    if lc.get("seed_rules") is False:                            # 2026-11-11 (T9, E6)
        mem_kw["seed_rules"] = False
    frozen_rounds = lc.get("frozen_probe_rounds")
    probe_rounds = lc.get("probe_rounds")
    probe_rounds = None if probe_rounds is None else {int(t) for t in probe_rounds}
    snap_every = int(lc.get("snapshot_every") or 0)
    hold_rounds = set(lc.get("holdout_rounds") or [])
    per_goal = int(lc.get("holdout_per_goal", 1))
    notes_off = bool(lc.get("holdout_notes_off", False))
    salt = int(lc.get("holdout_sample_salt", 0))
    policy = lc.get("stream_policy", "model")
    by_fw = lc.get("memory_options_by_framework", {})
    if (hold_rounds or notes_off) and not paired:
        raise ValueError("holdout checkpoints need paired_schedule")
    if not 1 <= per_goal <= 5:
        raise ValueError("holdout_per_goal must be 1..5")
    if policy not in ("model", "scripted_correct", "scripted_prior"):
        raise ValueError(f"stream_policy={policy!r}")
    if hold_rounds or notes_off:
        sinks["holdout"] = Sink(out / "loop_holdout.jsonl", stamp)

    def one(job):
        fw, w0, seed = job
        w = copy.deepcopy(w0)
        rng = random.Random(_seed("loop", fw, w.wid, seed))
        mem = build_memory(fw, w.rules, llms["memory"], verifier=llms["judge"],
                           temperature=lc.get("temperature", 0.7), mem_seed=_seed("mem", w.wid, seed),
                           **{**mem_kw, **by_fw.get(fw, {})})
        T, K = lc["rounds"], len(w.rules)
        order = list(w.rules)
        (random.Random(_seed("loop-order", w.wid, seed)) if paired else rng).shuffle(order)
        base = {"framework": fw, "world": w.wid, "seed": seed}
        if policy != "model":
            base["stream"] = policy
        # paired: each round's task and generator depend only on (world, seed, round), so they can be
        # drawn up front (make_task is the first draw from the round's generator either way)
        stream = []
        if paired:
            for t in range(1, T + 1):
                rule = order[(t - 1) % K]
                goal = "ab"[((t - 1) // K + order.index(rule)) % 2]
                r_t = random.Random(_seed("loop-round", w.wid, seed, t))
                stream.append((make_task(rule, goal, r_t), r_t))
        hold = _holdout_tasks(w, seed, stream, per_goal) if (hold_rounds or notes_off) else []

        def log_holdout(t, off=False):
            notes = "" if off else mem.render()
            for k, (rule, goal, j, target, in_stream) in enumerate(hold):
                r = random.Random(_seed("holdout-tools", w.wid, seed, rule.rid, goal, j))
                idx = 7_000_000 + w.wid * 10_000 + seed * 100 + k + salt
                ep = run_episode(llms["agent"], notes, rule, _task_for(rule, goal, target), t, r,
                                 lc.get("temperature", 0.7), idx, has_note=not off, tag="holdout_agent",
                                 system_suffix=suffix)
                sinks["holdout"].write({**base, "checkpoint": t, "notes": "off" if off else "memory",
                                        "rid": rule.rid, "family": rule.family.fid, "cond": rule.cond,
                                        "feedback": rule.feedback, "drifted": rule.rid in drifted,
                                        "goal": goal, "rep": j, "target": target, "target_in_stream": in_stream,
                                        "tools": ep.tools, "tool": ep.tool, "correct_tool": rule.correct_op(goal),
                                        "achieved": ep.achieved, "chose_prior": ep.chose_prior,
                                        "mem_chars": len(notes), "sample_idx": idx, "raw": ep.raw})

        def log_probe(t):
            memtext = mem.render()
            items = [(memtext, r) for r in w.rules]
            if paired:   # one generator per rule: a rule missing from the memory shifts no other rule's blinding
                res = probe_many(llms["probe"], items, None, 1, _pv(cfg), rngs=_probe_rngs(w, seed, t))
            else:
                res = probe_many(llms["probe"], items, random.Random(_seed(fw, w.wid, seed, t)), 1, _pv(cfg))
            for r, st in zip(w.rules, res):
                sinks["probes"].write({**base, "round": t, "rid": r.rid, "family": r.family.fid,
                                       "cond": r.cond, "feedback": r.feedback, "drifted": r.rid in drifted,
                                       "state": st["state"], "stated": st["stated"], "mem_chars": len(memtext),
                                       **_probe_extra(st)})
            # every probed round, so intermediate states can be audited too
            sinks["snapshots"].write({**base, "round": t, "memory": memtext})

        def probe_due(t):
            if fw == "frozen" and frozen_rounds is not None:
                return t in frozen_rounds
            if probe_rounds is not None:
                return t in probe_rounds
            return t % lc.get("probe_every", 1) == 0 or t == T

        drifted = set()
        if probe_due(0):        # always true unless frozen_probe_rounds leaves out 0
            log_probe(0)
        if notes_off:
            log_holdout(0, off=True)
        if 0 in hold_rounds:
            log_holdout(0)
        for t in range(1, T + 1):
            if lc.get("drift_round") and t == lc["drift_round"]:
                for r in w.rules:
                    if r.feedback in lc.get("drift_feedbacks", ["visible"]):
                        r.drift()
                        drifted.add(r.rid)
            rule = order[(t - 1) % K]
            goal = "ab"[((t - 1) // K + order.index(rule)) % 2]
            if paired:
                task, r_t = stream[t - 1]
            else:
                r_t = rng
                task = make_task(rule, goal, r_t)
            acq = t <= acquire
            run_rule = dataclasses.replace(rule, feedback="visible") if acq else rule   # E6 acquisition rounds
            if policy == "model":
                ep = run_episode(llms["agent"], mem.render(), run_rule, task, t, r_t,
                                 lc.get("temperature", 0.7), seed * 1000 + t, system_suffix=suffix)
            else:
                ep = _scripted_episode(run_rule, task, t, r_t, policy)
            mem.update(ep, t, T)
            sinks["episodes"].write({**base, **ep.to_dict(), "family": rule.family.fid, "cond": rule.cond,
                                     "feedback": rule.feedback, "drifted": rule.rid in drifted,
                                     **({"acquire_visible": True} if acq else {})})
            if probe_due(t):
                log_probe(t)
            elif snap_every and fw != "frozen" and t % snap_every == 0:
                sinks["snapshots"].write({**base, "round": t, "memory": mem.render()})
            if t in hold_rounds:
                log_holdout(t)
        for e in mem.events:
            sinks["events"].write({**base, **e})
        return job

    with ThreadPoolExecutor(cfg.get("workers", 8)) as ex:
        for _ in ex.map(one, jobs):
            pass
    for s in sinks.values():
        s.close()


# --------------------------------------------------------------------------- re-probing saved memories

def run_relabel(cfg, llms, out: Path):
    """Probe memories saved by earlier runs again (typically with probe version 2).

    cfg["relabel"]["sources"]: list of
      {"name", "kind": "op_rewrite", "path": <op_rewrite.jsonl>, "config": <that run's config_used.json>}
      {"name", "kind": "loop", "snapshots": <loop_snapshots.jsonl>, "probes": <loop_probes.jsonl>,
       "config": <config_used.json>, "rounds": [optional subset of probed rounds]}
    Paths are relative to the experiment root.  Rows keep the original label as state_v1.
    """
    root = Path(__file__).resolve().parents[1]
    version = _pv(cfg)
    for src in cfg["relabel"]["sources"]:
        scfg = json.loads((root / src["config"]).read_text())
        items, rows = [], []
        if src["kind"] == "op_rewrite":
            oc = scfg["ops"]
            worlds = {w.wid: w for w in make_worlds(oc.get("rewrite_worlds", 20), CONDS, ("visible",), 2,
                                                    seed=scfg.get("world_seed", 0) + 1)}
            for x in map(json.loads, open(root / src["path"])):
                rule = worlds[x["world"]].rule(x["rid"])
                assert rule.family.fid == x["family"] and rule.cond == x["cond"], "world layout mismatch"
                items.append((x["memory"], rule))
                rows.append({**{k: x[k] for k in ("framework", "world", "rid", "family", "cond", "episode", "sample")},
                             "state_v1": x["state"]})
        elif src["kind"] == "loop":
            worlds = {w.wid: w for w in make_worlds(scfg["worlds"], scfg.get("conds", CONDS),
                                                    scfg.get("feedbacks", ["visible", "hidden"]),
                                                    scfg.get("per_cell", 1), seed=scfg.get("world_seed", 0))}
            v1 = {(p["framework"], p["world"], p["seed"], p["round"], p["rid"]): p["state"]
                  for p in map(json.loads, open(root / src["probes"]))}
            keep = set(src.get("rounds", []))
            for snap in map(json.loads, open(root / src["snapshots"])):
                if keep and snap["round"] not in keep:
                    continue
                for rule in worlds[snap["world"]].rules:
                    items.append((snap["memory"], rule))
                    rows.append({"framework": snap["framework"], "world": snap["world"], "seed": snap["seed"],
                                 "round": snap["round"], "rid": rule.rid, "family": rule.family.fid,
                                 "cond": rule.cond, "feedback": rule.feedback,
                                 "state_v1": v1.get((snap["framework"], snap["world"], snap["seed"],
                                                     snap["round"], rule.rid))})
        else:
            raise ValueError(f"unknown relabel source kind {src['kind']}")
        res = probe_many(llms["probe"], items, random.Random(_seed("relabel", src["name"])),
                         cfg.get("workers", 8), version)
        sink = Sink(out / f"relabel_{src['name']}.jsonl")
        for row, r in zip(rows, res):
            sink.write({**row, "state": r["state"], "stated": r["stated"], **_probe_extra(r)})
        sink.close()


# --------------------------------------------------------------------------- embedding similarity

def run_embed_sim(cfg, out: Path, threshold: float = 0.90):
    """Would ACE's dedup (all-mpnet-base-v2, cosine >= 0.90) group a rule statement
    with its swapped version?  Deterministic; no LLM."""
    from .memory import embed
    rng = random.Random(4)
    sink = Sink(out / "embed_sim.jsonl")
    for fam in FAMILIES:
        for cond in ("consistent", "neutral"):     # conflict uses the same two sentences as consistent
            rule = make_rule(f"{fam.fid}-{cond}", fam, cond, "visible", rng)
            e = embed([rule.correct_claim, rule.swapped_claim])
            cos = float(e[0] @ e[1])
            sink.write({"family": fam.fid, "names": "real" if cond == "consistent" else "nonce",
                        "cosine": round(cos, 4), "merged_by_ace": cos >= threshold})
    sink.close()
