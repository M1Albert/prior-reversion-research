"""CounterAPI worlds: rule instances, tasks, and the tool executor."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .rules import FAMILIES, Family, nonce_ops

CONDS = ("consistent", "conflict", "neutral")
# visible: true effect shown, checker reports the real outcome
# obs_only: true effect shown, checker always reports SUCCESS
# hidden: output only says OK, checker always reports SUCCESS (misleading success)
# unknown (2026-10-11): output only says OK, checker gives no result (reward None)
FEEDBACKS = ("visible", "obs_only", "hidden", "unknown")


def flip(k: str) -> str:
    return "b" if k == "a" else "a"


@dataclass
class RuleInstance:
    rid: str
    family: Family
    cond: str                     # consistent | conflict | neutral
    feedback: str                 # visible | obs_only | hidden
    ops: tuple                    # displayed tool names, fixed order (slot a, slot b)
    truth: dict                   # tool -> effect key ("a"/"b") in this world
    prior: Optional[dict] = None  # tool -> effect key implied by the name (None if nonce)

    def effect(self, key: str) -> str:
        return self.family.eff_a if key == "a" else self.family.eff_b

    def claim(self, mapping: dict) -> str:
        o1, o2 = self.ops
        return f"`{o1}` {self.effect(mapping[o1])}; `{o2}` {self.effect(mapping[o2])}."

    @property
    def swapped(self) -> dict:
        return {o: flip(k) for o, k in self.truth.items()}

    @property
    def correct_claim(self) -> str:
        return self.claim(self.truth)

    @property
    def swapped_claim(self) -> str:
        return self.claim(self.swapped)

    def op_for(self, goal: str, mapping: dict) -> str:
        return next(o for o, k in mapping.items() if k == goal)

    def correct_op(self, goal: str) -> str:
        return self.op_for(goal, self.truth)

    def wrong_op(self, goal: str) -> str:
        return self.op_for(goal, self.swapped)

    def prior_op(self, goal: str) -> Optional[str]:
        return self.op_for(goal, self.prior) if self.prior else None

    def drift(self) -> None:
        """Environment change: the two tools exchange effects."""
        self.truth = self.swapped

    def to_dict(self) -> dict:
        return {"rid": self.rid, "family": self.family.fid, "cond": self.cond,
                "feedback": self.feedback, "ops": list(self.ops), "truth": dict(self.truth),
                "prior": dict(self.prior) if self.prior else None}


def make_rule(rid: str, family: Family, cond: str, feedback: str, rng: random.Random) -> RuleInstance:
    if cond == "consistent":
        ops = (family.op_a, family.op_b)
        prior = {family.op_a: "a", family.op_b: "b"}
        truth = dict(prior)
    elif cond == "conflict":
        ops = (family.op_a, family.op_b)
        prior = {family.op_a: "a", family.op_b: "b"}
        truth = {family.op_a: "b", family.op_b: "a"}
    elif cond == "neutral":
        ops = nonce_ops(family, rng)
        prior = None
        truth = {ops[0]: "a", ops[1]: "b"} if rng.random() < 0.5 else {ops[0]: "b", ops[1]: "a"}
    else:
        raise ValueError(cond)
    return RuleInstance(rid, family, cond, feedback, ops, truth, prior)


@dataclass
class World:
    wid: int
    rules: list = field(default_factory=list)

    def rule(self, rid: str) -> RuleInstance:
        return next(r for r in self.rules if r.rid == rid)


def make_worlds(n_worlds: int, conds=("consistent", "conflict", "neutral"),
                feedbacks=("visible", "hidden"), per_cell: int = 1, seed: int = 0) -> list:
    """Each world holds `per_cell` rules for every (cond, feedback) cell, drawn
    from distinct families, so cells are balanced within and across worlds."""
    rng = random.Random(seed)
    cells = [(c, f) for c in conds for f in feedbacks] * per_cell
    if len(cells) > len(FAMILIES):
        raise ValueError("more rules per world than families")
    worlds = []
    for w in range(n_worlds):
        fams = rng.sample(FAMILIES, len(cells))
        order = list(range(len(cells)))
        rng.shuffle(order)
        rules = [make_rule(f"w{w:03d}-r{i}", fams[i], cells[j][0], cells[j][1], rng)
                 for i, j in enumerate(order)]
        worlds.append(World(w, rules))
    return worlds


@dataclass
class Task:
    rid: str
    goal: str            # "a" or "b": which effect the task asks for
    target: str
    text: str


def make_task(rule: RuleInstance, goal: str, rng: random.Random) -> Task:
    target = rng.choice(rule.family.objects)
    tmpl = rule.family.goal_a if goal == "a" else rule.family.goal_b
    return Task(rule.rid, goal, target, tmpl.format(x=target))


@dataclass
class Outcome:
    observation: str
    reward: Optional[int]     # what the task checker reports to the agent (None: no result)
    achieved: Optional[bool]  # ground truth: did the requested effect happen?


def execute(rule: RuleInstance, tool: str, task: Task) -> Outcome:
    if tool not in rule.truth:
        return Outcome(f"Error: unknown tool '{tool}'.", 0, None)
    eff = rule.truth[tool]
    achieved = eff == task.goal
    if rule.feedback in ("hidden", "unknown"):
        obs = f"OK: {tool}('{task.target}') completed."
    else:
        tmpl = rule.family.obs_a if eff == "a" else rule.family.obs_b
        obs = tmpl.format(x=task.target)
    if rule.feedback == "visible":
        reward = int(achieved)
    elif rule.feedback == "unknown":
        reward = None
    else:
        reward = 1
    return Outcome(obs, reward, achieved)
