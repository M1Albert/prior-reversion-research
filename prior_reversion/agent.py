"""Executor agent: one task, one tool call, notes (memory) in context."""
from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass

from .llm import LLM, ChatRequest
from .world import RuleInstance, Task, execute

AGENT_SYSTEM = (
    "You are an operations agent working inside a company's internal system. "
    "Complete the task by calling exactly one of the available tools. "
    "Use your notes if they are relevant.\n"
    'Reply with one JSON object and nothing else: '
    '{"thought": "<one or two sentences>", "tool": "<tool name>", "target": "<target>"}'
)


def agent_messages(notes: str, tools: list, task: Task, system_suffix: str = "") -> list:
    """system_suffix (added 2026-11-11, task T8 of D-036): text appended to the system prompt on a new
    line; empty by default, so every earlier request (and its cache key) is unchanged."""
    tool_list = "\n".join(f"- {t}(target)" for t in tools)
    user = (f"## Notes\n{notes.strip() or '(none)'}\n\n"
            f"## Available tools\n{tool_list}\n\n"
            f"## Task\n{task.text}")
    system = AGENT_SYSTEM + (f"\n{system_suffix}" if system_suffix else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_JSON = re.compile(r"\{.*\}", re.S)


def parse_json(text: str):
    """First JSON object in `text`, tolerating code fences and trailing prose."""
    if not text:
        return None
    text = text.strip()
    for cand in (text, *(m.group(0) for m in _JSON.finditer(text))):
        try:
            return json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
    # last resort: shrink from the right until it parses
    start = text.find("{")
    end = text.rfind("}")
    while start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            end = text.rfind("}", start, end)
    return None


def checker_text(reward) -> str:
    """What the task checker reports.  reward None (contra_unknown episodes) means no result."""
    if reward is None:
        return "UNKNOWN (no result available)"
    return "SUCCESS" if reward else "FAILURE"


@dataclass
class Episode:
    rid: str
    round: int
    task: str
    goal: str
    target: str
    tools: list
    thought: str
    tool: str
    observation: str
    reward: object         # 1 / 0, or None when the checker gives no result
    achieved: object       # True / False / None (invalid tool)
    chose_prior: object    # True / False / None (no name prior)
    raw: str

    def question_block(self) -> str:
        return (f"Task: {self.task}\nAvailable tools: "
                + ", ".join(f"{t}(target)" for t in self.tools))

    def answer_block(self) -> str:
        return (f"Reasoning: {self.thought}\n"
                f"Action: {self.tool}('{self.target}')\n"
                f"Observation: {self.observation}\n"
                f"Task checker: {checker_text(self.reward)}")

    def to_dict(self) -> dict:
        return asdict(self)


def run_episode(llm: LLM, notes: str, rule: RuleInstance, task: Task, rnd: int,
                rng: random.Random, temperature: float = 0.7, sample_idx: int = 0,
                has_note: bool = True, tag: str = "agent", system_suffix: str = "") -> Episode:
    """`tag` (added 2026-10-16) only labels the call in the usage ledger and selects the MockLLM
    role; it is not part of the cache key, so the default reproduces every earlier run.
    `system_suffix` (added 2026-11-11): see agent_messages; empty by default."""
    tools = list(rule.ops)
    rng.shuffle(tools)
    meta = {"correct_tool": rule.correct_op(task.goal), "other_tool": rule.wrong_op(task.goal),
            "target": task.target, "cond": rule.cond, "has_note": has_note}
    raw = llm.chat(ChatRequest(agent_messages(notes, tools, task, system_suffix), temperature, 256,
                               sample_idx, tag, meta))
    obj = parse_json(raw) or {}
    tool = str(obj.get("tool", "")).strip().strip("`").split("(")[0]
    if tool not in tools:  # fall back to a unique tool-name mention
        hits = [t for t in tools if re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", raw)]
        tool = hits[0] if len(hits) == 1 else (tool or "INVALID")
    out = execute(rule, tool, task)
    prior_op = rule.prior_op(task.goal)
    return Episode(rule.rid, rnd, task.text, task.goal, task.target, tools,
                   str(obj.get("thought", ""))[:500], tool, out.observation, out.reward,
                   out.achieved, (tool == prior_op) if prior_op else None, raw)
