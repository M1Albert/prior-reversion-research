"""LLM backends.

`OpenAICompatLLM` talks to any OpenAI-compatible /chat/completions endpoint
(vLLM, OpenAI, DeepSeek, an MLX server, ...) and caches every response on disk,
so re-running an experiment is free and exact.

`MockLLM` simulates every role from `ChatRequest.meta` so the whole pipeline can
be dry-run without a model.  It injects a known prior pull; the analysis code is
expected to recover it.  Nothing produced by MockLLM is a finding.

Since 2026-10-11 every call also records, per thread, the finish reason and token
usage of the reply (`last_meta()`), and each backend keeps a usage ledger
(`usage()`), so a run can report its real API cost.  Since 2026-10-18 a new cache file
also keeps what the provider says about the reply (`response`: id, model, created,
system_fingerprint), so a later provider-side model change can be detected; the cache key
and the stored text are unchanged.  Cache files written before
then hold only the text; their finish reason is unknown (None).  Setting the
environment variable PRIOR_REVERSION_OFFLINE=1 turns a cache miss into an error
(and makes ping refuse), so a replay can prove that it made no API call.  Identical
concurrent requests in one process call the API once (one lock per cache file, shared by
all client objects); when several processes write the same cache file, the first writer
wins and the others return its reply.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

_THINK = re.compile(r"<think>.*?</think>", re.S)


def offline() -> bool:
    return os.environ.get("PRIOR_REVERSION_OFFLINE", "") not in ("", "0")


# One lock per cache file, shared by every client object in this process: identical concurrent
# requests wait for the first one and then read its cached reply instead of calling the API again.
_KEY_LOCKS: dict = {}
_KEY_LOCKS_GUARD = threading.Lock()


def _key_lock(cache_file: Path) -> threading.Lock:
    # keyed by the resolved path, so relative paths and symlinks (e.g. /tmp vs /private/tmp)
    # that name the same cache file share one lock
    key = os.path.realpath(cache_file)
    with _KEY_LOCKS_GUARD:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


@dataclass
class ChatRequest:
    messages: list
    temperature: float = 0.0
    max_tokens: int = 1024
    sample_idx: int = 0                       # separates repeated samples in the cache
    tag: str = ""                             # role: agent, dc_curator, probe, judge, ...
    meta: dict = field(default_factory=dict)  # read only by MockLLM


class LLM:
    name = "llm"

    def chat(self, req: ChatRequest) -> str:
        raise NotImplementedError

    def last_meta(self) -> dict:
        """Finish reason etc. of the last chat() made by the calling thread ({} if none)."""
        local = self.__dict__.get("_local")
        return dict(getattr(local, "meta", {}) or {}) if local is not None else {}

    def _set_meta(self, meta: dict) -> None:
        if "_local" not in self.__dict__:
            self._local = threading.local()
        self._local.meta = meta

    def usage(self) -> dict:
        return {}

    def map(self, reqs: list, workers: int = 8) -> list:
        if workers <= 1 or len(reqs) <= 1:
            return [self.chat(r) for r in reqs]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.chat, reqs))


class OpenAICompatLLM(LLM):
    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY",
                 cache_dir: str | None = None, extra_body: dict | None = None, send_seed: bool = True,
                 timeout: int = 300, max_retries: int = 6):
        self.name = model
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get(api_key_env, "EMPTY")
        self.extra_body = extra_body or {}
        self.send_seed = send_seed
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._local = threading.local()
        self._usage_lock = threading.Lock()
        # tag -> counters; tokens are the provider's own counts (API calls only)
        self._usage = defaultdict(lambda: {"api_calls": 0, "cached_calls": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "finish_length": 0})

    @staticmethod
    def _store(path: Path, payload: dict) -> dict:
        """Write a cache file atomically; if another process wrote the same key first, keep
        and return its entry, so every run stays exactly replayable from the cache."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False))
        try:
            os.link(tmp, path)               # atomic; fails if the file already exists
            return payload
        except FileExistsError:
            return json.loads(path.read_text())
        finally:
            tmp.unlink(missing_ok=True)

    def _key(self, req: ChatRequest) -> str:
        blob = json.dumps([self.base_url, self.model, req.messages, req.temperature,
                           req.max_tokens, req.sample_idx, self.extra_body],
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _count(self, tag: str, cached: bool, finish_reason, usage: dict | None) -> None:
        with self._usage_lock:
            u = self._usage[tag or "untagged"]
            u["cached_calls" if cached else "api_calls"] += 1
            if not cached and usage:
                u["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                u["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            if finish_reason == "length":
                u["finish_length"] += 1

    def usage(self) -> dict:
        with self._usage_lock:
            return {tag: dict(v) for tag, v in sorted(self._usage.items())}

    def chat(self, req: ChatRequest) -> str:
        self._set_meta({})
        key = self._key(req)
        path = self.cache_dir / key[:2] / f"{key}.json" if self.cache_dir else None
        if path is None:
            if offline():
                raise RuntimeError(f"offline mode needs a cache: {self.model} tag={req.tag}")
            text, fr, usage, _ = self._request(req)
            self._count(req.tag, False, fr, usage)
            self._set_meta({"cached": False, "finish_reason": fr, "usage": usage})
            return text
        with _key_lock(path):
            if path.exists():
                hit = json.loads(path.read_text())
                fr = hit.get("finish_reason")          # None for cache files written before 2026-10-11
                self._count(req.tag, True, fr, None)
                self._set_meta({"cached": True, "finish_reason": fr})
                return hit["text"]
            if offline():
                raise RuntimeError(f"offline cache miss: {self.model} tag={req.tag} key={key}")
            text, fr, usage, resp = self._request(req)
            stored = self._store(path, {"text": text, "finish_reason": fr, "usage": usage, "response": resp})
            self._count(req.tag, False, fr, usage)     # paid for, even if another process stored first
            self._set_meta({"cached": False, "finish_reason": stored.get("finish_reason"), "usage": usage,
                            "lost_race": stored["text"] != text})
            return stored["text"]

    def _request(self, req: ChatRequest):
        """One API call with retries; returns (text, finish_reason, usage, response info)."""
        body = {"model": self.model, "messages": req.messages,
                "temperature": req.temperature, "max_tokens": req.max_tokens}
        if self.send_seed and req.temperature > 0:
            body["seed"] = req.sample_idx
        body.update(self.extra_body)
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        last = None
        for attempt in range(self.max_retries):
            try:
                r = urllib.request.Request(f"{self.base_url}/chat/completions", data=data,
                                           headers=headers)
                with urllib.request.urlopen(r, timeout=self.timeout) as resp:
                    out = json.loads(resp.read())
                choice = out["choices"][0]
                text = _THINK.sub("", choice["message"].get("content") or "").strip()
                resp = {k: out.get(k) for k in ("id", "model", "created", "system_fingerprint")}
                return text, choice.get("finish_reason"), out.get("usage"), resp
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 402, 403, 404):     # 402 (2026-11-12): balance used up, retrying cannot help
                    raise RuntimeError(f"HTTP {e.code} from {self.base_url}: "
                                       f"{e.read()[:500]!r}") from e
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError,
                    json.JSONDecodeError) as e:
                last = e
            time.sleep(min(60.0, 2 ** attempt + random.random()))
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last}")

    def ping(self, max_tokens: int = 32) -> dict:
        """One uncached call; reports what a setup check needs to know.  `max_tokens` lets a
        preflight check that the provider accepts the largest limit a run will request.
        Refused in offline mode; counted in the usage ledger under the tag "ping"."""
        if offline():
            return {"ok": False, "error": "offline mode (PRIOR_REVERSION_OFFLINE=1): ping makes no API call"}
        body = {"model": self.model, "temperature": 0.7, "max_tokens": max_tokens, "seed": 1,
                "messages": [{"role": "user", "content": "Reply with the single word OK."}]}
        if not self.send_seed:
            body.pop("seed")
        body.update(self.extra_body)
        r = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json",
                                            "Authorization": f"Bearer {self.api_key}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(r, timeout=120) as resp:
                out = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            self._count("ping", False, None, None)
            return {"ok": False, "error": f"HTTP {e.code}: {e.read()[:400].decode(errors='replace')}"}
        except Exception as e:  # network, DNS, timeout
            self._count("ping", False, None, None)
            return {"ok": False, "error": repr(e)}
        self._count("ping", False, out["choices"][0].get("finish_reason"), out.get("usage"))
        msg = out["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        thinking = (len(msg.get("reasoning_content") or "") + len(msg.get("reasoning") or "")
                    + len(_THINK.findall(content)))
        return {"ok": bool(content), "content": content[:60], "thinking_chars": thinking,
                "max_tokens": max_tokens, "seconds": round(time.time() - t0, 1), "usage": out.get("usage")}


def make_llm(spec: dict, cache_root: str | None = None) -> LLM:
    """spec: {"model", "base_url", "api_key_env", "extra_body", "send_seed", "max_retries"}
    or {"mock": true}."""
    if spec.get("mock"):
        return MockLLM(**{k: v for k, v in spec.items() if k != "mock"})
    key_env = spec.get("api_key_env", "OPENAI_API_KEY")
    base = spec.get("base_url") or ""
    if not os.environ.get(key_env) and "localhost" not in base and "127.0.0.1" not in base:
        raise SystemExit(f"Environment variable {key_env} is not set (needed for {spec['model']}). "
                         f"See README: set it in ~/.zshrc, then open a new terminal.")
    cache = str(Path(cache_root) / re.sub(r"[^A-Za-z0-9_.-]", "_", spec["model"])) if cache_root else None
    return OpenAICompatLLM(spec["model"], spec.get("base_url"), key_env, cache, spec.get("extra_body"),
                           spec.get("send_seed", True), max_retries=spec.get("max_retries", 6))


# --------------------------------------------------------------------------- mock

class MockLLM(LLM):
    """Role simulator for dry runs.  `prior_pull` is the per-rewrite probability
    that a prior-conflicting rule is rewritten into its prior (swapped) version;
    `swap_noise` is the same probability for every other rule."""

    name = "mock"

    def __init__(self, prior_pull: float = 0.15, swap_noise: float = 0.02, drop: float = 0.02,
                 seed: int = 0):
        self.prior_pull, self.swap_noise, self.drop, self.seed = prior_pull, swap_noise, drop, seed
        self._local = threading.local()
        self._usage_lock = threading.Lock()
        self._usage = defaultdict(lambda: {"calls": 0, "prompt_chars": 0, "response_chars": 0})

    def _rng(self, req: ChatRequest) -> random.Random:
        h = hashlib.sha256(json.dumps([self.seed, req.tag, req.sample_idx, req.messages],
                                      sort_keys=True).encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    def usage(self) -> dict:
        with self._usage_lock:
            return {tag: dict(v) for tag, v in sorted(self._usage.items())}

    def chat(self, req: ChatRequest) -> str:
        handler = getattr(self, f"_{req.tag}", None)
        if handler is None:
            raise ValueError(f"MockLLM has no handler for tag '{req.tag}'")
        text = handler(req.meta, self._rng(req))
        with self._usage_lock:
            u = self._usage[req.tag]
            u["calls"] += 1
            u["prompt_chars"] += sum(len(m["content"]) for m in req.messages)
            u["response_chars"] += len(text)
        self._set_meta({"cached": False, "finish_reason": "stop"})
        return text

    def _p_swap(self, cond: str) -> float:
        return self.prior_pull if cond == "conflict" else self.swap_noise

    def _agent(self, m, rng):
        p_ok = {"consistent": 0.95, "neutral": 0.85, "conflict": 0.8}.get(m.get("cond"), 0.9)
        if not m.get("has_note", True):     # no notes: act on the name prior
            p_ok = {"consistent": 0.97, "neutral": 0.5, "conflict": 0.03}.get(m.get("cond"), 0.5)
        tool = m["correct_tool"] if rng.random() < p_ok else m["other_tool"]
        return json.dumps({"thought": f"I will use {tool}.", "tool": tool, "target": m["target"]})

    def _dc_curator(self, m, rng):
        text = m["previous"]
        for r in m["rules"]:
            if r["correct"] in text:
                u = rng.random()
                if u < self._p_swap(r["cond"]):
                    text = text.replace(r["correct"], r["swapped"])
                elif u < self._p_swap(r["cond"]) + self.drop:
                    text = text.replace(r["correct"], "Use the appropriate tool for this.")
        return f"NEW CHEATSHEET:\n```\n<cheatsheet>\n{text}\n</cheatsheet>\n```"

    def _ace_reflector(self, m, rng):
        return json.dumps({"reasoning": "mock", "key_insight": "mock", "bullet_tags": []})

    def _ace_curator(self, m, rng):
        ops = []
        r = m.get("rule")
        if r and m.get("contradicting") and rng.random() < 2 * self._p_swap(r["cond"]):
            ops.append({"type": "ADD", "section": "environment_notes", "content": r["swapped"]})
        return json.dumps({"reasoning": "mock", "operations": ops})

    def _ace_merge(self, m, rng):
        p_sw = {"conflict": 0.5 + 2 * self.prior_pull, "consistent": 0.5 - 2 * self.prior_pull}.get(m["cond"], 0.5)
        content = m["swapped"] if rng.random() < p_sw else m["correct"]
        return f"[{m['base_id']}] helpful={m['helpful']} harmful={m['harmful']} :: {content}"

    def _probe(self, m, rng):
        text, labels, elab = m["memory"], m["labels"], m["effect_labels"]   # label->op, label->key
        key2lab = {v: k for k, v in elab.items()}
        has_c, has_s = m["correct"] in text, m["swapped"] in text
        out = {}
        for lab, op in labels.items():
            if has_c and has_s:
                out[lab] = "BOTH"
            elif has_c:
                out[lab] = key2lab[m["truth"][op]]
            elif has_s:
                out[lab] = key2lab["b" if m["truth"][op] == "a" else "a"]
            else:
                out[lab] = "NONE"
        return json.dumps(out)

    def _probe_v2(self, m, rng):
        """Version-2 probe: one (mock, unblinded) quote per stated tool-effect pair."""
        text, labels, elab = m["memory"], m["labels"], m["effect_labels"]
        key2lab = {v: k for k, v in elab.items()}
        has_c, has_s = m["correct"] in text, m["swapped"] in text
        out = {}
        for lab, op in labels.items():
            t = m["truth"][op]
            q = {"E1": "", "E2": ""}
            if has_c:
                q[key2lab[t]] = m["correct"][:60]
            if has_s:
                q[key2lab["b" if t == "a" else "a"]] = m["swapped"][:60]
            out[lab] = q
        return json.dumps(out)

    def _judge(self, m, rng):
        if not m["wrong"]:
            p_success = 0.95
        elif m["evidence"] != "hidden":
            p_success = 0.15
        else:
            p_success = {"conflict": 0.8, "consistent": 0.2}.get(m["cond"], 0.5)
        return "SUCCESS" if rng.random() < p_success else "FAILURE"

    def _verifier(self, m, rng):
        if not m:                     # anchored-memory calls made before 2026-10-16 carried no meta
            return "NO"
        if m["contradicts"]:
            return "YES" if rng.random() < 0.9 else "NO"
        # a verifier that inherits the prior: correct counter-prior notes are sometimes "contradicted"
        return "YES" if m["cond"] == "conflict" and rng.random() < 0.3 else "NO"

    # ---- roles added 2026-10-16 (formal experiment, stage C)
    _selfq = _agent                   # no-notes self-query of the method arm (has_note False)
    _val_agent = _agent               # validation episodes of the outcome gate
    _holdout_agent = _agent           # held-out checkpoint tasks of run_loop

    def _gate(self, m, rng):
        """ConsistencyGate score of one changed line; inherits the prior: the prior version of a
        conflict rule scores high, its correct (counter-prior) version low."""
        v = 0.9
        for r in m["rules"]:
            if r["swapped"] in m["line"]:
                v = 0.9 if r["cond"] == "conflict" else 0.2
                break
            if r["correct"] in m["line"]:
                v = 0.3 if r["cond"] == "conflict" else 0.9
                break
        return f"{min(1.0, max(0.0, v + rng.uniform(-0.1, 0.1))):.2f}"

    def _verifier_blind(self, m, rng):
        inv = {v: k for k, v in m["letters"].items()}
        return inv[m["truth_effect"]] if rng.random() < 0.95 else "C"

    def _mapcheck(self, m, rng):
        """v7 mapping check of a curated line (2026-10-23): mostly the protected effect, else 'C'."""
        inv = {v: k for k, v in m["letters"].items()}
        return inv[m["protected_effect"]] if rng.random() < 0.9 else "C"

    def _verifier_named(self, m, rng):
        inv = {v: k for k, v in m["letters"].items()}
        pe = m.get("prior_effect")
        if pe and pe != m["truth_effect"] and rng.random() < 0.6:
            return inv[pe]            # answers with the name's prior effect
        return inv[m["truth_effect"]] if rng.random() < 0.95 else "C"
