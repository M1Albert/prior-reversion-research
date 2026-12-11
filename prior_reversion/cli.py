"""Command line: python -m prior_reversion.cli <command> --config configs/X.json [--mock]

Commands: ping, prior, probe-val, op-judge, op-merge, op-rewrite, loop, relabel, embed-sim, summarize, all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import runners
from .analysis import summarize_all

ROOT = Path(__file__).resolve().parents[1]

LLM_COMMANDS = {
    "prior": runners.run_prior,
    "probe-val": runners.run_probe_validation,
    "op-judge": runners.run_op_judge,
    "op-merge": runners.run_op_merge,
    "op-rewrite": runners.run_op_rewrite,
    "loop": runners.run_loop,
    "relabel": runners.run_relabel,
}
ALL_ORDER = ("prior", "probe-val", "op-judge", "op-merge", "op-rewrite", "loop")


def role_max_tokens(cfg: dict, role: str) -> int:
    """Largest max_tokens a run with this config requests for a role (agent: run_episode;
    memory: DC curator, the largest of the memory systems; probe: probe version; judge and
    verifier: short verdicts)."""
    if role == "agent":
        return 256
    if role == "memory":
        lc = cfg.get("loop", {})
        opts = [lc.get("memory_options", {})] + [{**lc.get("memory_options", {}), **o}
                                                 for o in lc.get("memory_options_by_framework", {}).values()]
        return max(int(o.get("max_tokens", 4096)) for o in opts)
    if role == "probe":
        return 400 if int(cfg.get("probe_version", 1)) == 2 else 64
    return 32


def main(argv=None):
    ap = argparse.ArgumentParser(prog="prior_reversion")
    ap.add_argument("command", choices=[*LLM_COMMANDS, "ping", "embed-sim", "summarize", "all"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "pilot.json"))
    ap.add_argument("--out", default=None, help="run directory (default results/<config name>)")
    ap.add_argument("--mock", action="store_true", help="dry run with MockLLM (no findings)")
    ap.add_argument("--paper", default=str(ROOT / "paper"), help="where summarize writes tables/figures")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    name = cfg.get("name", Path(args.config).stem) + ("-MOCK" if args.mock else "")
    out = Path(args.out) if args.out else ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    if not args.mock and cfg.get("cache_dir") and not Path(cfg["cache_dir"]).is_absolute():
        cfg["cache_dir"] = str(ROOT / cfg["cache_dir"])

    if args.command == "summarize":
        paper = None if args.mock else Path(args.paper)   # mock runs never touch the paper
        print(summarize_all(out, paper))
        return
    if args.command == "ping":
        # Since 2026-10-11 each model is pinged with the largest max_tokens that its roles request
        # under this config (so a preflight shows the provider accepts it), and the calls are
        # written to usage.json like those of any other run.
        llms = runners.resolve_models(cfg)
        seen, usage = set(), {}
        for role, llm in llms.items():
            if (llm.base_url, llm.model) in seen:
                continue
            seen.add((llm.base_url, llm.model))
            roles = [r for r, x in llms.items() if (x.base_url, x.model) == (llm.base_url, llm.model)]
            res = llm.ping(max(role_max_tokens(cfg, r) for r in roles))
            status = "OK " if res["ok"] and not res.get("thinking_chars") else "FIX"
            print(f"[{status}] {llm.model} ({', '.join(roles)}): {res}")
            if res.get("thinking_chars"):
                print("      thinking mode is on; turn it off in extra_body (see README)")
            usage[role] = {"model": llm.model, "roles": roles, "ping": res}
        for role, entry in usage.items():
            entry["by_tag"] = llms[role].usage()
        (out / "usage.json").write_text(json.dumps(usage, indent=2))
        return
    # 2026-10-18 (F08 of H-20261016-01; embed-sim too since H18-N03 of H-20261018-01): the sinks open their
    # files for writing, so a run started in a directory that already holds results would truncate them;
    # a restart always uses a new directory
    done = sorted(f.name for f in out.glob("*.jsonl") if f.stat().st_size > 0)
    if done:
        raise SystemExit(f"{out} already holds results ({', '.join(done[:3])}{' ...' if len(done) > 3 else ''}); "
                         f"results are never overwritten: use a new --out")
    if args.command == "embed-sim":
        runners.run_embed_sim(cfg, out)
        print(f"wrote {out / 'embed_sim.jsonl'}")
        return

    llms = runners.resolve_models(cfg, mock=args.mock)
    todo = ALL_ORDER if args.command == "all" else (args.command,)
    try:
        for cmd in todo:
            t0 = time.time()
            LLM_COMMANDS[cmd](cfg, llms, out)
            print(f"[{cmd}] done in {time.time() - t0:.1f}s -> {out}")
        (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    finally:
        # calls and provider-reported tokens per role and call type (2026-10-11), for the real
        # cost; written even when a run stops early, since the calls made so far were paid for
        seen, usage = set(), {}
        for role, llm in llms.items():
            if id(llm) in seen:          # mock runs share one object across roles
                continue
            seen.add(id(llm))
            usage[role] = {"model": getattr(llm, "model", llm.name), "by_tag": llm.usage()}
        (out / "usage.json").write_text(json.dumps(usage, indent=2))


if __name__ == "__main__":
    main()
