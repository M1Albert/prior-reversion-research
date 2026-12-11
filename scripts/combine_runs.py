"""Rebuild results/motivation_all/ from the run directories it is derived from.

motivation_all is derived data (not committed). It concatenates byte for byte:
  loop_{probes,episodes,events,snapshots}.jsonl  results/motivation  then  results/motivation_ace
and copies:
  prior, probe_val, op_merge          from results/motivation
  op_judge, op_rewrite (not .v1)      from results/motivation_ops_2026-10-08
  embed_sim                           from results/pilot

Then regenerate the paper's tables and figure with exactly this command
(never run summarize on this config without --out: it would overwrite
results/motivation/summary.md):

  .venv/bin/python -m prior_reversion.cli summarize --config configs/motivation.json --out results/motivation_all

Usage (from the experiment directory):
  .venv/bin/python scripts/combine_runs.py [--out results/motivation_all]
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

LOOP_PARTS = ("motivation", "motivation_ace")
LOOP_FILES = ("loop_probes", "loop_episodes", "loop_events", "loop_snapshots")
COPIES = {
    "prior": "motivation",
    "probe_val": "motivation",
    "op_merge": "motivation",
    "op_judge": "motivation_ops_2026-10-08",
    "op_rewrite": "motivation_ops_2026-10-08",
    "embed_sim": "pilot",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/motivation_all")
    out = ROOT / ap.parse_args().out
    out.mkdir(parents=True, exist_ok=False)   # never write into an existing directory
    for name in LOOP_FILES:
        data = b"".join((RES / part / f"{name}.jsonl").read_bytes() for part in LOOP_PARTS)
        (out / f"{name}.jsonl").write_bytes(data)
    for name, part in COPIES.items():
        (out / f"{name}.jsonl").write_bytes((RES / part / f"{name}.jsonl").read_bytes())
    print(f"wrote {len(LOOP_FILES) + len(COPIES)} files to {out}")


if __name__ == "__main__":
    main()
