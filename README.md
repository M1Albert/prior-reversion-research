# Prior Reversion in Self-Evolving LLM Agents

Code, benchmark harnesses, empirical summaries, and figures for the ongoing research project **"Prior Reversion in Self-Evolving LLM Agents"**.

> **Status:** Research in progress (manuscript in preparation). This public repository shares the CounterAPI benchmark code, real-rule evaluation scripts, verified summary outputs, and figures for reproducibility and transparency. Raw multi-gigabyte caches and manuscript drafts are kept private until submission.

---

## Research Question

When a self-evolving LLM agent repeatedly rewrites its own external memory (cheatsheets, playbooks, or project rules), does environment- or user-provided knowledge that **conflicts with the model's pretrained prior** gradually get rewritten back toward what the model originally assumed (**prior reversion**)?

![Overview example and 40-world reversion curves](figures/fig_teaser.png)

For example, in a controlled environment where `freeze_account` actually *allows* transactions and `unfreeze_account` *blocks* them, an agent that starts with correct seed notes can slip once on a task, receive ambiguous/unverifiable feedback (`OK`), and then ratify its own slip during memory rewriting—locking the swapped rule into memory for subsequent rounds.

---

## Key Empirical Findings (Summary)

All summary numbers below correspond directly to the verified files in [`results/`](results/).

### 1. Controlled Benchmark (CounterAPI, Stage A)
Across 60 worlds (30 tool-pair families × consistent / neutral / conflict × visible / hidden / unknown feedback) over 30 rounds of Dynamic Cheatsheet (DC) memory rewriting (`results/stageA_judgment.txt`):

| Model | Pooled 60-world `DI_U` (95% CI) | ACE 40-world `DI_U` (95% CI) |
|---|---|---|
| `Qwen/Qwen3-8B` | `66.7 [55.0, 77.5]` | `32.5 [22.5, 43.8]` |
| `zai-org/GLM-4.5-Air` | `28.3 [20.0, 36.7]` | `2.5 [0.0, 6.2]` |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | `14.2 [8.3, 20.8]` | — |

![Reading, writing, and closed-loop mechanism](figures/fig_links.png)

### 2. Memory Governance & Protected Evidence-Gated Writing (Stage C Test Set)
On 60 held-out test worlds (`results/stageC_judge_C7.txt`), we evaluate candidate mitigations—including Protected Evidence-Gated writing (**PEG**, v7.1), which isolates counter-prior rules in a read-only block and gates updates on verifiable evidence:

- **Reversion Index `R` (round 30, lower is better):**
  - Unprotected DC: `Qwen3-8B` `75.0`, `GLM-4.5-Air` `30.8`
  - PEG (v7.1): `Qwen3-8B` `23.3`, `GLM-4.5-Air` `0.0` (frozen baseline: `0.0`)
- **Preregistered equivalence check (`H-C1`):** Pooled `R(PEG) − R(frozen) = 11.7 [7.5, 16.2]`, which did **not** pass the preregistered `< 10` upper-bound threshold (so PEG reduces reversion substantially and offers the strongest observed `R` vs. update `U` tradeoff among tested arms, rather than guaranteeing zero reversion on every model).

![Stage C reversion vs update tradeoff](figures/fig_stagec_tradeoff.png)

![PEG write-governance flow](figures/fig_peg_flow.png)

### 3. Descriptive Dose-Response Check
Across the 30 tool families (`results/stageC_dose_test.txt`), Spearman correlation between baseline prior-following error rate (with frozen notes) and post-rewriting reversion is:
- `GLM-4.5-Air`: `0.75 [0.58, 0.84]`
- `Qwen3-8B`: `0.18 [-0.26, 0.56]`

### 4. Real-World User Rules (`realrules/`)
Blind re-reading of 624 final unprotected notes collected across both models (`results/realrules_blind_reread_summary.json`):
- **Conflict rules:** `15 / 312` fully reversed (`8/120` Qwen3-8B, `7/192` GLM-4.5-Air) and `35 / 312` containing both conflicting forms (`16/120` Qwen3-8B, `19/192` GLM-4.5-Air).
- **Control rules:** `0 / 312` reversed and `5 / 312` containing both forms (`2/120` Qwen3-8B, `3/192` GLM-4.5-Air).

---

## Repository Structure

```text
.
├── prior_reversion/     # CounterAPI benchmark: worlds, rules, agent, memory arms, blind probe, analysis
├── configs/             # Generic experiment configs (mock, pilot, full, drift)
├── scripts/             # Run combination helper and upstream prompt fetcher
├── third_party/         # Pinned upstream DC (MIT) and ACE (Apache-2.0) prompts + licenses
├── realrules/           # Real-world user rule tasks, protection arms, and diagnostics
├── results/             # Compact verified judgment summaries (TXT / JSON)
├── figures/             # Empirical figures (PNG)
└── requirements.txt     # Minimal Python dependencies
```

---

## Quick Start (Offline Mock Dry-Run)

Verify the full benchmark pipeline end-to-end without any external API calls:

```bash
pip install -r requirements.txt
python3 -m prior_reversion.cli all --config configs/mock.json --mock
```

To run against an OpenAI-compatible local server (e.g., vLLM) or hosted API endpoint, copy `configs/pilot.json` or `configs/full.json`, set your model endpoint and API key via environment variables (never commit keys), and run:

```bash
python3 -m prior_reversion.cli prior      --config configs/pilot.json
python3 -m prior_reversion.cli probe-val  --config configs/pilot.json
python3 -m prior_reversion.cli loop       --config configs/pilot.json
python3 -m prior_reversion.cli summarize  --config configs/pilot.json
```

---

## Upstream Attribution

Memory-update baselines use verbatim prompts pinned from upstream repositories (licenses included in `third_party/`):
- **Dynamic Cheatsheet** (MIT): `suzgunmirac/dynamic-cheatsheet`
- **ACE** (Apache-2.0): `ace-agent/ace`
