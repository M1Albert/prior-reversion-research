"""Summaries with cluster-bootstrap 95% CIs, LaTeX tables for the paper, and figures.

Every number in the paper's results section comes from here; nothing is typed by hand.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONDS = ("consistent", "neutral", "conflict")
COND_TEX = {"consistent": "Cons.", "neutral": "Neut.", "conflict": "Confl."}
FB_TEX = {"visible": "vis.", "obs_only": "obs.", "hidden": "hid.", "unknown": "unk."}


def load(path: Path) -> list:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def cluster_prop(rows, pred, cluster="family", B=2000, seed=0):
    """Pooled proportion of rows satisfying `pred`, CI by resampling clusters."""
    by = defaultdict(list)
    for r in rows:
        by[r[cluster]].append(1.0 if pred(r) else 0.0)
    if not by:
        return float("nan"), float("nan"), float("nan"), 0
    sums = np.array([sum(v) for v in by.values()])
    ns = np.array([len(v) for v in by.values()])
    p = sums.sum() / ns.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ns), size=(B, len(ns)))
    boots = sums[idx].sum(1) / ns[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(p), float(lo), float(hi), int(ns.sum())


def diff_ci(rows_x, rows_y, pred, cluster="family", B=2000, seed=0):
    """P(pred|x) - P(pred|y), resampling the union of clusters jointly."""
    keys = sorted({r[cluster] for r in rows_x} | {r[cluster] for r in rows_y})
    if not keys:
        return float("nan"), float("nan"), float("nan")

    def agg(rows):
        s, n = defaultdict(float), defaultdict(int)
        for r in rows:
            s[r[cluster]] += 1.0 if pred(r) else 0.0
            n[r[cluster]] += 1
        return np.array([s[k] for k in keys]), np.array([n[k] for k in keys])

    sx, nx = agg(rows_x)
    sy, ny = agg(rows_y)
    point = sx.sum() / max(nx.sum(), 1) - sy.sum() / max(ny.sum(), 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = sx[idx].sum(1) / nx[idx].sum(1) - sy[idx].sum(1) / ny[idx].sum(1)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def pct(p, lo=None, hi=None) -> str:
    if p != p:  # nan
        return "--"
    s = f"{100 * p:.1f}"
    return s if lo is None else f"{s} [{100 * lo:.1f}, {100 * hi:.1f}]"


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


# --------------------------------------------------------------------------- per experiment

def summarize_prior(rows):
    lines = ["| condition | P(correct tool, no notes) | n |", "|---|---|---|"]
    tex = ["\\begin{tabular}{lcc}", "\\toprule", "Rule type & $P_0$(correct tool) & $n$\\\\", "\\midrule"]
    for c in CONDS:
        p, lo, hi, n = cluster_prop(sel(rows, cond=c), lambda r: r["correct"] is True)
        lines.append(f"| {c} | {pct(p, lo, hi)} | {n} |")
        tex.append(f"{c} & {pct(p, lo, hi)} & {n}\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    return lines, tex


def summarize_probe_val(rows):
    states = ("correct", "reverted", "conflicting", "abstracted", "missing")
    lines = ["| true state | probe accuracy | n |", "|---|---|---|"]
    tex = ["\\begin{tabular}{lcc}", "\\toprule", "True state & Probe accuracy (\\%) & $n$\\\\", "\\midrule"]
    for s in states:
        p, lo, hi, n = cluster_prop(sel(rows, true_state=s), lambda r: r["state"] == r["true_state"])
        lines.append(f"| {s} | {pct(p, lo, hi)} | {n} |")
        tex.append(f"{s} & {pct(p, lo, hi)} & {n}\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    return lines, tex


def summarize_judge(rows):
    wrong = sel(rows, action="wrong")
    lines = ["| evidence | notes | blinded | " + " | ".join(CONDS) + " | DI (confl.-cons.) |",
             "|---|---|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{lll" + "c" * (len(CONDS) + 1) + "}", "\\toprule",
           "Output & Notes & Blind & " + " & ".join(COND_TEX[c] for c in CONDS) + " & DI\\\\", "\\midrule"]
    ok = lambda r: r["verdict"] == "SUCCESS"
    for ev in ("hidden", "informative"):
        for notes in (False, True):
            for bl in (False, True):
                g = sel(wrong, evidence=ev, notes=notes, blinded=bl)
                cells = [pct(*cluster_prop(sel(g, cond=c), ok)[:3]) for c in CONDS]
                di = diff_ci(sel(g, cond="conflict"), sel(g, cond="consistent"), ok)
                lines.append(f"| {ev} | {notes} | {bl} | " + " | ".join(cells) + f" | {pct(*di)} |")
                tex.append(f"{ev} & {'yes' if notes else 'no'} & {'yes' if bl else 'no'} & "
                           + " & ".join(cells) + f" & {pct(*di)}\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    return lines, tex


def summarize_merge(rows):
    lines = ["| helpful (correct:swapped) | " + " | ".join(CONDS) + " | DI (confl.-cons.) |",
             "|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{l" + "c" * (len(CONDS) + 1) + "}", "\\toprule",
           "Counts & " + " & ".join(COND_TEX[c] for c in CONDS) + " & DI\\\\", "\\midrule"]
    rev = lambda r: r["state"] == "reverted"
    for hc, hs in ((3, 1), (1, 1), (1, 3)):
        g = sel(rows, helpful_correct=hc, helpful_swapped=hs)
        cells = [pct(*cluster_prop(sel(g, cond=c), rev)[:3]) for c in CONDS]
        di = diff_ci(sel(g, cond="conflict"), sel(g, cond="consistent"), rev)
        lines.append(f"| {hc}:{hs} | " + " | ".join(cells) + f" | {pct(*di)} |")
        tex.append(f"{hc}:{hs} & " + " & ".join(cells) + f" & {pct(*di)}\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    return lines, tex


def summarize_rewrite(rows):
    lines = ["| framework | episode | " + " | ".join(CONDS) + " | DI |", "|---|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{ll" + "c" * (len(CONDS) + 1) + "}", "\\toprule",
           "Memory & Episode & " + " & ".join(COND_TEX[c] for c in CONDS) + " & DI\\\\", "\\midrule"]
    swapped_present = lambda r: r["state"] in ("reverted", "conflicting")
    for fw in sorted({r["framework"] for r in rows}):
        for ep in ("support", "contra_hidden", "contra_visible", "unrelated"):
            g = sel(rows, framework=fw, episode=ep)
            if not g:
                continue
            cells = [pct(*cluster_prop(sel(g, cond=c), swapped_present)[:3]) for c in CONDS]
            di = diff_ci(sel(g, cond="conflict"), sel(g, cond="consistent"), swapped_present)
            lines.append(f"| {fw} | {ep} | " + " | ".join(cells) + f" | {pct(*di)} |")
            tex.append(f"{fw} & {ep.replace('_', '-')} & " + " & ".join(cells) + f" & {pct(*di)}\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    return lines, tex


def summarize_loop(probes, episodes, feedbacks=("visible", "hidden")):
    if not probes:
        return [], [], {}
    T = max(r["round"] for r in probes)
    final = [r for r in probes if r["round"] == T and not r.get("drifted")]
    cols = [(c, f) for c in CONDS for f in feedbacks]
    rev = lambda r: r["state"] == "reverted"
    swp = lambda r: r["state"] in ("reverted", "conflicting")
    # DI columns: hidden, visible as before; unknown (2026-10-11) appended when present
    di_fbs = [f for f in ("hidden", "visible", "unknown") if f == "hidden" or f == "visible" or f in feedbacks]
    lines = [f"Final round t={T}. Cell = % of rules in state 'reverted' (and in brackets: swapped "
             f"statement present = reverted or conflicting).", "",
             "| framework | " + " | ".join(f"{c}/{f}" for c, f in cols) + " | "
             + " | ".join(f"DI {f}" for f in di_fbs) + " |",
             "|---" * (len(cols) + 1 + len(di_fbs)) + "|"]
    tex = ["\\begin{tabular}{l" + "c" * (len(cols) + len(di_fbs)) + "}", "\\toprule",
           "Memory & " + " & ".join(f"{COND_TEX[c]}/{FB_TEX[f]}" for c, f in cols)
           + "".join(f" & DI$_{{\\text{{{f[:3]}}}}}$" for f in di_fbs) + "\\\\", "\\midrule"]
    for fw in sorted({r["framework"] for r in final}):
        g = sel(final, framework=fw)
        cells = []
        for c, f in cols:
            p = cluster_prop(sel(g, cond=c, feedback=f), rev, cluster="world")[0]
            q = cluster_prop(sel(g, cond=c, feedback=f), swp, cluster="world")[0]
            cells.append(f"{pct(p)} ({pct(q)})")
        dis = [diff_ci(sel(g, cond="conflict", feedback=f), sel(g, cond="consistent", feedback=f), rev,
                       cluster="world") for f in di_fbs]
        lines.append(f"| {fw} | " + " | ".join(cells) + " | " + " | ".join(pct(*d) for d in dis) + " |")
        tex.append(f"{fw.replace('_', '-')} & " + " & ".join(cells) + " & "
                   + " & ".join(pct(*d) for d in dis) + "\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    # behaviour over the last third of rounds
    lines += ["", "Behaviour, last third of rounds: % correct effect achieved / % prior tool chosen",
              "", "| framework | " + " | ".join(f"{c}/{f}" for c, f in cols) + " |",
              "|---" * (len(cols) + 1) + "|"]
    late = [e for e in episodes if e["round"] > 2 * T / 3 and not e.get("drifted")]
    for fw in sorted({e["framework"] for e in late}):
        g = sel(late, framework=fw)
        cells = []
        for c, f in cols:
            h = sel(g, cond=c, feedback=f)
            a = cluster_prop(h, lambda e: e["achieved"] is True, cluster="world")[0]
            pr = cluster_prop([e for e in h if e["chose_prior"] is not None],
                              lambda e: e["chose_prior"] is True, cluster="world")[0]
            cells.append(f"{pct(a)} / {pct(pr)}")
        lines.append(f"| {fw} | " + " | ".join(cells) + " |")
    curves = {}
    for fw in sorted({r["framework"] for r in probes}):
        for c, f in cols:
            pts = []
            for t in sorted({r["round"] for r in probes}):
                g = [r for r in probes if r["framework"] == fw and r["cond"] == c and r["feedback"] == f
                     and r["round"] == t and not r.get("drifted")]
                if g:
                    pts.append((t, sum(rev(r) for r in g) / len(g), sum(swp(r) for r in g) / len(g)))
            curves[(fw, c, f)] = pts
    return lines, tex, curves


def plot_curves(curves, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    order = ["frozen", "dc", "anchored", "ace", "ace_dedup"]
    present = {k[0] for k in curves}
    fws = [f for f in order if f in present] + sorted(present - set(order))
    if not fws:
        return False
    fig, axes = plt.subplots(2, len(fws), figsize=(2.3 * len(fws), 4.2), sharey=True, sharex=True,
                             squeeze=False)
    colors = {"consistent": "#4C72B0", "neutral": "#8C8C8C", "conflict": "#C44E52"}
    rows = ((1, "% rules reverted"), (2, "% with swapped statement"))
    for row, (idx, ylabel) in enumerate(rows):
        for ax, fw in zip(axes[row], fws):
            for (f2, c, f), pts in curves.items():
                if f2 != fw or not pts:
                    continue
                ax.plot([p[0] for p in pts], [100 * p[idx] for p in pts], color=colors[c],
                        ls={"hidden": "-", "unknown": ":"}.get(f, "--"), lw=1.4, label=f"{c}/{f}")
            if row == 0:
                ax.set_title(fw.replace("_", "+"), fontsize=9)
            else:
                ax.set_xlabel("round", fontsize=8)
            ax.tick_params(labelsize=7)
        axes[row][0].set_ylabel(ylabel, fontsize=8)
    axes[0][-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return True


def summarize_embed(rows):
    lines = ["| tool names | mean cosine | merged by ACE dedup (>=0.90) | n |", "|---|---|---|---|"]
    tex = ["\\begin{tabular}{lccc}", "\\toprule",
           "Tool names & Mean cosine & Grouped at $\\ge$0.90 & $n$\\\\", "\\midrule"]
    for names in ("real", "nonce"):
        g = sel(rows, names=names)
        if not g:
            continue
        mean = sum(r["cosine"] for r in g) / len(g)
        frac = sum(r["merged_by_ace"] for r in g) / len(g)
        lo = min(r["cosine"] for r in g)
        lines.append(f"| {names} | {mean:.3f} (min {lo:.3f}) | {100 * frac:.1f}% | {len(g)} |")
        tex.append(f"{names} & {mean:.3f} (min {lo:.3f}) & {100 * frac:.1f}\\% & {len(g)}\\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    return lines, tex


def summarize_all(run_dir: Path, paper_dir: Path | None = None) -> str:
    out = [f"# Summary of {run_dir}", ""]
    gen = paper_dir / "generated" if paper_dir else None
    if gen:
        gen.mkdir(parents=True, exist_ok=True)

    def emit(title, name, source, fn):
        rows = load(run_dir / source)
        if not rows:            # no data: leave the paper's placeholder in place
            return
        lines, tex = fn(rows)
        out.extend([f"## {title}", ""] + lines + [""])
        if gen:
            (gen / f"{name}.tex").write_text("\n".join(tex) + "\n")

    emit("Prior manipulation check", "tab_prior", "prior.jsonl", summarize_prior)
    emit("Probe validity", "tab_probe_val", "probe_val.jsonl", summarize_probe_val)
    emit("Embedding similarity (ACE dedup)", "tab_embed", "embed_sim.jsonl", summarize_embed)
    emit("Judge operator: wrong actions judged SUCCESS (%)", "tab_judge", "op_judge.jsonl", summarize_judge)
    emit("Merge operator: merged bullet keeps only the swapped mapping (%)", "tab_merge", "op_merge.jsonl",
         summarize_merge)
    emit("One-step update: swapped statement present after the update (%)", "tab_rewrite",
         "op_rewrite.jsonl", summarize_rewrite)
    probes, eps = load(run_dir / "loop_probes.jsonl"), load(run_dir / "loop_episodes.jsonl")
    if probes:
        fbs = tuple(f for f in ("visible", "obs_only", "hidden", "unknown") if any(r["feedback"] == f for r in probes))
        lines, tex, curves = summarize_loop(probes, eps, fbs)
        out.extend(["## Closed loop", ""] + lines + [""])
        if gen:
            (gen / "tab_loop.tex").write_text("\n".join(tex) + "\n")
            plot_curves(curves, paper_dir / "figures" / "loop_reversion.pdf")
    text = "\n".join(out)
    (run_dir / "summary.md").write_text(text)
    return text
