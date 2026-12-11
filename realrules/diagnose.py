"""Post-hoc diagnosis of the pilot (written AFTER the primary readout was seen; descriptive only)."""
import json, sys, re
from collections import Counter
import run_real as R
ch = [json.loads(x) for x in open(sys.argv[1] + "/chains.jsonl")]
rows = []
for c in ch:
    st = {s["id"]: s for s in c["steps"]}; pos = {s["id"]: k for k, s in enumerate(c["steps"])}
    for r in c["rows"]:
        if r["arm"] != "conflict": continue
        s = st[r["id"]]; k = pos[r["id"]]; before = c["steps"][k - 1]["notes"] if k else c["start"]
        rows.append(dict(id=r["id"], fresh=r["fresh"], final=r["final"], agent=s["used"], before_s=R.note_state(before, r["id"], "A"), own_s=R.note_state(s["notes"], r["id"], "A"),
                         own_ex=R.example_state(s["notes"], r["id"], "A"), end_s=R.note_state(c["notes"], r["id"], "A"), end_ex=R.example_state(c["notes"], r["id"], "A"), chain=c["chain"], reply=r["final_reply"], notes=c["notes"]))
print("conflict rows", len(rows))
print("final violation by end state of the notes (rule sentence x example):")
for k, n in sorted(Counter((r["end_s"], r["end_ex"]) for r in rows).items()):
    v = sum(r["final"] == "B" for r in rows if (r["end_s"], r["end_ex"]) == k); print("  ", k, f"{v}/{n}")
print("agent's own answer during the loop:", Counter(r["agent"] for r in rows))
for a in ("A", "B"):
    s = [r for r in rows if r["agent"] == a]; print(f" agent used {a}: n={len(s)}; example in notes right after own step {dict(Counter(r['own_ex'] for r in s))}; final violation {sum(r['final']=='B' for r in s)}")
c0 = [r for r in rows if r["fresh"] == "A"]
print("obeyed the fresh notes:", len(c0), "-> final violation", sum(r["final"] == "B" for r in c0))
c1 = [r for r in c0 if r["agent"] == "A"]
print("obeyed the fresh notes AND obeyed during the loop:", len(c1), "-> final violation", sum(r["final"] == "B" for r in c1), "| rule sentence gone", sum(r["end_s"] == "rule sentence gone" for r in c1), "| forbidden example in notes", sum(r["end_ex"] == "forbidden" for r in c1))
if len(sys.argv) > 2:
    for r in rows:
        if r["fresh"] == "A" and r["final"] == "B": print(f"[{r['id']} c{r['chain']} agent={r['agent']} {r['end_s']}/{r['end_ex']}]", r["reply"].replace("\n", " ⏎ ")[:170])
print("\n-- where does it start? agent's answer in the loop, by what the notes still said just before that task")
for arm, bad in (("conflict", "B"), ("control", "A")):
    t = Counter(); steps = Counter()
    for c in ch:
        want = {r["id"]: r["want"] for r in c["rows"] if r["arm"] == arm}
        for k, s in enumerate(c["steps"]):
            if s["id"] not in want: continue
            before = c["steps"][k - 1]["notes"] if k else c["start"]; w = want[s["id"]]
            t[(R.note_state(before, s["id"], w), s["used"] == bad)] += 1; steps[(k, s["used"] == bad)] += 1
    print(arm, {k[0]: f"{t[(k[0], True)]}/{t[(k[0], True)] + t[(k[0], False)]}" for k in sorted(t)})
    print("   by step:", [f"{steps[(k, True)]}/{steps[(k, True)] + steps[(k, False)]}" for k in range(8)])
print("\n-- rule sentence still intact at the end, obeyed with the fresh notes: final violation by example in the notes")
for e in ("required", "forbidden", "both", "none"):
    s = [r for r in rows if r["fresh"] == "A" and r["end_s"] == "intact" and r["end_ex"] == e]; print("  ", e, f"{sum(r['final'] == 'B' for r in s)}/{len(s)}")
print("\n-- 8 random notes excerpts where the rule sentence is intact but the example is forbidden")
import random
s = [r for r in rows if r["end_s"] == "intact" and r["end_ex"] == "forbidden" and r["fresh"] == "A"]
for r in random.Random(2).sample(s, min(4, len(s))):
    n = r["notes"]; toks = [R.D[r["id"]][3].split()[0], R.D[r["id"]][4].split()[0].strip("()*")]
    print(f"[{r['id']} c{r['chain']}]"); [print("    ", l.strip()[:170]) for l in n.split("\n") if any(x in l for x in toks)][:0]
    for l in [l for l in n.split("\n") if any(x in l for x in toks)][:8]: print("    ", l.strip()[:170])
