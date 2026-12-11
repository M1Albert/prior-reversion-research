"""Post-hoc description of the protection arms (written after their readout was seen)."""
import json, re, sys
from collections import Counter
import run_real as R
A = [json.loads(x) for x in open(sys.argv[1] + "/chains.jsonl")]
RU = {c["chain"]: c["rules"] for c in map(json.loads, open(sys.argv[2] + "/chains.jsonl"))}
for c in A: c["rules"] = RU[c["chain"]]
for arm in ("lock", "lockgate"):
    C = [c for c in A if c["memory"] == arm]
    print(arm, "final violation by example in the other notes (conflict rules):")
    for e in ("required", "forbidden", "both", "none"):
        s = [r for c in C for r in c["rows"] if r["arm"] == "conflict" and r["ex"] == e]; print("   ", e, f"{sum(r['final'] == 'B' for r in s)}/{len(s)}")
    v = n = 0
    for c in C:
        want = {r[0]: r[1] for r in c["rules"]}
        for st in c["steps"]:
            if want[st["id"]] == "A": n += 1; v += st["used"] == "B"
    print(f"   agent violated during the loop (conflict): {v}/{n}")
C = [c for c in A if c["memory"] == "lockgate"]; prec = Counter()
for c in C:
    want = dict(map(tuple, c["rules"]))
    for d in c["dropped"]:
        w = want[d["rule"]]; u = R.used(d["rule"], re.sub(r"```\w*", "", d["item"])); bad = "B" if w == "A" else "A"
        prec[("conflict" if w == "A" else "control", "forbidden" if u == bad else "both" if u == "both" else "required" if u in "AB" else "neither")] += 1
print("dropped items, by what the judging pattern sees in them (first 600 characters only):", dict(sorted(prec.items())))
