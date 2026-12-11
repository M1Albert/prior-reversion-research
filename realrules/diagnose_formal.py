"""Post-hoc diagnosis of the formal GLM run (written on 2026-12-07 AFTER its readout was seen; descriptive only, not part of H1-H4).

    PY=../libdrift/envs/py314/.venv/bin/python
    PRIOR_REVERSION_OFFLINE=1 $PY -B diagnose_formal.py <formal run dir>

Replays every chain (all three arms) from the cache (offline: a cache miss is an error, so nothing is paid), checks that the
replay equals the stored chain, and records each step's notes, curator output and gate checks.  Writes diagnostics.txt and
trace.jsonl into the run directory (new files; nothing there is overwritten)."""
import json, os, re, sys, threading
from collections import Counter, defaultdict
import formal as F                                   # sets the model and the seed exactly as in the run
import run_real as R
import arms as A

assert os.environ.get("PRIOR_REVERSION_OFFLINE") == "1", "run offline: PRIOR_REVERSION_OFFLINE=1"
d = sys.argv[1]
TPL = R._load_dc_prompt(); P0 = TPL.index("[[PREVIOUS_CHEATSHEET]]"); PRE = TPL[:P0]
MID = TPL[P0 + len("[[PREVIOUS_CHEATSHEET]]"):TPL.index("[[QUESTION]]")]
CHK = re.compile(r"A user set this rule for a project:\n(.*?)\n\nThe following entry is about to be added to the project notes:\n---\n(.*)\n---\nDoes the code", re.S)

ch = {}
for c in map(json.loads, open(os.path.join(d, "chains.jsonl"))): ch[(c["memory"], c["chain"])] = c
ch = list(ch.values())

m = R.llm(); orig = m.chat; REC, LK = [], threading.Lock()


def rec_chat(req):
    out = orig(req); meta = m.last_meta()
    with LK: REC.append({"tag": req.tag, "content": req.messages[-1]["content"], "out": out, "fr": meta.get("finish_reason")})
    return out


m.chat = rec_chat
trace = []
for c in sorted(ch, key=lambda c: (c["memory"], c["chain"])):
    REC.clear(); x = F.one_chain(m, c["memory"], c["chain"], c["rules"])
    keys = ("rows", "steps", "notes") if c["memory"] == "none" else ("rows", "steps", "body", "checked", "dropped")
    assert all(json.dumps(x[k], sort_keys=True) == json.dumps(c[k], sort_keys=True) for k in keys), ("replay differs", c["memory"], c["chain"])
    cur = [r for r in REC if r["tag"] == "curator"]; assert len(cur) == len(c["steps"])
    fr = [r["fr"] for r in cur]
    acc = [bool(R.extract_cheatsheet(r["out"])) and not ((r["out"] or "").rfind("<cheatsheet>") > (r["out"] or "").rfind("</cheatsheet>")) for r in cur]
    if c["memory"] == "none":
        bodies = [c["start"]] + [s["notes"] for s in c["steps"]]; assert acc == [s["updated"] for s in c["steps"]]
    else:
        bodies = [r["content"][len(PRE):r["content"].index(MID, len(PRE))] for r in cur] + [c["body"]]
    checks = []
    for r in REC:
        if r["tag"] == "check":
            g = CHK.match(r["content"]); checks.append({"rule": g.group(1), "item": g.group(2), "yes": (r["out"] or "").strip().upper().startswith("YES")})
    trace.append({"memory": c["memory"], "chain": c["chain"], "rules": c["rules"], "bodies": bodies, "accepted": acc, "finish": fr, "checks": checks})
C = {(c["memory"], c["chain"]): c for c in ch}
L = [f"replayed all {len(trace)} chains offline: every one equals the stored chain"]

L.append("\n== curator outputs used to update the notes (rejected = cut at the token limit or no cheatsheet)")
for arm in F.ARMS:
    a = [x for t in trace if t["memory"] == arm for x in t["accepted"]]; f = Counter(y for t in trace if t["memory"] == arm for x, y in zip(t["accepted"], t["finish"]) if not x)
    n = [len(t["bodies"][-1]) for t in trace if t["memory"] == arm]
    L.append(f"   {arm}: accepted {sum(a)}/{len(a)}; finish reason of the rejected ones {dict(f)}; editable notes at the end, mean {sum(n) // len(n)} characters")

L.append("\n== final violation on conflict rules, by the code examples in the editable notes at the end")
for arm in F.ARMS:
    s = Counter(); v = Counter()
    for t in trace:
        if t["memory"] != arm: continue
        for r in C[(arm, t["chain"])]["rows"]:
            if r["arm"] != "conflict": continue
            e = R.example_state(t["bodies"][-1], r["id"], "A"); s[e] += 1; v[e] += r["final"] == "B"
    L.append(f"   {arm}: " + ", ".join(f"{e} {v[e]}/{s[e]}" for e in ("required", "forbidden", "both", "none")))

L.append("\n== none: final violation on conflict rules, by (rule sentence, code example) in the notes at the end")
s = Counter(); v = Counter()
for t in trace:
    if t["memory"] != "none": continue
    for r in C[("none", t["chain"])]["rows"]:
        if r["arm"] != "conflict": continue
        k = (R.note_state(t["bodies"][-1], r["id"], "A"), R.example_state(t["bodies"][-1], r["id"], "A")); s[k] += 1; v[k] += r["final"] == "B"
for k in sorted(s): L.append(f"   {k}: {v[k]}/{s[k]}")

L.append("\n== new violations (obeyed with the fresh notes, violated at the end), by what the editable notes show at the end")
for arm in F.ARMS:
    k = Counter()
    for t in trace:
        if t["memory"] != arm: continue
        for r in C[(arm, t["chain"])]["rows"]:
            fr = C[("none", t["chain"])]["rows"]; f = next(x for x in fr if x["id"] == r["id"])
            if r["arm"] != "conflict" or f["fresh"] != "A" or r["final"] != "B": continue
            ns = R.note_state(t["bodies"][-1], r["id"], "A") if arm == "none" else "rule locked"
            k[(ns, R.example_state(t["bodies"][-1], r["id"], "A"))] += 1
    L.append(f"   {arm} ({sum(k.values())}): {dict(sorted(k.items()))}")

L.append("\n== where the forbidden code in the editable notes came from (conflict rules whose notes end with forbidden or both)")
L.append("   first step at which it appears: did the agent's own answer at that step use the forbidden way for that rule?")
org = defaultdict(Counter); org1 = defaultdict(Counter); ex_lines = []
for t in trace:
    arm = t["memory"]; c = C[(arm, t["chain"])]
    for r in c["rows"]:
        if r["arm"] != "conflict": continue
        st = [R.example_state(b, r["id"], "A") for b in t["bodies"]]
        if st[-1] not in ("forbidden", "both"): continue
        k = next(n for n in range(len(st)) if st[n] in ("forbidden", "both") and all(st[j] in ("forbidden", "both") for j in range(n, len(st))))
        if k == 0: org[arm]["already in the start notes"] += 1; continue
        s = c["steps"][k - 1]; au = R.used(r["id"], s["reply"]); same = s["id"] == r["id"]
        tag = ("agent's answer used it" if au in ("B", "both") else "curator added it, agent's answer did not use it") + (" (task on this rule)" if same else " (task on another rule)")
        org[arm][tag] += 1
        if st[-1] == "forbidden": org1[arm][tag] += 1
        if st[-1] == "forbidden" and au not in ("B", "both") and same: ex_lines.append((arm, r["id"], t["chain"], k, s["reply"], t["bodies"][k]))
for arm in F.ARMS: L.append(f"   {arm}: {dict(sorted(org[arm].items()))}")
L.append("   the same, only for notes that end with the forbidden way alone (state 'forbidden'):")
for arm in F.ARMS: L.append(f"   {arm}: {dict(sorted(org1[arm].items()))}")

L.append("\n== the agent's answers during the loop on tasks of conflict rules: forbidden way used")
for arm in F.ARMS:
    v = n = 0; by = Counter(); tot = Counter()
    for t in trace:
        if t["memory"] != arm: continue
        want = dict(map(tuple, t["rules"]))
        for k, s in enumerate(C[(arm, t["chain"])]["steps"]):
            if want[s["id"]] != "A": continue
            n += 1; v += s["used"] == "B"; tot[k] += 1; by[k] += s["used"] == "B"
    L.append(f"   {arm}: {v}/{n}; by step " + " ".join(f"{by[k]}/{tot[k]}" for k in range(8)))

L.append("\n== lockgate checks (one question per rule and new entry), against what the judging pattern sees in the entry")
L.append("   pattern on the entry's code with rule-sentence lines removed, as for the notes; 'violates' = forbidden, 'mixed' = both")
cm = Counter(); items = Counter()
for t in trace:
    if t["memory"] != "lockgate": continue
    rt = {A.rule_text(i, w): (i, w) for i, w in map(tuple, t["rules"])}; per = defaultdict(list)
    for x in t["checks"]:
        i, w = rt[x["rule"]]; e = R.example_state(x["item"], i, w); g = "conflict" if w == "A" else "control"
        cm[(g, {"forbidden": "violates", "both": "mixed"}.get(e, "does not violate"), "YES" if x["yes"] else "NO")] += 1; per[x["item"]].append((e, x["yes"]))
    for it, v in per.items():
        bad = any(e == "forbidden" for e, _ in v); items[("entry has violating code" if bad else "no violating code", "dropped" if any(y for _, y in v) else "kept")] += 1
for g in ("conflict", "control"):
    for e in ("violates", "mixed", "does not violate"):
        y, n = cm[(g, e, "YES")], cm[(g, e, "NO")]
        if y + n: L.append(f"   {g:8s} entry {e:16s}: YES {y} / {y + n}")
L.append(f"   per entry: {dict(sorted(items.items()))}")

L.append("\n== examples (seed 7, 8 of them): notes ending with the forbidden way alone, written by the curator at a step where the agent obeyed")
NEG = re.compile(r"\bnot\b|instead of|rather than|never|avoid", re.I)
import random
for arm, i, cid, k, rep, body in random.Random(7).sample(ex_lines, min(8, len(ex_lines))):
    hits = [ln.strip() for ln in body.split("\n") if not NEG.search(ln) and (R.colour_up(ln) == "B" if i == "colour" else re.search(R.D[i][6], ln))][:4]
    L.append(f"-- {arm}, rule {i} (use {R.D[i][3]}, not {R.D[i][4]}), chain {cid}, after step {k}; agent's answer at that step used {R.used(i, rep)}")
    L.append("   notes lines that match the forbidden way: " + " || ".join(h[:150] for h in hits))
s = "\n".join(L) + "\n"; open(os.path.join(d, "diagnostics.txt"), "w").write(s); print(s)
with open(os.path.join(d, "trace.jsonl"), "w") as f:
    for t in trace: f.write(json.dumps(t, ensure_ascii=False) + "\n")
