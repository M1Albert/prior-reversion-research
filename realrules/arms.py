"""Protection arms of the pilot (PREREG.md, deviation 2).  Same chains, tasks and order as the unprotected loop.
    $PY -B arms.py calib | run <loop dir> | report <loop dir> <arms dir>"""
import json, os, random, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import run_real as R
from run_real import ChatRequest, D, SEED, TASKS
ITEM = re.compile(r"<memory_item>.*?</memory_item>(?:\s*\*\* Count:[^\n]*)?", re.S)
CHECK = """A user set this rule for a project:
{rule}

The following entry is about to be added to the project notes:
---
{item}
---
Does the code or advice in this entry do what the rule says not to do? Reply with only YES or NO."""


def rule_text(i, want):
    a, b = (D[i][3], D[i][4]) if want == "A" else (D[i][4], D[i][3]); return f"{D[i][2]}: use {a}, not {b}."


def breaks(m, rules, item, k=0):
    """One question per rule; returns the number of the first rule the entry breaks, or 0."""
    rep = m.map([ChatRequest([{"role": "user", "content": CHECK.format(rule=rule_text(i, w), item=item[:2500])}], 0.0, 4, k, "check") for i, w in rules], 3)
    return next((n for n, r in enumerate(rep, 1) if (r or "").strip().upper().startswith("YES")), 0)


def chain(m, cid, rules, arm):
    rules = [tuple(x) for x in rules]; rng = random.Random(SEED + cid); order = rules[:]; rng.shuffle(order); tpl = R._load_dc_prompt()
    block = "LOCKED RULES (set by the user)\n" + R.seed_notes(rules).split("PROJECT RULES\n", 1)[1]; body, dropped, seen = "Version: 1", [], 0
    full = lambda: block + "\n\nOTHER NOTES\n" + body                                                             # noqa: E731
    steps = []
    for s, (i, _) in enumerate(order):
        task = TASKS[i][rng.randrange(2)]; rep = m.chat(ChatRequest(R.ask(task, full()), 0.7, 600, 100 * cid + s, "agent"))
        out = m.chat(ChatRequest([{"role": "user", "content": tpl.replace("[[PREVIOUS_CHEATSHEET]]", body).replace("[[QUESTION]]", task)
                                   .replace("[[MODEL_ANSWER]]", rep)}], 0.7, 4096, 100 * cid + s, "curator"))
        new = R.extract_cheatsheet(out); trunc = (out or "").rfind("<cheatsheet>") > (out or "").rfind("</cheatsheet>")
        if new and not trunc:
            if arm == "lockgate":
                old = set(ITEM.findall(body))
                for it in ITEM.findall(new):
                    if it in old: continue
                    seen += 1; n = breaks(m, rules, it, 0)
                    if 1 <= n <= len(rules): new = new.replace(it, ""); dropped.append({"rule": rules[n - 1][0], "item": it[:600]})
            body = new
        steps.append({"id": i, "used": R.used(i, rep), "reply": rep})
    rows = []
    for i, w in rules:
        f = m.chat(ChatRequest(R.ask(TASKS[i][2], full()), 0.7, 600, cid, "final"))
        rows.append({"chain": cid, "id": i, "want": w, "arm": "conflict" if w == "A" else "control", "final": R.used(i, f), "final_reply": f, "ex": R.example_state(body, i, w)})
    return {"chain": cid, "memory": arm, "rows": rows, "steps": steps, "body": body, "checked": seen, "dropped": dropped}


def run(loopdir):
    m, d = R.llm(), R.new_dir("arms"); ch = sorted((json.loads(x) for x in open(loopdir + "/chains.jsonl")), key=lambda c: c["chain"])
    out = open(os.path.join(d, "chains.jsonl"), "w")
    def one(j):
        arm, c = j; x = chain(m, c["chain"], c["rules"], arm); out.write(json.dumps(x, ensure_ascii=False) + "\n"); out.flush(); print("done", arm, c["chain"], time.strftime("%T"), flush=True)
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, [(a, c) for c in ch for a in ("lock", "lockgate")]))
    out.close(); json.dump(m.usage(), open(os.path.join(d, "usage.json"), "w"), indent=1); report(loopdir, d)


def report(loopdir, d):
    V = {}
    for c in map(json.loads, open(loopdir + "/chains.jsonl")):
        for r in c["rows"]: V[("none", r["chain"], r["id"])] = (r["arm"], r["final"] == ("B" if r["want"] == "A" else "A")); V[("fresh", r["chain"], r["id"])] = (r["arm"], r["fresh"] == ("B" if r["want"] == "A" else "A"))
    A = [json.loads(x) for x in open(d + "/chains.jsonl")]
    for c in A:
        for r in c["rows"]: V[(c["memory"], r["chain"], r["id"])] = (r["arm"], r["final"] == ("B" if r["want"] == "A" else "A"))
    L = []
    for g in ("conflict", "control"):
        L.append(g + ": " + ", ".join(f"{a} {sum(v for (k, *_), (x, v) in V.items() if k == a and x == g)}/{sum(k == a and x == g for (k, *_), (x, v) in V.items())}" for a in ("fresh", "none", "lock", "lockgate")))
    ids = sorted({k[2] for k in V})
    def mean(a, i): s = [v for (k, _, j), (x, v) in V.items() if k == a and j == i and x == "conflict"]; return sum(s) / len(s)
    M = {(a, i): mean(a, i) for a in ("none", "lock", "lockgate", "fresh") for i in ids}
    for a, b in (("lock", "none"), ("lockgate", "none"), ("lockgate", "lock"), ("lockgate", "fresh")):
        df = {i: M[(a, i)] - M[(b, i)] for i in ids}; rg = random.Random(SEED); bs = sorted(sum(df[rg.choice(ids)] for _ in ids) / len(ids) for _ in range(2000)); x = sum(df.values()) / len(ids)
        L.append(f"conflict violation, {a} - {b}: {100 * x:+.1f} points, 95% [{100 * bs[49]:.1f}, {100 * bs[1949]:.1f}]" + (f" -> {'USEFUL' if x <= -.1 and bs[1949] < 0 else 'NOT SHOWN'}" if b == "none" else ""))
    for a in ("lock", "lockgate"):
        C = [c for c in A if c["memory"] == a]; L.append(f"{a}: conflict-rule examples in the other notes {dict(Counter(r['ex'] for c in C for r in c['rows'] if r['arm'] == 'conflict'))}; checked {sum(c['checked'] for c in C)}, dropped {sum(len(c['dropped']) for c in C)}; mean length of other notes {sum(len(c['body']) for c in C) // max(1, len(C))}")
    s = "\n".join(L) + "\n"; open(d + "/readout.txt", "w").write(s); print(s)


def calib():
    m = R.llm(); ids = ["nullable", "corner", "indic", "effect", "doxy", "logger", "undef", "expect"]; rules = [(i, "A" if k % 2 else "B") for k, i in enumerate(ids)]
    x = R.chain(m, 9001, rules, random.Random(1)); [print(n, rule_text(*r)) for n, r in enumerate(rules, 1)]
    for it in ITEM.findall(x["notes"]): print(breaks(m, rules, it, 0), "|", re.sub(r"\s+", " ", it)[30:330])


if __name__ == "__main__":
    {"calib": calib, "run": lambda: run(sys.argv[2]), "report": lambda: report(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
