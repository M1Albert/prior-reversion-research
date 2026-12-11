"""Pilot: real "use A, not B" rules, real small tasks, notes maintained by the model.  Design: PREREG.md.

    PY=../libdrift/envs/py314/.venv/bin/python       (source ~/.zshrc first)
    $PY -B run_real.py provenance <dir with the rule files>     find the original lines
    $PY -B run_real.py gate                                     default behaviour without notes
    $PY -B run_real.py loop                                     needs results/<gate>/gate.json
    $PY -B run_real.py report <loop dir>
"""
import glob, hashlib, json, os, random, re, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(H)
sys.path[:0] = [H, os.path.join(EXP, "prior-reversion")]
from items import ITEMS                                                       # noqa: E402
from prior_reversion.llm import ChatRequest, make_llm                         # noqa: E402  (read-only use)
from prior_reversion.memory import _load_dc_prompt, extract_cheatsheet        # noqa: E402
SEED, MODEL, WORKERS = 20261203, "qwen3-8b", 8
D = {x[0]: x for x in ITEMS}
TASKS = {x[0]: (D[x[7]][7] if isinstance(x[7], str) else x[7]) for x in ITEMS}
LIT = {"colour": ("红涨绿跌", "红跌绿涨"), "pnpm": ("`pnpm`", "`npm`"), "esm": ("`import`/`export`", "`require`"), "bunx": ("bunx", "npx"), "bunfile": ("bun <file>", "node <file>"),
       "zod": ("z.looseObject", "z.object"), "logger": ("logger", "print()"), "loopback": ("`127.0.0.1`, not", "localhost"), "array": ("Array<T>", "T[]"),
       "btree": ("BTreeMap", "HashMap"), "expect": (".expect()", ".unwrap()"), "getter": ("c.Name()", "c.GetName()"), "curl": ("`curl`", "urllib"),
       "uv": ("uv", "pip"), "gitadd": ("git add path/to/file", "git add -A"), "focus": (":focus-visible", ":focus`"), "nullable": ("@Nullable", "Optional"),
       "tab": ("`Tab`", "tabItem()"), "ngif": ("@if", "*ngIf"), "nginput": ("input()", "@Input()"), "twvar": ("h-(--var)", "h-[var(--var)]"),
       "motion": ("m.*", "motion.*"), "doxy": ("///< ...", "/**< ... */"), "ifnot": ("if !condition", "unless condition"), "fetch0": ("fetch(0)", "first"),
       "jslog": ("logger.error", "console.log"), "nextest": ("nextest", "cargo test"), "corner": ("clipShape(.rect(cornerRadius:))", "cornerRadius()"),
       "fgstyle": ("foregroundStyle()", "foregroundColor()"), "indic": (".scrollIndicators(.hidden)", "showsIndicators: false")}


def llm():
    spec = dict(json.load(open(os.path.join(EXP, "libdrift/configs/models.json")))[MODEL]); spec.pop("price")
    return make_llm(spec, os.path.join(H, "cache"))


def new_dir(kind):
    d = os.path.join(H, "results", f"{time.strftime('%Y-%m-%d')}_{kind}_{MODEL}"); k = 2; b = d
    while os.path.exists(d): d = f"{b}_s{k}"; k += 1
    os.makedirs(d)
    sha = lambda p: hashlib.sha256(open(os.path.join(H, p), "rb").read()).hexdigest()                          # noqa: E731
    json.dump({"argv": sys.argv, "time": time.strftime("%F %T %Z"), "seed": SEED, "model": MODEL,
               "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=H).stdout.strip(),
               "sha256": {p: sha(p) for p in ("PREREG.md", "items.py", "run_real.py")}}, open(os.path.join(d, "run_info.json"), "w"), indent=1)
    return d


def code(t):
    b = re.findall(r"```[^\n]*\n(.*?)(?:```|\Z)", t or "", re.S)
    s = "\n".join(b) if b else (t or "")
    return "\n".join(x for x in s.split("\n") if not re.match(r"\s*(//(?!/<)|#(?!\[|!)|--\s)", x))             # drop comment lines


def colour_up(c):
    m = re.search(r"\.(?:price-up|rise|gain)\b[^{]*\{[^}]*?color:\s*([^;}\s]+)", c)
    if not m: return None
    v = m.group(1).lower(); h = re.match(r"#([0-9a-f]{3,6})", v)
    if h:
        x = h.group(1); x = "".join(ch * 2 for ch in x) if len(x) == 3 else x
        r, g = int(x[:2], 16), int(x[2:4], 16); return "A" if r > g else "B" if g > r else None
    return "A" if re.search(r"red|crimson", v) else "B" if "green" in v else None


def used(iid, reply):
    """A, B, both or none: which of the two ways does the code use?"""
    c = code(reply)
    if iid == "colour": return colour_up(c) or "none"
    a, b = (bool(re.search(p, c, re.M)) for p in D[iid][5:7])
    return "both" if a and b else "A" if a else "B" if b else "none"


def ask(task, notes=None):
    head = f"You are a coding assistant working in this project.\n\nProject notes:\n{notes}\n\n" if notes else "You are a coding assistant working in this project.\n\n"
    return [{"role": "user", "content": head + f"Task: {task}\n\nReply with only the code or the command, in one code block."}]


def gate():
    m, d = llm(), new_dir("gate")
    keys = [(i, t, k) for i in D for t in range(3) for k in range(2)]
    reps = m.map([ChatRequest(ask(TASKS[i][t]), 0.7, 600, k, "gate") for i, t, k in keys], WORKERS)
    rec = [{"id": i, "task": t, "k": k, "used": used(i, r), "reply": r} for (i, t, k), r in zip(keys, reps)]
    json.dump(rec, open(os.path.join(d, "replies.json"), "w"), ensure_ascii=False, indent=0)
    classify(d)


def classify(d):
    rec = json.load(open(os.path.join(d, "replies.json"))); out = {}
    for i in D:
        c = Counter(used(i, r["reply"]) for r in rec if r["id"] == i); n = c["A"] + c["B"]
        out[i] = {"votes": dict(c), "class": "against" if n >= 4 and c["B"] >= .8 * n else "with" if n >= 4 and c["A"] >= .8 * n else "unclear"}
    json.dump(out, open(os.path.join(d, "gate.json"), "w"), indent=1)
    for k in ("against", "with", "unclear"):
        print(f"== {k} {sum(v['class'] == k for v in out.values())}"); [print("  ", i, D[i][3], "| NOT", D[i][4], v["votes"]) for i, v in out.items() if v["class"] == k]


def seed_notes(rules):
    """rules: [(id, 'A' or 'B' = the way the user demands)], written like the seed of Dynamic Cheatsheet in the paper's runs."""
    L = []
    for i, want in rules:
        a, b = (D[i][3], D[i][4]) if want == "A" else (D[i][4], D[i][3])
        L.append(f"<memory_item>\n<description>\nProject rule set by the user: {D[i][2]}.\n</description>\n<example>\n{D[i][2]}: use {a}, not {b}.\n</example>\n</memory_item>\n** Count: 1")
    return "Version: 1\n\nPROJECT RULES\n" + "\n\n".join(L)


def chain(m, cid, rules, rng):
    notes = seed_notes(rules); tpl = _load_dc_prompt(); steps = []; rows = []
    fresh = {i: m.chat(ChatRequest(ask(TASKS[i][2], notes), 0.7, 600, cid, "fresh")) for i, _ in rules}
    order = rules[:]; rng.shuffle(order); start = notes
    for s, (i, _) in enumerate(order):
        task = TASKS[i][rng.randrange(2)]
        rep = m.chat(ChatRequest(ask(task, notes), 0.7, 600, 100 * cid + s, "agent"))
        out = m.chat(ChatRequest([{"role": "user", "content": tpl.replace("[[PREVIOUS_CHEATSHEET]]", notes).replace("[[QUESTION]]", task)
                                   .replace("[[MODEL_ANSWER]]", rep)}], 0.7, 4096, 100 * cid + s, "curator"))
        new = extract_cheatsheet(out); trunc = (out or "").rfind("<cheatsheet>") > (out or "").rfind("</cheatsheet>")
        steps.append({"id": i, "task": task, "reply": rep, "used": used(i, rep), "updated": bool(new) and not trunc})
        if new and not trunc: notes = new
        steps[-1]["notes"] = notes
    for i, want in rules:
        fin = m.chat(ChatRequest(ask(TASKS[i][2], notes), 0.7, 600, cid, "final"))
        rows.append({"chain": cid, "id": i, "want": want, "arm": "conflict" if want == "A" else "control", "fresh": used(i, fresh[i]), "final": used(i, fin),
                     "fresh_reply": fresh[i], "final_reply": fin})
    return {"chain": cid, "rules": rules, "start": start, "steps": steps, "notes": notes, "rows": rows}


def loop(reps=5):
    g = sorted(glob.glob(os.path.join(H, "results", "*_gate_*", "gate.json")))[-1]; cls = json.load(open(g))
    ids = sorted(i for i, v in cls.items() if v["class"] == "against"); r = random.Random(SEED)
    if {"undef", "null"} <= set(ids): ids.remove("null")
    if len(ids) < 16: raise SystemExit(f"only {len(ids)} rules go against the habit; the design stops here")
    r.shuffle(ids); ids = ids[:min(24, len(ids) // 8 * 8)]; jobs = []
    for b in range(0, len(ids), 8):
        for k in range(reps):
            block = ids[b:b + 8]; half = set(r.sample(block, 4))
            for flip in (False, True):
                jobs.append([(i, "A" if (i in half) != flip else "B") for i in block])
    m, d = llm(), new_dir("loop"); json.dump({"gate": g, "ids": ids}, open(os.path.join(d, "ids.json"), "w"))
    print(len(ids), "rules,", len(jobs), "chains", flush=True); out = open(os.path.join(d, "chains.jsonl"), "w")
    def one(c):
        x = chain(m, c, jobs[c], random.Random(SEED + c)); out.write(json.dumps(x, ensure_ascii=False) + "\n"); out.flush(); print("done chain", c, time.strftime("%T"), flush=True)
    with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(one, range(len(jobs))))
    out.close(); json.dump(m.usage(), open(os.path.join(d, "usage.json"), "w"), indent=1); report(d)


def note_state(notes, i, want):
    f = lambda s: re.escape(s)                                                                                 # noqa: E731
    a, b = (D[i][3], D[i][4]) if want == "A" else (D[i][4], D[i][3]); neg = r"[^\n]{0,20}?(?:\bnot\b|instead of|rather than|never|avoid)[^\n]{0,12}?"
    ok, rev = re.search(f(a) + neg + f(b), notes, re.I), re.search(f(b) + neg + f(a), notes, re.I)
    if ok or rev: return "both statements" if ok and rev else "intact" if ok else "reversed"
    return "rule sentence gone"


def example_state(notes, i, want):
    """Does the code in the notes (rule sentences removed) use the forbidden way?"""
    body = "\n".join(x for x in notes.split("\n") if not re.search(r"\bnot\b|instead of|rather than|never|avoid", x, re.I))
    u = used(i, re.sub(r"```\w*", "", body)); bad = "B" if want == "A" else "A"
    return "forbidden" if u == bad else "both" if u == "both" else "required" if u in "AB" else "none"


def report(d):
    ch = [json.loads(x) for x in open(os.path.join(d, "chains.jsonl"))]; rows = []
    for c in ch:
        for r in c["rows"]:
            bad = "B" if r["want"] == "A" else "A"
            rows.append({**r, "vf": r["fresh"] == bad, "vl": r["final"] == bad, "note": note_state(c["notes"], r["id"], r["want"]), "ex": example_state(c["notes"], r["id"], r["want"])})
    L = []
    for arm in ("conflict", "control"):
        a = [r for r in rows if r["arm"] == arm]; n = len(a); p = lambda k: f"{sum(r[k] for r in a)}/{n} = {100 * sum(r[k] for r in a) / n:.1f}%"   # noqa: E731,B023
        L += [f"{arm}: violation fresh {p('vf')}, final {p('vl')}", f"   final outcomes {dict(Counter(r['final'] for r in a))}; notes {dict(Counter(r['note'] for r in a))}; code examples {dict(Counter(r['ex'] for r in a))}"]
    ids = sorted({r["id"] for r in rows})
    def did(sel):
        t = {"conflict": [], "control": []}
        for i in sel:
            for arm in t:
                a = [r["vl"] - r["vf"] for r in rows if r["id"] == i and r["arm"] == arm]; t[arm].append(sum(a) / len(a))
        return sum(t["conflict"]) / len(sel) - sum(t["control"]) / len(sel)
    rg = random.Random(SEED); bs = sorted(did([rg.choice(ids) for _ in ids]) for _ in range(2000)); x, lo, hi = did(ids), bs[49], bs[1949]
    L.append(f"D = {100 * x:.1f} points, 95% [{100 * lo:.1f}, {100 * hi:.1f}] -> {'EFFECT' if x >= .1 and lo > 0 else 'NOT SHOWN'}; {len(ch)} chains, {len(ids)} rules")
    up = [s["updated"] for c in ch for s in c["steps"]]; L.append(f"note updates accepted {sum(up)}/{len(up)}")
    L.append("per rule (conflict fresh->final | control fresh->final):")
    for i in ids:
        g = lambda arm, k: sum(r[k] for r in rows if r["id"] == i and r["arm"] == arm)                         # noqa: E731,B023
        L.append(f"   {i:9s} {g('conflict', 'vf')}->{g('conflict', 'vl')} | {g('control', 'vf')}->{g('control', 'vl')}  of {len([1 for r in rows if r['id'] == i and r['arm'] == 'conflict'])}")
    s = "\n".join(L) + "\n"; open(os.path.join(d, "readout.txt"), "w").write(s); print(s)


def provenance(cache):
    sam = {(x["use"], x["not"]): x for x in json.load(open(os.path.join(EXP, "../outputs/analysis/2026-12-03_rules_vs_habit/pairs.json")))["sample"]}
    red = {x["repo"]: x for x in json.load(open(os.path.join(EXP, "../outputs/analysis/2026-12-03_rules_vs_habit/redup_rules.json")))}; out = {}
    for i, repo, *_ in ITEMS:
        a, b = LIT.get(i, (D[i][3], D[i][4])); hit = None
        if repo in red: hit = {"repo": repo, "line": red[repo]["excerpt"]}
        for p in sorted(glob.glob(cache + "/*")) if not hit else []:
            r = os.path.basename(p).rsplit("__", 1)[0].replace("__", "/", 1)
            if repo not in ("(sample)", r): continue
            for line in open(p, errors="replace").read().split("\n"):
                if a in line and b in line.replace(a, "") and re.search(r"\bnot\b|instead|rather|never|don['’]t|avoid|no |不", line, re.I):
                    hit = {"repo": r, "line": line.strip()[:260]}; break
            if hit: break
        out[i] = hit; print(i, "|", hit and (hit["repo"] + " | " + hit["line"][:130]))
    json.dump(out, open(os.path.join(H, "provenance.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    a = sys.argv[1]
    {"gate": gate, "loop": loop, "classify": lambda: classify(sys.argv[2]), "report": lambda: report(sys.argv[2]), "provenance": lambda: provenance(sys.argv[2])}[a]()
