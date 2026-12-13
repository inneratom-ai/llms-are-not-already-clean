#!/usr/bin/env python3
"""Rescore "LLMs Are Not Already Clean, Part 2" from the released labels. No model calls.

    python3 score_part2.py [--data DIR] [--boot 2000] [--json results.json] [--check-prompts]

Needs Python 3.8+ and numpy only. Reads the labels_*.jsonl.gz, detection.jsonl.gz, judgements.jsonl.gz and second_look.jsonl.gz
files in DIR (default: this script's folder) and prints each recomputed number beside the value printed in the paper.

Every category is recomputed here from the labeller's raw structured output with the registered rule (category() below) and
checked against the category stored in the record. Bootstrap intervals use the study's own resampling scheme, seeds and record
order (the field key_order), so they match the paper's to the printed digit, except where the notes printed at the end say why
they cannot.

--check-prompts rebuilds every label prompt from prompts/labeller.txt and the record's contexts and checks its sha256.
"""
import argparse, glob, gzip, hashlib, json, os, sys, zlib
from collections import Counter, defaultdict
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MULTI = ("two_or_more_unrelated", "two_related")


# ============================================================================ the registered category rule
def category(lab, n, k_unrel=2):
    """In order: not understood (coherence "none", or more than half the contexts "unclear"); one main job (the largest job holds
    more than half the contexts and no job marked unrelated holds k_unrel or more); two or more unrelated jobs (a job marked
    unrelated holds k_unrel or more); two related jobs (a further job marked related holds 2 or more); otherwise not understood.
    The registered rule is k_unrel = 2. Returns (category, share of contexts in the largest job)."""
    a = lab["assign"]; cnt = Counter(x for x in a if x != "unclear"); unclear = sum(1 for x in a if x == "unclear")
    largest = max(cnt.values()) if cnt else 0; m = largest / n
    rel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "related"]
    unrel = [j for j, jb in enumerate(lab["jobs"], 1) if jb["relation"] == "unrelated"]
    if lab["coherence"] == "none" or unclear > n / 2:
        return "not_understood", m
    if largest > n / 2 and not any(cnt.get(j, 0) >= k_unrel for j in unrel):
        return "one_main_job", m
    if any(cnt.get(j, 0) >= k_unrel for j in unrel):
        return "two_or_more_unrelated", m
    if any(cnt.get(j, 0) >= 2 for j in rel):
        return "two_related", m
    return "not_understood", m


def usable(lab):
    return lab is not None and lab.get("coherence") in ("coherent", "partial")


def distinct(v):
    return v in ("related_distinct", "unrelated")


# ============================================================================ helpers
def seed(name, base=4000):
    return [base, zlib.crc32(name.encode())]


def pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)] if x.size else x
    return float(np.percentile(x, q)) if len(x) else None


def ci(x):
    return [pct(x, 2.5), pct(x, 97.5)]


def cohen_kappa(a, b):
    a = np.asarray(a, int); b = np.asarray(b, int)
    po = float((a == b).mean()); pa = a.mean(); pb = b.mean(); pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def fleiss(rows):
    X = np.array(rows, float); n = X.shape[1]; p1 = X.mean()
    P = (X.sum(1) * (X.sum(1) - 1) + (n - X.sum(1)) * (n - X.sum(1) - 1)) / (n * (n - 1)); pe = p1 ** 2 + (1 - p1) ** 2
    return float((P.mean() - pe) / (1 - pe))


def rogan_gladen(p_obs_pos, se, sp):
    if se + sp - 1 <= 0:
        return None
    return float(min(1.0, max(0.0, (p_obs_pos + sp - 1) / (se + sp - 1))))


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); xc = x - x.mean(); return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


# ============================================================================ loading
class Data:
    def __init__(self, d):
        self.dir = d; self.labels = []; self.by_id = {}
        for f in sorted(glob.glob(os.path.join(d, "labels_*.jsonl.gz"))):
            self.labels += read_gz(f)
        refs = [r for r in self.labels if r.get("reused_label")]
        for r in self.labels:
            if not r.get("reused_label") and r.get("labeller") == "claude-opus-5-5":
                self.by_id[r["set_id"]] = r
        self.mismatch = 0; self.n_checked = 0
        for r in self.labels:  # recompute every category from the raw output
            if r.get("reused_label"):
                continue
            c = category(r["output"], r["n"])[0] if r.get("valid") else None
            self.n_checked += 1; self.mismatch += c != r.get("category"); r["_cat"] = c
        for r in refs:  # reused labels resolve to the record they point to
            src = self.by_id[r["set_id"]]; r["_cat"] = src["_cat"]; r["_src"] = src; r["n"] = src["n"]
        self.study = defaultdict(list)
        for r in self.labels:
            self.study[(r["study_code"], r.get("labeller", "claude-opus-5-5"))].append(r)
        for v in self.study.values():
            v.sort(key=lambda r: r["key_order"])
        self.detection = read_gz(os.path.join(d, "detection.jsonl.gz"))
        self.judgements = read_gz(os.path.join(d, "judgements.jsonl.gz"))
        self.second = read_gz(os.path.join(d, "second_look.jsonl.gz"))

    def recs(self, code, labeller="claude-opus-5-5"):
        return self.study[(code, labeller)]


def check_prompts(D):
    T = open(os.path.join(D.dir, "prompts", "labeller.txt"), encoding="utf-8").read()
    tsha = hashlib.sha256(T.encode()).hexdigest(); bad = 0; n = 0
    for r in D.labels:
        if r.get("reused_label"):
            continue
        p = T + f"\n=== Set 1 of 1 (set_id: {r['set_id']}, {len(r['contexts'])} excerpts)\n" + "".join(f"{i}. {c['text']}\n" for i, c in enumerate(r["contexts"], 1))
        n += 1; bad += hashlib.sha256(p.encode()).hexdigest() != r["prompt_sha256"] or r["prompt_template_sha256"] != tsha
    return n, bad


# ============================================================================ Section 2: the Qwen3-32B replication (study 3g)
def g_share(poles):
    by = defaultdict(list)
    for b, x in poles:
        by[b].append(x)
    return float(np.mean([np.mean(v) for v in by.values()])) if by else None


def neuron_boot(neurons, stat, B, name):
    by = defaultdict(list)
    for n in neurons:
        by[n["bin"]].append(n)
    rng = np.random.default_rng(seed(name)); out = []
    for _ in range(B):
        r = []
        for b in sorted(by):
            g = by[b]; r += [g[i] for i in rng.integers(0, len(g), len(g))]
        v = stat(r)
        if v is not None:
            out.append(v)
    return np.array(out)


def score_3g(D, B):
    arm = defaultdict(list); retest = {}; allr = []
    for rec in D.recs("3g") + D.recs("3e"):  # the builder's item order (key_order); 3e items fall in arms of their own
        if rec["_cat"] is None:
            continue
        parts = rec["set_name"].split("/"); model = parts[1]
        x = dict(item=rec["set_id"], model=model, arm=rec["arm"], col=int(parts[2][1:]) if parts[2].startswith("c") else -1,
                 category=rec["_cat"], m=category(rec["output"], rec["n"])[1], set=rec["set_name"], bin=rec.get("depth_bin") or 0, rec=rec)
        allr.append(x)
        role = rec.get("role", "main")
        if role != "main":
            if role == "retest":
                retest.setdefault(rec["set_name"], {})["retest"] = x
        else:
            arm[(model, rec["arm"])].append(x); retest.setdefault(rec["set_name"], {})["orig"] = x
    share = lambda rs: float(np.mean([x["category"] == "one_main_job" for x in rs])) if rs else None
    multi = lambda rs: float(np.mean([x["category"] in MULTI for x in rs])) if rs else None

    def neurons_of(rs):
        by = {}
        for x in rs:
            by.setdefault(x["col"], dict(bin=x["bin"], poles=[]))["poles"].append(x["category"] == "one_main_job")
        return list(by.values())
    stat = lambda ns: g_share([(n["bin"], p) for n in ns for p in n["poles"]])
    out = {}
    for role, model, armA, armC2b, armC4 in (("primary", "Qwen3-32B", "A", "C2b", "C4"), ("C3prime", "Qwen3-4B-Base", "A", "C2b", "C4"),
                                              ("C3", "OLMo-7B-0724-hf", "A", "C2b", "C4"), ("half_max", "Qwen3-32B", "Ahalf", "C2bhalf", "C4half")):
        tag = model if armA == "A" else f"{model}/{armA}"
        A = arm[(model, armA)]; C2b = arm[(model, armC2b)]; C0 = arm[(model, "C0")]; C1 = arm[(model, "C1")]
        c4 = arm[("randinit-Qwen3-4B-Base", armC4)]; c4n = neurons_of(c4)
        ns = neurons_of(A); p = stat(ns); bs = neuron_boot(ns, stat, B, f"3g/{tag}")
        r = dict(n_poles=len(A), n_neurons=len(ns), share=p, ci95=ci(bs), counts=dict(Counter(x["category"] for x in A)),
                 per_bin={b: share([x for x in A if x["bin"] == b]) for b in (0, 1, 2)}, unweighted=share(A),
                 C2b_multi=multi(C2b), C2b_one=share(C2b), C2b_n=len(C2b), C0_one=share(C0), C1_one=share(C1), C4_one=share(c4), C4_n=len(c4),
                 all_poles_share=sum(x["category"] == "one_main_job" for x in A) / (2 * len(ns)))
        rng_c4 = np.random.default_rng(seed(f"3g/{tag}/minusC4")); bt = neuron_boot(ns, stat, B, f"3g/{tag}/minusC4/trained")
        c4s = np.array([np.mean([q for n in [c4n[i] for i in rng_c4.integers(0, len(c4n), len(c4n))] for q in n["poles"]]) for _ in range(len(bt))])
        r["trained_minus_C4"] = dict(point=p - share(c4), ci95=ci(bt - c4s))
        tr = [(v["orig"]["category"] == "one_main_job", v["retest"]["category"] == "one_main_job") for v in retest.values()
              if "orig" in v and "retest" in v and v["orig"]["model"] == model and v["orig"]["arm"] == "A"]
        if tr:
            rng_k = np.random.default_rng(seed(f"3g/{tag}/kappa")); ks = []
            for _ in range(B):
                ix = rng_k.integers(0, len(tr), len(tr)); kk = cohen_kappa([tr[i][0] for i in ix], [tr[i][1] for i in ix])
                if kk is not None:
                    ks.append(kk)
            r["retest"] = dict(n=len(tr), agreement=float(np.mean([a == b for a, b in tr])), kappa=cohen_kappa([a for a, _ in tr], [b for _, b in tr]), ci95=ci(ks))
        if C2b and C0:
            se, sp = float(np.mean([x["category"] != "one_main_job" for x in C2b])), share(C0)
            adj = rogan_gladen(1 - p, se, sp); rng_rg = np.random.default_rng(seed(f"3g/{tag}/RG")); vals = []
            for v in neuron_boot(ns, stat, B, f"3g/{tag}/RG/p"):
                c2s = [C2b[i] for i in rng_rg.integers(0, len(C2b), len(C2b))]; c0s = [C0[i] for i in rng_rg.integers(0, len(C0), len(C0))]
                a_ = rogan_gladen(1 - v, float(np.mean([x["category"] != "one_main_job" for x in c2s])), share(c0s))
                if a_ is not None:
                    vals.append(1 - a_)
            r["rogan_gladen"] = dict(point=1 - adj, ci95=ci(vals), sensitivity=se, specificity=sp)
        out[role] = r
    out["_arm"] = arm; out["_all"] = allr
    return out


def by_neuron(recs):
    d = defaultdict(list)
    for r in recs:
        d[(r["model"], r["col"])].append(r)
    return list(d.values())


def boot_groups(groups, stat, B, s):
    rng = np.random.default_rng(s); out = []
    for _ in range(B):
        v = stat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if v is not None:
            out.append(v)
    return np.array(out)


def claim_B(arm, B):
    """Addendum 3n item 4: the two-or-more-unrelated share, equal weight per depth third, against single-token sets."""
    out = {}
    C0 = arm[("Qwen3-32B", "C0")]
    for tag, A in (("half_max", "Ahalf"), ("registered", "A")):
        R = arm[("Qwen3-32B", A)]; G = by_neuron(R)

        def share(gs):
            d = defaultdict(list)
            for g in gs:
                for r in g:
                    d[r["bin"]].append(r["category"] == "two_or_more_unrelated")
            return float(np.mean([np.mean(v) for v in d.values()]))
        bs = boot_groups(G, share, B, [4400, len(A)])
        c0u = lambda rs: float(np.mean([r["category"] == "two_or_more_unrelated" for r in rs]))
        rng = np.random.default_rng([4401, len(A)]); dd = [v - c0u([C0[i] for i in rng.integers(0, len(C0), len(C0))]) for v in boot_groups(G, share, B, [4402, len(A)])]
        out[tag] = dict(unrelated=share(G), ci95=ci(bs), C0_unrelated=c0u(C0), minus_C0_ci95=ci(dd))
    return out


def review_boot(by, stat, s, B=4000):
    """the descriptive re-analyses' bootstrap: neurons resampled with all their poles, unweighted, 4,000 resamples."""
    ks = list(by); rng = np.random.default_rng(s)
    pt = stat([x for k in ks for x in by[k]])
    bs = [stat([x for i in rng.integers(0, len(ks), len(ks)) for x in by[ks[i]]]) for _ in range(B)]
    return float(pt), ci(bs)


def descriptive_3g(D):
    rows = lambda a: [r for r in D.recs("3g") if r["set_name"].startswith("3g/Qwen3-32B/") and r["arm"] == a and r["copy"] == 0
                      and r.get("role") == "main" and r["valid"]]
    A = rows("A"); out = {}
    byA = defaultdict(list)
    for r in A:
        byA[r["set_name"].split("/")[2]].append(r["_cat"])
    for c in ("one_main_job", "two_related", "two_or_more_unrelated", "not_understood"):
        out[c] = review_boot(byA, lambda v, c=c: np.mean([x == c for x in v]), 21)
    uk = {}
    for k in range(2, 7):
        e = {}
        for a in ("A", "C0", "C2b"):
            by = defaultdict(list)
            for r in rows(a):
                by[r["set_name"].split("/")[2]].append(category(r["output"], r["n"], k)[0] == "one_main_job")
            e[a] = review_boot(by, np.mean, 30 + k)
        uk[k] = e
    out["unrelated_k"] = uk
    by = defaultdict(list)
    for r in A:
        by[r["set_name"].split("/")[2]].append(category(r["output"], r["n"])[1] > 0.5)
    out["largest_over_half"] = review_boot(by, np.mean, 41)
    out["one_or_two_related"] = review_boot({k: [x in ("one_main_job", "two_related") for x in v] for k, v in byA.items()}, np.mean, 42)
    return out


def three_labels(D):
    by = defaultdict(dict)
    for r in D.recs("3g"):
        if r["model"] == "Qwen/Qwen3-32B" and r["arm"] == "A" and r["valid"]:
            by[r["set_name"]][r["copy"]] = r["_cat"] == "one_main_job"
    three = [[v[0], v[1], v[2]] for v in by.values() if all(k in v for k in (0, 1, 2))]
    return dict(n=len(three), at_least_one=float(np.mean([any(t) for t in three])), all_three=float(np.mean([all(t) for t in three])), fleiss=fleiss(three))


def second_look(D, arm, B):
    sec = {c["label_set_id"]: c["output"]["reconciled"] for c in D.second if c["valid"]}
    out = {}
    real = [r for r in arm[("Qwen3-32B", "A")] if r["category"] in MULTI and r["item"] in sec]
    mix = [r for r in arm[("Qwen3-32B", "C2b")] if r["category"] in MULTI and r["item"] in sec]
    rec = lambda rs: float(np.mean([sec[r["item"]] == "yes" for r in rs]))
    G = by_neuron(real); rng = np.random.default_rng([4100, len("registered")]); ds = []
    for _ in range(B):
        g = [G[i] for i in rng.integers(0, len(G), len(G))]; m_ = [mix[i] for i in rng.integers(0, len(mix), len(mix))]
        ds.append(rec([x for gg in g for x in gg]) - rec(m_))
    allA = arm[("Qwen3-32B", "A")]; n = len(allA)
    one = sum(r["category"] == "one_main_job" for r in allA) / n; rec_n = sum(sec[r["item"]] == "yes" for r in real) / n
    out = dict(n_real=len(real), n_C2b=len(mix), reconciled_real=rec(real), reconciled_C2b=rec(mix), difference=rec(real) - rec(mix), ci95=ci(ds),
               one_job_unweighted=one, one_job_counting_reconciled=one + rec_n)
    return out


def fable(D):
    opus = {r["set_id"]: r["_cat"] for r in D.recs("3g") + D.recs("3e")}
    ct = Counter()
    for r in D.recs("3g", "claude-fable-5-2") + D.recs("3e", "claude-fable-5-2"):
        ct[(opus[r["set_id"]], r["_cat"])] += 1
    pr = []
    for (o, f), v in ct.items():
        pr += [(o == "one_main_job", f == "one_main_job")] * v
    a = np.array(pr, int); b_ = int(((a[:, 0] == 1) & (a[:, 1] == 0)).sum()); c_ = int(((a[:, 0] == 0) & (a[:, 1] == 1)).sum()); nd = b_ + c_
    p = min(1.0, 2 * sum(comb(nd, i) for i in range(min(b_, c_) + 1)) / 2 ** nd)
    rng = np.random.default_rng(51); ds = [(lambda s: s[:, 1].mean() - s[:, 0].mean())(a[rng.integers(0, len(a), len(a))]) for _ in range(4000)]
    rel = sum(v for (o, f), v in ct.items() if {o, f} == {"one_main_job", "two_related"})
    return dict(n=len(a), opus=float(a[:, 0].mean()), fable=float(a[:, 1].mean()), diff=float(a[:, 1].mean() - a[:, 0].mean()), ci95=ci(ds),
                opus_only=b_, fable_only=c_, one_vs_related=rel, agree=float((a[:, 0] == a[:, 1]).mean()), kappa=cohen_kappa(a[:, 0], a[:, 1]), mcnemar_p=p)


def neurons_3p(D, B):
    """Addendum 3p item 1: a neuron counts if both its registered-cut poles are one main job and the judge does not call the two
    labels unrelated; beside it, the pole-level share on the same neurons. Neuron bootstrap 95 %."""
    cat = {r["set_id"]: r["_cat"] for r in D.recs("3g")}
    out = {}
    for k, (short, repo) in enumerate((("Qwen3-32B", "Qwen/Qwen3-32B"), ("OLMo-7B-0724-hf", "allenai/OLMo-7B-0724-hf"), ("Qwen3-4B-Base", "Qwen/Qwen3-4B-Base"))):
        rows = []
        for j in D.judgements:
            if not j["study"].startswith("neuron_level") or j["model"] != repo or not j["valid"] or cat.get(j["a_set_id"]) is None or cat.get(j["b_set_id"]) is None:
                continue
            ca, cb = cat[j["a_set_id"]] == "one_main_job", cat[j["b_set_id"]] == "one_main_job"; v = j["output"]["verdict"]
            rows.append((ca and cb and v != "unrelated", v == "unrelated", (ca + cb) / 2))
        bs = boot_groups(rows, lambda rs: float(np.mean([r[0] for r in rs])), B, [4300, k])
        out[short] = dict(n_neurons=len(rows), neuron_share=float(np.mean([r[0] for r in rows])), ci95=ci(bs),
                          pole_share_same_neurons=float(np.mean([r[2] for r in rows])), unrelated=float(np.mean([r[1] for r in rows])))
    return out


# ============================================================================ Section 3: detection (D6)
def detection(D):
    acc = {}
    for d in D.detection:
        if d["study"] == "replication" and d["valid"]:
            acc[(d["label_set_name"], d["arm"])] = d["accuracy"]
    out = {}
    for a, s in (("random_text", 11), ("same_token", 11), ("shuffled", 11)):
        by = defaultdict(list)
        for (sn, aa), v in acc.items():
            if aa == a:
                by[sn.split("/")[2]].append(v)
        m, iv = review_boot(by, np.mean, s); out[a] = dict(n_poles=sum(len(v) for v in by.values()), mean_by_pole=m, ci95=iv)
        calls = [d["accuracy"] for d in D.detection if d["study"] == "replication" and d["valid"] and d["arm"] == a]
        out[a].update(n=len(calls), mean=float(np.mean(calls)))  # the registered figure: the mean over calls (Addendum 3n item 6)
    pairs = defaultdict(list)
    for (sn, aa), v in acc.items():
        if aa == "random_text" and (sn, "same_token") in acc:
            pairs[sn.split("/")[2]].append((v, acc[(sn, "same_token")]))
    dm, div = review_boot({k: [a - b for a, b in v] for k, v in pairs.items()}, np.mean, 12)
    out["paired"] = dict(n=sum(len(v) for v in pairs.values()), random_text=float(np.mean([a for v in pairs.values() for a, _ in v])),
                         same_token=float(np.mean([b for v in pairs.values() for _, b in v])), drop=dm, ci95=div)
    byc = defaultdict(list); val = []
    for d in D.detection:
        if d["study"] == "replication" and d["valid"]:
            byc[(d["arm"], d.get("label_category"))].append(d["accuracy"])
            if d["arm"] == "same_token" and d.get("label_category") == "one_main_job":
                val.append(d["correct"] >= 15)
    out["one_job"] = {a: float(np.mean(byc[(a, "one_main_job")])) for a in ("random_text", "same_token")}
    out["validated_share"] = float(np.mean(val))
    return out


# ============================================================================ Table 1 rows 4-5 and the Qwen3.6 comparison (study 3e)
def score_3e(D, B):
    arms = defaultdict(list)
    for r in sorted(D.recs("3e"), key=lambda r: r["key_order"]):
        if r.get("role") == "main" and r["_cat"] is not None and r["arm"] in ("G2", "G4", "G4frac"):
            arms[r["arm"]].append((r["_cat"] == "one_main_job", r["depth_bin"]))
    out = {}
    for a, recs in sorted(arms.items()):
        x = np.array([o for o, _ in recs], float); rng = np.random.default_rng([4900, len(a)])
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
        by = {}
        for o, b in recs:
            by.setdefault(int(b), []).append(float(o))
        rng = np.random.default_rng([4901, len(a)])
        bb = [np.mean([np.mean(np.asarray(z)[rng.integers(0, len(z), len(z))]) for z in by.values()]) for _ in range(B)]
        out[a] = dict(n=len(x), share=float(x.mean()), ci95=ci(bs), eqbin=float(np.mean([np.mean(z) for z in by.values()])), eqbin_ci95=ci(bb))
    a = np.array([o for o, _ in arms["G2"]], float)
    for tag in ("G4", "G4frac"):
        b = np.array([o for o, _ in arms[tag]], float); rng = np.random.default_rng([4800, len(tag)])
        bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(B)]
        out[f"G2_minus_{tag}"] = dict(point=float(a.mean() - b.mean()), ci95=ci(bs))
    return out


# ============================================================================ Table 2 and the window test (study 3u)
PARAMS = {"Qwen/Qwen3-0.6B-Base": 440467456, "Qwen/Qwen3-1.7B-Base": 1409410048, "Qwen/Qwen3-4B-Base": 3633511936, "Qwen/Qwen3-8B-Base": 6946075648,
          "Qwen/Qwen3-14B-Base": 13212482560, "Qwen/Qwen3-14B": 13212482560, "Qwen/Qwen3-32B": 31206298624,
          "ibm-granite/granite-3.0-1b-a400m-base": 1284293632, "ibm-granite/granite-3.0-3b-a800m-base": 3223291392,
          "ibm-granite/granite-3.0-2b-base": 2432862208, "ibm-granite/granite-3.0-8b-base": 7969509376,
          "google/gemma-3-270m": 100326016, "google/gemma-3-1b-pt": 697896064, "google/gemma-3-4b-pt": 3209010688,
          "google/gemma-3-12b-pt": 10759155456, "google/gemma-3-27b-pt": 25599716096}  # non-embedding parameters
LADDER = ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base"]
IND = {"one": lambda c: c == "one_main_job", "multi": lambda c: c in MULTI, "nu": lambda c: c == "not_understood"}


def score_3u(D, B):
    sets = {}
    for r in D.recs("3u"):
        model = r["_src"]["model"] if r.get("reused_label") else r.get("model")
        s = sets.setdefault(r["set_name"], dict(model=model, arm=r["arm"], dbin=r.get("depth_bin"), fam=r.get("family"), cat={}))
        if r["_cat"] is not None:
            s["cat"][r["window"]] = r["_cat"]

    def vals(m, what):
        by = defaultdict(list)
        for s in sets.values():
            if s["model"] != m or s["arm"] != "A":
                continue
            if what[0] == "level":
                c = s["cat"].get("60/8")
                if c is not None:
                    by[s["dbin"]].append(float(IND[what[1]](c)))
            else:
                a, b = s["cat"].get("60/8"), s["cat"].get("8/8")
                if a is not None and b is not None:
                    by[s["dbin"]].append(float(IND[what[1]](a)) - float(IND[what[1]](b)))
        return {b: np.array(v) for b, v in by.items() if len(v)}

    def model_stat(v, name):
        rng = np.random.default_rng(seed(name)); pt = float(np.mean([x.mean() for x in v.values()])); bs = np.zeros(B)
        for b in sorted(v):
            x = v[b]; bs += x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        return pt, bs / len(v)
    M = {}
    for m in sorted({s["model"] for s in sets.values() if s["arm"] == "A"}):
        M[m] = {nm: model_stat(vals(m, w), f"3u/{m}/{nm}") for nm, w in (("one_6008", ("level", "one")), ("multi_change", ("change", "multi")),
                                                                        ("one_change", ("change", "one")))}
        M[m]["n"] = sum(1 for s in sets.values() if s["model"] == m and s["arm"] == "A")
    x = np.log10([PARAMS[m] for m in LADDER]); y = [M[m]["one_6008"][0] for m in LADDER]; Y = np.stack([M[m]["one_6008"][1] for m in LADDER], 1)
    s1 = dict(slope=slope(x, y), ci95=ci([slope(x, Y[i]) for i in range(B)]),
              loo=[slope(np.delete(x, j), np.delete(np.array(y), j)) for j in range(5)])
    fams = {"qwen3": LADDER + ["Qwen/Qwen3-14B"], "granite": ["ibm-granite/granite-3.0-1b-a400m-base", "ibm-granite/granite-3.0-3b-a800m-base",
                                                             "ibm-granite/granite-3.0-2b-base", "ibm-granite/granite-3.0-8b-base"]}
    s0 = {}
    for f, ms in fams.items():
        for nm in ("multi_change", "one_change"):
            s0[(f, nm)] = (float(np.mean([M[m][nm][0] for m in ms])), ci(np.mean([M[m][nm][1] for m in ms], 0)))
    g = ("ibm-granite/granite-3.0-3b-a800m-base", "ibm-granite/granite-3.0-1b-a400m-base")
    s3 = (M[g[0]]["one_6008"][0] - M[g[1]]["one_6008"][0], ci(M[g[0]]["one_6008"][1] - M[g[1]]["one_6008"][1]))
    post = (M["Qwen/Qwen3-14B"]["one_6008"][0] - M["Qwen/Qwen3-14B-Base"]["one_6008"][0], ci(M["Qwen/Qwen3-14B"]["one_6008"][1] - M["Qwen/Qwen3-14B-Base"]["one_6008"][1]))
    return dict(models={m: dict(n=v["n"], share=v["one_6008"][0], ci95=ci(v["one_6008"][1])) for m, v in M.items()}, S1=s1, S0=s0, granite_moe=s3, post_minus_base=post)


# ============================================================================ Tables 3 and 7 (studies 3w, 3x, 3xs)
def depth_tables(D, B):
    out = {}
    for code in ("3w", "3x", "3xs"):
        sets = {}
        for r in D.recs(code):
            sets[r["set_name"]] = dict(model=r.get("model"), arm=r["arm"], dbin=r.get("depth_bin"), cat=r["_cat"])
        models = sorted({s["model"] for s in sets.values() if s["arm"] == "A"})
        for m in models:
            V = defaultdict(list)
            for s in sets.values():
                if s["model"] == m and s["arm"] == "A" and s["cat"] is not None:
                    V[s["dbin"]].append(float(s["cat"] == "one_main_job"))
            T = {}
            for b in (0, 1, 2):
                v = np.array(V.get(b, []))
                if len(v):
                    rng = np.random.default_rng(seed(f"{code}/{m}/one/t{b}")); T[b] = (float(v.mean()), v[rng.integers(0, len(v), (B, len(v)))].mean(1))
                else:
                    T[b] = (None, np.full(B, np.nan))
            n = sum(1 for s in sets.values() if s["model"] == m and s["arm"] == "A")
            out[m] = dict(code=code, n=n, thirds=[T[b][0] for b in (0, 1, 2)], D=T[2][0] - T[0][0], D_boot=T[2][1] - T[0][1])
    fp = ["google/gemma-3-270m", "google/gemma-3-1b-pt", "google/gemma-3-4b-pt", "google/gemma-3-12b-pt"]
    avg = (float(np.mean([out[m]["D"] for m in fp])), ci(np.mean([out[m]["D_boot"] for m in fp], 0)))
    x = np.log10([PARAMS[m] for m in fp]); Y = np.stack([out[m]["D_boot"] for m in fp], 1)
    h2 = (slope(x, [out[m]["D"] for m in fp]), ci([slope(x, Y[i]) for i in range(B)]))
    a, b = out["allenai/OLMoE-1B-7B-0924"], out["allenai/OLMo-7B-0724-hf"]
    c = (a["D"] - b["D"], ci(a["D_boot"] - b["D_boot"]))
    e1, e2 = out["allenai/StdMoE_1b14b_130B"], out["allenai/StdMoE_1b4b_130B"]
    ec = (e1["D"] - e2["D"], ci(e1["D_boot"] - e2["D_boot"]))
    return dict(models=out, gemma_average=avg, gemma_slope=h2, olmoe_minus_olmo=c, stdmoe_difference=ec)


# ============================================================================ Table 5 (study 3y)
def score_3y(D, B):
    rows = D.recs("3y"); by = {}; meta = {}
    for phase in (("R", "M"), None):
        for r in rows:
            if (phase is not None and r["arm"] not in phase) or (phase is None and r["arm"] in ("R", "M")):
                continue
            key = (r["model"], r["neuron_col"])
            mt = meta.setdefault(key, dict(layer=r["layer"], cluster=""))
            if r.get("kmeans_group"):
                mt["cluster"] = r["kmeans_group"]
            if not mt["cluster"]:
                mt["cluster"] = f"{r['model']}|{r['layer']}|{r['neuron_col']}"
            if not r["arm"].startswith("C2b") and r["_cat"] is not None:
                by.setdefault(key, {})[r["arm"]] = r["_cat"]

    def boot_layers(v, lay, name):
        v = np.asarray(v, float); lay = np.asarray(lay); rng = np.random.default_rng(seed(name)); o = np.zeros(B)
        for l in np.unique(lay):
            i = np.flatnonzero(lay == l); o += v[i][rng.integers(0, len(i), (B, len(i)))].sum(1)
        return float(v.mean()), o / len(v)

    def boot_clusters(v, cl, name):
        v = np.asarray(v, float); cl = np.asarray(cl); u = np.unique(cl); rng = np.random.default_rng(seed(name))
        idx = [np.flatnonzero(cl == c) for c in u]; s = np.array([v[i].sum() for i in idx]); n = np.array([len(i) for i in idx])
        pick = rng.integers(0, len(u), (B, len(u))); return float(v.mean()), s[pick].sum(1) / n[pick].sum(1)
    MOE, DENSE = "allenai/StdMoE_1b4b_130B", "allenai/Dense_1b_130B"
    one = lambda c: float(c == "one_main_job")

    def level(model, arm):
        v = [(k[1], one(a[arm])) for k, a in by.items() if k[0] == model and arm in a]; cols = [c for c, _ in v]; x = [y for _, y in v]
        f = boot_clusters if arm in ("Dk", "Dc") else boot_layers
        return f(x, [meta[(model, c)]["cluster" if arm in ("Dk", "Dc") else "layer"] for c in cols], f"3y/L/{arm}") + (len(x),)

    def paired(model, a1, a2, name):
        d, cols = [], []
        for k, a in by.items():
            if k[0] == model and a1 in a and a2 in a:
                d.append(one(a[a1]) - one(a[a2])); cols.append(k[1])
        if "Dk" in (a1, a2) or "Dc" in (a1, a2):
            return boot_clusters(d, [meta[(model, c)]["cluster"] for c in cols], name)
        return boot_layers(d, [meta[(model, c)]["layer"] for c in cols], name)
    lv = {a: level(MOE, a) for a in ("M", "Md", "R")}; lv.update({a: level(DENSE, a) for a in ("D", "Dk", "Dc")})
    out = dict(levels={a: (v[0], ci(v[1]), v[2]) for a, v in lv.items()})
    out["A1 M-D"] = (lv["M"][0] - lv["D"][0], ci(lv["M"][1] - lv["D"][1]))
    out["A2 M-Dk"] = (lv["M"][0] - lv["Dk"][0], ci(lv["M"][1] - lv["Dk"][1]))
    for nm, (m, a1, a2, s) in {"A3 Dk-D": (DENSE, "Dk", "D", "3y/A3"), "B1 Md-M": (MOE, "Md", "M", "3y/B1"), "B2 Dc-D": (DENSE, "Dc", "D", "3y/B2")}.items():
        p, b = paired(m, a1, a2, s); out[nm] = (p, ci(b))
    return out


# ============================================================================ Table 4: routing (study 3c)
KINDS = ("XY", "XX2", "YY2")


def score_3c(D, B):
    lab = {r["set_id"]: (r["output"] if r["valid"] else None) for r in D.recs("3c")}
    rec = {r["set_id"]: r for r in D.recs("3c")}
    sets = defaultdict(dict)
    for r in D.recs("3c"):
        if r.get("role") != "main" or r["copy"] != 0 or r["arm"] == "Unoise":
            continue
        p = r["set_name"].split("/"); sets[(p[1], p[3], "/".join(p[:4]))][(p[4], int(p[5][1:]))] = lab[r["set_id"]]
    pairs = defaultdict(list)
    for j in D.judgements:
        if j["study"] != "routing" or not j["valid"] or j["kind"] not in KINDS:
            continue
        a, b = lab.get(j["a_set_id"]), lab.get(j["b_set_id"])
        if a is None or b is None:
            continue
        p = rec[j["a_set_id"]]["set_name"].split("/")
        pairs[(p[1], p[3], j["unit_split"])].append(dict(kind=j["kind"], v=j["output"]["verdict"], ua=usable(a), ub=usable(b)))
    U = defaultdict(list)
    for key in sorted(set(sets) | set(pairs)):  # NOTE: the study's scorer iterated a Python set here (see the notes)
        model, split, us = key; rt = {k: [0, 0] for k in KINDS}
        for q in pairs.get(key, []):
            if q["ua"] and q["ub"]:
                rt[q["kind"]][1] += 1; rt[q["kind"]][0] += int(distinct(q["v"]))
        ex = None if any(rt[k][1] == 0 for k in KINDS) else rt["XY"][0] / rt["XY"][1] - 0.5 * (rt["XX2"][0] / rt["XX2"][1] + rt["YY2"][0] / rt["YY2"][1])
        col = int(us.split("/")[2][1:]); b = next(r["depth_bin"] for r in D.recs("3c") if r["set_name"].startswith(us + "/"))
        U[(model, split)].append(dict(us=us, bin=b, ex=ex, slots=sets.get(key, {})))

    def exm(units):
        v = [u["ex"] for u in units if u["ex"] is not None]; return float(np.mean(v)) if v else None

    def boot(units, stat, name):
        by = defaultdict(list)
        for u in units:
            by[u["bin"]].append(u)
        rng = np.random.default_rng(seed(name)); o = []
        for _ in range(B):
            res = []
            for b in sorted(by):
                g = by[b]; res += [g[i] for i in rng.integers(0, len(g), len(g))]
            v = stat(res)
            if v is not None:
                o.append(v)
        return np.array(o)
    out = {}
    for (model, split), units in sorted(U.items()):
        ys = [l["coherence"] == "none" for u in units for (s, r), l in u["slots"].items() if l and s in ("Y", "Y2")]
        out[(model, split)] = dict(ex=exm(units), lower90=pct(boot(units, exm, f"3c/{model}/{split}"), 10), entering=sum(u["ex"] is not None for u in units),
                                   units=len(units), none_Y=float(np.mean(ys)))
    for model in ("OLMoE-1B-7B-0924", "granite-3.0-3b-a800m-base"):
        rr = {}
        for split in ("RU", "PQ"):
            for u in U[(model, split)]:
                rr.setdefault(u["us"].rsplit("/", 1)[0], dict(bin=u["bin"]))[split] = u

        def dstat(r):
            a = exm([x["RU"] for x in r if "RU" in x]); b = exm([x["PQ"] for x in r if "PQ" in x]); return None if a is None or b is None else a - b
        out[(model, "D")] = dict(point=dstat(list(rr.values())), lower90=pct(boot(list(rr.values()), dstat, f"3c/D/{model}"), 10))
    return out


# ============================================================================ report
def f3(x):
    return "None" if x is None else f"{x:.3f}"


def iv(c):
    return f"[{f3(c[0])}, {f3(c[1])}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=HERE); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json"); ap.add_argument("--check-prompts", action="store_true")
    a = ap.parse_args(); B = a.boot
    D = Data(a.data)
    rows = []

    def row(section, what, got, paper):
        rows.append((section, what, got, paper))
    print(f"categories recomputed from raw output: {D.n_checked} labels, {D.mismatch} differ from the stored category")
    if a.check_prompts:
        n, bad = check_prompts(D); print(f"label prompts rebuilt: {n}, sha256 mismatches: {bad}")
    G = score_3g(D, B); arm = G.pop("_arm"); G.pop("_all")
    p = G["primary"]
    row("S2", "Qwen3-32B one-job share (equal weight per depth third) [95%]", f"{f3(p['share'])} {iv(p['ci95'])}", "0.494 [0.437, 0.548]")
    row("S2", "Qwen3-32B poles / neurons", f"{p['n_poles']} / {p['n_neurons']}", "359 / 200")
    row("S2", "category counts: one / unrelated / related / not understood",
        " / ".join(str(p["counts"].get(c, 0)) for c in ("one_main_job", "two_or_more_unrelated", "two_related", "not_understood")), "178 / 123 / 24 / 34")
    row("S2", "C0 one job (single-token sets)", f3(p["C0_one"]), "0.93")
    row("S2", "C1 one job (random weak contexts)", f3(p["C1_one"]), "0.09")
    row("S2", "C4 one job (randomly initialized Qwen3)", f"{f3(p['C4_one'])} (n {p['C4_n']})", "0.13")
    row("S2", "trained minus C4 [95%]", f"{f3(p['trained_minus_C4']['point'])} {iv(p['trained_minus_C4']['ci95'])}", "0.364 [0.275, 0.449]")
    row("S2", "test-retest kappa [95%] (n)", f"{f3(p['retest']['kappa'])} {iv(p['retest']['ci95'])} ({p['retest']['n']})", "0.52 [0.27, 0.73] (50)")
    row("S2", "C2b mixtures called multi-job / one job", f"{f3(p['C2b_multi'])} / {f3(p['C2b_one'])}", "0.545 / 0.25")
    rg = p["rogan_gladen"]; row("S2", "Rogan-Gladen corrected share [95%]", f"{f3(rg['point'])} {iv(rg['ci95'])}", "0.359 [0.251, 0.457]")
    row("C.1", "per depth third (first / middle / last)", " / ".join(f3(p["per_bin"][b]) for b in (0, 1, 2)), "0.573 / 0.475 / 0.435")
    row("C.1", "share over all 400 poles (ineligible = not one job)", f3(p["all_poles_share"]), "0.445")
    h = G["half_max"]; row("S2", "half-max cut one-job share [95%] (poles)", f"{f3(h['share'])} {iv(h['ci95'])} ({h['n_poles']})", "0.506 [0.435, 0.577] (195)")
    for role, nm, pv in (("C3prime", "Qwen3-4B-Base", "0.535 [0.464, 0.614] (172)"), ("C3", "OLMo-7B", "0.460 [0.407, 0.518] (346)")):
        r = G[role]; row("T1", f"{nm} one-job share [95%] (poles)", f"{f3(r['share'])} {iv(r['ci95'])} ({r['n_poles']})", pv)
    E = score_3e(D, B)
    row("T1", "Qwen3.6-35B-A3B routed (G2) share [95%] (poles)", f"{f3(E['G2']['share'])} {iv(E['G2']['ci95'])} ({E['G2']['n']})", "0.485 [0.415, 0.555] (200)")
    row("T1", "Qwen3.6-27B (G4) share [95%] (poles)", f"{f3(E['G4']['share'])} {iv(E['G4']['ci95'])} ({E['G4']['n']})", "0.495 [0.430, 0.565] (200)")
    row("T1", "G2 / G4 with equal weight per third", f"{f3(E['G2']['eqbin'])} {iv(E['G2']['eqbin_ci95'])} / {f3(E['G4']['eqbin'])} {iv(E['G4']['eqbin_ci95'])}",
        "0.493 [0.424, 0.567] / 0.492 [0.423, 0.562]")
    row("S6", "G2 minus G4 [95%]", f"{f3(E['G2_minus_G4']['point'])} {iv(E['G2_minus_G4']['ci95'])}", "-0.010 [-0.110, +0.080]")
    row("C.7", "fraction-matched dense (G4frac) share", f3(E["G4frac"]["share"]), "0.15")
    R = descriptive_3g(D)
    for c, nm, pv in (("two_related", "two related jobs (each pole once)", "0.067 [0.042, 0.095]"), ("not_understood", "not understood", "0.095 [0.066, 0.126]"),
                      ("two_or_more_unrelated", "two or more unrelated jobs (each pole once)", "0.343 (interval: see next row)")):
        row("S2", nm + " [95%]", f"{f3(R[c][0])} {iv(R[c][1])}", pv)
    CB = claim_B(arm, B)
    row("S2", "unrelated share at the registered cut, equal weight per third [95%]", f"{f3(CB['registered']['unrelated'])} {iv(CB['registered']['ci95'])}", "0.343 [0.291, 0.399]")
    row("S2", "claim B: unrelated share at half-max [95%]", f"{f3(CB['half_max']['unrelated'])} {iv(CB['half_max']['ci95'])}", "0.304 [0.241, 0.373]")
    row("S2", "claim B: C0 unrelated; lower end of (share - C0)", f"{f3(CB['half_max']['C0_unrelated'])}; {f3(CB['half_max']['minus_C0_ci95'][0])}", "0.06; 0.160")
    S = second_look(D, arm, B)
    row("S2", "second look: reconciled real multi-job poles (n)", f"{f3(S['reconciled_real'])} ({S['n_real']})", "0.109 (147)")
    row("S2", "second look: one-job share counting reconciled (from unweighted)", f"{f3(S['one_job_unweighted'])} -> {f3(S['one_job_counting_reconciled'])}", "0.496 -> 0.540")
    row("C.1", "second look on true mixtures (n); difference [95%]", f"{f3(S['reconciled_C2b'])} ({S['n_C2b']}); {f3(S['difference'])} {iv(S['ci95'])}", "0.009 (109); 0.100 [0.048, 0.156]")
    T3 = three_labels(D)
    row("C.1", "three labels: one job at least once / all three / Fleiss kappa (n)", f"{f3(T3['at_least_one'])} / {f3(T3['all_three'])} / {f3(T3['fleiss'])} ({T3['n']})", "0.61 / 0.30 / 0.58 (100)")
    F = fable(D)
    row("S2", "second labelling model: Fable / Opus one-job share (n)", f"{f3(F['fable'])} / {f3(F['opus'])} ({F['n']})", "0.45 / 0.50 (60)")
    row("S2", "Fable minus Opus [95%]", f"{f3(F['diff'])} {iv(F['ci95'])}", "-0.05 [-0.18, +0.08]")
    row("C.1", "Fable: Opus-only / Fable-only / one-vs-related among them; agreement; kappa",
        f"{F['opus_only']} / {F['fable_only']} / {F['one_vs_related']}; {f3(F['agree'])}; {f3(F['kappa'])}", "10 / 7 / 9; 0.72; 0.43")
    for k, pv in ((3, "0.56"), (4, "0.63"), (5, "0.67"), (6, "0.68 [0.63, 0.73]")):
        e = R["unrelated_k"][k]["A"]; row("S4", f"one-job share if an unrelated job needs {k} contexts [95%]", f"{f3(e[0])} {iv(e[1])}", pv)
    row("S4", "C2b called one job at k = 2 / k = 6", f"{f3(R['unrelated_k'][2]['C2b'][0])} / {f3(R['unrelated_k'][6]['C2b'][0])}", "0.25 / 0.50")
    row("S4", "largest job holds more than half [95%]", f"{f3(R['largest_over_half'][0])} {iv(R['largest_over_half'][1])}", "0.755 [0.706, 0.801]")
    row("S4", "one job or two related [95%]", f"{f3(R['one_or_two_related'][0])} {iv(R['one_or_two_related'][1])}", "0.563 [0.507, 0.617]")
    NP = neurons_3p(D, B)
    row("S4", "Qwen3-32B neurons with two one-job, not-unrelated poles [95%] (n); pole share on them",
        f"{f3(NP['Qwen3-32B']['neuron_share'])} {iv(NP['Qwen3-32B']['ci95'])} ({NP['Qwen3-32B']['n_neurons']}); {f3(NP['Qwen3-32B']['pole_share_same_neurons'])}",
        "0.264 [0.195, 0.333] (159); 0.484")
    row("C.1", "neuron-level share OLMo-7B / Qwen3-4B-Base [95%]", f"{f3(NP['OLMo-7B-0724-hf']['neuron_share'])} {iv(NP['OLMo-7B-0724-hf']['ci95'])} / "
        f"{f3(NP['Qwen3-4B-Base']['neuron_share'])} {iv(NP['Qwen3-4B-Base']['ci95'])}", "0.122 [0.075, 0.177] / 0.194 [0.111, 0.292]")
    Dt = detection(D)
    row("S3", "detection, random-text distractor [95%] (calls)", f"{f3(Dt['random_text']['mean'])} {iv(Dt['random_text']['ci95'])} ({Dt['random_text']['n']})", "0.82 [0.80, 0.84] (317)")
    row("S3", "detection, shuffled label (calls)", f"{f3(Dt['shuffled']['mean'])} ({Dt['shuffled']['n']})", "0.53 (80)")
    row("S3", "  shuffled, one value per label set (as the descriptive re-analysis keys it)", f"{f3(Dt['shuffled']['mean_by_pole'])} ({Dt['shuffled']['n_poles']})", "not printed")
    row("S3", "detection, same-token distractor (calls)", f"{f3(Dt['same_token']['mean'])} ({Dt['same_token']['n']})", "0.72 (207)")
    pp = Dt["paired"]; row("S3", "poles tested both ways: random / same token; paired drop [95%]",
                           f"{f3(pp['random_text'])} / {f3(pp['same_token'])}; {f3(pp['drop'])} {iv(pp['ci95'])} ({pp['n']})", "0.79 / 0.72; 0.071 [0.051, 0.090] (207)")
    row("S3", "one-job poles: random text / same token; validated share", f"{f3(Dt['one_job']['random_text'])} / {f3(Dt['one_job']['same_token'])}; {f3(Dt['validated_share'])}",
        "0.87 / 0.78; 0.636")
    U = score_3u(D, B)
    for m, pv in (("Qwen/Qwen3-0.6B-Base", "0.587 [0.548, 0.626] (600)"), ("Qwen/Qwen3-1.7B-Base", "0.588 [0.548, 0.627] (600)"),
                  ("Qwen/Qwen3-4B-Base", "0.535 [0.496, 0.575] (599)"), ("Qwen/Qwen3-8B-Base", "0.535 [0.495, 0.572] (600)"),
                  ("Qwen/Qwen3-14B-Base", "0.502 [0.462, 0.543] (600)")):
        r = U["models"][m]; row("T2", f"{m.split('/')[1]} [95%] (poles)", f"{f3(r['share'])} {iv(r['ci95'])} ({r['n']})", pv)
    row("T2", "slope per tenfold [95%]; leave-one-out range", f"{f3(U['S1']['slope'])} {iv(U['S1']['ci95'])}; {f3(min(U['S1']['loo']))} to {f3(max(U['S1']['loo']))}",
        "-0.060 [-0.095, -0.025]; -0.082 to -0.052")
    q = U["S0"][("qwen3", "multi_change")]; g = U["S0"][("granite", "multi_change")]; o = U["S0"][("qwen3", "one_change")]
    row("Lim", "window 60 vs 8: multi-job change Qwen3 / Granite [95%]", f"{f3(q[0])} {iv(q[1])} / {f3(g[0])} {iv(g[1])}", "-0.023 [-0.039, -0.007] / -0.057 [-0.076, -0.036]")
    row("Lim", "window 60 vs 8: Qwen3 one-job change [95%]", f"{f3(o[0])} {iv(o[1])}", "+0.042 [0.028, 0.057]")
    row("C.3", "Granite 3B-A800M minus 1B-A400M [95%]", f"{f3(U['granite_moe'][0])} {iv(U['granite_moe'][1])}", "-0.035 [-0.089, +0.020]")
    row("C.3", "Qwen3-14B post-trained minus base [95%]", f"{f3(U['post_minus_base'][0])} {iv(U['post_minus_base'][1])}", "+0.003 [-0.055, +0.058]")
    W = depth_tables(D, B)
    for m, pv in (("google/gemma-3-270m", "599: 0.634 0.727 0.473; -0.161 [-0.251, -0.070]"), ("google/gemma-3-1b-pt", "600: 0.647 0.617 0.483; -0.164 [-0.255, -0.072]"),
                  ("google/gemma-3-4b-pt", "600: 0.661 0.547 0.430; -0.231 [-0.323, -0.144]"), ("google/gemma-3-12b-pt", "600: 0.590 0.584 0.425; -0.165 [-0.261, -0.065]"),
                  ("google/gemma-3-27b-pt", "598: 0.532 0.465 0.379; -0.153 [-0.241, -0.060]"), ("Qwen/Qwen3.6-27B", "428: 0.527 - 0.490; -0.037 [-0.129, +0.062]"),
                  ("allenai/OLMoE-1B-7B-0924", "600: 0.593 0.721 0.560; -0.032 [-0.124, +0.060]"), ("allenai/OLMo-7B-0724-hf", "599: 0.504 0.434 0.575; +0.071 [-0.023, +0.165]"),
                  ("Qwen/Qwen3-30B-A3B-Base", "399: 0.667 - 0.667; 0.000 [-0.097, +0.093]"), ("allenai/StdMoE_1b4b_130B", "600: 0.647 0.663 0.614; -0.034 [-0.128, +0.060]"),
                  ("allenai/StdMoE_1b14b_130B", "600: 0.674 0.727 0.643; -0.032 [-0.120, +0.065]")):
        r = W["models"][m]; tbl = "T3" if r["code"] == "3w" else "T7"
        row(tbl, f"{m.split('/')[1]}: poles; shallow middle deep; deep - shallow [95%]",
            f"{r['n']}: {' '.join(f3(x) if x is not None else '-' for x in r['thirds'])}; {f3(r['D'])} {iv(ci(r['D_boot']))}", pv)
    row("S5", "Gemma four fp32 models, average deep - shallow [95%]", f"{f3(W['gemma_average'][0])} {iv(W['gemma_average'][1])}", "-0.180 [-0.227, -0.132]")
    row("S5", "slope of the Gemma depth effect on size [95%]", f"{f3(W['gemma_slope'][0])} {iv(W['gemma_slope'][1])}", "-0.014 [-0.078, +0.048]")
    row("C.5", "OLMoE minus OLMo-7B depth effect [95%]", f"{f3(W['olmoe_minus_olmo'][0])} {iv(W['olmoe_minus_olmo'][1])}", "-0.103 [-0.233, +0.026]")
    row("C.5", "StdMoE 1b14b minus 1b4b depth effect [95%]", f"{f3(W['stdmoe_difference'][0])} {iv(W['stdmoe_difference'][1])}", "+0.002 [-0.127, +0.128]")
    Y = score_3y(D, B)
    for a_, pv in (("M", "0.593 [0.546, 0.640]"), ("Md", "0.435 [0.388, 0.479]"), ("D", "0.521 [0.474, 0.568]"), ("Dk", "0.553 [0.504, 0.600]"), ("Dc", "0.368 [0.321, 0.418]")):
        v = Y["levels"][a_]; row("T5", f"arm {a_} [95%] (neurons)", f"{f3(v[0])} {iv(v[1])} ({v[2]})", pv + " (405)")
    for k, pv in (("A1 M-D", "+0.072 [+0.005, +0.138]"), ("A2 M-Dk", "+0.040 [-0.023, +0.109]"), ("A3 Dk-D", "+0.032 [-0.033, +0.096]"),
                  ("B1 Md-M", "-0.158 [-0.217, -0.099]"), ("B2 Dc-D", "-0.153 [-0.212, -0.091]")):
        row("S6", f"matched pair {k} [95%]", f"{f3(Y[k][0])} {iv(Y[k][1])}", pv)
    if os.path.exists(os.path.join(a.data, "labels_cut_depth.jsonl.gz")):  # Section 4 and Figure 3: the cut-depth test (score_cutdepth.py)
        sys.path.insert(0, HERE); import score_cutdepth as SC
        z = SC.clean(SC.run(a.data, B)); zg = z["registered"]; zl = z["descriptive"]["levels"]
        for k, nm, pv in (("K0", "top 0.1% (registered cut, labelled afresh)", "0.451 [0.399, 0.505]"), ("K1", "top 1%", "0.291 [0.240, 0.340]"),
                          ("K2", "top 5%", "0.152 [0.115, 0.190]")):
            row("S4", f"cut depth, Qwen3-32B one-job share at the {nm} [95%]", f"{f3(zl[k]['point'])} {iv(zl[k]['ci95'])}", pv)
        row("S4", "cut depth P: top 5% minus top 0.1% [95%]", f"{f3(zg['P']['point'])} {iv(zg['P']['ci95'])}", "-0.299 [-0.357, -0.242]")
        row("S4", "cut depth S1: top 1% minus top 0.1% [95%]", f"{f3(zg['S1']['point'])} {iv(zg['S1']['ci95'])}", "-0.160 [-0.226, -0.096]")
    C = score_3c(D, B)
    for m, nm, pv in (("OLMoE-1B-7B-0924", "OLMoE", "0.285 / 0.227 / 0.518 / -0.233 (-0.314) / 53 of 94 / 0.50"),
                      ("granite-3.0-3b-a800m-base", "Granite 3B-A800M", "0.321 / 0.270 / 0.418 / -0.096 (-0.184) / 83 of 98 / 0.22"),
                      ("Qwen3-30B-A3B-Base", "Qwen3-30B-A3B", "0.330 / 0.257 / - / - / 44 of 97 / 0.52"),
                      ("Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "0.443 / 0.362 / - / - / 47 of 89 / 0.46")):
        ru = C[(m, "RU")]; pq = C.get((m, "PQ")); dd = C.get((m, "D"))
        got = (f"{f3(ru['ex'])} / {f3(ru['lower90'])} / {f3(pq['ex']) if pq else '-'} / "
               f"{(f3(dd['point']) + ' (' + f3(dd['lower90']) + ')') if dd else '-'} / {ru['entering']} of {ru['units']} / {ru['none_Y']:.2f}")
        row("T4", f"{nm}: R/U excess / 90% lower end / P/Q excess / router - k-means (lower end) / neurons entering / U sets no pattern", got, pv)
    width = max(len(r[1]) for r in rows)
    print(f"\n{'':4} {'quantity':{width}}  {'recomputed':48}  paper")
    last = None
    for sec, what, got, paper in rows:
        if sec != last:
            print(f"--- {sec}"); last = sec
        print(f"{sec:4} {what:{width}}  {got:48}  {paper}")
    print("""
Notes
- Sections: S2 = Section 2, T1 = Table 1, etc.; C.x = Appendix C.x; Lim = Limitations.
- Table 4 lower ends: the study's routing scorer iterated neurons in an order that depends on Python's hash seed, so its fixed-seed
  bootstrap lands on different neurons in different runs (Limitations, "Bootstrap seeds in the routing study"). This script sorts
  the neurons instead, so its lower ends can differ from the paper's in the third decimal; the points are exact.
- Detection: the printed accuracies are means over calls. The 0.82 interval resamples neurons (descriptive re-analysis), which keys
  calls by label set; for the shuffled arm 9 label sets were each used twice, so that keying keeps 71 of the 80 shuffled calls.
- Cut depth (Section 4, Figure 3, Appendices B.8 and C.8): the rows above come from score_cutdepth.py, which prints the test's
  other readings (the not-understood and multi-job split, the band arm, the controls at each cut, the cross-run comparison).
- Detection intervals, the unweighted category shares, the k-context rule, the largest-job shares and the Fable comparison use the
  paper's descriptive re-analysis (4,000 resamples, neurons with all their poles, no weighting by depth third).""")
    if a.json:
        json.dump(dict(rows=[dict(section=s, quantity=w, recomputed=g, paper=p_) for s, w, g, p_ in rows]), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
