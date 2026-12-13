"""Rescore the cut-depth test of "LLMs Are Not Already Clean, Part 2" (Section 4, Figure 3, Appendices B.8 and C.8) from the
released labels. No model calls.

    python3 score_cutdepth.py [--data DIR] [--boot 2000] [--json results.json]

Needs Python 3.8+ and numpy only. Reads labels_cut_depth.jsonl.gz (the 1,593 labels of this test), labels_replication.jsonl.gz
(the production labels of the same poles, for the cross-run comparison) and cut_depth_mixing_means.csv in DIR (default: this
script's folder), and prints each recomputed number beside the value printed in the paper.

This is the study's own scorer, written and committed before any label of the test existed, with only its input layer changed to
read the released records. Categories are recomputed from the labeller's raw output with the registered rule. Intervals use the
study's seeds and resampling scheme, so they match the paper's to the printed digit.

The arms: K0, K1 and K2 label each of the 359 Qwen3-32B poles from 20 contexts drawn from the top 0.1%, 1% and 5% of its neuron's
firings by magnitude (K0 is the registered cut, labelled afresh); Kb labels 150 of the poles from firings in the top 5% but outside
the top 1%; C2b_K* are known mixtures (15 contexts of one pole and 5 of another, unrelated pole) at each cut; C0 are single-token sets.

Conventions (as registered):
- One-job = category(label, n) == "one_main_job", the registered rule (score_part2.category). An item without a valid label is missing.
- A level is the one-job share with equal weight per depth third (the mean over thirds of the third’s share, as in score_part2.g_share).
- Intervals: 95 % percentile bootstrap, 2,000 resamples, seeds default_rng([4000, crc32(name)]); neurons resampled within depth thirds
  with all their poles and cuts (the draw sequence of the study’s neuron bootstrap, reproduced exactly).
  Paired contrasts use the poles with a valid label at both cuts (3h F5); the neurons resampled are those holding such a pole.
- P (primary): p_K2 - p_K0, raw, paired, on the 359 poles. Read in order: 1 "a deeper cut lowers the one-job share" if the interval lies
  below 0; 2 "a deeper cut raises the one-job share" if above 0; 3 "no change larger than 0.102" if it lies within +-X, X = 0.1019907329
  (the unrounded cutoff); 4 "not resolved". Every verdict carries "on Qwen3-32B, on the labeller's scale". Prediction: lowers (hit/miss).
- S1 (secondary): p_K1 - p_K0, the same rules and X.
- Corrected reading (descriptive): pi_k = (p_k - f_k) / (t - f_k), f_k the cut's own C2b one-job rate (all valid C2b sets at that cut),
  t the C0 one-job rate. Contrasts use the unclipped pi_k computed from the paired levels; levels are clipped to [0, 1]. Interval: the
  coupled scheme of F-1 = P's own neuron draws (the same seed name), each C2b set resampled with its base pole's neuron (a neuron drawn
  k times brings its C2b sets k times, with all their cuts), C0 resampled independently (seed name + "/C0"). A cut with t - f_k <= 0 at
  the point estimate or in more than 2.5 % of draws is "not estimable"; draws with t - f_k <= 0 give no value.
- Joint-reading rule (F-1), for P and for S1: df = f_Kk - f_K0, the paired C2b one-job drift (pairs valid at both cuts); the residual
  r = (p_Kk - p_K0) - (1 - pi_K0) x df, pi_K0 the K0 level (clipped to [0, 1], a share) from the K0 share of the contrast's poles and
  f_K0; r bootstrapped jointly with the raw change in the coupled scheme. A raw change (verdict "lowers" or "raises") is reported as
  "possibly a labeller effect" if df has the raw change's sign and r's 95 % interval includes 0 or lies on the other side of 0.
  Fallback: if pi_K0 is not estimable, the caveat is applied to any raw change. The rule adds a caveat only; it never changes a verdict.
- Descriptive (no verdicts): levels; the shape kappa = (p_K2 - p_K1) / log10 5 - (p_K1 - p_K0) with its interval, beside the three-cut
  OLS slope per decade (x = log10 of each cut's realised fraction n / 319,024) against 3y's -0.158 and -0.126; raw against corrected for
  every level and contrast; C2b per cut on both outcomes (one main job; multi-job), the paired drifts K1 - K0 and K2 - K0, and the
  restricted reading (mixtures whose base pole was labelled one job at that cut); the band arm (Kb - K2, Kb - K0, the Kb level, and the
  share of each K2 draw's contexts in the top 1 % and the top 0.1 %) with its reading; the F-3 mixing analysis (linear-probability
  slope of one-job at K1 on the draw's top-0.1 % count minus the pole's mean count, and at K2 on its top-1 % count minus the mean; neuron
  bootstrap); F-4 (median shown position and visible context per cut; P within position halves, a pole's half set by the mean of its K0
  and K2 sets' median shown positions against 64); the split into multi-job and not understood; by depth third; token sameness (P on
  poles whose K0 and K2 sets are both not token-same); eligibility counts (counts_z3.json); across runs (K0 against production's labels
  of the same poles, if given; K0's C2b against production's 0.25 and C0 against 0.93).
"""
import argparse, csv, json, math, os, sys, zlib
from collections import Counter, defaultdict
import gzip
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_part2 import category, MULTI
X_BOUND = 0.1019907329; X_WORD = "0.102"; B_DEF = 2000; QUAL = "on Qwen3-32B, on the labeller's scale"
NPOS = 319024; NS = {"K0": 320, "K1": 3191, "K2": 15952}; XDEC = {k: math.log10(n / NPOS) for k, n in NS.items()}
CUTS = ("K0", "K1", "K2"); PROD_C2B_ONE = 0.25; PROD_C0_ONE = 0.93; SLOPES_3Y = (-0.158, -0.126)
CAVEAT = "possibly a labeller effect"


def seed(name):
    return [4000, zlib.crc32(name.encode())]


def pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.percentile(x, q)) if len(x) else None


def ci(x):
    return [pct(x, 2.5), pct(x, 97.5)]


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def key_from_records(recs):
    """the study's key rows, rebuilt from the released records in their scoring order (key_order)."""
    rows = []
    for r in sorted(recs, key=lambda r: r["key_order"]):
        rows.append(dict(item_id=r["set_id"], arm=r["arm"], cut=r.get("cut_code") or "", n=r["n"], dbin=r["depth_bin"] if r.get("depth_bin") is not None else -1,
                         col=r["neuron_col"] if r.get("neuron_col") is not None else -1,
                         pole=r["pole"] if r.get("pole") is not None else f"tok{r.get('token_id')}",
                         partner_col=r.get("partner_col", -1), partner_pole=r.get("partner_pole", ""), band=int(r["arm"] == "Kb"),
                         token_same=r["token_same"], n_top01=r["contexts_in_top_0_1pct"], n_top1=r["contexts_in_top_1pct"],
                         median_position=r["median_shown_position"], median_visible60=r["median_visible_tokens_before"],
                         positions=[c["pos"] for c in r["contexts"]]))
    return rows


def read4(iv, bound, below, above, within):
    if iv is None or None in iv:
        return "pending"
    if iv[1] < 0:
        return below
    if iv[0] > 0:
        return above
    if -bound <= iv[0] and iv[1] <= bound:
        return within
    return "not resolved"


def verdict_P(iv, what):
    v = read4(iv, X_BOUND, f"a deeper cut ({what}) lowers the one-job share", f"a deeper cut ({what}) raises the one-job share",
              f"no change larger than {X_WORD}")
    return v if v == "pending" else f"{v} ({QUAL})"


# ------------------------------------------------------------------------------------------------- bootstrap machinery
class Draws:
    """neuron draws within depth thirds, the study’s neuron-bootstrap sequence: for each resample, for each third in ascending
    order, rng.integers(0, n_b, n_b). neurons: list of (col, bin); order within a third is ascending col."""
    def __init__(self, neurons, B, name):
        self.by = defaultdict(list)
        for c, b in sorted(set(neurons), key=lambda t: (t[1], t[0])):
            self.by[b].append(c)
        self.bins = sorted(self.by); rng = np.random.default_rng(seed(name)); self.name = name
        self.idx = {b: np.empty((B, len(self.by[b])), np.int64) for b in self.bins}
        for t in range(B):
            for b in self.bins:
                self.idx[b][t] = rng.integers(0, len(self.by[b]), len(self.by[b]))
        self.B = B

    def sums(self, per_neuron):
        """per_neuron: {col: array of per-neuron totals (k columns)} -> {bin: (B, k) totals over the drawn neurons}."""
        out = {}
        for b in self.bins:
            M = np.array([per_neuron.get(c, np.zeros(self._k(per_neuron))) for c in self.by[b]], float)
            out[b] = M[self.idx[b]].sum(1)
        return out

    @staticmethod
    def _k(pn):
        for v in pn.values():
            return len(v)
        return 1


def gshare_from(poles):
    """poles: list of (col, bin, value) -> the equal-weight-per-third mean (g_share)."""
    by = defaultdict(list)
    for _, b, v in poles:
        by[b].append(v)
    return float(np.mean([np.mean(v) for v in by.values()])) if by else None


def gshare_boot(poles, D):
    """bootstrap of g_share over D's neuron draws: per neuron (sum of values, count) of its poles; per draw, the mean over the thirds that
    hold a drawn pole of (sum / count)."""
    pn = defaultdict(lambda: np.zeros(2))
    for c, _, v in poles:
        pn[c] += (v, 1.0)
    S = D.sums(dict(pn)); vals = []; mask = []
    for b in D.bins:
        s, n = S[b][:, 0], S[b][:, 1]; vals.append(np.where(n > 0, s / np.where(n > 0, n, 1), 0.0)); mask.append(n > 0)
    vals, mask = np.array(vals), np.array(mask); k = mask.sum(0)
    return np.where(k > 0, (vals * mask).sum(0) / np.where(k > 0, k, 1), np.nan)


def mean_boot_attached(sets, D, k):
    """C2b sets attached to their base neuron: per draw, the plain mean of the value over the drawn sets. sets: list of (base_col, value)."""
    pn = defaultdict(lambda: np.zeros(2))
    for c, v in sets:
        pn[c] += (v, 1.0)
    S = D.sums(dict(pn)); s = sum(S[b][:, 0] for b in D.bins); n = sum(S[b][:, 1] for b in D.bins)
    return np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)


def iv(pt, bs, **kw):
    return dict(point=pt, ci95=ci(bs) if bs is not None else [None, None], **kw)


# ------------------------------------------------------------------------------------------------- the score
class Scorer:
    def __init__(self, key, L, B=B_DEF, mixing=None, prod=None):
        self.key = key; self.B = B; self.mixing = mixing; self.counts = None; self.prod = prod
        self.cat = {r["item_id"]: (category(L[r["item_id"]], r["n"])[0] if r["item_id"] in L else None) for r in key}
        self.pole = {}  # (col, pole) -> dict(bin, cats {arm: cat}, rows {arm: keyrow})
        self.c2b = {}   # (base col, base pole, partner col, partner pole) -> dict(base=(col,pole), cats {cut: cat})
        self.c0 = []
        for r in key:
            c = self.cat[r["item_id"]]; a = r["arm"]
            if a in ("K0", "K1", "K2", "Kb"):
                d = self.pole.setdefault((r["col"], r["pole"]), dict(col=r["col"], bin=r["dbin"], cats={}, rows={}))
                d["cats"][a] = c; d["rows"][a] = r
            elif a.startswith("C2b_"):
                d = self.c2b.setdefault((r["col"], r["pole"], r["partner_col"], r["partner_pole"]), dict(base=(r["col"], r["pole"]), col=r["col"], bin=r["dbin"], cats={}))
                d["cats"][r["cut"]] = c
            elif a == "C0":
                self.c0.append(c)
        self._draws = {}
        self.missing = {a: sum(1 for r in key if r["arm"] == a and self.cat[r["item_id"]] is None) for a in sorted({r["arm"] for r in key})}

    # --- helpers
    @staticmethod
    def one(c):
        return float(c == "one_main_job")

    @staticmethod
    def ind(c, what):
        return float(dict(one=c == "one_main_job", multi=c in MULTI, nu=c == "not_understood")[what])

    def poles_with(self, arms, filt=None):
        return [d for d in self.pole.values() if all(d["cats"].get(a) is not None for a in arms) and (filt is None or filt(d))]

    def D(self, poles, name, extra_cols=()):
        neurons = [(d["col"], d["bin"]) for d in poles] + list(extra_cols)
        k = (name, tuple(sorted(set(neurons))))
        if k not in self._draws:
            self._draws[k] = Draws(neurons, self.B, name)
        return self._draws[k]

    def level(self, arm, name, what="one", filt=None):
        ps = self.poles_with([arm], filt); vals = [(d["col"], d["bin"], self.ind(d["cats"][arm], what)) for d in ps]
        if not vals:
            return dict(point=None, ci95=[None, None], n=0)
        D = self.D(ps, name); return iv(gshare_from(vals), gshare_boot(vals, D), n=len(vals))

    def lincomb(self, weights, name, filt=None, what="one"):
        """g_share of a per-pole linear combination sum_k w_k y_k over the poles valid in every arm named; returns (point, draws, n, D)."""
        ps = self.poles_with(list(weights), filt)
        vals = [(d["col"], d["bin"], sum(w * self.ind(d["cats"][a], what) for a, w in weights.items())) for d in ps]
        if not vals:
            return None, None, 0, None
        D = self.D(ps, name); return gshare_from(vals), gshare_boot(vals, D), len(vals), D

    # --- C2b and C0
    def c2b_sets(self, cut, what="one", restrict=False):
        out = []
        for d in self.c2b.values():
            c = d["cats"].get(cut)
            if c is None:
                continue
            if restrict:
                bc = self.pole.get(d["base"], {}).get("cats", {}).get(cut)
                if bc != "one_main_job":
                    continue
            out.append((d["col"], self.ind(c, what)))
        return out

    def c2b_drift(self, cut, what="one"):
        return [(d["col"], self.ind(d["cats"][cut], what) - self.ind(d["cats"]["K0"], what)) for d in self.c2b.values()
                if d["cats"].get(cut) is not None and d["cats"].get("K0") is not None]

    def c0_boot(self, name):
        v = np.array([self.one(c) for c in self.c0 if c is not None])
        if not len(v):
            return None, np.full(self.B, np.nan), 0
        rng = np.random.default_rng(seed(name + "/C0")); return float(v.mean()), v[rng.integers(0, len(v), (self.B, len(v)))].mean(1), len(v)

    def coupled(self, cut, name):
        """F-1's coupled scheme for the contrast Kk - K0 (cut = "K1" or "K2"); name = the raw contrast's seed name, so the raw draws are P's
        (or S1's) own. Returns raw change, df, pi levels, corrected contrast and the residual, each with its draws."""
        ps = self.poles_with(["K0", cut])
        c2_all = {k: self.c2b_sets(k) for k in ("K0", cut)}; drift = self.c2b_drift(cut)
        have = {d["col"] for d in ps}; extra = {(d["col"], d["bin"]) for d in self.c2b.values() if d["col"] not in have and any(v is not None for v in d["cats"].values())}
        D = self.D(ps, name, extra)
        y0 = [(d["col"], d["bin"], self.one(d["cats"]["K0"])) for d in ps]; yk = [(d["col"], d["bin"], self.one(d["cats"][cut])) for d in ps]
        p0, pk = gshare_from(y0), gshare_from(yk); b0, bk = gshare_boot(y0, D), gshare_boot(yk, D)
        f0 = float(np.mean([v for _, v in c2_all["K0"]])) if c2_all["K0"] else None; fk = float(np.mean([v for _, v in c2_all[cut]])) if c2_all[cut] else None
        bf0 = mean_boot_attached(c2_all["K0"], D, "K0") if c2_all["K0"] else np.full(self.B, np.nan)
        bfk = mean_boot_attached(c2_all[cut], D, cut) if c2_all[cut] else np.full(self.B, np.nan)
        df = float(np.mean([v for _, v in drift])) if drift else None; bdf = mean_boot_attached(drift, D, "drift") if drift else np.full(self.B, np.nan)
        t, bt, nt = self.c0_boot(name)
        out = dict(n_poles=len(ps), n_c2b={k: len(v) for k, v in c2_all.items()}, n_drift_pairs=len(drift), n_C0=nt, t=t, f_K0=f0, **{f"f_{cut}": fk})
        out["raw"] = iv(None if None in (p0, pk) else pk - p0, bk - b0)
        out["df"] = iv(df, bdf)
        est = {}
        for k, p, bp, f, bf in (("K0", p0, b0, f0, bf0), (cut, pk, bk, fk, bfk)):
            if None in (p, f, t):
                est[k] = dict(estimable=False, why="no data"); continue
            den = t - f; bden = bt - bf; share_bad = float(np.mean(~(bden > 0)))
            ok = den > 0 and share_bad <= 0.025
            pi = (p - f) / den if den > 0 else None; bpi = np.where(bden > 0, (bp - bf) / np.where(bden > 0, bden, 1), np.nan)
            est[k] = dict(estimable=bool(ok), t_minus_f=den, share_draws_t_minus_f_le0=share_bad, pi_unclipped=pi,
                          pi_level_clipped=None if pi is None else min(1.0, max(0.0, pi)), ci95_level_clipped=ci(np.clip(bpi, 0, 1)), _b=bpi)
        out["pi"] = {k: {a: b for a, b in v.items() if a != "_b"} for k, v in est.items()}
        if est["K0"].get("estimable") and est[cut].get("estimable"):
            out["corrected_contrast"] = iv(est[cut]["pi_unclipped"] - est["K0"]["pi_unclipped"], est[cut]["_b"] - est["K0"]["_b"], unclipped=True)
        else:
            out["corrected_contrast"] = dict(status="not estimable", cuts=[k for k in ("K0", cut) if not est[k].get("estimable")])
        if est["K0"].get("estimable") and df is not None and None not in (p0, pk):
            pi0 = est["K0"]["pi_level_clipped"]; bpi0 = np.clip(est["K0"]["_b"], 0, 1)
            out["residual"] = iv((pk - p0) - (1 - pi0) * df, (bk - b0) - (1 - bpi0) * bdf, labeller_implied_shift=(1 - pi0) * df)
        else:
            out["residual"] = dict(status="not computable" + (": pi_K0 not estimable" if not est["K0"].get("estimable") else ": no drift pairs"))
        out["_raw_draws"] = bk - b0; out["_D"] = D
        return out

    @staticmethod
    def joint_rule(verdict, raw_pt, cp):
        """F-1. Returns dict(caveat, why)."""
        if not (verdict.startswith("a deeper cut") and (" lowers " in verdict or " raises " in verdict)):
            return dict(caveat=None, why="no raw change (the verdict is not 'lowers' or 'raises'); the rule does not apply")
        sgn = -1 if " lowers " in verdict else 1
        if not cp["pi"]["K0"].get("estimable"):
            return dict(caveat=CAVEAT, why="fallback: pi_K0 is not estimable, so the residual cannot be computed and the caveat is applied")
        df = cp["df"]["point"]; r = cp["residual"]
        if df is None or "ci95" not in r:
            return dict(caveat=CAVEAT, why="fallback: the residual cannot be computed")
        same = df != 0 and np.sign(df) == sgn; lo, hi = r["ci95"]
        other = (lo <= 0 <= hi) or (hi < 0 if sgn > 0 else lo > 0)
        if same and other:
            return dict(caveat=CAVEAT, why=f"df = {df:+.4f} has the raw change's sign and the residual's interval [{lo:+.4f}, {hi:+.4f}] includes 0 or lies on the other side")
        return dict(caveat=None, why=f"df = {df:+.4f} ({'same' if same else 'not the same'} sign as the raw change); residual interval [{lo:+.4f}, {hi:+.4f}]"
                    + ("" if not same else " excludes 0 on the raw change's side") + "; the raw change is reported with the corrected reading beside it")

    # --- the registered readings
    def registered(self):
        res = {}
        for nm, cut, what in (("P", "K2", "top 5 %"), ("S1", "K1", "top 1 %")):
            cp = self.coupled(cut, f"3z/{nm}")
            raw = cp["raw"]; v = verdict_P(raw["ci95"], what)
            r = dict(contrast=f"p_{cut} - p_K0", raw_paired=True, point=raw["point"], ci95=raw["ci95"], n_poles=cp["n_poles"], n_neurons=len({c for c, _ in
                     [(d["col"], 0) for d in self.poles_with(["K0", cut])]}), bound=X_BOUND, verdict=v)
            r["joint_reading"] = self.joint_rule(v, raw["point"], cp)
            r["corrected_beside"] = {k: cp[k] for k in ("t", "f_K0", f"f_{cut}", "df", "pi", "corrected_contrast", "residual", "n_c2b", "n_drift_pairs", "n_C0")}
            if nm == "P":
                hit = raw["ci95"][1] is not None and raw["ci95"][1] < 0
                r["prediction"] = dict(predicted="lowers", hit=bool(hit), changes_no_verdict=True)
            res[nm] = r; setattr(self, f"_cp_{nm}", cp)
        res["multiplicity"] = "P is the one confirmatory reading; S1 is secondary; no correction (as 3x, 3y)"
        return res

    # --- descriptive
    def descriptive(self, reg):
        out = {}; B = self.B
        out["levels"] = {a: self.level(a, f"3z/L/{a}") for a in ("K0", "K1", "K2", "Kb")}
        # shape and slope
        l5 = math.log10(5)
        pt, bs, n, _ = self.lincomb({"K2": 1 / l5, "K1": -1 / l5 - 1, "K0": 1.0}, "3z/kappa")
        out["shape_kappa"] = iv(pt, bs, n=n, definition="(p_K2 - p_K1) / log10 5 - (p_K1 - p_K0), raw, per decade", verdict=None, bound=None)
        xs = np.array([XDEC[k] for k in CUTS]); w = (xs - xs.mean()) / ((xs - xs.mean()) ** 2).sum()
        pt, bs, n, _ = self.lincomb(dict(zip(CUTS, w)), "3z/slope")
        out["slope_per_decade"] = iv(pt, bs, n=n, x=dict(zip(CUTS, xs.tolist())), against_3y=list(SLOPES_3Y))
        # corrected levels and contrasts, raw against corrected
        rc = {}
        for cut in ("K1", "K2"):
            cp = self._cp_P if cut == "K2" else self._cp_S1
            rc[f"{cut}-K0"] = dict(raw=dict(point=cp["raw"]["point"], ci95=cp["raw"]["ci95"]), corrected=cp["corrected_contrast"], df=cp["df"], residual=cp["residual"])
        cpk = self.coupled_pair("K1", "K2", "3z/K2-K1")
        rc["K2-K1"] = dict(raw=cpk["raw"], corrected=cpk["corrected"])
        out["raw_against_corrected"] = dict(contrasts=rc, levels=self.corrected_levels())
        # C2b per cut, both outcomes
        Dp = self._cp_P["_D"]; c2 = {}
        for cut in CUTS:
            row = {}
            for what in ("one", "multi"):
                s = self.c2b_sets(cut, what); sr = self.c2b_sets(cut, what, restrict=True)
                row[what] = iv(float(np.mean([v for _, v in s])) if s else None, mean_boot_attached(s, Dp, cut) if s else None, n=len(s))
                row[f"{what}_restricted_base_one_job"] = iv(float(np.mean([v for _, v in sr])) if sr else None, mean_boot_attached(sr, Dp, cut) if sr else None, n=len(sr))
            c2[cut] = row
        for cut in ("K1", "K2"):
            for what in ("one", "multi"):
                dr = self.c2b_drift(cut, what)
                c2[f"drift_{cut}-K0_{what}"] = iv(float(np.mean([v for _, v in dr])) if dr else None, mean_boot_attached(dr, Dp, "d") if dr else None, n=len(dr))
        t, bt, nt = self.c0_boot("3z/C0")
        c2["C0_one_job"] = iv(t, bt, n=nt)
        out["C2b_by_cut"] = c2
        # band arm
        out["band"] = self.band(reg)
        out["mixing_F3"] = self.mixing_analysis()
        out["position_F4"] = self.f4()
        out["split"] = {a: {w: self.level(a, f"3z/split/{a}/{w}", what=w) for w in ("multi", "nu")} for a in ("K0", "K1", "K2", "Kb")}
        thirds = {}
        for b in (0, 1, 2):
            f = (lambda d, b=b: d["bin"] == b); t_ = {}
            for nm, cut in (("P", "K2"), ("S1", "K1")):
                pt, bs, n, _ = self.lincomb({cut: 1.0, "K0": -1.0}, f"3z/third{b}/{nm}", filt=f); t_[nm] = iv(pt, bs, n=n)
            for a in ("K0", "K1", "K2", "Kb"):
                t_[f"L_{a}"] = self.level(a, f"3z/third{b}/L/{a}", filt=f)
            thirds[str(b)] = t_
        out["by_third"] = thirds
        nts = lambda d: all(d["rows"][a]["token_same"] == 0 for a in ("K0", "K2"))
        pt, bs, n, _ = self.lincomb({"K2": 1.0, "K0": -1.0}, "3z/nts/P", filt=nts)
        out["token_sameness"] = dict(share_token_same={a: float(np.mean([r["token_same"] for r in self.key if r["arm"] == a])) for a in sorted({r["arm"] for r in self.key})},
                                     P_not_token_same=iv(pt, bs, n=n))
        out["transitions_K0_to_K2"] = {f"{int(a)}->{int(b)}": n for (a, b), n in Counter((d["cats"]["K0"] == "one_main_job", d["cats"]["K2"] == "one_main_job")
                                                                                          for d in self.poles_with(["K0", "K2"])).items()}
        if self.counts:
            c = json.load(open(self.counts)); out["eligibility_counts"] = dict(per_cut=c.get("per_cut"), eligible_only_at_deeper_cut={k: v["n"] for k, v in c.get("eligible_only_at_deeper_cut", {}).items()},
                                                                                X=c.get("X"))
        out["across_runs"] = self.across_runs(c2)
        out["missing_labels_per_arm"] = self.missing
        return out

    def coupled_pair(self, a, b, name):
        """raw and corrected b - a (both deeper cuts), on the poles valid at both; the coupled scheme with its own seed name."""
        ps = self.poles_with([a, b]); D = self.D(ps, name, {(d["col"], d["bin"]) for d in self.c2b.values()} - {(d["col"], d["bin"]) for d in ps})
        ya = [(d["col"], d["bin"], self.one(d["cats"][a])) for d in ps]; yb = [(d["col"], d["bin"], self.one(d["cats"][b])) for d in ps]
        pa, pb = gshare_from(ya), gshare_from(yb); ba, bb = gshare_boot(ya, D), gshare_boot(yb, D)
        t, bt, _ = self.c0_boot(name); res = dict(raw=iv(None if None in (pa, pb) else pb - pa, bb - ba, n=len(ps)))
        pis = {}
        for k, p, bp in ((a, pa, ba), (b, pb, bb)):
            s = self.c2b_sets(k)
            if not s or None in (p, t):
                pis[k] = None; continue
            f = float(np.mean([v for _, v in s])); bf = mean_boot_attached(s, D, k); den = t - f; bden = bt - bf
            ok = den > 0 and float(np.mean(~(bden > 0))) <= 0.025
            pis[k] = ((p - f) / den, np.where(bden > 0, (bp - bf) / np.where(bden > 0, bden, 1), np.nan)) if ok else None
        res["corrected"] = iv(pis[b][0] - pis[a][0], pis[b][1] - pis[a][1], unclipped=True) if pis[a] and pis[b] else dict(status="not estimable")
        return res

    def corrected_levels(self):
        out = {}
        for k in ("K0", "K1", "K2", "Kb"):
            ps = self.poles_with([k]); fcut = k if k != "Kb" else None
            y = [(d["col"], d["bin"], self.one(d["cats"][k])) for d in ps]
            if not y:
                out[k] = dict(status="no data"); continue
            if fcut is None:
                out[k] = dict(raw=gshare_from(y), corrected=None, note="the band has no C2b of its own; no corrected level"); continue
            D = self.D(ps, f"3z/RG/{k}", {(d["col"], d["bin"]) for d in self.c2b.values()} - {(d["col"], d["bin"]) for d in ps})
            p = gshare_from(y); bp = gshare_boot(y, D); s = self.c2b_sets(fcut); t, bt, _ = self.c0_boot(f"3z/RG/{k}")
            if not s or t is None:
                out[k] = dict(raw=p, corrected=None, status="no C2b or C0"); continue
            f = float(np.mean([v for _, v in s])); bf = mean_boot_attached(s, D, k); den = t - f; bden = bt - bf; bad = float(np.mean(~(bden > 0)))
            if den > 0 and bad <= 0.025:
                bpi = np.where(bden > 0, (bp - bf) / np.where(bden > 0, bden, 1), np.nan)
                out[k] = dict(raw=p, raw_ci95=ci(bp), corrected=min(1.0, max(0.0, (p - f) / den)), corrected_ci95=ci(np.clip(bpi, 0, 1)), f=f, t=t, clipped=True)
            else:
                out[k] = dict(raw=p, raw_ci95=ci(bp), corrected="not estimable", f=f, t=t, share_draws_t_minus_f_le0=bad)
        return out

    def band(self, reg):
        out = {}
        for nm, a, b in (("Kb-K2", "Kb", "K2"), ("Kb-K0", "Kb", "K0")):
            pt, bs, n, _ = self.lincomb({a: 1.0, b: -1.0}, f"3z/band/{nm}"); out[nm] = iv(pt, bs, n=n)
        out["Kb_level"] = self.level("Kb", "3z/band/L")
        k2 = [r for r in self.key if r["arm"] == "K2"]; bandp = {(r["col"], r["pole"]) for r in self.key if r["arm"] == "Kb"}
        for tag, rows in (("all_359", k2), ("band_150", [r for r in k2 if (r["col"], r["pole"]) in bandp])):
            out[f"K2_draw_contexts_{tag}"] = dict(n=len(rows), share_in_top1=float(np.mean([r["n_top1"] / r["n"] for r in rows])) if rows else None,
                                                   share_in_top01=float(np.mean([r["n_top01"] / r["n"] for r in rows])) if rows else None,
                                                   share_of_draws_ge2_top1=float(np.mean([r["n_top1"] >= 2 for r in rows])) if rows else None)
        kb = out["Kb-K2"]["ci95"]; pv = reg["P"]["verdict"]
        if None in kb:
            rd = "pending"
        elif kb[0] > 0:
            rd = "Kb - K2 above 0: the mixing of levels costs the label"
        elif kb[0] <= 0 <= kb[1] and "lowers" in pv:
            rd = "Kb - K2 near 0 while P falls: the weak firings themselves carry the fall (the arm detects only about 0.13)"
        else:
            rd = "stated as read (Kb - K2 not above 0)"
        out["reading"] = rd; out["planned_se_Kb_K0"] = math.sqrt(0.414534 / 150); return out

    def mixing_analysis(self):
        if not self.mixing:
            return dict(status="no mixing means file")
        class Row:
            def __init__(self, d):
                self.__dict__.update({k: (float(v) if k.endswith(("_mean", "_sd", "_ge2")) else v) for k, v in d.items()})
        mm = {(int(r["col"]), r["pole"]): Row(r) for r in csv.DictReader(open(self.mixing))}; out = {}
        for cut, cnt, mcol in (("K1", "n_top01", "K1_top01_mean"), ("K2", "n_top1", "K2_top1_mean")):
            ps = self.poles_with([cut]); rows = [(d["col"], d["bin"], d["rows"][cut][cnt] - getattr(mm[(d["col"], d["rows"][cut]["pole"])], mcol), self.one(d["cats"][cut])) for d in ps]
            if len(rows) < 3:
                out[cut] = dict(status="too few", n=len(rows)); continue
            x = np.array([r[2] for r in rows]); y = np.array([r[3] for r in rows])
            X = np.column_stack([np.ones(len(x)), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]
            D = self.D(ps, f"3z/mix/{cut}"); pn = defaultdict(lambda: np.zeros(5))
            for c, _, xi, yi in rows:
                pn[c] += (1.0, xi, yi, xi * xi, xi * yi)
            S = D.sums(dict(pn)); T = sum(S[bb] for bb in D.bins); n, sx, sy, sxx, sxy = T.T
            den = sxx - sx * sx / n; slope = np.where(den > 0, (sxy - sx * sy / n) / np.where(den > 0, den, 1), np.nan)
            out[cut] = dict(slope_per_extra_context=float(b[1]), ci95=ci(slope), intercept=float(b[0]), n=len(rows), deviation_mean=float(x.mean()), deviation_sd=float(x.std()),
                            regressor=f"{cnt} of the {cut} set minus the pole's mean over 2,000 repeated draws ({mcol})", model="linear probability, OLS with intercept")
        return out

    def f4(self):
        out = {}
        for a in ("K0", "K1", "K2", "Kb", "C2b_K0", "C2b_K1", "C2b_K2", "C0"):
            rows = [r for r in self.key if r["arm"] == a]
            out[a] = dict(sets=len(rows), per_set_median_position_median=float(np.median([r["median_position"] for r in rows])),
                          per_set_median_visible_median=float(np.median([r["median_visible60"] for r in rows])),
                          share_sets_median_position_gt64=float(np.mean([r["median_position"] > 64 for r in rows])))
        for a in list(out):
            if True:
                pos = np.array([p for r in self.key if r["arm"] == a for p in r["positions"]])
                if len(pos):
                    out[a].update(median_position_all_shown=float(np.median(pos)), median_visible_all_shown=float(np.median(np.minimum(pos, 60))),
                                                           share_second_half=float(np.mean(pos > 64)))
        half = lambda d: "first" if (d["rows"]["K0"]["median_position"] + d["rows"]["K2"]["median_position"]) / 2 <= 64 else "second"
        hv = {}
        for h in ("first", "second"):
            f = (lambda d, h=h: "K0" in d["rows"] and "K2" in d["rows"] and half(d) == h)
            pt, bs, n, _ = self.lincomb({"K2": 1.0, "K0": -1.0}, f"3z/F4/{h}/P", filt=f)
            hv[h] = dict(P=iv(pt, bs, n=n), L_K0=self.level("K0", f"3z/F4/{h}/K0", filt=f), L_K2=self.level("K2", f"3z/F4/{h}/K2", filt=f),
                         poles=sum(1 for d in self.pole.values() if "K0" in d["rows"] and "K2" in d["rows"] and half(d) == h))
        out["P_within_position_halves"] = hv; out["half_rule"] = "mean of the pole's K0 and K2 sets' median shown positions; first half if <= 64"
        return out

    def across_runs(self, c2):
        out = dict(K0_C2b_one_job=c2["K0"]["one"]["point"], production_C2b_one_job=PROD_C2B_ONE, C0_one_job=c2["C0_one_job"]["point"], production_C0_one_job=PROD_C0_ONE)
        if not self.prod:
            out["K0_against_production"] = "not computed (pass --prod-items and --prod-labels)"; return out
        prod = {}
        for r in self.prod:
            p = r["set_name"].split("/")
            if (r.get("labeller") == "claude-opus-5-5" and r.get("study_code") == "3g" and len(p) == 5 and p[1] == "Qwen3-32B" and p[3] == "A"
                    and r.get("role", "main") == "main" and r.get("valid")):
                prod[(int(p[2][1:]), p[4])] = category(r["output"], r["n"])[0]
        ps = [d for d in self.poles_with(["K0"]) if (d["col"], d["rows"]["K0"]["pole"]) in prod]
        vals = [(d["col"], d["bin"], self.one(d["cats"]["K0"]) - self.one(prod[(d["col"], d["rows"]["K0"]["pole"])])) for d in ps]
        if vals:
            D = self.D(ps, "3z/across/K0-prod")
            out["K0_against_production"] = dict(mean_shift=iv(gshare_from(vals), gshare_boot(vals, D), n=len(vals)),
                                                flip_rate=float(np.mean([v != 0 for _, _, v in vals])))
        return out


def run(data=HERE, B=B_DEF):
    Z = read_gz(os.path.join(data, "labels_cut_depth.jsonl.gz"))
    key = key_from_records(Z)
    L = {r["set_id"]: r["output"] for r in Z if r.get("valid")}
    mismatch = sum((category(r["output"], r["n"])[0] if r.get("valid") else None) != r.get("category") for r in Z)
    prod = read_gz(os.path.join(data, "labels_replication.jsonl.gz"))
    mix = os.path.join(data, "cut_depth_mixing_means.csv")
    sc = Scorer(key, L, B, mix if os.path.exists(mix) else None, prod)
    reg = sc.registered(); out = dict(study="cut depth (3z)", boot=B, X=X_BOUND, registered=reg, descriptive=sc.descriptive(reg))
    out["categories_recomputed"] = dict(labels=len(Z), differ_from_stored=mismatch)
    return out


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return None
    return o


def f3(x):
    return "None" if x is None else f"{x:.3f}"


def g3(x):
    return "None" if x is None else f"{x:+.3f}"


def show(d, sign=False):
    f = g3 if sign else f3
    return f"{f(d['point'])} [{f(d['ci95'][0])}, {f(d['ci95'][1])}]"


def verdict(v):
    return v.split(" (on Qwen3-32B")[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=HERE); ap.add_argument("--boot", type=int, default=B_DEF); ap.add_argument("--json")
    a = ap.parse_args()
    r = clean(run(a.data, a.boot)); g = r["registered"]; d = r["descriptive"]; L = d["levels"]; sp = d["split"]; c2 = d["C2b_by_cut"]
    print(f"categories recomputed from raw output: {r['categories_recomputed']['labels']} labels, {r['categories_recomputed']['differ_from_stored']} differ from the stored category")
    rows = [
        ("one-job share, top 0.1% (registered cut, labelled afresh) [95%]", show(L["K0"]), "0.451 [0.399, 0.505]"),
        ("one-job share, top 1% [95%]", show(L["K1"]), "0.291 [0.240, 0.340]"),
        ("one-job share, top 5% [95%]", show(L["K2"]), "0.152 [0.115, 0.190]"),
        ("one-job share, band (top 5% outside top 1%) [95%] (poles)", show(L["Kb"]) + f" ({L['Kb']['n']})", "0.173 [0.116, 0.233] (150)"),
        ("P: top 5% minus top 0.1% [95%]", show(g["P"], True), "-0.299 [-0.357, -0.242]"),
        ("P: verdict", verdict(g["P"]["verdict"]), "a deeper cut (top 5 %) lowers the one-job share"),
        ("P: caveat from the joint-reading rule", str(g["P"]["joint_reading"]["caveat"]), "None"),
        ("S1: top 1% minus top 0.1% [95%]", show(g["S1"], True), "-0.160 [-0.226, -0.096]"),
        ("S1: verdict", verdict(g["S1"]["verdict"]), "a deeper cut (top 1 %) lowers the one-job share"),
        ("S1: caveat from the joint-reading rule", str(g["S1"]["joint_reading"]["caveat"]), "possibly a labeller effect"),
        ("slope per tenfold widening [95%]", show(d["slope_per_decade"], True), "-0.175 [-0.211, -0.138]"),
        ("not understood: top 0.1% / 1% / 5%", " / ".join(f3(sp[k]["nu"]["point"]) for k in ("K0", "K1", "K2")), "0.09 / 0.30 / 0.52"),
        ("more than one job: top 0.1% / 1% / 5%", " / ".join(f3(sp[k]["multi"]["point"]) for k in ("K0", "K1", "K2")), "0.46 / 0.41 / 0.33"),
        ("poles one job -> other / other -> one job (top 0.1% to top 5%)", f"{d['transitions_K0_to_K2'].get('1->0')} / {d['transitions_K0_to_K2'].get('0->1')}", "126 / 18"),
        ("band minus top 5% [95%]", show(d["band"]["Kb-K2"], True), "+0.020 [-0.060, +0.102]"),
        ("known mixtures called one job: top 0.1% / 1% / 5%", " / ".join(f3(c2[k]["one"]["point"]) for k in ("K0", "K1", "K2")), "0.28 / 0.15 / 0.10"),
        ("known mixtures called multi-job: top 0.1% / 1% / 5%", " / ".join(f3(c2[k]["multi"]["point"]) for k in ("K0", "K1", "K2")), "0.52 / 0.47 / 0.25"),
        ("single-token sets called one job", f3(c2["C0_one_job"]["point"]), "0.924"),
        ("fresh top 0.1% minus production labels of the same poles [95%]; flip rate",
         show(d["across_runs"]["K0_against_production"]["mean_shift"], True) + f"; {f3(d['across_runs']['K0_against_production']['flip_rate'])}", "-0.043 [-0.100, +0.018]; 0.337"),
        ("P on poles whose sets are not token-same [95%]", show(d["token_sameness"]["P_not_token_same"], True), "-0.302 (interval not printed)"),
    ]
    w = max(len(x[0]) for x in rows)
    print(f"\n{'quantity':{w}}  {'recomputed':52}  paper")
    for q, got, paper in rows:
        print(f"{q:{w}}  {got:52}  {paper}")
    print("\nThe full result, including the corrected readings, the shape test, the mixing and position analyses and the by-third levels, is\nwritten by --json.")
    if a.json:
        open(a.json, "w").write(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
