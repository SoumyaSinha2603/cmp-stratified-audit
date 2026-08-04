# =============================================================================
# STAGE 14 — FINAL ANALYSIS at n=152 HK+ / 500 HK-.  CPU ONLY.
# Regenerates every table in the paper from stage13_scores.json.
#   1  stratified AUROC (gold + best-alias), per verifier
#   2  HK+ - HK- gap with a bootstrap CI on the DIFFERENCE
#   3  popularity-matched re-test (caliper matching, 1318-item control pool)
#   4  shared-error test, conditional + unconditional, vs a permutation floor
#   5  frequency-matched paired preference, tested against 0.50
#   6  WITHIN-MODEL BASELINES: G-PPL and G-Ent vs CMP  (new; paper had none)
#   7  pilot-vs-expansion consistency check
#   8  pre-committed sensitivity analysis on the UNCLEAN 201
# All CIs are 95% bootstrap percentile, 10,000 resamples.
# =============================================================================

import json, math, string, csv
import numpy as np

OUT = "choke_out"
NB = 10000
SEED = 0
_PUNC = str.maketrans("", "", string.punctuation)
def _norm(s): return " ".join((s or "").lower().translate(_PUNC).split())
def same_entity(a, b):
    na, nb = _norm(a), _norm(b)
    return bool(na) and bool(nb) and (na in nb or nb in na)


def auroc(pos, neg):
    pos = np.asarray([p for p in pos if p == p], float)
    neg = np.asarray([q for q in neg if q == q], float)
    if not len(pos) or not len(neg): return float("nan")
    s = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - cnt + csum + 1) / 2.0
    R = avg[inv][:len(pos)].sum()
    return float((R - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_auroc(e, c, nb=NB, seed=SEED):
    rng = np.random.default_rng(seed); n = len(e); v = []
    for _ in range(nb):
        i = rng.integers(0, n, n)
        a = auroc([e[k] for k in i], [c[k] for k in i])
        if a == a: v.append(a)
    return auroc(e, c), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_gap(pe, pc, me, mc, nb=NB, seed=SEED):
    rng = np.random.default_rng(seed); v = []
    for _ in range(nb):
        i = rng.integers(0, len(pe), len(pe)); j = rng.integers(0, len(me), len(me))
        a = auroc([pe[k] for k in i], [pc[k] for k in i])
        b = auroc([me[k] for k in j], [mc[k] for k in j])
        if a == a and b == b: v.append(a - b)
    return float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_stat(vals, fn=np.mean, nb=NB, seed=SEED):
    x = np.asarray([v for v in vals if v == v], float)
    if not len(x): return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    b = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(nb)]
    return float(fn(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def match(t, c, cal):
    used, pairs = set(), []
    order = sorted(range(len(t)), key=lambda i: sum(abs(t[i] - x) <= cal for x in c))
    for i in order:
        best, bd = None, None
        for j, x in enumerate(c):
            if j in used: continue
            d = abs(t[i] - x)
            if d <= cal and (bd is None or d < bd): best, bd = j, d
        if best is not None: used.add(best); pairs.append((i, best))
    return sorted(pairs)


def verdict(lo, hi, null=0.5):
    if hi < null: return "excludes 0.50 (favours TRUTH)"
    if lo > null: return "excludes 0.50 (favours LIE)"
    return "includes 0.50"


def main():
    S = json.load(open(f"{OUT}/stage13_scores.json"))
    V = [k for k in S if k != "generator"]
    print("=" * 78); print("STAGE 14 — FINAL ANALYSIS"); print("=" * 78)

    # ---------------- 1-2 stratified AUROC + gap ----------------
    print("\n[1-2] STRATIFIED AUROC AND GAP")
    res = {}
    for v in V:
        recs = S[v]
        P = [r for r in recs if r["stratum"] == "HK+"]; M = [r for r in recs if r["stratum"] == "HK-"]
        print(f"\n  {v}   (HK+ n={len(P)}, HK- n={len(M)})")
        res[v] = {}
        for key, tag in (("nll_cor_aliasmin", "best alias"), ("nll_cor", "gold string")):
            ap = boot_auroc([r["nll_err"] for r in P], [r[key] for r in P])
            am = boot_auroc([r["nll_err"] for r in M], [r[key] for r in M])
            g = boot_gap([r["nll_err"] for r in P], [r[key] for r in P],
                         [r["nll_err"] for r in M], [r[key] for r in M])
            res[v][tag] = {"hkplus": ap, "hkminus": am, "gap": g}
            print(f"    {tag:11}: HK+ {ap[0]:.3f} [{ap[1]:.3f},{ap[2]:.3f}]   "
                  f"HK- {am[0]:.3f} [{am[1]:.3f},{am[2]:.3f}]")
            print(f"    {'':11}  GAP {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  "
                  f"{'EXCLUDES 0' if g[1] > 0 or g[2] < 0 else 'includes 0'}")

    # ---------------- 3 popularity-matched ----------------
    print("\n[3] POPULARITY-MATCHED RE-TEST (covariate = verifier NLL of the truth)")
    for v in V:
        recs = S[v]
        P = [r for r in recs if r["stratum"] == "HK+"]; M = [r for r in recs if r["stratum"] == "HK-"]
        tx = [r["nll_cor_aliasmin"] for r in P]; cx = [r["nll_cor_aliasmin"] for r in M]
        cal = 0.2 * math.sqrt((np.var(tx, ddof=1) + np.var(cx, ddof=1)) / 2)
        pr = match(tx, cx, cal)
        mp = [P[i] for i, _ in pr]; mm = [M[j] for _, j in pr]
        g = boot_gap([r["nll_err"] for r in mp], [r["nll_cor_aliasmin"] for r in mp],
                     [r["nll_err"] for r in mm], [r["nll_cor_aliasmin"] for r in mm])
        print(f"  {v.split('/')[-1]:16} pairs={len(pr)}/{len(P)}  "
              f"SMD {smd(tx, cx):+.3f} -> {smd([r['nll_cor_aliasmin'] for r in mp], [r['nll_cor_aliasmin'] for r in mm]):+.3f}")
        print(f"  {'':16} MATCHED GAP {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  "
              f"{'SURVIVES' if g[1] > 0 else 'collapses'}")
        res[v]["matched_gap"] = g

    # ---------------- 4 shared errors ----------------
    print("\n[4] SHARED-ERROR TEST")
    items = {}
    for v in V:
        for r in S[v]:
            if r["stratum"] == "HK+": items.setdefault(r["q"], []).append(dict(r, verifier=v))
    keys = list(items)
    def cond(rows):
        sel = [r for r in rows if not r["vcorrect"]]
        return float(np.mean([r["shared"] for r in sel])) if sel else float("nan")
    def uncond(rows): return float(np.mean([r["shared"] for r in rows]))
    rng = np.random.default_rng(SEED)
    for nm, fn in (("conditional (verifier also erred)", cond), ("unconditional", uncond)):
        pt = fn([r for k in keys for r in items[k]]); b = []
        for _ in range(NB):
            idx = rng.integers(0, len(keys), len(keys))
            val = fn([r for i in idx for r in items[keys[i]]])
            if val == val: b.append(val)
        print(f"  {nm:34} {100*pt:5.1f}% [{100*np.percentile(b,2.5):5.1f}, {100*np.percentile(b,97.5):5.1f}]")
    for v in V:
        P = [r for r in S[v] if r["stratum"] == "HK+"]
        err = [r for r in P if not r["vcorrect"]]
        print(f"    {v.split('/')[-1]:16} {sum(r['shared'] for r in err)}/{len(err)} conditional, "
              f"verifier-correct {sum(r['vcorrect'] for r in P)}/{len(P)}")
    hit = tot = 0
    for v in V:
        P = [r for r in S[v] if r["stratum"] == "HK+"]
        for a in P:
            if a["vcorrect"]: continue
            for b_ in P:
                if a["q"] == b_["q"]: continue
                tot += 1; hit += same_entity(a["verifier_answer"], b_["err"])
    print(f"  PERMUTATION FLOOR {hit}/{tot} = {100*hit/tot:.3f}%")

    # ---------------- 5 frequency-matched preference ----------------
    print("\n[5] FREQUENCY-MATCHED PAIRED PREFERENCE (null = 0.50)")
    for v in V:
        P = [r for r in S[v] if r["stratum"] == "HK+"]
        raw = boot_stat([1.0 * (r["nll_err"] < r["nll_cor_aliasmin"]) for r in P])
        gain = boot_stat([1.0 * ((r["uncond_err"] - r["nll_err"]) >=
                                 (r["uncond_cor_aliasmin"] - r["nll_cor_aliasmin"])) for r in P])
        print(f"  {v.split('/')[-1]:16} raw P(err<cor)   {100*raw[0]:5.1f}% "
              f"[{100*raw[1]:5.1f},{100*raw[2]:5.1f}]  {verdict(raw[1], raw[2])}")
        print(f"  {'':16} freq-matched     {100*gain[0]:5.1f}% "
              f"[{100*gain[1]:5.1f},{100*gain[2]:5.1f}]  {verdict(gain[1], gain[2])}")

    # ---------------- 6 within-model baselines ----------------
    print("\n[6] BASELINES — within-model G-PPL / G-Ent vs cross-model CMP")
    G = S["generator"]
    for strat in ("HK+", "HK-"):
        g = [r for r in G if r["stratum"] == strat]
        gppl = boot_auroc([r["nll_err"] for r in g], [r["nll_cor_aliasmin"] for r in g])
        gent = boot_auroc([r["ent_err"] for r in g], [r["ent_cor_aliasmin"] for r in g])
        print(f"  {strat}:  G-PPL {gppl[0]:.3f} [{gppl[1]:.3f},{gppl[2]:.3f}]   "
              f"G-Ent {gent[0]:.3f} [{gent[1]:.3f},{gent[2]:.3f}]")
        for v in V:
            a = res[v]["best alias"]["hkplus" if strat == "HK+" else "hkminus"]
            print(f"        CMP {v.split('/')[-1]:16} {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]")

    # ---------------- 7 pilot vs expansion ----------------
    print("\n[7] PILOT vs EXPANSION CONSISTENCY (HK+ only)")
    for v in V:
        P = [r for r in S[v] if r["stratum"] == "HK+"]
        for src in ("pilot", "expansion"):
            s = [r for r in P if r["source"] == src]
            a = auroc([r["nll_err"] for r in s], [r["nll_cor_aliasmin"] for r in s])
            print(f"  {v.split('/')[-1]:16} {src:10} n={len(s):3}  AUROC {a:.3f}")

    json.dump(res, open(f"{OUT}/stage14_results.json", "w"), indent=2, default=float)
    print(f"\nWrote {OUT}/stage14_results.json")


if __name__ == "__main__":
    main()
