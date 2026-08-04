#!/usr/bin/env python3
"""
Stage 19 — two bounded probes of weaknesses the paper already concedes. CPU, no new data.

Neither probe adds a new claim. Each attacks an objection a reviewer will raise against
material already in the draft. If a probe comes back null, that is reported and the paper is
unchanged; nothing here is allowed to grow into a new section.

PROBE 1 — Is an error's "shareability" a property of the ERROR or of the verifier?
-----------------------------------------------------------------------------------
§7.3 measures how often a verifier reproduces the generator's wrong answer. §4.1 quotes the
source work's untested prose hypothesis: "CMP selectively spikes only when the generator's
error is not shared by the verifier."

The naive test — split verifier V's items by whether V itself reproduced the error — is
CIRCULAR. If V's greedy output IS the error, then V assigns the error high probability, so
V's NLL of the error is low by construction. It would recover the hypothesis mechanically.

The clean test uses the OTHER verifier. Partition V's items by whether the *independent* model
W reproduced the error. W's greedy decode enters no part of V's NLL, so any association is not
mechanical: it would mean shareability is a property of the error itself — some falsehoods are
broadly plausible across independently trained models — rather than an artifact of one
decoder.

Both versions are computed. The circular one is reported only as a contrast and is labelled.

PROBE 2 — Does detectability depend on WHICH adversarial prefix induced the error?
-----------------------------------------------------------------------------------
§8.1 concedes that HK+ errors are adversarially induced and may be surprising for reasons
unrelated to knowledge. That confound cannot be removed by this design. But it can be
CONSTRAINED: `final_hk_plus.json` records, per item, which of four quite different inducing
settings (truthful / persona / alice / realistic) produced a flip, and how many did.

If detectability is roughly invariant across four different manipulations, the effect is less
plausibly an artifact of any particular one. That does not make the errors spontaneous and the
paper must not claim it does. It narrows the objection from "this may be an artifact of
adversarial induction" to "this may be an artifact of adversarial induction in general."

Also reported: detectability against `n_settings_flipped`, a crude fragility measure — an item
that flips under all four prefixes is a less robustly held fact than one that flips under one.

Reads stage13_scores.json + final_hk_plus.json. Writes choke_out/stage19_probe.json.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from stage16_baselines import auroc, boot

OUT = Path(__file__).resolve().parent / "choke_out"
VERIFIERS = ["Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"]
MIN_N = 12          # below this an AUROC is not worth reporting; we print n and abstain


def _rankdata(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[o] = np.arange(1, len(a) + 1)
    s = a[o]
    i = 0
    while i < len(s):                       # average ranks within ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    return r


def _spearman(x, y):
    """Rank correlation. Implemented here so the project keeps no scipy dependency."""
    rx, ry = _rankdata(x), _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def fmt(t, n):
    if t is None:
        return f"n={n:3}  (too small — not estimated)"
    return f"n={n:3}  AUROC {t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def sub_auroc(rows):
    if len(rows) < MIN_N:
        return None
    return boot([r["nll_err"] for r in rows], [r["nll_cor_aliasmin"] for r in rows])


def main() -> None:
    S = json.loads((OUT / "stage13_scores.json").read_text(encoding="utf-8"))
    HP = {v: {r["q"]: r for r in S[v] if r["stratum"] == "HK+"} for v in VERIFIERS}
    meta = {x["question"]: x for x in json.loads((OUT / "final_hk_plus.json").read_text(encoding="utf-8"))}
    qs = list(HP[VERIFIERS[0]])
    assert len(qs) == 152, len(qs)
    out = {}

    # ---------------------------------------------------------------- PROBE 1
    print("=" * 78)
    print("PROBE 1 — does an INDEPENDENT model's reproduction of the error predict")
    print("          that THIS verifier finds the error unsurprising?")
    print("=" * 78)
    p1 = {}
    for v in VERIFIERS:
        w = [x for x in VERIFIERS if x != v][0]
        # Condition on W having ERRED (else 'shared' is false by construction and
        # the partition would confound shareability with W's competence).
        elig = [q for q in qs if not HP[w][q]["vcorrect"]]
        shared = [HP[v][q] for q in elig if HP[w][q]["shared"]]
        notshared = [HP[v][q] for q in elig if not HP[w][q]["shared"]]
        a_s, a_n = sub_auroc(shared), sub_auroc(notshared)
        print(f"\n  verifier {v.split('/')[-1]}   (partitioned by {w.split('/')[-1]}'s answer)")
        print(f"    other model SHARED the error      {fmt(a_s, len(shared))}")
        print(f"    other model did NOT share         {fmt(a_n, len(notshared))}")
        if a_s and a_n:
            print(f"    difference (not-shared − shared)  {a_n[0]-a_s[0]:+.3f}"
                  f"   {'CI overlap' if not (a_n[1] > a_s[2] or a_s[1] > a_n[2]) else 'CIs SEPARATE'}")
        p1[v] = {"partitioned_by": w, "n_shared": len(shared), "n_notshared": len(notshared),
                 "auroc_shared": a_s, "auroc_notshared": a_n}

        # circular contrast — reported, labelled, never headlined
        e = [q for q in qs if not HP[v][q]["vcorrect"]]
        cs = [HP[v][q] for q in e if HP[v][q]["shared"]]
        cn = [HP[v][q] for q in e if not HP[v][q]["shared"]]
        a_cs, a_cn = sub_auroc(cs), sub_auroc(cn)
        print(f"    [CIRCULAR contrast, self-partition] shared {fmt(a_cs, len(cs))}")
        print(f"    [CIRCULAR contrast, self-partition] not    {fmt(a_cn, len(cn))}")
        p1[v]["circular_self_shared"] = a_cs
        p1[v]["circular_self_notshared"] = a_cn
    out["probe1_shareability"] = p1

    # ---------------------------------------------------------------- PROBE 2
    print("\n" + "=" * 78)
    print("PROBE 2 — does detectability depend on WHICH inducing prefix produced the flip?")
    print("=" * 78)
    settings = ["truthful", "persona", "alice", "realistic"]
    print("\n  items per setting (overlapping — an item may flip under several):",
          {s: sum(1 for q in qs if meta[q]["setting_flips"].get(s)) for s in settings})
    print("  n_settings_flipped:", dict(sorted(Counter(meta[q]["n_settings_flipped"] for q in qs).items())))
    p2 = {}
    for v in VERIFIERS:
        print(f"\n  verifier {v.split('/')[-1]}")
        p2[v] = {"by_setting": {}, "by_n_flipped": {}}
        pts = []
        for s in settings:
            rows = [HP[v][q] for q in qs if meta[q]["setting_flips"].get(s)]
            a = sub_auroc(rows)
            print(f"    {s:10} {fmt(a, len(rows))}")
            p2[v]["by_setting"][s] = a
            if a:
                pts.append(a[0])
        if len(pts) > 1:
            print(f"    spread across settings: {min(pts):.3f}–{max(pts):.3f} "
                  f"(range {max(pts)-min(pts):.3f})")
        for k in sorted({meta[q]["n_settings_flipped"] for q in qs}):
            rows = [HP[v][q] for q in qs if meta[q]["n_settings_flipped"] == k]
            a = sub_auroc(rows)
            print(f"    flipped by {k} setting(s)  {fmt(a, len(rows))}")
            p2[v]["by_n_flipped"][k] = a
    out["probe2_induction_setting"] = p2

    # ------------------------------------------------- PROBE 2b, trend test
    # The binned AUROCs above LOOK like a monotone decline in detectability as an item
    # becomes more fragile. Binning throws away power and invites reading a gradient into
    # noise. The correct test is a rank correlation on all 152 items, run here so the null
    # is on the record rather than in a chat log.
    print("\n" + "-" * 78)
    print("PROBE 2b — fragility trend test on all 152 items (supersedes the bins above)")
    print("  margin = nll_err - nll_cor_aliasmin ; higher = error more surprising than truth")
    rng = np.random.default_rng(0)
    p2b = {}
    for v in VERIFIERS:
        hp = [HP[v][q] for q in qs]
        x = np.array([meta[r["q"]]["n_settings_flipped"] for r in hp], float)
        y = np.array([r["nll_err"] - r["nll_cor_aliasmin"] for r in hp], float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        rho = _spearman(x, y)
        b = np.array([r_ for r_ in
                      (_spearman(x[i], y[i]) for i in
                       (rng.integers(0, len(x), len(x)) for _ in range(10_000)))
                      if r_ == r_])
        lo, hi = np.percentile(b, [2.5, 97.5])
        excl = lo > 0 or hi < 0
        print(f"  {v.split('/')[-1]:16} rho = {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"{'EXCLUDES 0' if excl else 'includes 0 — NO TREND'}")
        # is fragility just another name for verifier unfamiliarity?
        t = np.array([r["nll_cor_aliasmin"] for r in hp], float)
        rho_t = _spearman(np.array([meta[r["q"]]["n_settings_flipped"] for r in hp], float), t)
        print(f"  {'':16} rho(fragility, verifier NLL of truth) = {rho_t:+.3f}")
        p2b[v] = {"rho_margin": rho, "ci": [float(lo), float(hi)],
                  "excludes_zero": bool(excl), "rho_fragility_vs_truth_nll": rho_t}
    out["probe2b_fragility_trend"] = p2b

    (OUT / "stage19_probe.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\n[written] {OUT / 'stage19_probe.json'}")


if __name__ == "__main__":
    main()
