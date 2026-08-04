#!/usr/bin/env python3
"""
Stage 18 — the pre-committed unclean-set sensitivity analysis. CPU only.

THE PRE-COMMITMENT, quoted from CLEANING_PROTOCOL.md (fixed 2026-07-30, before any
expansion candidate existed):

    "Because cleaning is a judgement step, the primary analysis is repeated on the
     UNCLEAN candidate set (all raw HK+, no drops). If the headline gap changes sign or
     loses significance under unclean data, cleaning is load-bearing and this is reported
     prominently in the results rather than in an appendix."

This file implements exactly that rule and prints its verdict. The rule was written before
the data existed and is applied here without modification.

INPUTS
  choke_out/stage13_scores.json                 152 clean HK+ and 500 HK-
  choke_out/stage13_scores_unclean_delta.json   the 49 dropped candidates (stage 17)

The union of the two HK+ sets is the 201-candidate unclean set. HK- is identical in both
arms — the sensitivity varies the HK+ side only, which is the side cleaning touched.

Every statistical routine is IMPORTED from stage14_final_analysis and stage16_baselines.
Nothing is reimplemented, so the clean and unclean arms cannot diverge through an
implementation difference rather than a data difference.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

import stage14_final_analysis as S14
import stage16_baselines as S16

OUT = Path(__file__).resolve().parent / "choke_out"
VERIFIERS = ["Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"]


def load_arms():
    clean = json.loads((OUT / "stage13_scores.json").read_text(encoding="utf-8"))
    delta_path = OUT / "stage13_scores_unclean_delta.json"
    if not delta_path.exists():
        sys.exit(
            "MISSING: choke_out/stage13_scores_unclean_delta.json\n"
            "Run stage17_score_unclean_delta.py on a GPU first. That is the only\n"
            "remaining GPU dependency in this project."
        )
    delta = json.loads(delta_path.read_text(encoding="utf-8"))

    for tag in ["generator"] + VERIFIERS:
        assert tag in delta, f"delta missing {tag}"
        assert len(delta[tag]) == 49, f"{tag}: expected 49 dropped rows, got {len(delta[tag])}"
    return clean, delta


def arm(clean, delta, tag, use_delta):
    """HK+ rows for one arm; HK- is shared and never varies."""
    hp = [r for r in clean[tag] if r["stratum"] == "HK+"]
    if use_delta:
        hp = hp + delta[tag]
    hm = [r for r in clean[tag] if r["stratum"] == "HK-"]
    return hp, hm


def analyse(hp, hm, tag):
    """Stratified AUROC, gap, and caliper-matched gap — stage14's §1-3, unchanged."""
    a_p = S14.boot_auroc([r["nll_err"] for r in hp], [r["nll_cor_aliasmin"] for r in hp])
    a_m = S14.boot_auroc([r["nll_err"] for r in hm], [r["nll_cor_aliasmin"] for r in hm])
    gap = S14.boot_gap([r["nll_err"] for r in hp], [r["nll_cor_aliasmin"] for r in hp],
                       [r["nll_err"] for r in hm], [r["nll_cor_aliasmin"] for r in hm])
    tx = [r["nll_cor_aliasmin"] for r in hp]
    cx = [r["nll_cor_aliasmin"] for r in hm]
    cal = 0.2 * math.sqrt((np.var(tx, ddof=1) + np.var(cx, ddof=1)) / 2)
    pr = S14.match(tx, cx, cal)
    mp = [hp[i] for i, _ in pr]
    mm = [hm[j] for _, j in pr]
    mgap = S14.boot_gap([r["nll_err"] for r in mp], [r["nll_cor_aliasmin"] for r in mp],
                        [r["nll_err"] for r in mm], [r["nll_cor_aliasmin"] for r in mm])
    return {"n_hkplus": len(hp), "auroc_hkplus": a_p, "auroc_hkminus": a_m,
            "gap": gap, "matched_gap": mgap, "pairs": f"{len(pr)}/{len(hp)}"}


def main() -> None:
    clean, delta = load_arms()
    print("=" * 78)
    print("STAGE 18 — PRE-COMMITTED UNCLEAN-SET SENSITIVITY (CLEANING_PROTOCOL.md)")
    print("  clean arm: 152 HK+   unclean arm: 201 HK+   HK-: 500 in both")
    print("=" * 78)

    results, verdicts = {}, []
    for v in VERIFIERS:
        results[v] = {}
        for label, use in (("clean", False), ("unclean", True)):
            hp, hm = arm(clean, delta, v, use)
            results[v][label] = analyse(hp, hm, v)
        print(f"\n{v}")
        for label in ("clean", "unclean"):
            r = results[v][label]
            g, mg = r["gap"], r["matched_gap"]
            print(f"  {label:8} n_HK+={r['n_hkplus']:3}  "
                  f"HK+ {r['auroc_hkplus'][0]:.3f} [{r['auroc_hkplus'][1]:.3f},{r['auroc_hkplus'][2]:.3f}]  "
                  f"HK- {r['auroc_hkminus'][0]:.3f}")
            print(f"  {'':8} gap {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]   "
                  f"matched {mg[0]:+.3f} [{mg[1]:+.3f},{mg[2]:+.3f}]  ({r['matched_gap'] and r['pairs']})")

        # ---- the pre-committed decision rule, applied verbatim ----
        c, u = results[v]["clean"], results[v]["unclean"]
        sign_change = (c["gap"][0] > 0) != (u["gap"][0] > 0)
        lost_sig_gap = c["gap"][1] > 0 and u["gap"][1] <= 0
        lost_sig_matched = c["matched_gap"][1] > 0 and u["matched_gap"][1] <= 0
        fired = sign_change or lost_sig_gap or lost_sig_matched
        verdicts.append(fired)
        print(f"  RULE: sign change {sign_change} | gap lost significance {lost_sig_gap} "
              f"| matched gap lost significance {lost_sig_matched}  -> "
              f"{'CLEANING IS LOAD-BEARING — report in §7' if fired else 'robust to cleaning'}")

    # ---- baselines under the unclean HK+ (the 'right' class of §7.4) ----
    print("\n" + "-" * 78)
    print("§7.4 baselines under the unclean HK+ set (raw own-answer convention, as accepted)")
    G_hp_c, _ = arm(clean, delta, "generator", False)
    G_hp_u, G_hm = arm(clean, delta, "generator", True)
    base = {}
    for label, R in (("clean", G_hp_c), ("unclean", G_hp_u)):
        base[label] = {
            "G-PPL": S16.boot([r["nll_err"] for r in G_hm], [r["nll_cor"] for r in R]),
            "G-Ent": S16.boot([r["ent_err"] for r in G_hm], [r["ent_cor"] for r in R]),
        }
        for v in VERIFIERS:
            hp, hm = arm(clean, delta, v, label == "unclean")
            W = {r["q"]: r for r in hm}
            Rm = {r["q"]: r for r in hp}
            base[label][f"CMP-{v.split('/')[-1]}"] = S16.boot(
                [W[r["q"]]["nll_err"] for r in G_hm], [Rm[r["q"]]["nll_cor"] for r in R])
        print(f"  [{label}] " + "  ".join(
            f"{k} {a[0]:.3f}" for k, (a) in
            ((k, v_) for k, v_ in base[label].items())))

    overall = any(verdicts)
    print("\n" + "=" * 78)
    print("VERDICT: " + ("cleaning is LOAD-BEARING for at least one verifier — "
                         "report this prominently in §7, per the pre-commitment."
                         if overall else
                         "the headline survives the unclean set for both verifiers — "
                         "report in the appendix, per the pre-commitment."))
    print("=" * 78)

    (OUT / "stage18_unclean_sensitivity.json").write_text(json.dumps(
        {"rule": "CLEANING_PROTOCOL.md pre-committed sensitivity analysis",
         "arms": {"clean_hkplus": 152, "unclean_hkplus": 201, "hkminus": 500},
         "stratified": results, "baselines": base,
         "cleaning_load_bearing": bool(overall)}, indent=1, default=float), encoding="utf-8")
    print(f"[written] {OUT / 'stage18_unclean_sensitivity.json'}")


if __name__ == "__main__":
    main()
