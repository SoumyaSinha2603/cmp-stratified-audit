#!/usr/bin/env python3
# =============================================================================
# STAGE 21 — VERIFIER-VERIFIER REFERENCE RATE (amendment A13).  CPU ONLY.
#
# Implements the A13 specification in prereg/PREREG_Stage5_Reanalysis_ANON.md §7:
#   E     = HK+ items on which BOTH verifiers erred (vcorrect False for both)
#   R_vv  = share of E on which the two verifiers' greedy answers are equivalent
#           under the same screen used elsewhere (stage14.same_entity:
#           normalised bidirectional substring containment; empty -> not same)
#   Wilson 95% interval (primary) and percentile bootstrap, 10,000 resamples,
#   seed 0 (stage14.boot_stat).  No clustering: one observation per item.
#   Secondary, descriptive: three-way agreement count (generator error, Qwen
#   answer and Llama answer mutually equivalent).
#
# PROVENANCE.  A13 was specified and computed on 2026-09-15 in an interactive
# session whose code was not saved as a file.  This script was written on
# 2026-10-28 to the A13 text, after the fact, so that the logged values are
# re-derivable here; it is checked against them below and fails loudly if it
# does not reproduce them.  It is NOT the original computation.
# =============================================================================
import json, math
import numpy as np
from stage14_final_analysis import same_entity, _norm, boot_stat

OUT = "choke_out"
Q, L = "Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"
LOGGED = {"E": 40, "same": 9, "empty": 1, "wilson": (12.3, 37.5),
          "boot": (10.0, 35.0), "threeway": 3}


def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    S = json.load(open(f"{OUT}/stage13_scores.json", encoding="utf-8"))
    qv = {r["row_id"]: r for r in S[Q] if r["stratum"] == "HK+"}
    lv = {r["row_id"]: r for r in S[L] if r["stratum"] == "HK+"}
    assert qv.keys() == lv.keys() and len(qv) == 152
    E = sorted(i for i in qv if not qv[i]["vcorrect"] and not lv[i]["vcorrect"])
    obs, empty, three = [], 0, 0
    for i in E:
        a, b, g = qv[i]["verifier_answer"], lv[i]["verifier_answer"], qv[i]["err"]
        assert g == lv[i]["err"]
        if not _norm(a) or not _norm(b):
            empty += 1
        s = same_entity(a, b)
        obs.append(1.0 if s else 0.0)
        if s and same_entity(g, a) and same_entity(g, b):
            three += 1
    n, k = len(E), int(sum(obs))
    wl, wh = wilson(k, n)
    _, bl, bh = boot_stat(obs)
    res = {"amendment": "A13", "E": n, "same": k, "R_vv": k / n,
           "rows_with_empty_verifier_answer": empty,
           "wilson95_pct": [round(100 * wl, 1), round(100 * wh, 1)],
           "bootstrap95_pct": [round(100 * bl, 1), round(100 * bh, 1)],
           "bootstrap": {"resamples": 10000, "seed": 0},
           "comparator_screen_conditional_sharing": "29/138 = 21.0%",
           "interval_contains_comparator": wl <= 29 / 138 <= wh,
           "secondary_threeway_agreement": three}
    print(json.dumps(res, indent=1))
    ok = (n == LOGGED["E"] and k == LOGGED["same"] and empty == LOGGED["empty"]
          and tuple(res["wilson95_pct"]) == LOGGED["wilson"]
          and tuple(res["bootstrap95_pct"]) == LOGGED["boot"]
          and three == LOGGED["threeway"])
    print("\nMATCHES THE VALUES LOGGED IN A13:", ok)
    json.dump(res, open(f"{OUT}/stage21_verifier_reference_rate.json", "w"), indent=1)
    if not ok:
        raise SystemExit("Does not reproduce A13 as logged. Report; do not adjust.")


if __name__ == "__main__":
    main()
