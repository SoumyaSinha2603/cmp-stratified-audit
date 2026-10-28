#!/usr/bin/env python3
# =============================================================================
# STAGE 22 — CONDITIONAL SHARING BY CLEANING ARM (Appendix A, Table 8).  CPU ONLY.
#
# Screen-derived conditional sharing (verifier also erred) on the clean 152, the
# 49 restored candidates, and the unclean 201 = clean + restored. Counts the
# `shared` flag over rows with vcorrect == False, after first checking that every
# flag equals stage14.same_entity(err, verifier_answer), so the table uses the
# identical screen as Section 4.3.
#
# PROVENANCE. Written 2026-10-28 so that Table 8 is re-derivable here; the table
# itself was tallied during the analysis. Descriptive counts only.
# =============================================================================
import json
from stage14_final_analysis import same_entity

OUT = "choke_out"
VS = ["Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"]
EXPECT = {"clean": [(15, 83), (14, 55)], "restored": [(9, 20), (13, 19)],
          "unclean": [(24, 103), (27, 74)]}


def tally(rows):
    err = [r for r in rows if not r["vcorrect"]]
    for r in err:
        assert bool(r["shared"]) == same_entity(r["err"], r["verifier_answer"]), r["row_id"]
    return sum(bool(r["shared"]) for r in err), len(err)


def main():
    S = json.load(open(f"{OUT}/stage13_scores.json", encoding="utf-8"))
    D = json.load(open(f"{OUT}/stage13_scores_unclean_delta.json", encoding="utf-8"))
    res = {}
    for arm in ("clean", "restored", "unclean"):
        cells = []
        for v in VS:
            clean = [r for r in S[v] if r["stratum"] == "HK+"]
            rows = {"clean": clean, "restored": D[v], "unclean": clean + D[v]}[arm]
            cells.append(tally(rows))
        k, n = sum(c[0] for c in cells), sum(c[1] for c in cells)
        res[arm] = {"Qwen": f"{cells[0][0]}/{cells[0][1]}", "Llama": f"{cells[1][0]}/{cells[1][1]}",
                    "pooled": f"{k}/{n} = {100*k/n:.1f}%"}
        assert cells == EXPECT[arm], (arm, cells)
    print(json.dumps(res, indent=1))
    print("\nMATCHES Table 8: True")


if __name__ == "__main__":
    main()
