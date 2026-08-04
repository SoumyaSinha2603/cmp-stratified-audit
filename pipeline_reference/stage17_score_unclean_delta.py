#!/usr/bin/env python3
"""
Stage 17 — score the 49 HK+ candidates that cleaning DROPPED.

WHY
---
`CLEANING_PROTOCOL.md` pre-committed to repeating the primary analysis on the UNCLEAN
candidate set (all 201 raw HK+, no drops), and to reporting the result prominently in the
results section if the headline gap changes sign or loses significance under it. That
analysis has never been run at n=152: stage 13 scored only the 152 clean items, so the 49
dropped candidates have no scores (verified 2026-08-04 — zero overlap between the dropped
row_ids and the HK+ rows in stage13_scores.json).

This is a pre-registered obligation, not a new analysis. It is also the ONLY remaining item
in the project that requires a GPU.

WHAT THIS RUNS — AND WHAT IT DELIBERATELY DOES NOT
---------------------------------------------------
Scores ONLY the 49 dropped candidates, for all three models. It does not rescore:
  * the 152 clean HK+ items  — already in stage13_scores.json
  * the 500 HK- items        — unchanged; the sensitivity analysis varies the HK+ side only
Scoring is deterministic (verified cross-session to 0.00e+00), so rescoring settled items
would burn compute and risk introducing a discrepancy between two copies of the same number.

Everything that touches a model is IMPORTED from stage13_score_final, not reimplemented:
the span locator, the scorer, the 4-bit loader, the greedy decoder, the alias cap, the
exemplars and the prompt builder. The only thing this file decides is WHICH items to score.

COST ESTIMATE
-------------
49 items vs stage 13's 652, but the fixed cost dominates: three model loads and downloads.
Expect roughly 3 model loads + ~1k forward passes + 98 short generations. On a Colab A100:
~5 min of compute, 30-45 min wall clock, most of it loading. Checkpoints after each model,
so a disconnect costs one model rather than the run.

OUTPUT
------
  choke_out/stage13_scores_unclean_delta.json   same schema as stage13_scores.json
  choke_out/stage17_provenance.json

THEN run stage18_unclean_sensitivity.py (CPU) to merge and re-run the primary analysis.
"""

import json
import os
import time
import platform

import torch

import stage13_score_final as S13
from hk_plus_induction import build_prompt, get_stage1_shots

OUT = "choke_out"
DEST = f"{OUT}/stage13_scores_unclean_delta.json"


def build_dropped_items():
    """The 49 candidates present in the UNCLEAN set but absent from the clean set.

    Field mapping is copied verbatim from stage13_score_final.build_items() so that a
    dropped item is scored identically to a kept one. Any divergence here would make the
    sensitivity analysis compare two different scoring protocols rather than two item sets.
    """
    unclean = json.load(open(f"{OUT}/final_hk_plus_UNCLEAN.json"))
    clean = json.load(open(f"{OUT}/final_hk_plus.json"))
    kept = {x["row_id"] for x in clean}
    dropped = [x for x in unclean if x["row_id"] not in kept]

    assert len(unclean) == 201, f"expected 201 unclean candidates, got {len(unclean)}"
    assert len(clean) == 152, f"expected 152 clean items, got {len(clean)}"
    assert len(dropped) == 49, f"expected 49 dropped, got {len(dropped)}"

    already = {r["row_id"] for r in
               json.load(open(f"{OUT}/stage13_scores.json"))["generator"]
               if r["stratum"] == "HK+"}
    overlap = {x["row_id"] for x in dropped} & already
    assert not overlap, f"dropped items already scored — do not rescore: {sorted(overlap)[:5]}"

    return [{"q": x["question"], "stratum": "HK+", "err": x["halluc"],
             "cor": x["answers"][0], "gold": x["gold_value"],
             "aliases": x["gold_aliases"], "source": x["source"],
             "row_id": x["row_id"]} for x in dropped]


def run() -> None:
    shots = get_stage1_shots()
    blank = build_prompt(shots, "")
    items = build_dropped_items()

    print("=" * 74)
    print(f"STAGE 17 — scoring the {len(items)} DROPPED HK+ candidates")
    print("  (clean 152 and HK- 500 are NOT rescored; both are already settled)")
    print("=" * 74)

    out = json.load(open(DEST)) if os.path.exists(DEST) else {}
    if out:
        print(f"RESUMING: already scored {list(out)}")

    for name in [S13.GENERATOR] + S13.VERIFIERS:
        tag = "generator" if name == S13.GENERATOR else name
        if tag in out and len(out[tag]) == len(items):
            print(f"\n=== {tag} — checkpointed, skipped ===")
            continue
        print(f"\n=== {tag} ===")
        out[tag] = S13.score_model(name, items, shots, blank, name == S13.GENERATOR)
        json.dump(out, open(DEST, "w"), indent=2)
        print(f"    [checkpointed -> {DEST}]")

    json.dump({"stage": 17,
               "purpose": "pre-committed unclean-set sensitivity analysis "
                          "(CLEANING_PROTOCOL.md); scores the 49 dropped HK+ candidates only",
               "generator": S13.GENERATOR, "verifiers": S13.VERIFIERS,
               "n_dropped_scored": len(items),
               "not_rescored": {"clean_hk_plus": 152, "hk_minus": 500},
               "alias_cap": S13.ALIAS_CAP, "seed": S13.SEED,
               "scorer": "imported from stage13_score_final — identical to the primary run",
               "python": platform.python_version(), "torch": torch.__version__,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(f"{OUT}/stage17_provenance.json", "w"), indent=2)

    print("\n" + "=" * 74)
    for tag, recs in out.items():
        hp = [r for r in recs if r["stratum"] == "HK+"]
        if hp and "shared" in hp[0]:
            vc = sum(r["vcorrect"] for r in hp)
            erred = [r for r in hp if not r["vcorrect"]]
            # NOTE (fixed 2026-08-04): the numerator must be restricted to rows where the
            # verifier ERRED. The raw `shared` flag can be True on a verifier-correct row —
            # a verifier answering "Alexandrina Victoria" substring-matches both the gold
            # and the hallucination "Victoria" (§7.3 definition note). stage13_score_final.py
            # has the same defect in its summary print; the ANALYSIS is unaffected, because
            # stage14's cond() filters on vcorrect correctly. Only these summary lines were
            # wrong, and they were wrong in the direction of overstating sharing.
            sh_erred = sum(r["shared"] for r in erred)
            sh_all = sum(r["shared"] for r in hp)
            print(f"  {tag}: verifier-correct {vc}/{len(hp)}, "
                  f"conditional sharing {sh_erred}/{len(erred)} "
                  f"({100*sh_erred/max(len(erred),1):.1f}%)"
                  + (f"  [{sh_all - sh_erred} further raw-flag hit(s) on verifier-CORRECT "
                     f"rows, excluded by definition]" if sh_all != sh_erred else ""))
    print("=" * 74)
    print("Copy stage13_scores_unclean_delta.json + stage17_provenance.json back,")
    print("then run stage18_unclean_sensitivity.py on CPU.")


if __name__ == "__main__":
    run()
