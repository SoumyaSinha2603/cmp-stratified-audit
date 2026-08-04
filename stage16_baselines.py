#!/usr/bin/env python3
"""
Stage 16 — reconstruct and persist the §7.4 within-model baseline comparison.

WHY THIS FILE EXISTS
--------------------
The four numbers in RESULTS_DRAFT §7.4 (G-PPL 0.547, G-Ent 0.553, CMP-Qwen 0.571,
CMP-Llama 0.680) had no script behind them anywhere in the project as of 2026-08-04.
`stage14_final_analysis.py` §[6] computes the *retracted* within-stratum form that
PREREG A10 CORRECTION 1 discarded as authorship-confounded, and `CrossResearch.ipynb`
stops at stage 13. This script reconstructs the corrected form, reproduces all four
numbers exactly, and writes them to JSON so the claim is traceable.

THE CORRECTED DESIGN (PREREG A10 CORRECTION 1)
-----------------------------------------------
Score the generator's OWN answer, and ask whether the signal separates the questions it
got wrong from the ones it got right.

  "wrong" class = the 500 HK- questions. The generator's own answer is the error -> `err`.
  "right" class = the 152 HK+ questions. Knowledge-present means the generator's own
                  UNPROMPTED answer is correct -> `cor`. (The HK+ error only exists under
                  an adversarial prefix, which is not shown here.)

Authorship is therefore constant across classes — in both, the scored string is the
generator's own greedy output — which is exactly what the invalid within-stratum form
failed to hold fixed.

SCORING-CONVENTION FINDING — READ BEFORE EDITING
------------------------------------------------
The draft's four numbers reproduce to three decimals ONLY under the raw own-answer
strings (`nll_cor`, `ent_cor`). Under the best-alias convention that the paper declares
primary everywhere else (§7.1, §8.8), the same table gives materially different values
and the headline claim does not survive. Both are computed and written here.

The raw convention is defensible, and arguably required, for THIS table specifically:
the baseline is defined as "score the generator's own answer," and alias-minimisation
replaces that answer with a different string chosen to minimise NLL. But it IS a
deviation from the stated primary convention, it is currently undocumented in §7.4, and
a reviewer recomputing under the stated primary convention will not reproduce the table.
§7.4 must state the convention and justify it. See PAPER_PLAN.md Note 2.

CPU only, deterministic. Reads choke_out/stage13_scores.json.
"""

import json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent / "choke_out"
NB = 10_000
SEED = 0
VERIFIERS = ["Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"]


def auroc(pos, neg):
    """P(score(pos) > score(neg)), ties at 0.5. pos = 'wrong' questions."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    x = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(x, kind="mergesort")
    rank = np.empty(len(x))
    rank[order] = np.arange(1, len(x) + 1)
    xs = x[order]
    i = 0
    while i < len(xs):                      # average ranks within tie groups
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            rank[order[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    return (rank[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot(pos, neg, nb=NB, seed=SEED):
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    b = [
        auroc(pos[rng.integers(0, len(pos), len(pos))],
              neg[rng.integers(0, len(neg), len(neg))])
        for _ in range(nb)
    ]
    return float(auroc(pos, neg)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    S = json.loads((OUT / "stage13_scores.json").read_text(encoding="utf-8"))
    G = S["generator"]
    wrongQ = [r for r in G if r["stratum"] == "HK-"]
    rightQ = [r for r in G if r["stratum"] == "HK+"]
    assert len(wrongQ) == 500 and len(rightQ) == 152, (len(wrongQ), len(rightQ))
    print(f"wrong-questions (HK-) n={len(wrongQ)}   right-questions (HK+) n={len(rightQ)}\n")

    results = {}
    for conv, cor_nll, cor_ent in (
        ("raw_own_answer", "nll_cor", "ent_cor"),
        ("best_alias", "nll_cor_aliasmin", "ent_cor_aliasmin"),
    ):
        block = {}
        block["G-PPL"] = boot([r["nll_err"] for r in wrongQ], [r[cor_nll] for r in rightQ])
        block["G-Ent"] = boot([r["ent_err"] for r in wrongQ], [r[cor_ent] for r in rightQ])
        for v in VERIFIERS:
            W = {r["q"]: r for r in S[v] if r["stratum"] == "HK-"}
            R = {r["q"]: r for r in S[v] if r["stratum"] == "HK+"}
            block[f"CMP-{v.split('/')[-1]}"] = boot(
                [W[r["q"]]["nll_err"] for r in wrongQ],
                [R[r["q"]][cor_nll] for r in rightQ],
            )
        results[conv] = block

        print(f"[{conv}]")
        for k, (a, lo, hi) in block.items():
            print(f"  {k:24} {a:.3f} [{lo:.3f}, {hi:.3f}]")
        print()

    # --- reproduction check against the draft -------------------------------
    draft = {"G-PPL": 0.547, "G-Ent": 0.553,
             "CMP-Qwen2.5-7B": 0.571, "CMP-Meta-Llama-3-8B": 0.680}
    ok = all(abs(results["raw_own_answer"][k][0] - v) < 5e-4 for k, v in draft.items())
    print(f"RESULTS_DRAFT §7.4 reproduced under raw_own_answer: {'YES' if ok else 'NO'}")
    for k, v in draft.items():
        r = results["raw_own_answer"][k][0]
        a = results["best_alias"][k][0]
        print(f"  {k:24} draft {v:.3f} | raw {r:.3f} | alias {a:.3f} | Δ(alias−raw) {a - r:+.3f}")

    # does the headline ordering survive the alias convention?
    lla = results["best_alias"]["CMP-Meta-Llama-3-8B"]
    ent = results["best_alias"]["G-Ent"]
    overlap = not (lla[1] > ent[2] or ent[1] > lla[2])
    print(f"\nUnder best_alias, CMP-Llama {lla[0]:.3f} [{lla[1]:.3f}, {lla[2]:.3f}] vs "
          f"G-Ent {ent[0]:.3f} [{ent[1]:.3f}, {ent[2]:.3f}] -> intervals "
          f"{'OVERLAP (headline claim does NOT hold)' if overlap else 'do not overlap'}")

    payload = {
        "design": "corrected per PREREG A10 CORRECTION 1: score the generator's own answer; "
                  "wrong-questions = HK- (own answer = err), right-questions = HK+ "
                  "(own unprompted answer = cor)",
        "n_wrong": len(wrongQ), "n_right": len(rightQ),
        "bootstrap": {"resamples": NB, "seed": SEED, "type": "percentile"},
        "conventions": {
            "raw_own_answer": "scores the generator's own answer string as produced "
                              "(nll_cor / ent_cor) — reproduces RESULTS_DRAFT §7.4",
            "best_alias": "scores min over the canonical alias set — the paper's declared "
                          "primary convention elsewhere (§7.1, §8.8)",
        },
        "reproduces_results_draft_7_4": bool(ok),
        "results": results,
    }
    (OUT / "stage16_baselines.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\n[written] {OUT / 'stage16_baselines.json'}")


if __name__ == "__main__":
    main()
