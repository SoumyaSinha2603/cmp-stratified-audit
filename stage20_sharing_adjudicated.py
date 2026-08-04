#!/usr/bin/env python3
"""
Stage 20 — fold the 138-row human adjudication into the shared-error result. CPU only.

WHAT CHANGED
------------
§7.3's headline sharing rate was matcher-derived: `same_entity()`, a normalised substring
test, applied to all 152 HK+ items. §8.9 recorded that the 70-row pilot adjudication bounded
the matcher's error rate on an earlier, smaller sample but did not validate these labels.

All 138 error events have now been hand-coded blind (`choke_out/sharing_adjudication_coded.xlsx`,
built by stage 15, shuffled seed 0, labels and verifier identity withheld). This script merges
the coding and recomputes every quantity that depended on the matcher.

SCOPE NOTE — why 138 and not 304
---------------------------------
Under the corrected criterion (§7.3, definition note) `shared` is false by construction when
the verifier answered correctly: a verifier that produced the gold answer cannot have
reproduced the generator's error. Those 166 rows carry no information and were not shown to
the coder. They enter the unconditional denominator as zeros, exactly as before.

THE PERMUTATION FLOOR IS NOT RE-ADJUDICATED, AND THAT IS CONSERVATIVE
---------------------------------------------------------------------
The 0.418% floor (87/20,838 off-diagonal pairs) is matcher-derived and stays that way —
hand-coding 20,838 pairs is not feasible. The observed rate is now human-derived, so the two
sides of that comparison use different instruments. The mismatch runs in the safe direction:
the human pass produced 3 downgrades and 0 upgrades, i.e. the matcher only ever OVER-calls
sharing, so applying the same correction to the floor could only lower it. The reported ratio
is therefore a lower bound on the true one.

Writes choke_out/stage20_sharing_adjudicated.json.
"""

import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from stage16_baselines import boot

OUT = Path(__file__).resolve().parent / "choke_out"
VERIFIERS = ["Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"]
FLOOR = 0.418          # % — 87/20,838, matcher-derived, see docstring
NB, SEED = 10_000, 0


def main() -> None:
    key = json.loads((OUT / "sharing_adjudication_KEY.json").read_text(encoding="utf-8"))
    ws = load_workbook(OUT / "sharing_adjudication_coded.xlsx").active
    rows = list(ws.iter_rows())[1:]

    coded, problems = {}, []
    for r in rows:
        rid = str(r[0].value).strip()
        if rid not in key:
            problems.append((rid, "row_id absent from KEY"))
            continue
        lab = str(r[4].value).strip().upper()
        if lab not in ("Y", "YES", "N", "NO"):
            problems.append((rid, f"unusable label {lab!r}"))
            continue
        # content check; '' round-trips through Excel as a blank cell, so compare loosely
        if (str(r[2].value or "").strip() != str(key[rid]["generator_error"] or "").strip()
                or str(r[3].value or "").strip() != str(key[rid]["verifier_answer"] or "").strip()):
            problems.append((rid, "answer text altered"))
        coded[rid] = lab in ("Y", "YES")
    assert not problems, problems
    assert len(coded) == 138, len(coded)
    print(f"[ok] 138 rows coded, contents match the key, no unusable labels")

    auto = {rid: k["auto_shared"] for rid, k in key.items()}
    up = sorted(r for r in coded if coded[r] and not auto[r])
    down = sorted(r for r in coded if not coded[r] and auto[r])
    agree = sum(1 for r in coded if coded[r] == auto[r])
    print(f"\nmatcher vs human: agreement {agree}/138 = {100*agree/138:.1f}%   "
          f"upgrades {len(up)}  downgrades {len(down)}")
    for rid in down:
        k = key[rid]
        print(f"  DOWNGRADE {rid} [{k['verifier'].split('/')[-1]:16}] "
              f"error={k['generator_error']!r} vs verifier={k['verifier_answer']!r}")

    S = json.loads((OUT / "stage13_scores.json").read_text(encoding="utf-8"))
    HP = {v: [r for r in S[v] if r["stratum"] == "HK+"] for v in VERIFIERS}
    lookup = {(key[r]["verifier"], key[r]["item_row_id"]): coded[r] for r in coded}
    for v in VERIFIERS:
        for r in HP[v]:
            r["shared_human"] = False if r["vcorrect"] else lookup.get((v, r["row_id"]), False)

    items = {}
    for v in VERIFIERS:
        for r in HP[v]:
            items.setdefault(r["q"], []).append(r)
    keys = list(items)

    def clustered(fn, seed=SEED):
        rng = np.random.default_rng(seed)
        pt = fn([r for k in keys for r in items[k]])
        b = []
        for _ in range(NB):
            idx = rng.integers(0, len(keys), len(keys))
            val = fn([r for i in idx for r in items[keys[i]]])
            if val == val:
                b.append(val)
        return float(pt), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    res = {}
    for field, label in (("shared", "matcher"), ("shared_human", "human")):
        cond = clustered(lambda rows: np.mean([r[field] for r in rows if not r["vcorrect"]])
                         if any(not r["vcorrect"] for r in rows) else np.nan)
        unco = clustered(lambda rows: np.mean([r[field] for r in rows]))
        err = [r for k in keys for r in items[k] if not r["vcorrect"]]
        alll = [r for k in keys for r in items[k]]
        res[label] = {
            "conditional": {"n": sum(r[field] for r in err), "d": len(err), "ci": cond},
            "unconditional": {"n": sum(r[field] for r in alll), "d": len(alll), "ci": unco},
            "per_verifier": {v: [sum(r[field] for r in HP[v] if not r["vcorrect"]),
                                 sum(1 for r in HP[v] if not r["vcorrect"])] for v in VERIFIERS},
        }
        c, u = res[label]["conditional"], res[label]["unconditional"]
        print(f"\n[{label}] conditional {c['n']}/{c['d']} = {100*c['ci'][0]:.1f}% "
              f"[{100*c['ci'][1]:.1f}, {100*c['ci'][2]:.1f}]"
              f"   unconditional {u['n']}/{u['d']} = {100*u['ci'][0]:.1f}% "
              f"[{100*u['ci'][1]:.1f}, {100*u['ci'][2]:.1f}]")
        for v in VERIFIERS:
            n, d = res[label]["per_verifier"][v]
            print(f"    {v.split('/')[-1]:16} {n}/{d}")
        print(f"    ratio to permutation floor ({FLOOR}%): {100*c['ci'][0]/FLOOR:.0f}x")

    # probe 1 re-run on adjudicated labels
    print("\nPROBE 1 on adjudicated labels (each verifier partitioned by the OTHER's answer)")
    Q = {v: {r["q"]: r for r in HP[v]} for v in VERIFIERS}
    qs = list(Q[VERIFIERS[0]])
    p1 = {}
    for v in VERIFIERS:
        w = [x for x in VERIFIERS if x != v][0]
        elig = [q for q in qs if not Q[w][q]["vcorrect"]]
        sh = [Q[v][q] for q in elig if Q[w][q]["shared_human"]]
        ns = [Q[v][q] for q in elig if not Q[w][q]["shared_human"]]
        a = boot([r["nll_err"] for r in sh], [r["nll_cor_aliasmin"] for r in sh]) if len(sh) >= 12 else None
        b_ = boot([r["nll_err"] for r in ns], [r["nll_cor_aliasmin"] for r in ns]) if len(ns) >= 12 else None
        sep = a and b_ and (b_[1] > a[2] or a[1] > b_[2])
        print(f"  {v.split('/')[-1]:16} shared n={len(sh):3} "
              f"{f'{a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]' if a else '(too small)'} | "
              f"not-shared n={len(ns):3} "
              f"{f'{b_[0]:.3f} [{b_[1]:.3f}, {b_[2]:.3f}]' if b_ else '(too small)'}"
              f"  -> {'nominally separate' if sep else 'overlap'}")
        p1[v] = {"n_shared": len(sh), "n_notshared": len(ns),
                 "auroc_shared": a, "auroc_notshared": b_, "nominally_separate": bool(sep)}

    (OUT / "stage20_sharing_adjudicated.json").write_text(json.dumps(
        {"n_adjudicated": 138, "agreement_with_matcher": f"{agree}/138",
         "upgrades": up, "downgrades": down,
         "permutation_floor_pct": FLOOR,
         "floor_instrument": "matcher-derived; not re-adjudicated (see module docstring)",
         "rates": res, "probe1_on_adjudicated_labels": p1},
        indent=1, default=float), encoding="utf-8")
    print(f"\n[written] {OUT / 'stage20_sharing_adjudicated.json'}")


if __name__ == "__main__":
    main()
