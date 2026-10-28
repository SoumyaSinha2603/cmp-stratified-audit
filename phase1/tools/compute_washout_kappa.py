#!/usr/bin/env python3
"""
Compute the A14 washout statistic. CPU only. WRITTEN 2026-10-05, BEFORE THE RECODE EXISTS.

Reads   phase1/worksheets/washout_sheet_completed.csv   (the coder's recode)
        phase1/worksheets/washout_sheet.csv             (the issued sheet, for integrity)
        choke_out/sharing_adjudication_coded.json        (first-pass blind labels)
Writes  phase1/worksheets/washout_result.json

Implements A14 §4–§6 exactly. Changes no label. Aborts on any structural problem rather than
computing a statistic over a defective sheet.

Usage (from the project root):  python phase1/tools/compute_washout_kappa.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT   = Path(__file__).resolve().parents[2]
ISSUED = ROOT / "phase1/worksheets/washout_sheet.csv"
DONE   = ROOT / "phase1/worksheets/washout_sheet_completed.csv"
FIRST  = ROOT / "choke_out/sharing_adjudication_coded.json"
OUT    = ROOT / "phase1/worksheets/washout_result.json"
NB, SEED = 10_000, 0
YES, NO = {"Y", "YES"}, {"N", "NO"}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = float(pa * pb + (1 - pa) * (1 - pb))
    return (float("nan") if pe == 1.0 else (po - pe) / (1 - pe)), po, pe


def main():
    issued = list(csv.DictReader(open(ISSUED, encoding="utf-8-sig")))
    done = list(csv.DictReader(open(DONE, encoding="utf-8-sig")))
    first = json.load(open(FIRST, encoding="utf-8"))

    # ---- integrity: A14 §2/§3 ----
    problems = []
    if len(done) != 40: problems.append(f"{len(done)} rows, expected 40")
    ids_i = [r["row_id"].strip() for r in issued]
    ids_d = [r["row_id"].strip() for r in done]
    if sorted(ids_i) != sorted(ids_d): problems.append("row_ids differ from the issued sheet")
    if len(set(ids_d)) != len(ids_d): problems.append("duplicate row_ids")
    by_i = {r["row_id"].strip(): r for r in issued}
    for r in done:
        rid = r["row_id"].strip()
        if rid in by_i and (r["answer_A"] != by_i[rid]["answer_A"] or r["answer_B"] != by_i[rid]["answer_B"]):
            problems.append(f"{rid}: answer text altered")
        lab = (r["same_entity_YN"] or "").strip().upper()
        if lab not in YES | NO:
            problems.append(f"{rid}: invalid or blank label {lab!r} — re-examine before computing")
    if problems:
        print("ABORT — the sheet must be fixed before any statistic is computed:")
        for p in problems: print("  ", p)
        sys.exit(1)

    # ---- statistic: A14 §4, all 40 rows, no exclusions (§5) ----
    rec = [(r["row_id"].strip(), first[r["row_id"].strip()],
            (r["same_entity_YN"].strip().upper() in YES)) for r in done]
    f = [x[1] for x in rec]; s = [x[2] for x in rec]
    k = sum(a == b for a, b in zip(f, s))
    kap, po, pe = kappa(f, s)
    y2n = [rid for rid, a, b in rec if a and not b]
    n2y = [rid for rid, a, b in rec if (not a) and b]

    rng = np.random.default_rng(SEED); boot, undefined = [], 0
    for _ in range(NB):
        i = rng.integers(0, 40, 40)
        v, _, _ = kappa([f[j] for j in i], [s[j] for j in i])
        if v == v: boot.append(v)
        else: undefined += 1
    lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) if boot else (None, None)

    print(f"agreement            {k}/40")
    print(f"Cohen's kappa        {kap:.3f}" if kap == kap else "Cohen's kappa        UNDEFINED (degenerate marginals) — report k/40 only")
    if lo is not None: print(f"95% bootstrap        [{lo:.2f}, {hi:.2f}]   ({undefined} undefined resamples dropped)")
    print(f"disagreements        first Y -> recode N: {len(y2n)}   first N -> recode Y: {len(n2y)}")
    print("first-pass labels    UNCHANGED (A14 §6)")

    json.dump({"amendment": "A14", "n": 40, "agreement": k, "kappa": kap, "p_o": po, "p_e": pe,
               "bootstrap": {"lo": lo, "hi": hi, "resamples": NB, "seed": SEED,
                             "undefined_dropped": undefined},
               "disagreements": {"first_Y_recode_N": y2n, "first_N_recode_Y": n2y},
               "labels_changed": 0, "exclusions": 0}, open(OUT, "w"), indent=1)
    print(f"[written] {OUT}")


if __name__ == "__main__":
    main()
