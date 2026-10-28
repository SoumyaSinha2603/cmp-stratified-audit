#!/usr/bin/env python3
"""
Criterion-indeterminacy envelope for the 138 equivalence error events. CPU only.

Reads   phase1/worksheets/indeterminacy_sheet_completed.csv  (classification under
                                                 phase1/INDETERMINACY_TAXONOMY.md)
        choke_out/sharing_adjudication_coded.json  (first-pass blind labels)
        choke_out/sharing_adjudication_KEY.json    (screen labels, for the comparison)
Prints  N indeterminate, the envelope endpoints and the blind-coding rate, and checks
        them against phase1/worksheets/indeterminacy_result.json.

PROVENANCE. The envelope was computed on 2026-09-15 in an interactive session; this
script was written 2026-10-28 to re-derive it from the released files. It changes no
label: the first-pass labels are read, never written.
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEET = ROOT / "phase1/worksheets/indeterminacy_sheet_completed.csv"
FIRST = ROOT / "choke_out/sharing_adjudication_coded.json"
KEY = ROOT / "choke_out/sharing_adjudication_KEY.json"
LOGGED = ROOT / "phase1/worksheets/indeterminacy_result.json"


def main():
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    first = json.load(open(FIRST, encoding="utf-8"))
    key = json.load(open(KEY, encoding="utf-8"))
    assert len(rows) == 138 and {r["row_id"] for r in rows} == set(first) == set(key)
    for r in rows:  # the sheet must be the one built from KEY
        assert r["question"] == key[r["row_id"]]["question"], r["row_id"]
    v = {r["row_id"]: r["verdict_CLEARSAME_CLEARDIFF_INDET"].strip().upper() for r in rows}
    assert set(v.values()) <= {"CLEARSAME", "CLEARDIFF", "INDET"}
    indet = {i: r["taxonomy_code"].strip() for i, r in ((r["row_id"], r) for r in rows)
             if v[i] == "INDET"}
    base = sum(1 for i in first if first[i] and i not in indet)
    clearsame = sum(1 for x in v.values() if x == "CLEARSAME")
    blind = sum(first.values())
    hi, lo, n = base + len(indet), base, len(rows)
    upper_set = {i for i in first if (first[i] and i not in indet) or i in indet}
    screen_set = {i for i in key if key[i]["auto_shared"]}
    res = {"n_error_events": n, "N_indeterminate": len(indet),
           "indeterminate_rows": dict(sorted(indet.items())),
           "determinate_same_base": base, "clearsame_verdicts": clearsame,
           "upper_all_indet_same": f"{hi}/{n} = {100*hi/n:.1f}%",
           "lower_all_indet_not_same": f"{lo}/{n} = {100*lo/n:.1f}%",
           "blind_coding": f"{blind}/{n} = {100*blind/n:.1f}%",
           "indet_first_pass_same": sum(first[i] for i in indet),
           "screen_rate": f"{len(screen_set)}/{n}",
           "upper_set_not_in_screen": sorted(upper_set - screen_set),
           "screen_not_in_upper_set": sorted(screen_set - upper_set)}
    print(json.dumps(res, indent=1))
    L = json.load(open(LOGGED, encoding="utf-8"))
    ok = (len(indet) == L["N_indeterminate"] and indet == L["indeterminate_rows"]
          and base == L["determinate_same_base"]
          and res["upper_all_indet_same"] == L["X_upper_all_indet_same"]
          and res["lower_all_indet_not_same"] == L["Y_lower_all_indet_not_same"]
          and res["blind_coding"] == L["blind_coding"])
    print("\nMATCHES indeterminacy_result.json:", ok)
    if not ok:
        raise SystemExit("Does not reproduce the logged envelope. Report; do not adjust.")


if __name__ == "__main__":
    main()
