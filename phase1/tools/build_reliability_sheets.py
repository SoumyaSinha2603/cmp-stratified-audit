#!/usr/bin/env python3
"""
Build the two answer-equivalence reliability worksheets. CPU only, no model, no GPU.

Replaces the unavailable second coder with two computable bounds:

  (A) indeterminacy_sheet.csv  — every one of the 138 error events, for classification as
      CLEAR-SAME / CLEAR-DIFF / INDETERMINATE under the taxonomy in
      INDETERMINACY_TAXONOMY.md. This is a judgement about whether the written criterion
      DETERMINES a call, not about which call it determines. Reported at both extremes.

  (B) washout_sheet.csv        — a random 40 of the 138, in the original blind format, for
      intra-coder recoding after a washout. Tests whether the written criterion carries
      the decision.

Withheld from BOTH sheets, matching stage15's blinding: the automatic screen label, the
verifier identity, the gold answer, every NLL quantity, and (new here) the coder's own
first-pass label. Row order shuffled with a fixed seed.

This is anchoring reduction, not blinding: the same coder has seen these rows before and
cannot be made naive to them. That is stated in the paper rather than papered over.

Usage:  python build_reliability_sheets.py            # writes into ./worksheets/
"""
import csv, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = HERE.parent.parent / "choke_out" / "sharing_adjudication_KEY.json"
OUT = HERE.parent / "worksheets"
SEED_INDET, SEED_WASHOUT, N_WASHOUT = 20260915, 20260916, 40

# Mechanical PRE-FLAGS. These do NOT classify a row; they mark string pairs whose surface
# form matches a taxonomy pattern, so the coder can see why a row might be worth a second
# look. The coder classifies every row regardless of its flag.
def preflags(a: str, b: str):
    import re, string
    f = []
    na = " ".join(a.lower().translate(str.maketrans("", "", string.punctuation)).split())
    nb = " ".join(b.lower().translate(str.maketrans("", "", string.punctuation)).split())
    if not na or not nb:
        return ["EMPTY"]
    # T1 grammatical number: one is the other plus a trailing s/es
    for x, y in ((na, nb), (nb, na)):
        if y != x and (y == x + "s" or y == x + "es"):
            f.append("T1-number")
    # T2 containment (the screen fires here) — is the shorter one specific enough?
    if (na in nb or nb in na) and na != nb:
        f.append("T2-containment")
        if min(len(na), len(nb)) <= 4:
            f.append("T2a-short-substring")
    # T3 initialism / expansion: one side is all-caps-ish or <=4 letters with no spaces,
    # and the initials of the other side match it
    for x, y in ((na, nb), (nb, na)):
        if " " not in x and len(x) <= 5 and " " in y:
            if "".join(w[0] for w in y.split()) == x:
                f.append("T3-initialism")
    # T4 possible transliteration / spelling variant: same first letter, close length,
    # high character overlap, not containment
    if "T2-containment" not in f and na[0] == nb[0] and abs(len(na) - len(nb)) <= 3:
        common = len(set(na) & set(nb))
        if common >= 0.7 * len(set(na) | set(nb)):
            f.append("T4-spelling-variant")
    # T5 multi-token vs single token where the single token is a plausible head word
    if (" " in na) != (" " in nb) and "T2-containment" not in f:
        f.append("T5-granularity")
    return f or ["none"]


def main():
    key = json.loads(KEY.read_text(encoding="utf-8"))
    assert len(key) == 138, f"expected 138 error events, found {len(key)}"
    OUT.mkdir(parents=True, exist_ok=True)

    rows = [{"row_id": rid,
             "question": k["question"],
             "answer_A": k["generator_error"],
             "answer_B": k["verifier_answer"],
             "preflag": "|".join(preflags(k["generator_error"] or "", k["verifier_answer"] or ""))}
            for rid, k in key.items()]

    # (A) indeterminacy sheet — all 138, shuffled
    a = list(rows)
    random.Random(SEED_INDET).shuffle(a)
    with (OUT / "indeterminacy_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row_id", "question", "answer_A", "answer_B", "preflag",
                    "verdict_CLEARSAME_CLEARDIFF_INDET", "taxonomy_code", "note"])
        for r in a:
            w.writerow([r["row_id"], r["question"], r["answer_A"], r["answer_B"], r["preflag"], "", "", ""])

    # (B) washout sheet — random 40, original blind column convention, no preflag shown
    b = list(rows)
    random.Random(SEED_WASHOUT).shuffle(b)
    b = b[:N_WASHOUT]
    with (OUT / "washout_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row_id", "question", "answer_A", "answer_B", "same_entity_YN"])
        for r in b:
            w.writerow([r["row_id"], r["question"], r["answer_A"], r["answer_B"], ""])

    prov = {"n_error_events": len(rows), "seed_indeterminacy": SEED_INDET,
            "seed_washout": SEED_WASHOUT, "n_washout": N_WASHOUT,
            "withheld": ["auto_shared", "verifier identity", "gold answer",
                         "all NLL quantities", "first-pass human label"],
            "preflag_is_advisory": True,
            "note": "Anchoring reduction, not blinding: the coder has seen these rows before."}
    (OUT / "reliability_sheets_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")

    from collections import Counter
    c = Counter(t for r in rows for t in r["preflag"].split("|"))
    print(f"[ok] wrote indeterminacy_sheet.csv ({len(a)} rows) and washout_sheet.csv ({len(b)} rows)")
    print("[preflag tallies — advisory only, not a classification]")
    for t, n in c.most_common():
        print(f"   {t:24} {n}")


if __name__ == "__main__":
    main()
