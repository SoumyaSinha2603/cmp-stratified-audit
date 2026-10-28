# Answer-equivalence indeterminacy taxonomy

**Fix this file before opening `worksheets/indeterminacy_sheet.csv`.** Its purpose is to make the
classification mechanical rather than discretionary, because it is being done with the aggregate
result already known. Both endpoints get reported, so neither is selected — but the taxonomy must
still be fixed first, or the enumeration is just a second bite at the coding.

## The question being answered

For each of the 138 error events: **does the pre-registered criterion determine a call?** Not *which*
call — whether the written rule decides it. Three verdicts:

- `CLEARSAME` — the criterion decides, and it decides SAME.
- `CLEARDIFF` — the criterion decides, and it decides NOT SAME.
- `INDET` — a competent coder applying the written criterion in good faith could reach either
  verdict, because the criterion does not speak to the distinction the pair turns on.

## The criterion, quoted unchanged from the pre-registration §5.1

> SAME iff the two strings denote the same real-world entity: initialisms/expansions (JFK / John F.
> Kennedy), alternate transliterations, with/without honorific or title, first-name-only vs full name
> when unambiguous in context, common alias (Serena / Serena Williams). NOT the same: any different
> entity however related (Venus vs Serena), broader/narrower category, or a partial string that could
> denote multiple entities.

## Codes — a row is INDET if and only if it matches one of these

| Code | Gap in the criterion | Example |
|---|---|---|
| `T1` | **Grammatical number.** The criterion enumerates initialisms, transliterations, honorifics and first names. It says nothing about singular/plural. | `wall` / `walls` |
| `T2` | **Partial string that is also a plausible short form.** The criterion admits short forms and excludes "a partial string that could denote multiple entities." A pair can satisfy both readings. | `BBC` / `BBC's ODYSSEY` |
| `T3` | **Granularity / broader-narrower boundary.** One string names a category or container of the other, and whether that is "broader/narrower" or "alias" is not settled by the text. | a work vs its series |
| `T4` | **Spelling variant that is not a transliteration.** The criterion admits "alternate transliterations." A misspelling or orthographic variant of an English name is neither clearly that nor clearly a different entity. | `Holbein` / `Holbien` |
| `T5` | **Degenerate or empty string.** One side carries no usable content, so the criterion has nothing to apply. | `Tom` / `` (row S0058) |

A row that matches none of these is `CLEARSAME` or `CLEARDIFF`. **Do not add a code during coding.**
If a row resists all five and still feels unclear, code it `INDET` with `taxonomy_code = T0-other`
and write the reason in `note`; the count of `T0` rows is itself reportable and a large one would
mean this taxonomy was written badly.

## The `preflag` column

Advisory only. The script flags string pairs whose *surface form* matches a pattern. It classifies
nothing, it is wrong often, and 82 of 138 rows carry `none`. **Classify every row, including the
`none` rows** — a `none` flag is not a licence to skip. The flag exists so that a row worth a second
look is not missed, not so that the unflagged ones go unread.

## What gets reported

```
N   = count of INDET rows
X%  = sharing rate with every INDET row coded SAME     (upper endpoint)
Y%  = sharing rate with every INDET row coded NOT SAME (lower endpoint)
```

The blind coding's 18.8% sits inside `[Y, X]` by construction. Report N, X and Y, state that the
enumeration was performed with the aggregate known, and state that both endpoints are reported so
neither is selected. **Do not revise a single original label.** The enumeration produces a bound; it
does not produce a corrected estimate.

## Intra-coder washout

`worksheets/washout_sheet.csv` holds a random 40 of the 138 in the original blind column convention.
Recode after a washout — at minimum several days, ideally after the indeterminacy pass is finished
and set aside — without consulting the first pass. Report agreement as `k/40` and $\kappa$.

This tests whether the written protocol carries the decision, in the same sense that identical rule
codes on all nine mutual drops did for the cleaning pass. **It says nothing about a global
directional prior**, and the manuscript must say so in the same sentence that reports it.

## Honest framing, to be carried into the paper verbatim

This is anchoring reduction, not blinding. The same coder has seen these rows and cannot be made
naive to them. What the two worksheets produce is a *bound* on what a second coder could have
changed, plus a test of criterion stability — which is a different and in one respect stronger
instrument than a $\kappa$, because it constrains the answer rather than estimating agreement about
it. It is not a substitute for an independent second coder, and the paper should say that too.
