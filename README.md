# Reproduction artifact

Scored data and analysis code for *"Where Cross-Model Perplexity Has No Signal: A Pre-Registered
Audit Stratified by Generator Knowledge."* Section, table and appendix numbers below refer to that
manuscript.

Most reported quantities can be re-derived from this repository on a CPU, in minutes, with no GPU,
no model weights and no dataset download. **The ones that cannot are listed under "What this
repository does not reproduce" below**, so that nobody has to discover them. The scoring pass that
produced `stage13_scores.json` did need a GPU; its output is included so the analysis can be checked
without repeating it.

---

## Quick start

```bash
pip install numpy openpyxl                       # the only dependencies
python3 stage14_final_analysis.py                # 5-10 min — Tables 1 and 3, §4.1, §4.3 floor, §4.4, §4.6
python3 stage16_baselines.py                     # ~1 min  — Table 4, both scoring conventions
python3 stage18_unclean_sensitivity.py           # ~5 min  — Appendix A, Tables 6 and 7
python3 stage19_probe.py                         # ~2 min  — Table 5, fragility trend, circular contrast
python3 stage20_sharing_adjudicated.py           # ~1 min  — the 18.8% shared-error estimate
python3 stage21_verifier_reference_rate.py       # seconds — the 22.5% verifier–verifier rate (A13)
python3 stage22_sharing_arms.py                  # seconds — Appendix A, Table 8
python3 phase1/tools/compute_indeterminacy_envelope.py   # seconds — the 17.4–21.0% envelope (§5)
```

Run every command from the repository root. Each script prints its results; most also write a JSON
file into `choke_out/`. The JSON files shipped here are the outputs of those same scripts, so a
re-run reproduces them; across numpy versions the last floating-point digit can differ, which never
changes a printed value.

## What produces what

| Manuscript | Quantity | Source |
|---|---|---|
| §4.1, Table 1 | Stratified AUROC, best-alias and raw-gold, both verifiers | `stage14` `[1-2]` |
| §4.3 | Hand-adjudicated conditional sharing 26/138 = 18.8% [12.1, 26.0]; unconditional 26/304; per-verifier 13/83, 13/55; screen agreement 135/138, three downgrades | `stage20` |
| §4.3 | Screen-derived conditional sharing 29/138 = 21.0% | `stage14` `[4]`, also `stage20` |
| §4.3 | Coincidence floor, 87 of 20,838 = 0.418% | `stage14` `[4]` |
| §4.3 | Verifier–verifier reference rate, 9/40 = 22.5%, Wilson [12.3, 37.5]; three-way agreement 3/40 | `stage21` |
| §4.3 | Partition by the *other* verifier (0.515 / 0.414 shared, n = 13 each) | `stage20` (adjudicated labels) |
| §4.3 | Circular self-partition (0.173 and 0.265) | `stage19`, Probe 1 |
| §4.4, Table 3 | Unmatched stratum gap; caliper-matched gap, 150/152 pairs | `stage14` `[1-3]` |
| §4.5, Table 4 | G-PPL, G-Ent, CMP under the raw own-answer convention; alias-convention figures 0.347 / 0.548 / 0.532 / 0.547 | `stage16` |
| §4.5 | The invalid within-stratum implementation, G-PPL 0.172 on HK− | `stage14` `[6]` — see below |
| §4.6 | Frequency-matched paired preference | `stage14` `[5]` |
| §4.8, Table 5 | AUROC by inducing setting; fragility rank correlation | `stage19`, Probes 2 and 2b |
| §5 | Criterion-indeterminacy envelope: N = 5, 24/138 = 17.4% to 29/138 = 21.0% | `phase1/tools/compute_indeterminacy_envelope.py` |
| §5, App. E | Voided within-coder recode (A14) | `phase1/tools/compute_washout_kappa.py` — see below |
| App. A, Tables 6–7 | Clean versus unclean arm: AUROC, gap, matched gap, baselines | `stage18` |
| App. A, Table 8 | Screen-derived sharing by cleaning arm | `stage22` |
| App. B, Table 9 | Cleaning drops by rule code; 240 → 201 → 152; survival 75.6%; pilot/expansion survival p = 0.553 | `final_set_provenance.json`, `cleaning_sheet_provenance.json` |
| §3, §5, App. A | Second cleaning coder, 38/40, κ = 0.867 | `cleaning_sheet_second_coder_v2.xlsx` against `cleaning_sheet_blind_coded.csv`; also `final_set_provenance.json` |

`stage18`, `stage19`, `stage21` and `stage22` import their statistical routines and the equivalence
screen from `stage14` and `stage16` rather than reimplementing them, so no two analyses can diverge
through an implementation difference.

## Reading the console output of `stage14`

`stage14_final_analysis.py` serialises only its first three sections to `stage14_results.json`.
Sections `[4]` to `[7]` print to the console only.

**`[4]` shared errors.** The permutation floor is the paper's figure. The conditional rate printed
beside it is the **screen-derived** 21.0%, not the hand-adjudicated 18.8% estimate, which comes from
`stage20`.

**`[6]` within-model baselines — do not quote, with one exception.** This section scores the
generator's error against its correct answer *within* each stratum. That form is confounded by
authorship: one of the two strings is always the generator's own greedy output. It was identified as
invalid during the analysis. **Exactly one of its numbers appears in the paper**: G-PPL 0.172 on HK−,
quoted in §4.5 as the example of what the invalid form produces. Its other three values (G-PPL 0.564
and G-Ent 0.584 on HK+, G-Ent 0.518 on HK−) are not in the paper. Table 4 comes from `stage16`, which
holds authorship constant. Section `[6]` is left in place so that the script is byte-identical to the
one that produced `stage14_results.json`.

**`[7]` pilot versus expansion.** Per-subset AUROC point estimates only; see the next section.

**`stage19`, Probe 1.** Its *other-verifier* partition uses the automatic screen (n = 14 and 15) and
is superseded by `stage20`'s version on the adjudicated labels, which is the one reported. Its
*circular* self-partition is the source of 0.173 and 0.265. In `stage19` the inducing setting reported
as "dialogue" in Table 5 is named `alice`.

## What this repository does not reproduce

**The nats decomposition in §4.4** — error-side and truth-side differences between strata, e.g.
+0.869 and +0.932 nats. It is a difference of stratum means computed during the analysis; no script
here performs it. The inputs (`nll_err`, `nll_cor_aliasmin`, both strata) are in `stage13_scores.json`.

**The pilot-versus-expansion differences in §4.7** (−0.030 and +0.095 with intervals). `stage14`
`[7]` prints the per-subset point estimates only. The survival comparison, p = 0.553, is recorded in
`final_set_provenance.json`.

**The pilot-scale diagnostics**: Table 2 and §4.2, the gold-string canonicalisation figures in
Appendix C (25 of 100 upper-case gold strings, +0.642 nats), and the answer-span boundary audit and
determinism check in Appendix B. They were run on the earlier pilot sample; their run records belong
to the generation pipeline and are not included. The paper labels them pilot-scale wherever they
appear.

**Knowledge-detection provenance in Appendix B** (655 / 59 / 286; 59.5% versus 65.5%). These come
from the generation runs. Both matcher versions are in `pipeline_reference/` for reading — see "Not
runnable" below.

**The pilot cleaning survival rate (72.9%)** in Appendix B, which comes from the pilot run records.

**Two descriptive counts in §4.3 that no script prints**: the screen fires on exact normalised
equality on 24 of its 29 rows, and the human pass overturned three of the remaining five. Both follow
directly from `sharing_adjudication_KEY.json` and `sharing_adjudication_coded.json`.

Runtimes are dominated by 10,000-resample bootstraps implemented in plain Python for auditability
rather than speed. Nothing is parallelised.

## Answer-equivalence reliability (`phase1/`)

The single-coder exposure of the equivalence labels is addressed in §5 with two instruments. Both
are here, with the files they were computed from. The folder keeps the name it had during the
analysis, so that the scripts run unmodified and the paths quoted in the amendment log resolve.

| File | What it is |
|---|---|
| `INDETERMINACY_TAXONOMY.md` | The taxonomy, fixed before the indeterminacy sheet was opened, used to classify whether the pre-registered criterion *determines* a call on each pair |
| `tools/build_reliability_sheets.py` | Builds both sheets from `sharing_adjudication_KEY.json` with fixed seeds; re-running regenerates them byte-identically |
| `worksheets/indeterminacy_sheet.csv`, `…_completed.csv` | The 138-row sheet as issued, and as classified |
| `worksheets/indeterminacy_result.json` | The envelope as recorded at the time; `compute_indeterminacy_envelope.py` checks itself against it |
| `worksheets/washout_sheet.csv`, `…_completed.csv` | The 40-row within-coder recode sheet as issued, and as returned |
| `tools/compute_washout_kappa.py` | The statistic fixed in amendment A14, written before the recode existed |
| `worksheets/washout_result.json` | Its output. **The recode was voided** (A14 addendum): it was carried out under a misreading of the task, so it does not estimate criterion stability, and the paper reports no κ from it. The file is released so the voiding decision can be checked against the data. Re-running the script rewrites the numeric fields identically; the `status`, date and integrity fields were added afterwards by hand |

Neither instrument changes a label. The first-pass blind labels in `choke_out/` are read, never
written, by every script here.

**On the scripts' dates.** `stage21_verifier_reference_rate.py`, `stage22_sharing_arms.py` and
`compute_indeterminacy_envelope.py` were written after the quantities they compute had been reported,
which were first computed in interactive sessions. Each re-derives the logged values from the
released files and stops with an error if it does not reproduce them. They are reproductions, not the
original computations, and they are labelled as such in their headers.

## Data

| File | Contents |
|---|---|
| `stage13_scores.json` | The scoring pass. 652 items × 3 models: NLL of the error, of the raw gold string and of the best canonical alias; unconditional counterparts; generator entropies; verifier greedy answers with `shared` / `vcorrect` flags |
| `stage13_scores_unclean_delta.json` | The same quantities for the 49 candidates that cleaning dropped, used only by the sensitivity analysis |
| `final_hk_plus.json` | The 152 clean HK+ items, with per-item `setting_flips` |
| `final_hk_plus_UNCLEAN.json` | All 201 candidates before cleaning |
| `final_hk_minus_pool.json` | The 1,318-item knowledge-absent pool |
| `sharing_adjudication_blind.csv` | The blinded sheet as given to the coder: automatic labels, verifier identity, gold answer and all likelihood quantities withheld, rows shuffled |
| `sharing_adjudication_coded.xlsx` / `.json` | The returned human coding of all 138 error events |
| `sharing_adjudication_KEY.json` | The mapping back to items, opened only after coding |
| `cleaning_sheet_blind_coded.csv` | The first coder's full 201-candidate pass with rule codes |
| `cleaning_sheet_second_coder_v2.xlsx` | The second coder's independent 40-row sample |
| `*_provenance.json` | Run metadata: models, seeds, counts, environment |

## Pre-registration and protocols

`prereg/` holds the three governing documents, anonymised for review, each as markdown (which
renders in the browser) and as PDF.

| File | What it is |
|---|---|
| `PROPOSAL_CMP_Stress_Test_ANON` | The original study proposal, fixed before the experiments were run |
| `PREREG_Stage5_Reanalysis_ANON` | The re-analysis pre-registration: hypotheses, endpoints and their interpretations, plus the full amendment log **A1–A14**, six of which record reversals of the authors' own conclusions |
| `CLEANING_PROTOCOL_ANON` | The candidate-cleaning rules D1–D6, fixed before any expansion candidate was generated, and the pre-committed sensitivity rule reported in Appendix A |

Three amendments postdate the analyses above and are stated plainly in the log. **A12** registers a
third verifier; it had not been run at submission and no result from it appears in the paper.
**A13** specifies and reports the verifier–verifier reference rate; it was written and computed on
the same day, and entered into the log later — its entry says on what evidence the order rests.
**A14** specifies the within-coder recode; its addendum records the recode's failure and the
decision to void it, which departs from the amendment's own interpretation rule.

Only the author's name has been replaced; nothing else was changed. The originals, with their
filesystem timestamps, are retained and released with the full pipeline on acceptance. Neither
pre-registration was posted to a timestamping service — the proposal predates the experiments and
the re-analysis document predates only the re-analysis it governs, so both are honest as filesystem
artifacts, but registering them now would be backdating. The paper says so in the same terms.

## Verifying the blind protocols

**The equivalence coding was blind.** Compare `sharing_adjudication_blind.csv` (what the coder saw)
against `sharing_adjudication_KEY.json` (what was withheld). The blinded sheet carries only `row_id`,
`question`, `answer_A`, `answer_B`.

**The second cleaning coder was independent.** `cleaning_sheet_second_coder_v2.xlsx` contains only
the sampled rows and the written rule codes — no labels from the first coder. Recomputing agreement
between it and `cleaning_sheet_blind_coded.csv` gives 38/40, κ = 0.867, with identical rule codes on
all nine mutual drops.

## Not runnable: `pipeline_reference/`

The generation and scoring scripts are included for reading only. They require a GPU, model weights
and a dataset download, and are **not runnable from this repository as-is**. The full runnable
pipeline will be released publicly on acceptance.

`choke_knowledge_detection_v1_value_match.py` is the earlier knowledge-detection version, which
matched answers on the raw gold value; `choke_knowledge_detection.py` is the later version, which
applies the alias rule inline. Appendix B describes how the two were reconciled.

## A note on the code

`stage13_score_final.py` and `stage17_score_unclean_delta.py` contain a summary-print statement
that computed the shared-error numerator over all rows rather than only over rows where the verifier
erred, overstating the printed rate. **The analysis is unaffected** — every reported figure comes
from scripts that filter correctly, and `stage22` checks every `shared` flag against the screen — but
the console summaries of those two pipeline scripts should not be quoted. The defect is documented in
`stage17_score_unclean_delta.py`, where it was fixed.
