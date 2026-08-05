# Reproduction artifact

Scored data and analysis code for *"When Does Cross-Model Perplexity Detect Hallucinations?
A Pre-Registered Stratified Audit."*

**Every number reported in the paper can be re-derived from this repository on a CPU, in
minutes, with no GPU, no model weights and no dataset download.** The scoring pass that
produced `stage13_scores.json` did need a GPU; its output is included here so that the analysis
is independently checkable without repeating it.

---

## Quick start

```bash
pip install numpy openpyxl        # the only dependencies
python3 stage16_baselines.py      # ~1 min  — Table 3
python3 stage20_sharing_adjudicated.py   # ~1 min  — the 18.8% sharing headline
python3 stage19_probe.py          # ~2 min  — Table 5 and the fragility null
python3 stage14_final_analysis.py # ~5-10 min — Tables 1 and 2, permutation floor
python3 stage18_unclean_sensitivity.py   # ~5 min — Appendix A
```

Each script prints its results and writes a JSON file into `choke_out/`. The JSON files that
ship with this repository are the outputs of those same scripts, so a successful re-run
overwrites them with identical values.

## What stage14 writes, and what it only prints

`stage14_final_analysis.py` serialises only its first three sections — stratified AUROC, the
unmatched stratum gap, and the caliper-matched gap — to `stage14_results.json`. Sections `[4]`
through `[7]` print to the console and are never written to disk. Some of those prints are the
paper's source and some are superseded, so read this before quoting any of them.

**`[4]` shared errors.** The permutation floor, 87 of 20,838 off-diagonal comparisons =
0.418%, is the figure reported in the paper. The conditional and unconditional sharing rates
printed alongside it are **matcher-derived and are not the paper's headline.** The reported
26/138 = 18.8% is hand-adjudicated and comes from `stage20_sharing_adjudicated.py`. This
section prints the matcher's 29/138 = 21.0%, which appears in the paper only in Appendix A
Table 8, where all three arms are compared under the same instrument and must therefore be
matcher-derived to be comparable.

**`[5]` frequency-matched preference.** These are the figures reported in Section 4.5.

**`[6]` within-model baselines — superseded; do not quote.** This section computes G-PPL and
G-Ent as an AUROC separating the generator's erroneous answer from the correct answer **within
each stratum**. That form is confounded by authorship: in each stratum one of the two strings
is the generator's own greedy output, and a model assigns high likelihood to its own output
irrespective of correctness. It was identified as invalid during the analysis and discarded.
It prints G-PPL 0.564 and G-Ent 0.584 on HK+, and 0.172 and 0.518 on HK−. **None of those four
numbers is in the paper.** Table 3 reports G-PPL 0.547 and G-Ent 0.553 from
`stage16_baselines.py`, which holds authorship constant by scoring the generator's own answer
on questions it got wrong against questions it got right. `stage16_baselines.py` is the
artifact of record for Table 3; section `[6]` is left in place only so that this script is
byte-identical to the one that produced `stage14_results.json`.

**`[7]` pilot versus expansion.** Prints per-subset AUROC point estimates only. The paired
differences and intervals given in Section 4.7 are not produced here, and the cleaning-survival
comparison p = 0.553 comes from `final_set_provenance.json`.

## What this repository does not reproduce

Stated explicitly, since the alternative is a reader discovering it. Four reported quantities
are not re-derived by any script here.

**The nats decomposition in Section 4.2** — the error-side and truth-side differences between
strata — is a difference of stratum means computed during the analysis, and no script here
performs it. The inputs are present: `nll_err` and `nll_cor_aliasmin` for both strata, in
`stage13_scores.json`.

**The pilot-versus-expansion differences in Section 4.7.** Section `[7]` of
`stage14_final_analysis.py` prints per-subset AUROC point estimates; the paired differences and
their intervals are not computed. The cleaning-survival comparison, p = 0.553, is recorded in
`final_set_provenance.json`.

**The pilot-scale diagnostics.** The protocol-sensitivity table in Section 4.6, the answer-span
boundary audit and determinism check in Appendix B, and the gold-string diagnostic in
Appendix C were all performed on the earlier pilot sample. Their run records are part of the
generation pipeline rather than of this analysis set, and are not included here. They are
labelled pilot-scale in the paper wherever they are reported.

**The cleaning drop tally** in Appendix B is reported from `cleaning_sheet_provenance.json` and
`final_set_provenance.json`, both included, but the script that produced them is part of the
generation pipeline.

Everything else — Tables 1, 2, 3, 5, 6, 7 and 8, the permutation floor, the frequency-matched
preference, the hand-adjudicated sharing rates and the Section 4.8 probes — is re-derivable
here on a CPU.

Runtimes are dominated by 10,000-resample bootstraps implemented in plain Python for
auditability rather than speed. Nothing is parallelised.

## What produces what

| Script | Reproduces | Runtime |
|---|---|---|
| `stage14_final_analysis.py` | Stratified AUROC (Table 1), matched stratum gap (Table 2), permutation floor, frequency-matched preference (Section 4.5). Its baseline and sharing prints are superseded — see the section above | 5–10 min |
| `stage16_baselines.py` | Within-model baseline comparison (Table 3), under **both** scoring conventions | ~1 min |
| `stage18_unclean_sensitivity.py` | Pre-committed unclean-set sensitivity analysis (Appendix A, Tables 6–8) | ~5 min |
| `stage19_probe.py` | Inducing-setting invariance (Table 5), fragility trend null, shareability probe | ~2 min |
| `stage20_sharing_adjudicated.py` | Hand-adjudicated sharing rate, matcher-vs-human agreement | ~1 min |

`stage18` and `stage19` import statistical routines from `stage14` and `stage16` rather than
reimplementing them, so the clean and unclean arms cannot diverge through an implementation
difference.

## Data

| File | Contents |
|---|---|
| `stage13_scores.json` | The scoring pass. 652 items × 3 models: NLL of the error, of the raw gold string and of the best canonical alias; unconditional counterparts; generator entropies; verifier greedy answers with `shared` / `vcorrect` flags |
| `stage13_scores_unclean_delta.json` | The same quantities for the 49 candidates that cleaning dropped, used only by the sensitivity analysis |
| `final_hk_plus.json` | The 152 clean HK+ items, with per-item `setting_flips` |
| `final_hk_plus_UNCLEAN.json` | All 201 candidates before cleaning |
| `final_hk_minus_pool.json` | The 1,318-item knowledge-absent pool |
| `sharing_adjudication_blind.csv` | The blinded sheet as given to the coder: automatic labels, verifier identity, gold answer and all likelihood quantities withheld, rows shuffled |
| `sharing_adjudication_coded.xlsx` | The returned human coding of all 138 error events |
| `sharing_adjudication_KEY.json` | The mapping back to items, opened only after coding |
| `cleaning_sheet_blind_coded.csv` | The first coder's full 201-candidate pass with rule codes |
| `cleaning_sheet_second_coder_v2.xlsx` | The second coder's independent 40-row sample |
| `*_provenance.json` | Run metadata: models, seeds, counts, environment |

## Pre-registration and protocols

`prereg/` holds the three governing documents, anonymised for review. Each is provided as both
markdown, which renders in the browser, and PDF.

| File | What it is |
|---|---|
| `PROPOSAL_CMP_Stress_Test_ANON` | The original study proposal, fixed before the experiments were run |
| `PREREG_Stage5_Reanalysis_ANON` | The re-analysis pre-registration: hypotheses, endpoints and their interpretations, plus the full amendment log A1–A11, six of which record reversals of the authors' own conclusions |
| `CLEANING_PROTOCOL_ANON` | The candidate-cleaning rules D1–D6, fixed before any expansion candidate was generated, and the pre-committed sensitivity rule reported in Appendix A |

Only the author's name has been replaced; nothing else was changed. The originals, with their
filesystem timestamps, are retained by the author and released with the full pipeline on
acceptance. Neither pre-registration was posted to a timestamping service — the proposal
predates the experiments and the re-analysis document predates only the re-analysis it governs,
so both are honest as filesystem artifacts, but registering them now would be backdating. The
paper says so in the same terms.

## Verifying the blind protocols

Two claims in the paper are procedural rather than numerical, and both are checkable here.

**The equivalence coding was blind.** Compare `sharing_adjudication_blind.csv` (what the coder
saw) against `sharing_adjudication_KEY.json` (what was withheld). The blinded sheet carries only
`row_id`, `question`, `answer_A`, `answer_B`.

**The second cleaning coder was independent.** `cleaning_sheet_second_coder_v2.xlsx` contains
only the sampled rows and the written rule codes — no labels from the first coder.
Recomputing agreement between it and `cleaning_sheet_blind_coded.csv` gives 38/40, κ = 0.867,
with identical rule codes on all nine mutual drops.

## Not included

`pipeline_reference/` contains the generation and scoring scripts for reference only. They
require a GPU, model weights and a dataset download, and are **not runnable from this
repository as-is**. They are provided so the construction can be read, not re-executed. The
full runnable pipeline will be released publicly on acceptance. The pre-registration documents
and the cleaning protocol are in `prereg/` above.

## A note on the code

`stage13_score_final.py` and `stage17_score_unclean_delta.py` contain a summary-print statement
that computed the shared-error numerator over all rows rather than only over rows where the
verifier erred, overstating the printed rate. **The analysis is unaffected** — every reported
figure comes from `stage14`/`stage20`, which filter correctly — but the console summaries in
those two pipeline scripts should not be quoted. The defect is documented in
`stage17_score_unclean_delta.py` where it was fixed.
