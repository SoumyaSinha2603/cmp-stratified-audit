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

Runtimes are dominated by 10,000-resample bootstraps implemented in plain Python for
auditability rather than speed. Nothing is parallelised.

## What produces what

| Script | Reproduces | Runtime |
|---|---|---|
| `stage14_final_analysis.py` | Stratified AUROC (Table 1), matched stratum gap (Table 2), decomposition, shared-error counts, permutation floor | 5–10 min |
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
full pipeline, the pre-registration documents and the coding protocols will be released
publicly on acceptance.

## A note on the code

`stage13_score_final.py` and `stage17_score_unclean_delta.py` contain a summary-print statement
that computed the shared-error numerator over all rows rather than only over rows where the
verifier erred, overstating the printed rate. **The analysis is unaffected** — every reported
figure comes from `stage14`/`stage20`, which filter correctly — but the console summaries in
those two pipeline scripts should not be quoted. The defect is documented in
`stage17_score_unclean_delta.py` where it was fixed.
