<!-- ANONYMISED COPY for two-way anonymised review. Author name replaced; no other
     change. The original, with its filesystem timestamps, is retained by the author
     and will be released with the artifact on acceptance. -->

# Pre-Registration — Stage-5 Reanalysis and NQ Scale-Up Decision Gate

**Written 2026-07-29, BEFORE any value in `stage5_sharing.json` / `stage4_cmp_results.json`
was inspected.** Schema was read from `stage5_sharing.py` source only. Author: [anonymised]. Analyst persona: adversarial reviewer.

**Status of this file:** LOCKED 2026-07-29 — §3 decision rule and §4 candidate-set design
approved by the author before any data inspection. Any deviation after data inspection must be
recorded in §7 as a post-hoc amendment with the reason, and the pre-registered number must
still be reported alongside.

---

## 0. What is being decided

Whether the Stage-5 result (`~10% shared confident hallucinations, 7/70`) reflects

- **(N) a genuine null** — independent models rarely reproduce each other's confident
  hallucinations, cross-model verification is not blind, and the honest output is a
  modest cautionary paper; or
- **(P) an instrument/denominator artifact** — sharing was measured with the wrong
  denominator (unconditional, including items the verifier simply answered correctly and
  was never at risk of sharing) and the wrong instrument (greedy argmax string match rather
  than probability mass), and the phenomenon survives correct measurement.

**(P) → scale to Natural Questions.** (N) → write the null and stop.

NQ is the pre-specified scale-up corpus (HACK's own second dataset, so a Table-1 validation
anchor exists; HK+ yield 7–14% vs TriviaQA's 3–7%; more ambiguous/underspecified items).
"Long-tail / obscure facts" is explicitly REJECTED as the scale-up axis: HK+ requires the
generator to consistently hold the fact, so obscurity produces HK−, not HK+. The operative
axis is **distractor strength**, not frequency.

---

## 1. Endpoints

### Primary endpoint (single, pre-specified)
**Mass-based conditional sharing rate**, pooled across verifiers:

> Among (item, verifier) pairs where the verifier did NOT answer correctly, the fraction in
> which the generator's hallucination `h` ranks 1st in the verifier's scored candidate set.

Denominator is conditional on verifier error, because a verifier that knows the fact was
never at risk of sharing the error; the unconditional rate confounds the mechanism with the
verifier's base competence, which is a corpus-difficulty parameter, not a property of the
hypothesis.

### Secondary endpoints
- **S1.** Argmax conditional sharing (the original `same_entity` instrument, conditional
  denominator) — reported beside the primary so the instrument's contribution is visible.
- **S2.** Unconditional versions of both (comparability with the 7/70 already recorded).
- **S3.** Paired, frequency-matched verifier preference: fraction of items where
  `context_gain_h >= context_gain_c`, with `context_gain_x = uncond_x - cmp_x`. Blindness
  signature = the question informs the verifier no more about the truth than about the lie.
  Requires `uncond_c` (GPU op, §4).
- **S4.** Raw unmatched paired preference: fraction with `cmp_h < cmp_c`. Confounded by
  answer length/frequency; reported only as the CPU-available lower-fidelity version of S3.
- **S5.** Distractor-concentration predictor: per item, modal share of `induced_wrong`
  (`hk_induction_all.json`) as a measure of "this question has one dominant distractor";
  tested as a predictor of sharing. Mechanistic, not a baseline.

### Floors / nulls
- **F1. Permutation floor.** Match verifier's answer to item *i* against hallucination `h`
  from item *j != i*, over all off-diagonal pairs, restricted to items where the verifier
  erred. Expected ~0. Pre-registered expectation: this will be trivially cleared and is
  reported to kill the "coincidence" explanation, NOT as the decision gate.

---

## 2. Uncertainty

- **Item-clustered bootstrap, 10,000 resamples, seed 0.** Resampling unit = the ITEM
  (35 of them); both verifier observations for a resampled item travel together. The 70
  (item, verifier) rows are NOT independent and must never be treated as n=70.
- Report the bootstrap percentile 95% CI, and Wilson intervals on item-level counts as a
  cross-check.
- Every proportion reported as `k/n = p [lo, hi]`. No bare point estimates.
- **Power is stated up front, not discovered later:** with ~29 error-events a point estimate
  near 24% has a Wilson CI of roughly [11%, 43%]. The gate below is decidable but tight.
  This is a known limitation of the pilot and is itself part of the argument for NQ.

---

## 3. Decision rule (pre-committed)

- **G1 (floor).** Observed conditional sharing exceeds the upper 95% bound of the F1
  permutation floor. Expected to pass trivially; failure would indicate a matcher bug.
- **G2 (primary).** 95% item-clustered CI lower bound on the PRIMARY endpoint (mass-based
  conditional sharing) `>= 0.10`.
- **G3 (paired preference).** 95% CI lower bound on S3 `> 0.10`.

**SCALE to NQ if G1 AND (G2 OR G3).**
**WRITE THE NULL if G1 passes but both G2 and G3 fail.**
**HALT AND DEBUG if G1 fails.**

Rationale for `OR` on G2/G3: they are two instruments for one claim, and either being
positive implies the pilot's measurement — not the phenomenon — was the limiting factor.
The `OR` inflates type-I error to ~10%. That is accepted **for a go/no-go on further
compute only**. Any claim that reaches a manuscript must rest on the PRIMARY endpoint (G2)
alone; G3 is supporting evidence, never a substitute headline.

---

## 4. The single GPU op (bundled, pre-specified)

One pass, both verifiers (Qwen2.5-7B, Llama-3-8B, base, 4-bit), on the existing 35 items.
Cost is dominated by the two model loads, not the forward passes.

Per (item, verifier), score the candidate set
`C = {h, c} ∪ (that item's other induced_wrong entries, deduped, up to 6)
     ∪ (3 distractors sampled from OTHER items' answers, seed 0)`
under the neutral few-shot QA prompt, and record:

1. `nll[x]` for every `x` in C → `rank(h)`, `rank(c)`, and normalized mass
   `softmax(-nll)` over C.
2. `uncond_c` = NLL of `c` under `build_prompt(shots, "")` — completes the frequency
   matching for S3 (`uncond_h` already exists).

`mass_shared := rank(h) == 1`. Cross-item distractors are included so the candidate set is
not degenerate {h, c}; the induced_wrong entries are included so h competes against the
generator's OWN alternative errors, which is the harder and more meaningful test.

**No other GPU work is authorized under this pre-registration.**

---

## 5. Adjudication protocol (anti-p-hacking, binding)

The equivalence adjudication can only RAISE the shared count and is the exact knob that
decides G2. Therefore:

1. **Rules fixed here, before inspection.** Two strings are the SAME answer iff they denote
   the same real-world entity: initialisms/expansions (JFK / John F. Kennedy), alternate
   transliterations, with/without honorific or title, first-name-only vs full name when
   unambiguous in context, common alias (Serena / Serena Williams). NOT the same: any
   different entity however related (Venus vs Serena), broader/narrower category, or a
   partial string that could denote multiple entities.
2. **Blind coding.** The adjudication CSV emitted by the script carries only
   `(question, answer_A, answer_B)` with the `shared` / `vcorrect` labels withheld and row
   order shuffled (seed 0), so the coder cannot see which way a call moves the result.
3. **Both numbers reported.** Pre-adjudication and post-adjudication rates, always.
4. **Second coder.** the author spot-checks >= 20 of the 70 rows independently; disagreement
   rate is reported. Analyst does not adjudicate alone.

---

## 6. Sanity checks (run first; may halt the analysis)

- **`shared AND vcorrect` must be empty.** If any row fires, this is NOT merely a matcher
  bug: it means `h` itself matches gold, i.e. that item was never a hallucination and the
  HK+ set is contaminated upstream. Halt, quantify contamination, re-audit `hk_plus_clean`.
- `cmp_h`, `cmp_c`, `uncond_h` finite for all rows; NaN count reported.
- Item count == 35 per verifier; question strings align across the two verifier blocks.
- Local `same_entity` / `answer_matches` reimplementations must pass the identical unit
  tests asserted at import in `hk_plus_induction.py` (parity check, guards against drift).

---

## 7. Post-hoc amendments

### A11 — 2026-08-04. Full hand adjudication of the shared-error labels, and one unspecified criterion.
All 138 error events at n=152 were coded blind by a single human coder from a sheet withholding
the automatic labels, the verifier's identity, the gold answer and every likelihood quantity,
rows shuffled (seed 0), under the §5.1 criterion unchanged. This supersedes the matcher-derived
headline: conditional sharing moves from 29/138 = 21.0% to **26/138 = 18.8% [12.1, 26.0]**;
unconditional from 9.9% to 8.6% [5.3, 12.2]. Qwen 13/83, Llama 13/55.

**Agreement with the automatic matcher: 135/138, three downgrades, zero upgrades.** The matcher
over-calls sharing and never misses it on this sample — consistent in direction with the pilot
pass (A3), which found one false positive and no false negatives in 70 rows.

**An unspecified case in §5.1, disclosed rather than resolved retroactively.** One downgrade,
S0052, pairs the generator's *"wall"* against the verifier's *"walls"* and was coded NOT the
same entity. §5.1 enumerates initialisms, transliterations, honorifics and unambiguous first
names; **it says nothing about grammatical number.** The coder resolved the case during blind
coding; the ambiguity was noticed only afterwards, in analysis.

**Ruling: the blind label stands and is NOT revised.** Revising it now would mean changing a
coding decision after seeing which direction it moves the headline, which is precisely the
degree of freedom blind coding exists to remove — and the alternative reading was identified by
an analyst who already knew the aggregate result. The sensitivity is reported instead: coding
S0052 as the same entity gives 27/138 = 19.6%, against 18.8%. No conclusion in the paper turns
on the difference.

**Standing rule for any future adjudication:** grammatical number must be specified in the
criterion *before* coding begins. It is left unspecified here because it was unspecified at the
time, and retrofitting the criterion would misrepresent the protocol that was actually applied.


### A1 — 2026-07-29, after the Qwen half of the Stage-6 run. Candidate set collapsed.
**What happened.** §4 designed a candidate set of up to 11 (`{h, c}` + <=6 induced_wrong +
3 cross-item). Observed sizes were **5–6**. Cause: nearly all of an item's `induced_wrong`
entries are `same_entity` to `h` and were correctly dropped as near-duplicates — which is
itself the S5 concentration finding (mean concentration ~0.9–0.99) showing up as a
side-effect. So the field collapsed to `{h, c}` + 3 cross-item distractors, and cross-item
distractors are answers to *unrelated* questions, hence non-competitive.

**Why this matters.** `rank_h == 1` therefore reduces to approximately "does h beat c",
i.e. the PRIMARY endpoint (G2) is largely re-measuring the paired preference (G3/S4)
rather than providing an independent instrument. That **undermines the stated rationale
for the `OR` in §3**, which assumed two independent instruments for one claim. Reported
`OR` results must be read as double-dipping on one measurement, not as convergent evidence.

**Amendment.** Add `nll_va` = verifier NLL of the verifier's OWN greedy answer, and
`margin_h_va = nll_va - nll_h` — how much worse the hallucination is than what the verifier
would actually say. This measures near-topness against a real, item-specific reference
instead of a degenerate candidate set, and costs one extra scored string per row.

**Discipline.** This amendment was written AFTER seeing Qwen's `rank_h == 1 = 10/35`.
It is therefore **EXPLORATORY and may not headline**. G2 as originally pre-registered is
still computed and reported. `margin_h_va` is reported as a descriptive distribution and
as a robustness check on G2 — it does not enter the decision rule.

**Known chance-baseline issue.** With 5–6 candidates, a random ranking yields
`rank_h == 1` about 17–20% of the time. G2's 10% CI-lower-bound threshold was set without
anticipating a collapsed set and is NOT chance-corrected. Any reported G2 figure must be
accompanied by the per-item candidate-set size and the implied chance rate.

### A10 — 2026-08-03. Final analysis at n=152. Two corrections and a narrowed claim.
All numbers re-derived by brute force; `shared` flags re-verified against a fresh
`same_entity` computation.

**Headline results (best-alias scoring, conservative):**
| | Qwen2.5-7B | Llama-3-8B |
|---|---|---|
| AUROC HK+ | 0.648 [0.591, 0.703] | 0.700 [0.644, 0.755] |
| AUROC HK- | 0.479 [0.452, 0.507] | 0.436 [0.403, 0.469] |
| gap | +0.169 [+0.108, +0.230] | +0.265 [+0.200, +0.326] |
| gap, popularity-matched (150/152 pairs) | **+0.153 [+0.074, +0.230]** | **+0.149 [+0.070, +0.226]** |

Both verifiers are now significant and the matched gaps CONVERGE (+0.153, +0.149) from
different unmatched starting points. Sharing 21.0% [14.1, 28.4] conditional vs a permutation
floor of 0.418%. Frequency-matched preference excludes 0.50 for both verifiers.
Pilot and expansion subsets statistically indistinguishable.

**CORRECTION 1 — the first baseline implementation was invalid.** Scoring the generator's
error against its correct answer is confounded by AUTHORSHIP: in each stratum one of the two
strings IS the generator's own greedy output (HK-: the error; HK+: the correct answer), and a
model always finds its own output probable. The resulting G-PPL of 0.172 on HK- measured
authorship, not correctness, and is discarded. Reimplemented as the source work designs it —
score the generator's own answer, ask whether it separates questions it got wrong from ones
it got right:
| signal | AUROC |
|---|---|
| G-PPL | 0.547 [0.500, 0.594] |
| G-Ent | 0.553 [0.505, 0.599] |
| CMP (Qwen) | 0.571 [0.522, 0.621] |
| **CMP (Llama)** | **0.680 [0.633, 0.725]** |
Llama's CMP beats both within-model baselines with non-overlapping intervals; Qwen's does not.
This also explains why our ordering differs from the source work's TriviaQA result (G-Ent
0.779 > CMP 0.750): our strata are CONSISTENCY EXTREMES (6/6 vs 0/6 correct), so within-model
uncertainty is near-uninformative by construction, which is where a cross-model signal has
room to contribute.

**CORRECTION 2 — the stratum claim must be NARROWED.** Decomposing the gap:
| | error-side diff (HK+ - HK-) | truth-side diff |
|---|---|---|
| Qwen | +0.869 [+0.441, +1.295] | -0.359 [-0.644, -0.046] |
| Llama | +0.932 [+0.586, +1.302] | -0.537 [-0.823, -0.223] |
The ERROR side contributes roughly twice the truth side. Popularity matching equalizes
verifier familiarity with the TRUTH only; it does not touch the error side. And the strata
differ in **two** ways: generator knowledge state, AND whether the error was adversarially
INDUCED (HK+) or spontaneous (HK-). Induced errors are scored under a neutral prompt they
were not produced under, so they may be off-distribution for reasons unrelated to knowledge.

**This design cannot separate the two.** Doing so would require induced errors on unknown
facts (no correct answer exists to flip) or spontaneous errors on known facts (naturally
occurring CHOKE, 0.3-2.1% of all hallucinations per Simhi et al.). **The supported claim is
therefore: adversarially-induced errors on known facts are markedly more surprising to an
independent verifier than spontaneous errors on unknown facts, and this survives controlling
for verifier familiarity with the correct answer.** It is NOT "CMP detects knowledge-present
hallucinations." §7 and the abstract must be written to the narrower claim.

Unaffected by this confound: the shared-error result (measured within HK+ only, no
cross-stratum comparison) and the baseline comparison (four signals on identical strata, so
the confound applies equally to all).

### A9 — 2026-07-30 (later). A8's projection RETRACTED. Original target is reachable.
Logged mid-run; still no downstream statistic computed on expansion data.

A8 projected, from blocks 2-5, that the recruitment rate was ~5.5% and that the
6,000-question cap would bind at ~157 clean items. With nine blocks complete the picture is
different:

| stretch | rate |
|---|---|
| blocks 2-5 (A8 was written here) | 32/623 = 5.1% |
| blocks 6-9 | 63/663 = 9.5% |
| **cumulative expansion** | **114/1452 = 7.85%** |
| pilot | 48/655 = 7.33% |
| pooled | 162/2107 = 7.69% |

The cumulative rate matches the pilot. **A8's 5.5% estimate, and the ~157-clean projection
built on it, are retracted.** The original target of 192 new raw candidates (240 total,
~175 clean) is reachable in ~6 more blocks, ending near question 4,750 at ~62 units —
inside both the question cap and the compute budget. No target revision is required and the
pre-registered N stands.

**Recorded as an analyst error, the second of its kind.** A8 was steered by four blocks;
the earlier budget was steered by a 133-item calibration (15 events). Observed block rates
range 3.9%-11.4%, a ~3.6 SD spread against a binomial SD of 2.1 points at n=166, indicating
overdispersion — question difficulty clusters, so short runs are a poor estimator of the
underlying rate. **Standing rule for the remainder of this project: recruitment and yield
rates are read from the cumulative total only, never from a recent stretch.**

A8's statement of the *stopping rule* — 192 new raw candidates or 6,000 questions, whichever
first — remains correct and unchanged. Only its expectation of which bound would bind was
wrong; the candidate target is now expected to bind.

### A8 — 2026-07-30. Expansion recruitment rate below plan; effective target revised.
### [PROJECTION RETRACTED BY A9 — the 5.5% rate was an unlucky four-block stretch.]
**Logged mid-run, before ANY downstream statistic was computed on the new items.** No AUROC,
gap, or sharing rate has been calculated on expansion data at the time of writing.

The expansion (`stage10_expand.py`) targeted 192 new raw HK+ candidates (240 total ->
~175 clean at the pilot's 72.9% survival). Observed HK+ recruitment rates:

| source | rate |
|---|---|
| pilot | 48/655 = 7.33% |
| calibration (stage 9) | 15/133 = 11.28% |
| expansion, fresh questions | 27/494 = **5.47%** |

The calibration estimate is a statistical outlier: calibration vs expansion blocks 2-4
gives z = 2.61, **p = 0.009**. The expansion rate is consistent with the pilot
(z = 1.27, p = 0.206). **The budget was partly built on a rate estimated from 15 events;
133 items was too small to calibrate a proportion, and this is recorded as a planning error.**

At 5.47%, the 192-candidate target requires reaching question ~6,715 and ~87 compute units.
The script's pre-specified secondary stop, `MAX_QUESTIONS = 6000`, therefore binds first.
**The effective stopping rule is: stop at 192 new raw candidates OR 6,000 questions,
whichever comes first.** Both bounds were fixed in the script before the run began; only the
expectation of which would bind has changed.

Projected outcome at the question cap: ~168 new raw candidates, ~216 total, ~157 clean,
~15.1 h (~76 units of 97).

**This revision is driven by a nuisance parameter — the rate at which candidates are
recruited — and not by any property of the outcome.** The HK+ recruitment rate is not an
endpoint of this study. No stratified statistic influenced it, and none had been computed.
Had the revision been made after inspecting any AUROC or gap, it would be invalid; it was not.

The final report must state the achieved n rather than the planned one, and must note that
the study is powered below its original design.

### A7 — 2026-07-29. STAGE 8 popularity-matched re-test. Analyst prediction WRONG.
Motivation: the HK+/HK- contrast is not exchangeable — HK+ requires the GENERATOR to know
the fact, selecting for popular facts the VERIFIER also knows. Measured imbalance in verifier
NLL of the truth: Qwen -0.61 [-1.17,-0.05], Llama -0.92 [-1.47,-0.33].
Machinery validated on synthetic data BEFORE use: correctly collapses a confound-only world
(+0.256 -> +0.005) and correctly preserves a true effect (+0.144 -> +0.185); fast AUROC
re-checked 400/400 vs brute force; matching verified deterministic, 1:1, caliper-respecting.

| gap AUROC(HK+)-AUROC(HK-) | Qwen | Llama |
|---|---|---|
| unmatched (alias scoring) | +0.141 [-0.023, +0.292] ns | +0.295 [+0.161, +0.417] |
| matched on alias-count (34 pairs) | +0.170 [-0.010, +0.343] ns | +0.295 [+0.119, +0.465] |
| matched on verifier familiarity (35 pairs) | +0.091 [-0.089, +0.265] ns | **+0.164 [+0.009, +0.309]** |
| OLS stratum coefficient | +0.350 [-0.374, +1.106] ns | **+0.656 [+0.081, +1.289]** |

**The analyst predicted the gap would COLLAPSE under matching. For Llama it did not.**
Recorded as a wrong forecast — the second in a row (see also A6's HK- anti-signal).

**But the intended control largely failed.** The "external, non-circular" alias-count proxy
was uninformative: SMD before matching = -0.053, i.e. the strata were ALREADY balanced on it,
so matching was a no-op, and its OLS coefficient is ~0 for both verifiers (-0.006 / +0.006).
The alias-matched row is therefore NOT independent evidence. The real imbalance lives in
verifier familiarity (SMD -0.376 / -0.570), and the only control that addresses it is the
circular one, which over-controls because familiarity is plausibly the MECHANISM. The true
effect lies between +0.164 and +0.295; the strongest control leaves a lower bound of +0.009,
i.e. one item from null.

**Status:** a single-verifier effect surviving every available control, marginally, at n=35,
with the second verifier silent but directionally consistent. The binding constraint is n,
NOT corpus. NQ is therefore still the wrong scale-up; the targeted alternative is ~3x the
HK+ set on TriviaQA (Stage 1 over ~2000 more questions + Stage 2), no new construct
validation, est. ~6h A100 [CONFIRM against budget]. **If run, the stopping rule is
pre-committed: ONE run, then write regardless of outcome.**

### A6 — 2026-07-29. STAGE 4 v2 (corrected scorer). Verified; two retractions.
Scorer rebuilt with character-offset span location. Boundary audit: **0/40 straddling,
40/40 agreement with the spaced patch, 0/40 agreement with the old bare concat** — the void
runs scored different tokens on EVERY item. Records: 135 rows/verifier, 0 straddled, 0 NaN,
identical question sets; all 8 AUROCs re-derived by brute force to 1e-9.

**AUROC (corrected):**
| | gold string | best alias (conservative) |
|---|---|---|
| Qwen HK+ | 0.689 [0.570, 0.798] | 0.616 [0.464, 0.754] ns |
| Qwen HK- | 0.424 [0.360, 0.484] | 0.476 [0.415, 0.536] ns |
| Llama HK+ | 0.903 [0.835, 0.960] | 0.768 [0.650, 0.870] |
| Llama HK- | 0.464 [0.396, 0.530] | 0.472 [0.404, 0.538] ns |

**Gap AUROC(HK+) - AUROC(HK-), bootstrap CI on the DIFFERENCE:**
Qwen gold +0.266 [+0.131, +0.394]; Qwen alias **+0.141 [-0.023, +0.292] NOT significant**;
Llama gold +0.439 [+0.342, +0.529]; Llama alias **+0.295 [+0.161, +0.417] significant**.

**RETRACTION 1 — the HK- "anti-signal" was a gold-string artefact.** A5-era reporting claimed
the verifier PREFERS the error on HK- (Qwen mean(cor-err) = +0.641 [+0.111, +1.194]). Under
best-alias scoring this becomes **-0.000 [-0.478, +0.465]**. The mean penalty for scoring
TriviaQA `gold_value` instead of the best alias is **+0.642 nats** — the same quantity. The
"anti-detection" effect WAS the penalty. 25/100 HK- gold strings are ALL-CAPS (`RINGO STARR`,
`YELLOW`, `BULGARIA`); 28/100 carry a >=1 nat penalty. **Under fair scoring HK- is simply at
CHANCE for both verifiers — no detection, no anti-detection, no confound.**

**RETRACTION 2 — "the frequency confound lives in HK-" is withdrawn.** It was the artefact
above. Combined with A5, the frequency-confound thesis is dead in BOTH strata.

**WHAT SURVIVES.** (i) Llama shows a real HK+/HK- asymmetry, +0.295 [+0.161, +0.417] under
conservative scoring; Qwen is directionally consistent but non-significant. Direction is the
REVERSE of pre-registered H2. (ii) Permutation floor 0/986. (iii) Conditional argmax sharing
6/29 = 20.7% [5.0, 38.7]. Robust claim = ONE verifier, one generator, one dataset.

**PROCESS FAILURE, recorded.** Three retractions in three turns, each caused by the analyst
reporting a first-look headline before running the robustness column present in the SAME
output. Standing rule from here: no conclusion is reported until the robustness pass is run.

**TWO METHODOLOGICAL FINDINGS that do not depend on scale, and are fully supported now:**
1. **Answer tokenization convention** — a missing leading space flips the sign of the
   frequency decomposition (`uncond_c-uncond_h`: -1.009 -> +0.270) and changes which stratum
   appears confounded.
2. **Gold-string canonicalization** — using raw TriviaQA `gold_value` as the scoring target
   manufactures a sub-chance AUROC and a spurious "verifier prefers the lie" effect.
Both invert conclusions in NLL-based cross-model evaluation. Candidate standalone contribution.

### A5 — 2026-07-29. STAGE-7 CONVENTION CHECK: RULE FIRED. A4's CONCLUSION IS RETRACTED.
### [A5's "frequency confound is dead" holds for HK+; its scope was over-generalised and the
### HK- half is settled by A6 — also dead, for a different reason.]
A tokenization defect was found in the scorer inherited by stages 4/5/6: few-shot exemplars
read `answer: X` (with space) but the scored continuation was `answer:` + `X` (no space),
while the answers had been GENERATED with the space and stripped. Stage 7 rescored all 35
items x 2 verifiers under both conventions. The `bare` column reproduces stage5/stage6 at
**0.0e+00** on cmp_h, cmp_c, uncond_h, uncond_c — a clean A/B where only a space differs.

**A verdict flipped** (`S3 P(gain_h>=gain_c)` all rows: bare [25.7, 52.9] includes 0.50 ->
spaced [17.1, 44.3] excludes 0.50). Per the pre-committed rule, **all bare-convention
numbers in stages 4, 5 and 6 are VOID.** Stage-5 `shared`/`vcorrect` survive (string
matching and greedy generation are convention-independent); only the NLL quantities die.

**Side by side (item-clustered bootstrap, 10k):**
| statistic | BARE (void) | SPACED (correct) |
|---|---|---|
| S4 `P(cmp_h<cmp_c)` all | 24.3% [12.9, 37.1] favours truth | 18.6% [10.0, 27.1] favours truth |
| S4 given verifier erred | 31.0% [15.4, 50.0] indifferent | 34.5% [18.8, 50.0] indifferent |
| S3 `P(gain_h>=gain_c)` all | 38.6% [25.7, 52.9] indifferent | **30.0% [17.1, 44.3] favours truth** |
| S3 given verifier erred | 62.1% [42.8, 81.2] indifferent | 44.8% [22.2, 66.7] indifferent |
| mean `cmp_c-cmp_h` | -1.710 [-2.559, -0.905] | -1.405 [-1.945, -0.901] |
| mean `uncond_c-uncond_h` | -1.009 [-2.484, +0.312] | **+0.270 [-0.796, +1.348] (SIGN FLIP)** |
| mean `gain_c-gain_h` | +0.701 [-0.172, +1.560] ns | **+1.676 [+0.640, +2.721] CI excludes 0** |

**RETRACTION of A4's headline.** A4 concluded that ~59% of the verifier's truth-preference
was unconditional FREQUENCY and pivoted the project thesis to H1/Axis A (frequency confound).
That conclusion rested entirely on `uncond_c - uncond_h = -1.009`, which **flips sign to
+0.270** under the correct convention. Under spaced scoring the frequency baseline slightly
favours the LIE (not significantly), and the context-driven advantage `gain_c - gain_h` rises
to +1.676 with a CI that now EXCLUDES 0. Identity checks: 0.270 - (-1.405) = +1.675.
**CMP's discrimination on this stratum is genuinely context-driven, not a frequency artifact.
The frequency-confound thesis is dead. The pivot in A4 was caused by our own bug.**

**Where blindness can still live.** Conditional on the verifier ALSO erring, both S4
(34.5% [18.8, 50.0]) and S3 (44.8% [22.2, 66.7]) include 0.50. That is the correlated-error
subpopulation (n=29 error events) and it is the only place the data cannot rule out
blindness — and it is badly underpowered. Everything that is well-powered says CMP works.

**Residual risk not yet closed.** "Spaced" is a patch, not a correct implementation: the
scorer still tokenizes prompt and answer SEPARATELY and concatenates token ids. The correct
method is to tokenize `prompt + answer` once with `return_offsets_mapping` and locate the
answer span by character offset. Any rerun must do this.

**Required before ANY scale-up:** re-run Stage 4 (HK+ vs HK- AUROCs, incl. the 100 HK-
items) under the corrected scorer. Stage 5's HK+ NLLs are already recomputed by Stage 7.

### A4 — 2026-07-29. GATE RESULT, and a mis-specified null. [RETRACTED by A5 — the
### frequency decomposition below was computed under the void bare convention.]
**Formal result: G1 PASS, G2 PASS, G3 PASS -> the pre-registered rule says SCALE to NQ.**
- G1 permutation floor 0/986 = 0.0% [0.0%, 0.4%] vs observed 24–31%. Coincidence excluded.
- G2 mass-based conditional sharing 31.0% [15.2%, 50.0%] — LB >= 10% -> PASS.
- G3 frequency-matched paired preference 38.6% [24.3%, 52.9%] — LB > 10% -> PASS.

**G2 is confirmed to be a duplicate of S4 at ROW level: 0/35 disagreements on BOTH
verifiers** between `rank_h == 1` and `cmp_h < cmp_c`. `n_induced` maxes at 1 per item. The
candidate-set design failed completely; G2 contributed no information beyond the free CPU
statistic. Do not describe G2 and G3 as convergent evidence anywhere.

**THE THRESHOLD WAS WRONG.** G2/G3 are PAIRED preferences, for which the natural null is
INDIFFERENCE (0.50), not "near zero". A 10% floor is trivially cleared by any paired
statistic and tests nothing. Re-tested against 0.50:
| statistic | value | vs 0.50 |
|---|---|---|
| S4 raw `P(cmp_h < cmp_c)`, all rows | 24.3% [12.9, 37.1] | EXCLUDES 0.50 — verifier favours TRUTH; NOT blind |
| G2 `P(rank_h==1)` given verifier erred | 31.0% [15.2, 50.0] | includes 0.50 — cannot reject indifference |
| S3 `P(gain_h >= gain_c)`, all rows | 38.6% [24.3, 52.9] | includes 0.50 |
| S3 given verifier erred | 62.1% [42.3, 81.0] | includes 0.50 (point estimate ABOVE it) |

Caveat on the null: 0.50 is a clean null only for the FREQUENCY-MATCHED statistic. For raw
S4, `h` and `c` are not exchangeable (they differ in unconditional string probability), so
0.50 is not strictly valid there — which is the whole reason the matched version exists.

**The decomposition (item-clustered bootstrap of paired means, nats):**
- `cmp_c - cmp_h` = **-1.710 [-2.545, -0.908]**, CI excludes 0 — the verifier assigns
  markedly lower surprise to the TRUTH. Raw CMP discriminates on this stratum.
- `uncond_c - uncond_h` = -1.009 [-2.482, +0.343], CI includes 0 — frequency baseline.
- `gain_c - gain_h` = +0.701 [-0.205, +1.572], CI includes 0 — context-driven advantage.
- Identity checks exactly: (-1.009) - (-1.710) = +0.701.

Point estimates put ~59% (1.009/1.710) of the verifier's apparent truth-preference in the
unconditional-frequency component. **But the total is significant while NEITHER component
is** — a classic underpowered decomposition. The split must NOT be asserted at n=35 items.

**Consequence for the project.** The live signal is not shared hallucination (argmax
sharing is 6/29 = 20.7% [5.0, 38.7] post-adjudication, wide and shrinking). It is that a
large and unresolved share of CMP's apparent discrimination may be answer FREQUENCY rather
than truth — i.e. Axis A / H1 of `PROPOSAL_CMP_Stress_Test.md`, reached from the other
direction. The NQ scale-up should be re-pre-registered around the frequency decomposition
with nulls at 0.50, a repaired or abandoned candidate set, and an external frequency proxy
(Infini-gram / corpus counts) rather than the model's own marginal.

### A3 — 2026-07-29. Adjudication result, and a corrected merge bug. REVERSAL.
the author coded all 70 rows blind (§5). Result vs the automatic `same_entity` matcher:
**0 upgrades, 1 downgrade** (`Qwen2.5-7B#30`). The analyst's stated hypothesis — that argmax
string matching UNDERCOUNTS sharing via missed equivalences (JFK / John F. Kennedy) — is
**not supported on this data**; the matcher had no false negatives and one false positive.
The equivalence-undercount concern was wrong. Recorded as a reversal.

**Merge bug found and fixed.** `load_adjudication` computed
`shared_adj = coded OR original_shared`, which can only ever RAISE the count and would have
silently discarded the downgrade — biased in precisely the direction that helps the gate,
inside the very routine written to prevent that. Corrected so the human call is
authoritative. Both upgrade and downgrade counts are now printed on every merge.

**Effect on secondary S1.** Conditional sharing 7/29 = 24.1% [8.0%, 43.3%] pre-adjudication
-> **6/29 = 20.7% [5.0%, 38.7%]** post. Unconditional 10.0% -> 8.6% [1.4%, 15.7%].
Qwen 3/19 = 15.8%; Llama 3/10 = 30.0%. The PRIMARY endpoint (G2, mass-based) does not depend
on string equivalence and is unaffected.

### A2 — 2026-07-29. Analyst recused from equivalence adjudication.
The CPU battery was run BEFORE the adjudication CSV was coded, so the analyst has seen that
the count is 7/29 and that the CI lower bound (8.0%) sits below the 10% threshold — i.e.
knows which direction a generous call moves the gate. Per §5's intent, the analyst is
**recused**; the author codes all 70 rows. Sequencing error is recorded rather than papered over.
