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

### A14 — 2026-10-28. Intra-coder washout recode, specified before coding.

**WRITTEN BEFORE THE RECODE EXISTS.** Verified 2026-10-28: `washout_sheet.csv` is unmodified since
its creation on 2026-09-15, `same_entity_YN` is empty on all 40 rows, and no
`washout_sheet_completed.csv` exists. No recode label, agreement count or κ has been computed by
anyone. Drafted 2026-10-05; the only changes since are the resolution of §1 and the replacement of
two hard-coded day counts with values taken from the actual recode date (§7), both made before any
recode exists.

**PURPOSE.** The third bound in the Limitations' answer-equivalence paragraph: does the written
criterion carry the decision when the same coder applies it again? This is a **reliability check on
the existing adjudication. It is not a re-adjudication** and it cannot change any label.

**§1 CRITERION — decided 2026-10-28 by the author: §5.1 UNCHANGED.** The recode applies the
pre-registered §5.1 criterion exactly as the first pass applied it, with grammatical number
unspecified. A11 set a standing rule that grammatical number must be specified before any future
adjudication. That rule is read as governing any *new* adjudication pass — for instance, if the
third verifier's or the verifier–verifier rows are ever hand-adjudicated — and not a replication
of an existing pass. A11's own reasoning supports this reading: "retrofitting the criterion would
misrepresent the protocol that was actually applied." A recode under an amended criterion would
measure criterion change plus coder drift, and κ would no longer test the protocol that produced
the 18.8%. **This is a deliberate interpretation of A11, recorded before coding, and it is disclosed
as such.**

**§2 SHEET.** `phase1/worksheets/washout_sheet.csv`: a random 40 of the 138 error events, seed
20260916, generated 2026-09-15, in the original blind column convention. Withheld: the screen label,
verifier identity, gold answer, every NLL quantity, and the coder's first-pass label. Row IDs
verified on 2026-10-05 not to leak verifier identity (65 verifier switches along ID order, the value
random order gives).

**§3 PROTOCOL.** One sitting. `Y` or `N` in every row; a blank is invalid and is re-examined before
any statistic is computed, as in the original protocol. Revision within the sitting is allowed; once
the file is saved as `washout_sheet_completed.csv`, it is final. The coder works on a copy, leaving
the issued sheet unmodified for integrity checking, and does not open the first-pass labels, the
screen key, the completed indeterminacy sheet, or the manuscript's §4.3 and Limitations during
coding.

**§4 STATISTIC.** Over all 40 rows, first-pass blind label against recode label:

- agreement $k/40$;
- Cohen's $\kappa = (p_o - p_e)/(1 - p_e)$, $p_e$ from both raters' marginals;
- 95% percentile bootstrap over rows, 10,000 resamples, seed 0, reported to two decimals with the
  same instability caveat applied to the cleaning-pass κ; resamples with undefined κ are dropped and
  their count reported;
- direction of every disagreement — first-pass `Y` → recode `N`, or the reverse — reported as counts.

Computed by `phase1/tools/compute_washout_kappa.py`, written 2026-10-05 and tested on synthetic data
only; it aborts on any structural defect rather than computing over a defective sheet.

**§5 EDGE CASES.** All 40 rows are included; **no row is excluded after the fact**, including any
degenerate row. If both raters' marginals are degenerate ($p_e = 1$), κ is undefined and only $k/40$
is reported.

**§6 NO LABEL CHANGES.** Where the recode disagrees with the first pass, **the first-pass blind label
stands.** The 18.8%, the 26/138, and the indeterminacy envelope are not recomputed from the recode
under any outcome.

**§7 DISCLOSURE, reported whatever κ is.** The recode follows two prior exposures to these string
pairs: the blind adjudication of 2026-08-04 and the indeterminacy enumeration of 2026-09-15. The
elapsed days are computed from the recode date, taken from the completed file's save time. The
enumeration showed the pairs but withheld the first-pass labels; it nonetheless required judging
whether the criterion decides each pair, which is close to deciding it. **Agreement is therefore
likely to be inflated relative to a naive recode, and the paper says so.**

**§8 INTERPRETATION.** Descriptive; any κ is reported.

- High agreement: the written criterion carries the decision within coder. Not evidence about the
  global directional prior, and not evidence of between-coder reliability.
- Low agreement: the criterion does not reliably carry the decision even within one coder. That
  weakens the premise of the indeterminacy envelope — that rows outside the five indeterminate ones
  are decided by the criterion — and the paper says so. **No row is recoded in response.**

**MANUSCRIPT SENTENCE, wording fixed here.** Only `[d1]`, `[d2]`, `[k]`, `[kappa]`, `[lo]`, `[hi]`
and `[dir]` are filled after computation:

> *Criterion stability was tested within coder.* A random 40 of the 138 rows were recoded by the
> same coder from a freshly shuffled sheet with no access to the first-pass labels, [d1] days after
> the blind adjudication and [d2] days after the indeterminacy enumeration above, against the
> pre-registered criterion unchanged. Agreement was [k]/40, κ = [kappa] [[lo], [hi]]; [dir]. Because
> the enumeration required judging whether the criterion decides each pair, the recode was not naive
> to these rows, and this agreement is likely to overstate what a fresh recode would show. It tests
> whether the written protocol carries the decision within coder, in the same sense that identical
> rule codes on all nine mutual drops did for the cleaning pass; it is not evidence about the global
> prior or about agreement between coders, and no first-pass label was changed in response to it.

#### A14 ADDENDUM — 2026-10-28. Execution failed; recode VOIDED.

**WHAT HAPPENED.** The recode was completed and saved 2026-10-28 19:55 IST (d1 = 85, d2 = 43) and
computed with the unmodified `phase1/tools/compute_washout_kappa.py`: agreement 13/40, κ = 0.072
[0.02, 0.17] (row bootstrap, 10,000 resamples, seed 0); all 27 disagreements run first-pass N →
recode Y and none the other way; recode marginal 34 Y / 6 N. The output is preserved in
`phase1/worksheets/washout_result.json`.

**WHY IT IS VOID.** Before any manuscript use, the analyst read the recode labels against the §5.1
criterion and found them inconsistent with it on their face: pairs naming plainly different entities
were coded SAME, e.g. Marilyn Monroe / Katharine Hepburn, Boxing / rowing, Blackpool / Derby, Bruce
Reynolds / Ronnie Biggs, Colors of the Rainbow / The Bridge on the River Kwai. The coder, asked
directly, confirmed on 2026-10-28 that the task had been misread. The recode therefore answered a
different question from §5.1, not §5.1 with low reliability. §8 anticipated low agreement **under the
criterion**; it did not anticipate a recode under another question, and treating 0.072 as a §8
low-agreement result would misreport what was measured. This ruling is a deviation from §8 and is
recorded as one.

**RULING.** The washout is a failed protocol execution. κ is not reported as a measure of criterion
stability and the fixed manuscript sentence above is not used. **No redo:** the coder has now seen the
failure and discussed specific rows, so a second recode would be neither naive nor a single
pre-committed attempt. **No label is changed:** the 18.8% adjudicated rate and the 17.4%–21.0%
indeterminacy envelope stand as computed and are unaffected; the void removes a planned check, it
does not alter any reported number. The paper discloses that the check was attempted, failed in
execution, and was voided, so within-coder criterion stability is untested.

**MINOR, no effect.** The coder renamed the issued `washout_sheet.csv` (a §3 deviation). It was
regenerated from KEY + seed 20260916 and is byte-identical to the coder's original upload and to the
2026-09-15 build; the completed file differs from it only in the label column.


### A13 — 2026-09-15. Verifier–verifier reference rate. CPU only, no new data.

**PROVENANCE OF THIS ENTRY.** Written 2026-09-15 in `phase1/PREREG_A13_verifier_verifier.md`; the specification was fixed before the statistic was computed, within a single working session, and the result was appended below it in the same file. Entered into this log 2026-10-28, verbatim apart from the date, this note and heading levels. The file carries one modification timestamp — that of the later result write — so the specification-before-computation order rests on the session record, not on file metadata. (An earlier statement by the analyst that the file's timestamps prove the order was wrong and is withdrawn.)

**MOTIVATION.** §4.3 compares the observed conditional sharing rate against a permutation floor that
matches each verifier's answer on one question to the generator's error on a *different* question.
That floor estimates accidental string collision in the marginal answer space and excludes
coincidence, which is the only thing it was pre-registered to do (§1, F1: "reported to kill the
'coincidence' explanation, NOT as the decision gate"). It does not estimate the rate at which two
competent models erring on the *same* question converge on the same string. No such null is
constructible from the existing data — the generator's induced-wrong distribution has a median of two
draws per item and 113 of 152 items carry a single distinct string, and it measures the concentration
of the induction procedure rather than the question's answer space.

What *is* available at zero cost is an observed rate for a genuinely independent pair. Qwen2.5-7B and
Llama-3-8B come from different pretraining lineages, neither is the generator, neither saw an
adversarial prefix, and both produce spontaneous greedy answers under the same neutral prompt. Their
agreement rate on items where both erred is a descriptive reference for how often two independent
models converge on the same wrong string for this class of question.

**THE STATISTIC.**

Let $E$ be the set of HK+ items on which **both** verifiers answered incorrectly
(`vcorrect == False` for both, in `choke_out/stage13_scores.json`). For $i \in E$ let $a_i$ be
Qwen2.5-7B's greedy answer and $b_i$ Llama-3-8B's greedy answer, taken from the `verifier_answer`
field — the same field and the same generation protocol used for the sharing analysis.

$$R_{vv} \;=\; \frac{1}{|E|}\sum_{i \in E} \mathbf{1}\!\left[a_i \equiv b_i\right]$$

where $\equiv$ is the **same equivalence screen** used elsewhere: normalised bidirectional substring
containment (`same_entity`).

**COMPARATOR.** The primary comparator is the **screen-derived** conditional sharing rate,
$29/138 = 21.0\%$, **not** the hand-adjudicated $18.8\%$. Both sides of the comparison then use the
identical instrument on the same kind of strings. The screen over-called by 2.2 points on the one
side where a human checked it; that correction is noted but not applied to either side, because it
has not been measured on the verifier–verifier rows.

**UNCERTAINTY.** Wilson score 95% interval on $|E|$ binary observations, reported as primary. A
percentile bootstrap (10,000 resamples, seed 0) is reported alongside for consistency with the rest
of the paper. **Item clustering does not arise here** and no clustered bootstrap is used: each item
contributes exactly one observation — the agreement of the pair — rather than one observation per
verifier, so the dependence that motivates clustering elsewhere in this paper is absent by
construction.

**EDGE CASES, fixed in advance.** A row in which either verifier's answer normalises to the empty
string is counted as **not** the same entity, matching the screen's behaviour in the main analysis
(`same_entity` returns False when either side is empty). The number of such rows is reported.

**SECONDARY, descriptive.** The count of items in $E$ on which the generator's error, Qwen's answer
and Llama's answer are all mutually equivalent under the screen — a three-way agreement count,
reported as a raw count with no interval and no interpretation attached.

**NOT COMPUTED, and not to be added later.** No significance test of $R_{vv}$ against $18.8\%$ or
against $21.0\%$. No subsetting of $E$. No alternative equivalence instrument. No hand adjudication
of these 40 rows in this cycle — if one is performed later it is a new amendment, and the screen-derived
figure stands as reported here.

**WHAT THIS IS NOT.** $R_{vv}$ is **not a null** for the conditional sharing rate and no test against
it is licensed. The pair types differ: the sharing rate compares an *adversarially induced* generator
error to a *spontaneous* verifier answer, whereas $R_{vv}$ compares two *spontaneous* answers. They
differ along precisely the axis this paper's central confound runs on. Any comparison between them
inherits that confound and is convergent evidence at best, never independent evidence.

**POWER, stated before the result.** $|E| = 40$. A Wilson interval on 40 binary observations is
roughly $\pm 12$ points near 20%. For $R_{vv}$ to be distinguishable from the 21.0% comparator its
point estimate would have to fall below roughly 8% or above roughly 35%. **This analysis can detect
only a large difference. It cannot support a claim of no difference.**

**INTERPRETATION RULE, fixed now, all three outcomes.**

- **Interval entirely above 21.0%.** Two independent verifiers converge on the same wrong string more
  often than a verifier converges on the generator's induced error. Reading: induced errors are
  comparatively idiosyncratic. Reported in the shared-error section as *convergent with* — not
  independent of — the paper's finding that induced errors are more surprising to an independent
  verifier, because it shares the induced-vs-spontaneous confound.
- **Interval entirely below 21.0%.** Two independent verifiers converge *less* than
  verifier-and-generator do. No mechanism in this paper predicts that. Reported plainly, with the
  interval, and **not explained away**; the paper states that it does not have an account of it.
- **Interval contains 21.0%** — the outcome the power calculation above makes most likely. Reported
  as no detectable difference at this sample size, with the point estimate and interval given, and
  with the explicit statement that this is **not** evidence of no difference and that $n = 40$ can
  detect only a large one.

**REPORTING.** $R_{vv}$ is reported whatever it is. It appears in the shared-error section as a
descriptive reference rate with its interval, alongside the coincidence floor, never in place of it.

**RESULT — computed 2026-09-15, after the specification above was fixed.**

```
|E| = 40          rows with an empty verifier answer = 1 (counted NOT-same, as specified)
R_vv = 9/40 = 22.5%
   Wilson 95%      [12.3, 37.5]
   bootstrap 95%   [10.0, 35.0]   (10,000 resamples, seed 0)
Comparator, screen-derived conditional sharing = 29/138 = 21.0%
Interval contains the comparator: YES
SECONDARY, three-way agreement (generator error ≡ Qwen ≡ Llama) = 3/40
```

**Outcome: branch three of the pre-fixed interpretation rule.** The interval contains the comparator,
which is the outcome the power calculation identified as most likely. Reported as **no detectable
difference at this sample size**, with the explicit statement that this is not evidence of no
difference and that $n = 40$ can detect only a large one.

**Descriptive reading, which is arithmetic and not a test.** Two independent verifiers converge on
the same wrong string on 22.5% of items where both erred; a verifier reproduces the generator's
induced error on 21.0% of error events. The two rates are close. The observed sharing rate is
therefore near the rate at which two independent models converge anyway on this class of question,
which is a far more useful calibration for a reader than the 0.418% coincidence floor.

**A direction worth recording against our own expectation.** A13's first branch anticipated that if
anything differed, $R_{vv}$ would exceed the sharing rate, because induced errors ought to be
comparatively idiosyncratic. It does not exceed it by any detectable margin. At $n = 40$ this
establishes nothing in either direction, but the data offer no support for the idiosyncrasy reading
and it will not be asserted.

**No further analysis is performed on these rows.** No test, no subsetting, no hand adjudication in
this cycle, per the specification above.


### A12 — 2026-09-15. Third verifier, pre-specified before the run.

**MOTIVATION.** The HK− boundary result — both verifiers at or below chance on facts the generator
never answers correctly — is being promoted to the paper's lead finding. It rests on two verifiers.
This amendment adds a third, from a pretraining lineage shared with neither the generator nor the
existing verifiers, to test whether that result is checkpoint-specific. **It is a robustness check
on an existing result. It is not a new endpoint and may not headline.**

**WRITTEN BEFORE THE RUN.** No Gemma-2-9B quantity of any kind has been computed at the time of
writing, as with A7 and A8.

**CHECKPOINT.** `google/gemma-2-9b`, **base** (not `-it`). Two departures are recorded rather than
hidden. (i) Scale: 9B against a 7B generator, outside the 7–8B match used for the other two;
licensed by the source work's capability-gap null (ρ = 0.11, n.s.) and reported. (ii) **This
checkpoint appears in neither audited paper.** The two existing verifiers are both in the CMP work's
model set, which is what ties this study to the evaluation it audits. A third verifier from outside
that set speaks to generality, not to reproduction, and the paper will say so in those words.

**PRECISION.** 4-bit, identical quantization configuration to Qwen2.5-7B and Llama-3-8B.

**PRE-RUN GATE — binding, must pass before any scoring.**
1. **Backend numerical gate.** Gemma-2 applies `tanh` soft-capping to attention logits (50.0) and
   final logits (30.0). Score one fixed (prompt, answer) pair under `attn_implementation="eager"`
   and again under `"sdpa"`; record the absolute NLL difference.
   - If **0.00e+00**: soft-capping is backend-invariant in this stack. Record the check and proceed.
   - If **non-zero**: soft-capping is backend-dependent here. **Adopt `eager`**, because it is the
     reference implementation, not because of any downstream number — no downstream number exists at
     this point. Report the divergence and its magnitude in Appendix C as a third protocol-sensitivity
     instance. Proceed.
   - **The backend is never chosen by comparing downstream results.** If this gate is run after any
     AUROC has been computed, the run is void and must be redone from a fresh session.
2. **Tokenizer boundary audit.** Repeat the 40-item answer-span audit on the Gemma tokenizer.
   Character-offset span resolution is tokenizer-agnostic by design but is unverified for this
   tokenizer. If any span straddles the prompt/answer boundary: **HALT and report**, do not patch.

**PROMPTING.** Identical to the existing verifiers: the same neutral three-shot prompt, the same
seed-0 exemplars, adversarial prefixes never shown. **No Gemma chat template, no system message, no
instruction formatting** — a base checkpoint is scored as a base checkpoint.

**SCORING.** Identical to Method §3: prompt and answer tokenized as one string, answer span located
by character offset, CMP as the mean negative log-likelihood over answer tokens. Correct answer
scored as the minimum over the canonical alias set; raw-gold reported alongside. Determinism verified
by rescoring in a separate session, as for the other two verifiers.

**STRATA.** The identical 152 HK+ and 500 HK− items. No re-selection, no re-cleaning, no re-sampling.

**PRIMARY METRICS, in this order.**
1. **AUROC on HK−** — the pre-specified quantity of interest, since HK− is the result under test.
2. AUROC on HK+.
3. The unmatched stratum gap.
4. The gap under caliper matching on this verifier's own NLL of the correct answer, same 0.2-SD
   caliper.

All with 95% item-clustered bootstrap intervals, 10,000 resamples, seed 0.

**EXPLICITLY NOT COMPUTED FOR THIS VERIFIER.**
- **The nats decomposition of §4.2.** Logit soft-capping puts Gemma's NLL on a different scale, so
  error-side and truth-side differences in nats are not comparable with the other two and will not be
  pooled, averaged or tabulated alongside them. Within-model AUROC is unaffected, because it depends
  only on this model's own ordering.
- **Shared-error adjudication.** It would require a further 138-row blind human pass that is not
  available in this cycle, and a screen-only rate is not comparable with the hand-adjudicated 18.8%.

**REPORTING RULE — fixed now, both directions.**
- **Also at or below chance on HK−:** reported as a third replication in the HK− section, same table.
  The claim's scope widens from two checkpoints to three and from two lineages to three. It does
  **not** become a claim about cross-model perplexity in general, and no sentence will say so.
- **Discriminates on HK−:** reported in the same section, same table, equal prominence. The HK−
  boundary claim is narrowed to the verifiers on which it holds and the paper states that the result
  is verifier-dependent. The lead finding changes accordingly. **This outcome is not a reason to drop
  the verifier, to re-run it, or to move it to an appendix.**
- **Ambiguous** (interval straddling 0.5 with the point estimate near it): reported as ambiguous. No
  post-hoc subsetting, no re-matching, no substitute model.

**STOPPING RULE.** ONE run. No re-runs under different precision, prompt, or decoding after seeing a
result. If the pre-run gate halts the run, the halt is the reported outcome.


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
