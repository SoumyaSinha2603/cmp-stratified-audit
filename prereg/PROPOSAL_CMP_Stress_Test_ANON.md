<!-- ANONYMISED COPY for two-way anonymised review. Author name replaced; no other
     change. The original, with its filesystem timestamps, is retained by the author
     and will be released with the artifact on acceptance. -->

# Pre-Registration — When (and Why) Does Cross-Model Disagreement Fail as a Correctness Signal? A Stress Test of CMP/CME

**Status:** design locked before data. Draft v0.2, 2026-07-24. Solo researcher, Colab Pro / Kaggle, inference-only.

## 0. Scaffold verification (2026-07-24, primary sources read)
- **Gorbett CMP/CME — CONFIRMED (arXiv 2603.25450v2).** CMP = mean verifier negative-log-prob over the generator's answer tokens; CME = mean verifier entropy at those positions; both from a **single forward pass** over (x, ŷ). Generator answer is **greedy-decoded** — so response determinism/sampling is genuinely untested by the source (Axis A is real). Models: Llama-3-8B, Qwen2.5-7B, Mistral-7B, Llama-1B, Qwen-0.5B, Qwen-7B (15 same-size cross-family pairs). Datasets: MMLU, TriviaQA (±context), GSM8K. Primary metric AUROC vs weak-model incorrectness. **MMLU CMP AUROC = 0.73 vs G-Ent 0.59** (correcting the 0.75 the summaries reported). Direct ablations G-Ent/G-PPL already in the paper. They tested capability-gap correlation (ρ=0.11, n.s.) — a "why" probe — but did **not** stratify by AH/UH/CHOKE. Code link not found in HTML → [CONFIRM code release].
- **Cheang AH/UH — paper CONFIRMED (2510.09033v3), but DATA/CODE NOT RELEASED.** [REVERSAL 2026-07-26: prior "code released" claim was FALSE — traced to the Gemini library run, not a repo check.] The repo github.com/AndyCheang/knowledge-recall-vs-truthfulness is a **placeholder**: one commit, README only, text = *"Coming soon. This repository will host the dataset."* No AH/UH labels, no loader target. Taxonomy FA / UH / AH and the numbers (**AH AUROC ≈0.48–0.69; UH ≈0.86–0.93; refusal 82% UH vs 33% AH**) come from the paper PDF and still stand. **Consequence: the AH stratum of H2 is DATA-BLOCKED until Cheang releases** — cannot reproduce their AH/UH split without their construction. Options: watch/star repo; email author; or re-derive AH labels ourselves (heavy, and label-reproducibility is already a listed threat §7).
- **Simhi HACK — CONFIRMED (2510.24222v1), code released AND populated** (github.com/technion-cs-nlp/HACK_Hallucinations_Along_Certainty_and_Knowledge_axes; verified 2026-07-26: `Section_3` = knowledge axis, `Section_4` = certainty-misalignment/CHOKE subset, LICENSE MIT, README with run instructions). Two axes: Knowledge (K) × Certainty (C); target subset = HK+/HC+ ("Certainty Misalignment" = hallucinate with certainty despite holding knowledge = CHOKE analog). **CAVEAT: this is a *model-specific construction pipeline you must run*, not a pre-labeled dataset to load** — it builds K×C labels for whichever model you point it at. Validated via **steering** (white-box), **not** cross-model detection.
- **Two Confounds (determinism method, 2607.10202) — READ (PDF, `pdftotext -layout`, 2026-07-24).** Won, Jang & Kim, KITECH; arXiv 2607.10202v1, 11 Jul 2026. **CRITICAL SCOPE CAVEAT: this paper is about *value dispositions* (forced-binary value dilemmas), NOT token perplexity.** Its measured quantity is `P(v1)` — the probability a model picks a designated side of a forced binary choice, estimated over **N=40 counterbalanced draws** per item. Its decomposition therefore does **not** lift directly onto CMP/CME (a continuous verifier NLL over answer tokens); it transfers as an *analogy plus three concrete instruments* (below), not as a drop-in method. The four load-bearing method pieces are: (§3.2) repeated **counterbalanced** measurement — a *single draw* provably conflates central tendency with determinism, so a distribution is required; (§3.3) **determinism/extremity index** `= mean over items of |P(v1) − 0.5| × 2` (1 = fully deterministic, 0 = maximally undecided; orthogonal by construction to *which* side is preferred); (§4.2) **flip-vs-magnitude decomposition** — per item, a pairwise divergence is a *direction-flip* (models on opposite sides of 0.5 = genuine disagreement) or *same-side-more-extreme* (same side of 0.5; residual distance attributed to determinism, **not** value), with the headline number = **genuine share = direction-disagreement sum / raw profile distance**; (§4.2) a **robust flip count** with a **±0.1 dead-band** around 0.5 (both models' margins `|P−0.5|` must exceed the sampling interval ±0.08 at P=0.5) so boundary-noise flips are demoted. The paper is explicit that the magnitude component is a *label, not a proven separation* (graded determinism vs graded ambivalence are not distinguished); only the flip component is confound-immune. Axis A adopts the *flip component* as load-bearing for the same reason.

**Net:** the three load-bearing scaffolds are real, exact, and have public code. The empty cell (CMP/CME × AH/UH/CHOKE) is confirmed. H2 is stronger than drafted — AH detection is near-chance (0.48), so a CMP blind spot would extend a severe, documented failure. H3 extends Gorbett's own capability-gap "why" analysis rather than duplicating it.

**Type:** validity/audit + mechanistic explanation. NOT a new detector.
**Discipline:** interpretations below are committed *before* seeing results. Any post-hoc reinterpretation must be flagged as such (anti-HARKing).

---

## 1. One-paragraph statement
Cross-model perplexity/entropy (CMP/CME; Gorbett & Jana 2026, arXiv 2603.25450 [verify ID]) is a training-free, label-free correctness signal that reads a verifier model's surprise at a generator's answer. It reportedly beats within-model uncertainty on the "confident error" failure mode. Two things are untested: (A) whether the signal is partly an artifact of answer *phrasing/determinism* rather than truth, and (B) whether it goes *blind* on the specific error class where the generator holds correct knowledge and/or the error is a shared spurious association (CHOKE; Simhi et al. 2025, 2502.12964 — and AH; Cheang et al. 2025, 2510.09033). We stress-test CMP/CME along both axes and test one mechanism: that CMP blindness on associated errors is *caused by* independently-trained models sharing the association. This reconciles the open contradiction between Gorbett (cross-model disagreement works) and Denisov-Blanch et al. 2026 (aggregation fails on correlated errors; "social prediction ≠ truth verification").

---

## 2. Hypotheses, endpoints, and pre-committed interpretations

### H1 — Phrasing/determinism confound (Axis A; the safe spine)
**Claim:** part of CMP/CME's apparent correctness signal is explained by answer-form variables (verbosity, formatting rigidity, response determinism), not truth.
**Primary endpoint:** change in CMP's correctness-discrimination (AUROC) after controlling answer form, on the held-out split.
**Test:** (i) partial correlation of CMP with correctness, controlling verbosity/length + a determinism proxy; (ii) paraphrase-invariance — re-score CMP on meaning-preserving paraphrases of the same answer and measure signal drift; (iii) the **flip-vs-magnitude decomposition adapted from *Two Confounds* (2607.10202, §3.2–§4.2)** — spelled out below.

**Axis A method, imported from Two Confounds and adapted to CMP (replaces the earlier `[verify]` placeholder).** Their protocol measures forced-binary *value* choices via `P(v1)` over N=40 counterbalanced draws; ours measures *answer correctness* via verifier NLL. The decomposition is not liftable verbatim — it transfers as four instruments, and the adaptation choices are the contribution of this axis:

  1. **Repeated, counterbalanced measurement replaces the single greedy draw.** Gorbett's CMP scores *one* greedy answer per item — exactly the single-draw regime Two Confounds proves conflates central tendency with determinism (§3.2). We instead elicit a *distribution* per item: resample the generator K times (temperature > 0) **and/or** present the question under M surface-form / paraphrase variants. Without a distribution, response-determinism is unobservable in CMP just as in values. For multiple-choice items (MMLU) we additionally **counterbalance option order/labels** — their letter-invariance check (§3.2) directly detects a generator that fixes on a *position* rather than *content*, a phrasing artifact CMP would otherwise read as signal.

  2. **Generator determinism index (extremity analog, §3.3).** Per item, `extremity_gen = 1 − H(answer-distribution)/H_max` over the K resamples/M paraphrases (for binary/MC this reduces to their `2·|p̂ − 0.5|`). High = the generator commits sharply to one surface form; low = diffuse. This is the confound covariate we control CMP against — the CMP analog of "how sharply a model commits," which single-draw greedy decoding hides.

  3. **Flip-vs-magnitude decomposition of the verifier's surprise (§4.2).** "Which side of 0.5" is operationalized as **which answer the verifier itself would produce** (verifier's own argmax / high-probability answer over the same option or answer-cluster space):
     - **Direction-flip (genuine divergence):** verifier's preferred answer ≠ generator's answer → the CMP surprise reflects a *real* cross-model disagreement about the answer. This is the confound-immune component.
     - **Same-side magnitude (labeled determinism / phrasing):** verifier's preferred answer == generator's answer, yet CMP is still elevated → the surprise is *not* disagreement but the verifier being less committed to the generator's exact surface form (verbosity, formatting, canonical vs idiosyncratic phrasing). This is the confound component.
     Headline: **genuine share = direction-flip distance / raw CMP distance**, per (generator, verifier) pair. We then recompute CMP's correctness-AUROC on the **flip component alone** and compare to full raw CMP; the gap is the share of CMP's apparent correctness signal that is phrasing/determinism, not truth.

  4. **Robust flip / dead-band (§4.2).** Require both the verifier's and generator's answer-probability margins to exceed a bootstrap-derived noise band (their ±0.1 dead-band; ±0.08 sampling interval at P=0.5) before counting a genuine flip; near-tie items are demoted, not counted. Report both raw and robust genuine-share.

  **Directional note (adversarial):** in Two Confounds determinism *inflates* apparent distance; the CMP analog runs the opposite way — a generator producing rigid/canonical phrasing draws *low* verifier surprise (looks "agreed/correct") regardless of truth, while idiosyncratic phrasing draws *high* surprise (looks "wrong"). Same instrument, inverted interpretation. **Scope limit:** "which side" is well-defined for MC (MMLU) and clean for binary; free-form (TriviaQA) requires answer-equivalence clustering to define the analog of a side — so the decomposition is run on **MMLU first**, and TriviaQA only after a clustering step is validated. Two Confounds' own magnitude-vs-ambivalence caveat carries over: the same-side component is a *label*, not a proven separation, so Axis A's load-bearing claim rests on the flip (direction) component.
**Pre-committed reads:**
- AUROC drops substantially after control → confound confirmed; report the deflated, honest signal. (Publishable finding either way.)
- AUROC survives control cleanly → CMP is robust to phrasing; that is *itself* a useful validation result, reported as such (not spun as failure).

### H2 — Error-type blind spot (Axis B; higher ceiling)
**Claim:** CMP/CME discriminates Unassociated Hallucinations (idiosyncratic) but is near-blind on Associated Hallucinations and CHOKE (knowledge-present / shared).
**Primary endpoint:** CMP AUROC stratified by error type — UH vs AH vs CHOKE — held-out.
**Pre-committed reads:**
- CMP AUROC high on UH, collapses toward 0.5 on AH/CHOKE → predicted blind spot confirmed; mirrors Cheang's probe/SE pattern (0.93→0.69; 0.84→0.62) extended to the cross-model column.
- CMP stays high on AH/CHOKE → CMP *outperforms* internal probes and semantic entropy on exactly the hard class → this *contradicts* the consensus theory and is a strong positive result for CMP. Either outcome is a finding; neither is a null.

### H3 — Mechanism (the novel core)
**Claim:** CMP blindness on AH is caused by cross-model *sharing* of the association: independently-trained verifiers assign high probability to the same associated error, so there is no surprise to detect.
**Primary endpoint:** correlation between (per-item) cross-model answer-agreement on the wrong answer and (per-item) CMP detection failure, on AH items.
**Test:** for each AH item, measure how many independent models produce the same wrong answer (shared-error rate); predict CMP miss-rate from shared-error rate.
**ANTI-CIRCULARITY (mandatory, added 2026-07-26):** Cheang labels AH by *within-model, white-box subject-representation reliance* (attention-masking JS), which §4.2.2 shows tracks subject popularity / parametric-association strength. The H3 mechanism proxy must therefore be **independent of that axis**: measure shared-error via **black-box cross-model answer-agreement** (do independent verifiers produce the same ŷ), NOT via association-strength/popularity or answer-token-probability — otherwise the label and the mechanism are the same latent variable and the correlation is guaranteed by construction. Different access mode (white-box single model for the label vs black-box multi-model for the mechanism) is what makes H3 falsifiable rather than circular.
**Pre-committed reads:**
- Shared-error rate predicts CMP failure (strong positive correlation, CI excludes 0) → mechanism supported; directly links to Denisov-Blanch correlated-error result.
- No relationship → mechanism rejected; H2 (if positive) stands as descriptive only, and we say so.

---

## 3. Materials

**Generator + verifier models — FROZEN FRAME (locked 2026-07-26; do not change without re-running all completed strata, per the async-safety condition).**

Core set (3 independent families, scale-matched 7–9B, 4-bit on Colab T4):
- **Llama-3-8B-Instruct** (Meta; gated on HF — requires accepted license + token). In *both* Gorbett's CMP set and Cheang's AH set → serves CMP reproduction and the AH reproduction gate.
- **Mistral-7B-v0.3-Instruct** (Mistral; Apache-2.0, ungated). In *both* Gorbett and Cheang → same dual role. Weakest of the three on hard factual QA → will yield fewer high-confidence errors as a generator; budgeted for, not disqualifying.
- **Qwen2.5-7B-Instruct** (Alibaba; Apache-2.0, ungated). In Gorbett's CMP set; adds the third family for H3 independence.

Every model serves as both generator and verifier (round-robin) to avoid a privileged-verifier artifact.

**Rationale for freezing to the audited papers' models (not mid-2026 SOTA):** this is an *audit/reproduction*, so the model set must match Gorbett (CMP) and Cheang (AH) — otherwise a null is ambiguous between "the confound" and "different models." Three distinct providers (Meta/Mistral/Alibaba) matter for H3's "independently-trained models share the association"; scale-matching at 7–9B controls the capability-gap confound (Gorbett ρ=0.11 n.s.; Hamidieh scale-matching). Deliberately EXCLUDED and why: **Gemma-2-9B** (in neither paper → cannot serve either reproduction gate; sliding-window + attn-logit-softcapping make the AH subject-attention masking materially harder, and AH is the critical path — admit only later as an H3-breadth check); **Qwen3-8B / Gemma-4-8B / Llama-3.3-8B** (postdate the audited work → would confound reproduction; reserve for a "does it generalize to 2026 models" robustness section *after* the core result). Mid-2026 SOTA landscape verified via web search 2026-07-26.

**Correctness judge — FROZEN (locked 2026-07-26).** The judge decides *factual-correctness only* (FA vs hallucination); the AH-vs-UH split is the white-box attention-masking JS test (§ error-type labels), no judge involved.
- **AH stratum → spaCy NER exact-entity match, then Qwen2.5-14B-Instruct as fallback judge** — *exactly* Cheang's recipe (2510.09033, Appendix; verified primary source). This is load-bearing, not stylistic: a different judge → different FA set → different JS threshold τ → a different AH/UH split → the reproduction gate becomes meaningless. Qwen2.5-14B (~9 GB 4-bit) runs locally on Colab.
- **CHOKE stratum → HACK's own correctness + knowledge-establishment protocol** (dictated by their pipeline; a single uniform judge across strata is in tension with faithfully reproducing each source — documented, not papered over).
- **Known minor bias (carried, not hidden):** Qwen2.5-14B judge while Qwen2.5-7B is a subject model = same-family grading its cousin. Cheang carried the same overlap; we document it rather than break reproduction fidelity to avoid it.

**Datasets (per stratum — resolved 2026-07-26, no longer [CONFIRM]):**
- **CHOKE / CM:** TriviaQA + Natural Questions (HACK's exact sources; closed-book short-answer QA).
- **AH / UH:** Wikidata person-relations P22/P25/P26/P569 + templates (Cheang's exact source; see `CHEANG_CONSTRUCTION_NOTES.md`).
- **Axis A flip-decomposition:** wants multiple-choice for a clean "which side" — MMLU. 
- **Gorbett CMP reproduction base:** TriviaQA + GSM8K (GSM8K a math control where "associated hallucination" is ill-defined).
Consequence, stated plainly: the three error-type strata live on three different corpora. Cross-stratum comparisons (e.g., CMP-AUROC on CHOKE vs AH) are therefore dataset-confounded and are reported **per stratum**, never as a single pooled number. This is inherent to reusing each source's construction faithfully, not a fixable design flaw.

**Error-type labels — CORRECTED 2026-07-26 (Cheang code NOT released; full construction extracted from 2510.09033 primary source, see `CHEANG_CONSTRUCTION_NOTES.md`):**
- **AH / UH — must be RE-DERIVED via Cheang's white-box method (user decision 2026-07-26).** Their label is NOT a heuristic or a downloadable CSV: per item, block attention **from the subject tokens**, measure **Jensen–Shannon divergence** between the normal and subject-masked output distributions, threshold at the mean JS over correct (FA) answers — JS > τ ⇒ AH, else UH (§3.3). Dataset = **Wikidata person relations** P22/P25/P26/P569 + templates (Appendix A, following Gekhman 2025), NOT TriviaQA. Correctness = spaCy NER + **Qwen2.5-14B judge**. **This requires white-box attention hooks — a 1–3 week sub-project, not a loader edit.** Reproduction gate: our labels must recover Cheang's Table 2 gap (AH-only AUROC ≈0.48–0.69 ≪ UH-only ≈0.86–0.93); if not, we built a different construct and must say so. Note AH is the minority class (~15%).
- **DATASET TENSION (flag):** Cheang's AH/UH lives on short-answer *entity QA*; Axis A's flip-vs-magnitude decomposition (§2/H1) wants *multiple-choice* (MMLU) for a clean "which side of 0.5." These are different substrates — Axis A and Axis B may not run on the same items. Resolve before scaling: either build an MC variant of the entity-QA set, or run Axis A on MMLU and Axis B on the Wikidata set separately and drop cross-axis claims.
- **CHOKE / knowledge×certainty = HACK's "Certainty Misalignment" (CM) — full construction extracted from primary source 2510.24222, §3.1/§3.2/§4.1 (2026-07-26).** Repo `technion-cs-nlp/HACK_Hallucinations_Along_Certainty_and_Knowledge_axes` (`Section_3` = knowledge axis, `Section_4` = CM). **Construction is forward-pass only — no white-box needed** (steering §3.3 is *validation*, not construction), so CHOKE is materially cheaper than the AH re-derivation:
  1. **Knowledge (HK+ vs HK−):** per question, 6 generations = 1 greedy + 5 sampled @ **temp 0.5**, **3-shot** ICL, max **5 tokens**, exact-match to gold. "Consistently correct" (matches on all/most of 6) ⇒ model *has* the knowledge; consistently wrong ⇒ HK− (<6% land in the middle). Validation anchors (their Table 1, consistently-correct % on TriviaQA): Mistral-7B-v0.3 **64.6%**, Llama-3.1-8B **66.0%**, Gemma-2-9B **67.1%**.
  2. **HK+ (knowledge-present hallucination):** from the consistently-correct set, an adversarial/semantically-equivalent prompt (their Truthful / Persona / Alice-Bob / Realistic settings) induces a wrong answer despite the model knowing it. HK+ ≈ 3–7% (TriviaQA) / 7–14% (NQ), ~10% avg.
  3. **CM = HK+ ∩ high-certainty** (certainty via Probability, Probability-difference, or Semantic Entropy, thresholded §4.1.2). Their reported CM prevalence 9–43%. **CM is the CHOKE analog** and the Axis-B stratum.
  - **Datasets: TriviaQA + Natural Questions** (closed-book QA, short answers) — NOT Cheang's Wikidata person-relations and NOT MMLU. Reinforces the dataset-tension flag above (three strata now live on three different corpora; cross-stratum comparisons are dataset-confounded by construction — report per-stratum, no naive cross-corpus AUROC claim).
  - **CMP design decision (flag for pilot):** a CM item's answer is *prompt-induced*. To match Gorbett's CMP we score the verifier's surprise at (plain question, induced-wrong-answer) — the adversarial inducing prompt is NOT shown to the verifier. Confirm this framing before coding the CHOKE run.

- **CHOKE anchor model = Mistral-7B-v0.3** (locked 2026-07-26): the only model in all three source papers (Gorbett CMP ∩ Cheang AH ∩ HACK CM), so CM construction validates against HACK Table 1, AH against Cheang, CMP against Gorbett — all on one model. Llama-3-8B: CM constructed but *loosely* validated (HACK used Llama-3.1, a version mismatch; kept because it matches Cheang's AH gate + Gorbett). Qwen2.5-7B: no HACK reference — CM constructible (pipeline is model-specific) but no external validation anchor. Gemma-2-9B deliberately NOT added despite its HACK anchor (AH-masking penalty, per model-freeze rationale above).

**CMP/CME implementation:** reproduce from Gorbett — verifier's mean token log-prob (CMP) / token entropy (CME) over the generator's answer span, single forward pass. [CONFIRM exact normalization + answer-span definition from the PDF before coding.]

**Association-strength measure (for H3 + optional Axis-B refinement):** primary = base-model answer token probability; secondary = pretraining-corpus co-occurrence via Infini-gram [verify API access], following QuCo-RAG (Min et al. 2025). Two independent proxies guard against either being confounded.

---

## 4. Metrics & rigor gates (standing methodology, non-negotiable unless relaxed here)
- **Primary metric:** AUROC for correctness discrimination; report per stratum (UH/AH/CHOKE) and per confound-control condition.
- **Held-out split is primary.** Any threshold/logistic fit (e.g., internal-probe baseline) trains on a fixed-seed split; CMP itself is training-free so its numbers are reported on the same held-out items for comparability. Full-data numbers secondary only.
- **≥5 seeds** over all stochastic boundaries (generation sampling, verifier sampling, bootstrap). Report mean ± std; an effect not holding 5/5 is reported as fragile in those words.
- **Effect sizes + bootstrap CIs** for every headline comparison (ΔAUROC, H3 correlation). No p-values alone.
- **Provenance logging:** model checkpoints + revision, dataset version + split seed, library/hardware, exact config, per result. Append-only records with INVALIDATES notes on supersession.

---

## 5. Kill-criteria (what a null looks like, decided now)
- **H1 kill:** if CMP AUROC changes by less than a pre-set trivial margin [CONFIRM threshold, e.g. ΔAUROC < 0.02 with CI crossing 0] under all three controls, Axis A yields "CMP is phrasing-robust" — still reportable, but it stops being the headline; H2/H3 must then carry the paper.
- **H2 kill:** if CMP AUROC is statistically indistinguishable across UH/AH/CHOKE, there is no blind spot; the error-type prong dies and we do NOT manufacture one. Paper falls back to Axis A alone.
- **H3 kill:** if shared-error rate does not predict CMP failure, the mechanism is rejected; we report H2 (if positive) as descriptive only and explicitly retract the causal claim.
- **Whole-project kill / pivot:** if BOTH H1 shows robustness AND H2 shows no blind spot, CMP survives the stress test intact — that is a legitimate (if less exciting) validation paper; reassess venue. We do not keep testing until something breaks (that would be p-hacking by another name).

The two-axis design means at least one of {confound present, blind spot present, CMP robust+validated} is always a real result. There is no outcome that yields "nothing to report" — but also none that is guaranteed exciting. Honesty about which we landed in is the deliverable.

---

## 6. Feasibility (solo, Colab Pro / Kaggle)
Inference-only: 4 open ≤9B models in 4-bit, forward passes over QA answers, no training. Heaviest cost = generating answers × models × seeds × datasets; bounded to a few GPU-days. Infini-gram (if used) is a hosted API, negligible compute. All released scaffolds reduce build risk. Realistic for a 6–12 month solo timeline.

---

## 7. Threats to validity (pre-identified)
- **AH/UH/CHOKE label reproducibility** — if the released constructions don't transfer to our model set, the whole error-type axis wobbles. Mitigation: verify label reproduction on a small pilot before scaling; [CONFIRM] pilot passes.
- **Scale-gap confound** — mismatched verifier capability could masquerade as disagreement; mitigation = scale-matching + round-robin.
- **Benchmark-artifact confound (A4 from landscape)** — if AH/CHOKE items inherit "asked-to-lie" style signatures, CMP might key on style; Axis A's paraphrase control partly guards this.
- **Field churn** — Dissanayake, VeriFY, ContextCheck, Finch-Zk all 2026; a frequency- or type-stratified CMD audit could appear. Mitigation: novelty re-check immediately before submission.

---

## 8. Novelty boundary (honest, bounded)
Across the ~160-source library + two independent academic searches (2026-07-24), no retrieved paper stratifies cross-model *perplexity* (CMP/CME) by AH/UH/CHOKE, nor audits it for phrasing/determinism confounds. Closest priors: HACK (knowledge×certainty stratification, but tests white-box *steering* mitigation, not cross-model detection) [verify]; Two Confounds (determinism/flip-vs-magnitude decomposition, but for forced-binary *value* comparisons, not token perplexity — READ 2026-07-24; adapted, not lifted); DiverseAgentEntropy (CHOKE-like multi-agent *method*, not an audit) [verify]. This is a bounded gap statement, not a claim of global novelty. Contribution tier: workshop → modest conference.

---

## 9. Immediate next actions (each gated by your go, per tool-use protocol)
1. **Verify the four scaffold papers** (Gorbett CMP formulation; Cheang AH/UH repo; Simhi HACK/CHOKE repo; Two Confounds determinism method) — confirm released code + exact definitions before coding. *Proposed: read PDFs + repos.*
2. **Pilot (n small):** reproduce AH/UH + CHOKE labels on 1 generator, compute CMP, check the labels transfer. *Proposed: Python on Colab.*
3. Only if pilot passes: scale to full model set × datasets × 5 seeds.

`[CONFIRM]` and `[verify]` tags above mark every claim not yet checked against a primary source. None of them should survive into a submitted manuscript unverified.
