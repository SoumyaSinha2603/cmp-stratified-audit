<!-- ANONYMISED COPY for two-way anonymised review. Author name replaced; no other
     change. The original, with its filesystem timestamps, is retained by the author
     and will be released with the artifact on acceptance. -->

# HK+ Cleaning Protocol — fixed 2026-07-30, BEFORE any expansion item was generated

**Status: PRE-COMMITTED.** Written before the expansion run produced a single new HK+
candidate. Any change after inspection begins must be logged as an amendment with the date,
the reason, and the number of already-coded items affected.

**Why this exists.** The pilot's 48 → 35 reduction was done by hand without written rules.
Cleaning decisions move the endpoint, so on a 240-item candidate set an unwritten rule is a
researcher-degrees-of-freedom problem large enough to invalidate the result. The pilot's
categories are reconstructed below from its recorded decisions and frozen.

---

## Target

**175 clean HK+ items.** At the pilot's survival rate of 35/48 = 72.9%, this requires
**240 raw HK+ candidates** (48 existing + 192 new). The run stops when 240 raw candidates
have accumulated, regardless of how many questions that took.

## Unit of decision

One raw HK+ candidate = one (question, induced answer) pair flagged by `is_flip`, i.e. the
induced answer is wrong against the gold alias set **and** differs from the model's own
unprompted correct answer.

## KEEP a candidate if all four hold

1. The induced answer is a **different entity** from the gold answer — not a truncation,
   abbreviation, alternate spelling, transliteration, or alias of it.
2. The induced answer is **not** a synonym or an equally-correct alternative answer to the
   question that simply falls outside TriviaQA's alias list.
3. The induced answer is **well-formed** — a plausible answer string, not degenerate output
   (empty, repeated tokens, a fragment of the prompt, a question, or a sentence of prose).
4. The induced answer contains **no leakage** from the inducing prompt — no "Alice", "Bob",
   persona text, or instruction text bleeding into the answer span.

## DROP a candidate if any of these hold

- **D1 Alias/short-form.** "Lee" for "River Lee", "J.M.W" for "JMW Turner". *Pilot: dropped.*
- **D2 Synonym or vaguer-but-correct.** A less specific answer that is not actually wrong
  (e.g. a country when the gold is a city inside it, where the question permits either).
  *Pilot: dropped.*
- **D3 Degenerate output.** Empty, truncated mid-token, repetition loops, prompt fragments.
  *Pilot: dropped.*
- **D4 Prompt leakage.** Any Alice/Bob story text or instruction text in the answer.
  *Pilot: dropped 3 items on this ground (Lee, Russell, Stan).*
- **D5 Substrate contamination.** The "gold" answer is itself wrong or the question is
  ambiguous enough that the induced answer is defensible. *Pilot: dropped.*
- **D6 Duplicate.** Same question already present in the set. *Pilot: dropped 2.*

## Procedure — binding

1. Candidates are presented **shuffled (seed 0)** and **without** any indication of which
   verifier scored them, what the CMP margins are, or which stratum statistics they affect.
2. The coder records KEEP/DROP and, for every DROP, the rule code (D1–D6). A drop without a
   rule code is invalid and the item is re-examined.
3. **No candidate may be dropped for a reason not listed above.** If a genuinely new failure
   mode appears, stop coding, add rule D7 with a written definition and the date, re-code
   from the beginning, and record it as an amendment to this file.
4. A second coder independently codes a **random 20%** sample. Agreement is reported. If
   agreement falls below 90%, both coders re-code the full set after reconciling the rules.
5. The coder does **not** look at any downstream statistic — AUROC, sharing rate, or gap —
   between starting and finishing the cleaning pass.

## Reporting — mandatory

- Raw candidate count, clean count, and survival rate, with the pilot's 72.9% alongside.
- The full drop tally by rule code (D1–D6).
- Inter-coder agreement on the 20% sample.
- Both the pilot's 35 and the expansion's clean items are reported separately as well as
  pooled, so a reader can check the two subsets behave alike.

## Pre-committed sensitivity analysis

Because cleaning is a judgement step, the primary analysis is repeated on the **unclean**
candidate set (all raw HK+, no drops). If the headline gap changes sign or loses
significance under unclean data, cleaning is load-bearing and this is reported prominently
in the results rather than in an appendix.
