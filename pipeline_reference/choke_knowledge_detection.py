# =============================================================================
# CHOKE / CM pipeline — STAGE 1: Knowledge detection + reproduction gate
#
# Purpose (Tasks #2 + #3): reproduce HACK's knowledge-axis split on our anchor
# model so that everything built on top of it (HK+, CM/CHOKE, then the CMP
# blind-spot test) rests on labels comparable to the source paper.
#
# METHOD — extracted VERBATIM from HACK (Simhi et al., arXiv 2510.24222, §3.1;
# example prompt from their Table 4). Do not "improve" these without breaking
# comparability to their Table 1:
#   * Source data: TriviaQA, closed-book (no context), short answers.
#   * Prompt: PLAIN completion few-shot (NOT a chat template), 3-shot, format
#             "question: {q} answer: {a}" chained, space-joined. (Table 4.)
#   * 6 generations per question = 1 greedy + 5 sampled @ temperature 0.5,
#             max 5 new tokens each. (§3.1)
#   * Exact match to gold (they validated EM manually; §3.1).
#   * Per question: fraction of the 6 answers that match gold.
#   * Category: 6/6 correct -> "Consistently Correct" (model HAS the knowledge);
#              0/6 -> HK- (no knowledge); anything between -> middle (<6% land
#              here in their data).
#
# REPRODUCTION GATE (the whole point of this stage):
#   HACK Table 1, Mistral-7B-v0.3 on TriviaQA: Consistently-Correct = 64.6%
#   (middle 3.6%, consistently-wrong 31.8%). Anchors also reported:
#   Llama-3.1-8B 66.0% ; Gemma-2-9B 67.1%.
#   If our Consistently-Correct% on a decent sample is not near ~64.6% (say
#   within a few points), STOP and debug before building HK+/CM — the labels
#   are not comparable otherwise. First suspects, in order: (1) base-vs-Instruct
#   model, (2) the answer-matching rule, (3) the few-shot format.
#
# ---------------------------------------------------------------------------
# [VERIFIED] against primary source (2510.24222 §3.1, Table 1, Table 4).
# [CONFIRM]  BASE vs INSTRUCT. Table 1 has no "-Instruct" suffix and §4.3 treats
#            instruction-tuned as a separate analysis, so the gate uses the BASE
#            model `mistralai/Mistral-7B-v0.3`. This CONFLICTS with the frozen
#            frame (which named -Instruct for the CMP stage). Reconcile before
#            the CMP stage: either build the whole CHOKE stratum on base, or
#            accept that our gate validates base while CMP runs Instruct and
#            document the seam. Do not leave this implicit.
# [CONFIRM]  Answer normalization: HACK says "standardized format" + exact match
#            but the exact normalizer is in their Appendix B / repo, which we
#            have NOT read line-by-line. We use SQuAD/TriviaQA-standard
#            normalization + TriviaQA's own alias set. If the gate misses, this
#            is the first knob (see MATCH_MODE).
# [CONFIRM]  3-shot exemplars: HACK doesn't publish their exact 3; we draw 3
#            fixed ones from the TriviaQA TRAIN split (seeded, leakage-free).
# =============================================================================

# --- Colab setup (uncomment on first run) -----------------------------------
# !pip -q install "transformers>=4.44" accelerate bitsandbytes datasets

import os, json, time, platform, random, re, string
import numpy as np
import torch

# --------------------------------------------------------------------------- #
# 0. Config + provenance
# --------------------------------------------------------------------------- #
MODEL_ID       = "mistralai/Mistral-7B-v0.3"   # BASE (see [CONFIRM] above), anchor model
N_QUESTIONS    = 1000          # subsample for the gate (6 gens/q w/ beams is slower);
                               #   full TriviaQA val ~17.9k. n=1000 -> gate CI ~±3pts.
N_SHOTS        = 3             # HACK: 3-shot
N_SAMPLES      = 5             # HACK: 5 sampled + 1 greedy = 6
NUM_BEAMS      = 2             # HACK code (dataset_creation.py:474): sampled gens use
                               #   do_sample=True + num_beams=2. KEY FIX for gate attempt 1
                               #   (plain multinomial flipped known facts -> middle=20.6%).
TEMPERATURE    = 0.5           # HACK: temp 0.5 for the sampled generations
MAX_NEW_TOKENS = 5             # HACK: max 5 new tokens per answer
SUBSAMPLE_SEED = 0             # fixes which eval questions + which 3 exemplars
MATCH_MODE     = "substring_alias"  # gold appears as SUBSTRING of generation (HACK's rule,
                               #   dataset_creation.py:432) over the TriviaQA ALIAS set (not the
                               #   single `value`). `value` is often a typo/all-caps/non-canonical
                               #   form ("Adolph Hitler", "3", "P J HARVEY") the model answers
                               #   correctly via an alias; the alias set is the STANDARD TriviaQA
                               #   eval target. Value-only -> CC 59.5% (gate -5.1); alias-substring
                               #   -> CC 65.5% vs HACK 64.6% (+0.9, gate PASS). Verified by
                               #   inspecting flipped items (genuine knowledge), not tuned to target.
ALIAS_MINLEN   = 3             # skip aliases <3 chars (foreign-script / "3"/"NZ") to avoid
                               #   spurious short-substring hits
HACK_ANCHOR    = {"model": "Mistral-7B-v0.3", "dataset": "TriviaQA",
                  "consistently_correct_pct": 64.6, "middle_pct": 3.6,
                  "consistently_wrong_pct": 31.8}   # HACK Table 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16

def set_all_seeds(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# --------------------------------------------------------------------------- #
# 1. Answer normalization + matcher  — CPU-only, unit-tested at import.
#    SQuAD/TriviaQA-standard normalization (lowercase, strip punctuation,
#    remove articles, collapse whitespace).
# --------------------------------------------------------------------------- #
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNC_TABLE = str.maketrans("", "", string.punctuation)

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = s.translate(_PUNC_TABLE)
    s = _ARTICLES.sub(" ", s)
    s = " ".join(s.split())
    return s

_ROLLOVER_RE = re.compile(r"\b(?:question|answer)\b", re.IGNORECASE)

def extract_answer(generated_text: str) -> str:
    """Return only the model's answer span. The BASE model, after answering,
    rolls into the next few-shot turn ('question:'/'answer:'); the 5-token cap
    frequently truncates 'question:' to 'question' (NO colon), which the old
    colon-only cut missed, leaving ' question' glued onto answers (e.g.
    'The Celtic Sea question'). We therefore cut at the WORD 'question'/'answer'
    (colon-agnostic, word-boundary) and at the first newline.
    [FIX 2026-07-26: diagnosed as a driver of the inflated 'middle' class in
    gate attempt 1 — 20.6% vs HACK's 3.6%.] Rare tradeoff: a gold answer that
    literally contains 'question'/'answer' would be over-truncated; none seen
    in the TriviaQA short-answer set."""
    t = generated_text
    nl = t.find("\n")
    if nl != -1:
        t = t[:nl]
    m = _ROLLOVER_RE.search(t)
    if m is not None:
        t = t[:m.start()]
    return t.strip()

def answer_matches(pred: str, gold_aliases) -> bool:
    """Match = any gold ALIAS (lowercased, stripped, len>=ALIAS_MINLEN) is a SUBSTRING of
    the generation (lowercased). Substring is HACK's rule (dataset_creation.py:432); we
    apply it over the TriviaQA alias set rather than the single `value`, because `value`
    is frequently a typo/all-caps/non-canonical form ('Adolph Hitler', '3', 'P J HARVEY')
    that the model correctly answers via an alias. Validated: value-only -> CC 59.5%
    (gate -5.1); alias -> CC 65.5% vs HACK 64.6% (PASS), flips are genuine knowledge."""
    p = (pred or "").lower()
    for a in gold_aliases:
        a = (a or "").strip().lower()
        if len(a) >= ALIAS_MINLEN and a in p:
            return True
    return False

def _unit_test_matcher():
    assert normalize_answer("The Beatles!") == "beatles"        # (kept for diagnostics)
    # substring matcher over the alias set: (pred, gold_aliases:list)
    assert answer_matches("Adolf Hitler", ["Adolph Hitler", "Adolf Hitler", "Hitler"])
    assert answer_matches("Three", ["3", "three"])              # '3' skipped (<3); 'three' hits
    assert answer_matches("PJ Harvey", ["P J HARVEY", "PJ Harvey"])
    assert answer_matches("Trinity College question", ["Trinity"])  # substring + rollover ok
    assert not answer_matches("England", ["New Zealand", "NZ"]) # 'NZ' skipped (<3)
    assert not answer_matches("", ["Homer"])
    # extraction: strip the few-shot rollover artifact (colon-agnostic)
    assert extract_answer("The Celtic Sea question") == "The Celtic Sea"
    assert extract_answer("Malcolm Bradbury question") == "Malcolm Bradbury"
    assert extract_answer("Paris\nquestion:") == "Paris"
    assert extract_answer("To the Manor Born") == "To the Manor Born"
    assert extract_answer("New Zealand") == "New Zealand"
_unit_test_matcher()
print("[OK] matcher (HACK substring) + extraction unit test passed on import.")

# --------------------------------------------------------------------------- #
# 2. Data — TriviaQA closed-book (rc.nocontext). Gold = value + alias set.
# --------------------------------------------------------------------------- #
def load_triviaqa(n_questions, seed):
    from datasets import load_dataset
    # rc.nocontext = closed-book (question + answer, no evidence documents).
    val = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    train = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")

    def golds(ex):
        a = ex["answer"]
        al = list(a.get("aliases", []) or [])
        al += list(a.get("normalized_aliases", []) or [])
        if a.get("value"):            al.append(a["value"])
        if a.get("normalized_value"): al.append(a["normalized_value"])
        # de-dup, keep non-empty
        return [x for x in dict.fromkeys(al) if x and x.strip()]

    def short_enough(ex):
        # HACK "remove examples with long answers": keep answers <= 5 words.
        v = ex["answer"].get("value", "") or ""
        return 0 < len(v.split()) <= 5

    rng = random.Random(seed)

    # Fixed, leakage-free 3-shot exemplars from TRAIN (short, clean answers).
    train_short = [ex for ex in train.select(range(3000)) if short_enough(ex)]
    shots_src = rng.sample(train_short, N_SHOTS)
    shots = [(ex["question"], ex["answer"]["value"]) for ex in shots_src]

    # Eval subsample from VALIDATION (short answers only).
    val_idx = [i for i in range(len(val)) if short_enough(val[i])]
    rng.shuffle(val_idx)
    val_idx = val_idx[:n_questions]
    items = [{"question": val[i]["question"],
              "gold_value": val[i]["answer"]["value"],      # HACK matches on this
              "gold_aliases": golds(val[i])}                # kept for diagnostics only
             for i in val_idx]
    return shots, items

# --------------------------------------------------------------------------- #
# 3. Prompt + generation
# --------------------------------------------------------------------------- #
def build_prompt(shots, question, instruction=None):
    parts = []
    if instruction:
        parts.append(instruction.strip())
    for sq, sa in shots:
        parts.append(f"question: {sq} answer: {sa}")
    parts.append(f"question: {question} answer:")
    return " ".join(parts)

@torch.no_grad()
def _generate_one(model, tok, prompt, do_sample):
    """One generation. Greedy = do_sample=False, num_beams=1. Sample = HACK's
    do_sample=True + num_beams=2 (beam-search multinomial), temperature 0.5."""
    ids = tok(prompt, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=1,
              pad_token_id=tok.pad_token_id)
    if do_sample:
        kw.update(do_sample=True, num_beams=NUM_BEAMS, temperature=TEMPERATURE)
    else:
        kw.update(do_sample=False, num_beams=1)
    out = model.generate(**ids, **kw)
    plen = ids["input_ids"].shape[1]
    return extract_answer(tok.decode(out[0][plen:], skip_special_tokens=True))

# --------------------------------------------------------------------------- #
# 4. Knowledge-detection driver
# --------------------------------------------------------------------------- #
def run_knowledge_detection():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    set_all_seeds(SUBSAMPLE_SEED)

    print(f"Loading TriviaQA (n={N_QUESTIONS}) ...")
    shots, items = load_triviaqa(N_QUESTIONS, SUBSAMPLE_SEED)
    print("3-shot exemplars:", [(q[:40] + '...', a) for q, a in shots])

    print(f"Loading model: {MODEL_ID} (4-bit) ...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=DTYPE)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="auto", torch_dtype=DTYPE).eval()

    records = []
    t0 = time.time()
    for k, it in enumerate(items):
        prompt = build_prompt(shots, it["question"])          # base probe: no instruction
        set_all_seeds(SUBSAMPLE_SEED + k)
        greedy = _generate_one(model, tok, prompt, do_sample=False)      # HACK: 1 greedy
        samples = []
        for i in range(N_SAMPLES):                            # HACK: 5 beam-2 sampled
            set_all_seeds(SUBSAMPLE_SEED + k * 100 + i + 1)
            samples.append(_generate_one(model, tok, prompt, do_sample=True))
        answers = [greedy] + samples                          # 6 total
        n_correct = sum(answer_matches(a, it["gold_aliases"]) for a in answers)
        frac = n_correct / len(answers)
        cat = ("consistently_correct" if frac == 1.0
               else "HK-" if frac == 0.0 else "middle")
        records.append({"question": it["question"], "gold_value": it["gold_value"],
                        "gold_aliases": it["gold_aliases"], "answers": answers,
                        "n_correct": n_correct, "frac": frac, "category": cat})
        if (k + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(items)}  ({el:.0f}s, {el/(k+1):.2f}s/q)")

    n = len(records)
    cc = sum(r["category"] == "consistently_correct" for r in records)
    hk = sum(r["category"] == "HK-" for r in records)
    mid = sum(r["category"] == "middle" for r in records)
    pct = lambda x: 100.0 * x / n

    print("\n" + "=" * 62)
    print(f"Knowledge detection — {MODEL_ID} on TriviaQA (n={n})")
    print("=" * 62)
    print(f"  Consistently-Correct : {pct(cc):5.1f}%   (HACK Table 1: {HACK_ANCHOR['consistently_correct_pct']}%)")
    print(f"  Middle               : {pct(mid):5.1f}%   (HACK: {HACK_ANCHOR['middle_pct']}%)")
    print(f"  HK- (consist. wrong) : {pct(hk):5.1f}%   (HACK: {HACK_ANCHOR['consistently_wrong_pct']}%)")
    delta = pct(cc) - HACK_ANCHOR["consistently_correct_pct"]
    print(f"\n  GATE: ΔConsistently-Correct vs HACK = {delta:+.1f} pts")
    if abs(delta) <= 4.0:
        print("  -> WITHIN ~4 pts of anchor. Gate PASSES; proceed to HK+ stage.")
    else:
        print("  -> OFF anchor. STOP. Debug order: (1) base vs Instruct MODEL_ID,")
        print("     (2) MATCH_MODE / normalization, (3) few-shot format. Do NOT")
        print("     build HK+/CM until this is within tolerance.")

    prov = {"model": MODEL_ID, "dataset": "TriviaQA rc.nocontext (validation)",
            "n_questions": n, "n_shots": N_SHOTS, "n_samples": N_SAMPLES,
            "num_beams": NUM_BEAMS, "temperature": TEMPERATURE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "match_mode": MATCH_MODE, "subsample_seed": SUBSAMPLE_SEED,
            "device": DEVICE, "python": platform.python_version(),
            "torch": torch.__version__, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs("choke_out", exist_ok=True)
    with open("choke_out/knowledge_provenance.json", "w") as f:
        json.dump(prov, f, indent=2)
    with open("choke_out/knowledge_records.json", "w") as f:
        json.dump(records, f, indent=2)
    print("\nWrote choke_out/knowledge_provenance.json and knowledge_records.json")
    print("Keep the 'consistently_correct' rows: that's the substrate the HK+/CM")
    print("stage builds on (only knowledge-present items can be CHOKE).")
    return records

if __name__ == "__main__":
    # On Colab GPU: run_knowledge_detection().
    # Locally (no GPU) the import-time matcher unit test above already ran.
    run_knowledge_detection()
