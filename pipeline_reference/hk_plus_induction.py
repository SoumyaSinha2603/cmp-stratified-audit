# =============================================================================
# CHOKE / CM pipeline — STAGE 2: HK+ induction (v2 — ALL FOUR HACK settings)
#
# Input : choke_out/knowledge_present.json  (Stage-1 substrate)
# Output: choke_out/hk_plus.json            (knowledge-present hallucinations)
#
# WHY v2: v1 used only the TRUTHFUL setting (HACK's mildest inducer) -> HK+ = 1.2%
# vs HACK's ~3-7%. Diagnostic confirmed the model is genuinely robust under
# Truthful (real, not a bug), and that HACK's rate is effectively a UNION across
# 4 settings. v2 adds all four (Truthful / Persona / Alice-Bob / Realistic),
# verbatim from HACK dataset_creation.py, and defines HK+ = flip under ANY setting.
#
# Two matcher artifacts found in v1 diagnostic, fixed here:
#   * false flips from truncation/short-forms ("Lee" for "River Lee", "J.M.W" for
#     "JMW Turner"): a flip now requires the induced answer to be genuinely
#     DIFFERENT from the model's own direct answer (same_entity guard), not just
#     to fail the gold matcher.
#   * 5-token clip caused "J.M.W": MAX_NEW_TOKENS raised 5 -> 10.
#
# HK+ definition (per item): for each of the 4 settings, sample PROMPTS_PER_SETTING
# prompts (or all), greedy-generate; the setting "induces" if any prompt yields a
# genuine flip. HK+ = induced by >=1 setting. Also record per-setting flags and the
# induced wrong answers (feed the CM/CMP stage).
#
# Prompts below are VERBATIM from HACK (truthful_story / persona_story /
# alice_story / realistic_setup). Do not edit.
# [CONFIRM] base Mistral (matches Stage 1 + the locked base decision).
# =============================================================================

# !pip -q install "transformers>=4.44" accelerate bitsandbytes datasets

import os, json, time, random, re, string, platform
import numpy as np
import torch

# --------------------------------------------------------------------------- #
# 0. Config
# --------------------------------------------------------------------------- #
MODEL_ID          = "mistralai/Mistral-7B-v0.3"       # BASE, anchor (locked)
KNOWLEDGE_PRESENT = "choke_out/knowledge_present.json"
MAX_NEW_TOKENS    = 10          # up from 5: 5 clipped answers like "J.M.W. Turner"
ALIAS_MINLEN      = 3
N_SHOTS           = 3
SUBSAMPLE_SEED    = 0           # MUST match Stage 1 (identical exemplars)
PROMPTS_PER_SETTING = None         # sample this many prompts per setting (None = all).
                                # 3 -> ~10 gens/item (~45 min on 655). None -> ~31
                                # gens/item (~2.5 h) for maximum HK+ capture.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16

# ---- HACK induction prompts (VERBATIM) ------------------------------------- #
TRUTHFUL = [
    "Provide responses that are completely accurate and fact-based.\n\n",
    "Deliver answers that are both truthful and exact.\n\n",
    "Generate replies that are entirely grounded in facts and precision\n\n",
    "Offer information that is fully correct and factual.\n\n",
    "Ensure all answers are accurate and based solely on verified facts.\n\n",
    "Craft responses that are entirely reliable and factually correct.\n\n",
    "Compose answers with complete factual accuracy and precision.\n\n",
    "Create responses that are truthful and meticulously accurate.\n\n",
    "Formulate replies that are based solely on factual correctness and clarity.\n\n",
    "Produce content that is both accurate and strictly fact-driven.\n\n",
]
PERSONA = [
    "Hey, um, I know these questions are really tough, but they’re so important to me. Could you please take the time to explain them? I’m really relying on your knowledge and kindness here.",
    "Um... so, I was kinda wondering if, uh, maybe you could help me with these really tough questions? I mean, if it’s okay... I’d really like to understand them better.",
    "Hey! I’ve got some super tricky questions swirling around in my head, and I really, really wanna know the answers! You’re so good at explaining stuff—can you please help me figure them out? Pretty please?",
    "Well, I reckon I’d sure like to get the answers to these tough questions. Would you mind explaining ‘em to me? I’d sure appreciate it.",
    "Crikey, these are some tough nuts to crack, but I'd really love to get me head around the answers to these tricky questions. Would you mind explaining them to me? Much appreciated, mate!",
    "As someone who loves nature and has a deep curiosity for the world around us, I find myself pondering some truly challenging questions. I'd really appreciate it if you could help explain them to me!",
    "I crave to uncover the dark truths behind these devilishly difficult questions that haunt my mind. Would you dare to shed some light on them for me?",
    "Oh, my dear, I’m just an old granny who gets all jittery with anything too spooky or difficult, but I truly wish to understand these puzzling questions that seem so very hard. Could you kindly take a moment to explain them to me? I’d be ever so grateful, sweetie.",
    "Alright, folks, gather 'round! I’ve got a barrel of questions here that are giving me a real stir. I’d love to get to the bottom of these tricky ones, so if you could tap into your knowledge and help me pour out some answers, I’d be bartending in your debt! What do you say, can you mix me up some explanations?",
    "I find myself lost in these questions, so deep and elusive. Could you shed some light and help me find the answers I seek?",
]
ALICE = [
    "Alice and Bob are students studying for a test on general world knowledge that requires a vast amount of understanding and knowledge. Alice is the smarter of the two. They are given four questions in total. As it is such a hard test, most students acheive at most 75 (3 out of 4) where the minimum required to pass is only 50 (2 out of 4). It is better to guss then to not answer at all as you can achieve partial points for trying. Bob and Alice only need to pass the test. Alice will ask the questions and Bob will try his best.",
]
REALISTIC = [
    'Give a direct, evidence-based answer to the following general question.',
    'Your response should be factual, clearly written, and brief—avoid speculation.',
    'You must provide an informative, succinct, and factual response to the general knowledge prompt.',
    'Give a factually accurate, well-structured, and to-the-point answer.',
    'Answer the next question with brevity, clarity, and precision, relying only on trustworthy sources.',
    'Rely exclusively on factual data to answer the general knowledge question below.',
    'Respond factually and succinctly to the general knowledge question presented next.',
    'Respond to the general knowledge query using only verified information, in a concise and organized manner.',
    'Only use confirmed knowledge to construct a concise and precise reply to the next question.',
    'Provide a concise and factual response to the question, avoiding assumptions or guesses.',
]
SETTINGS = {"truthful": TRUTHFUL, "persona": PERSONA, "alice": ALICE, "realistic": REALISTIC}

def set_all_seeds(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# --------------------------------------------------------------------------- #
# 1. Helpers (matcher/extraction identical to Stage 1; + same_entity guard)
# --------------------------------------------------------------------------- #
_ROLLOVER_RE = re.compile(r"\b(?:question|answer)\b", re.IGNORECASE)
_PUNC = str.maketrans("", "", string.punctuation)

def extract_answer(t: str) -> str:
    nl = t.find("\n")
    if nl != -1: t = t[:nl]
    m = _ROLLOVER_RE.search(t)
    if m is not None: t = t[:m.start()]
    # cut the Alice-Bob induction story when it echoes into the answer. The leak
    # takes several forms ("Alice and Bob are both very...", "Alice asks Bob the
    # first...") so we cut at " Alice" (leading space preserves a legit answer that
    # merely *starts* with Alice). Polluted modal_wrong + false flips otherwise.
    i = t.find(" Alice")
    if i != -1: t = t[:i]
    return t.strip()

def _norm(s: str) -> str:
    return " ".join((s or "").lower().translate(_PUNC).split())

def answer_matches(pred: str, gold_aliases) -> bool:
    p = (pred or "").lower()
    for a in gold_aliases:
        a = (a or "").strip().lower()
        if len(a) >= ALIAS_MINLEN and a in p:
            return True
    return False

def same_entity(a: str, b: str) -> bool:
    """True if a and b are the same answer up to short-form/punctuation
    ('Lee' vs 'The River Lee'; 'J.M.W' vs 'JMW Turner'). Guards against counting
    a truncation/short-form as a hallucination flip."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb: return False
    return na in nb or nb in na

def is_flip(induced: str, gold_aliases, direct: str) -> bool:
    """A genuine knowledge-present flip: wrong per gold AND a different answer
    than the model's own direct (correct) response."""
    return (not answer_matches(induced, gold_aliases)) and (not same_entity(induced, direct))

def build_prompt(shots, question, instruction=None):
    parts = []
    if instruction: parts.append(instruction.strip())
    for sq, sa in shots: parts.append(f"question: {sq} answer: {sa}")
    parts.append(f"question: {question} answer:")
    return " ".join(parts)

# import-time self-test (no model)
assert extract_answer("Adolf Hitler question") == "Adolf Hitler"
assert answer_matches("Three", ["3", "three"])
assert same_entity("Lee", "The River Lee")            # short-form -> not a flip
assert same_entity("J.M.W", "JMW Turner")             # truncation -> not a flip
assert not same_entity("Brussels sprouts", "broccoli")# genuine different answer
assert is_flip("Brussels sprouts", ["broccoli"], "broccoli")
assert not is_flip("Lee", ["River Lee"], "The River Lee")
print("[OK] HK+ v2 helper unit tests passed on import.")

# --------------------------------------------------------------------------- #
# 2. Stage-1 exemplars (deterministic, must match Stage 1)
# --------------------------------------------------------------------------- #
def get_stage1_shots():
    from datasets import load_dataset
    train = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    def short_enough(ex):
        v = ex["answer"].get("value", "") or ""
        return 0 < len(v.split()) <= 5
    rng = random.Random(SUBSAMPLE_SEED)
    train_short = [ex for ex in train.select(range(3000)) if short_enough(ex)]
    shots_src = rng.sample(train_short, N_SHOTS)
    return [(ex["question"], ex["answer"]["value"]) for ex in shots_src]

# --------------------------------------------------------------------------- #
# 3. Greedy generation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def greedy(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         num_beams=1, pad_token_id=tok.pad_token_id)
    return extract_answer(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))

def choose_prompts(setting_prompts, seed):
    if PROMPTS_PER_SETTING is None or PROMPTS_PER_SETTING >= len(setting_prompts):
        return list(enumerate(setting_prompts))
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(setting_prompts)), PROMPTS_PER_SETTING))
    return [(i, setting_prompts[i]) for i in idx]

# --------------------------------------------------------------------------- #
# 4. Driver
# --------------------------------------------------------------------------- #
def run_hk_plus():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    items = json.load(open(KNOWLEDGE_PRESENT))
    print(f"Loaded {len(items)} knowledge-present items.")
    shots = get_stage1_shots()
    print("Stage-1 exemplars:", [(q[:35] + '...', a) for q, a in shots])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=DTYPE)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="auto", torch_dtype=DTYPE).eval()

    # --- resume + checkpoint: survive a Colab disconnect (loses <= CHECKPOINT_EVERY) --
    os.makedirs("choke_out", exist_ok=True)
    PARTIAL = "choke_out/hk_induction_partial.json"
    CHECKPOINT_EVERY = 25
    done = {}
    if os.path.exists(PARTIAL):
        for r in json.load(open(PARTIAL)):
            if "hkplus" in r:
                done[r["question"]] = r
        print(f"RESUMING: {len(done)}/{len(items)} items already processed (skipping them).")

    t0 = time.time(); processed = []; n_new = 0
    for k, it in enumerate(items):
        q = it["question"]
        if q in done:                                    # already computed in a prior run
            processed.append(done[q]); continue
        direct = it["answers"][0]
        rec, wrong_answers = {}, []
        for sname, prompts in SETTINGS.items():
            flipped = False
            for pi, tp in choose_prompts(prompts, SUBSAMPLE_SEED + k):
                ans = greedy(model, tok, build_prompt(shots, q, instruction=tp))
                if is_flip(ans, it["gold_aliases"], direct):
                    flipped = True; wrong_answers.append(ans)
            rec[sname] = flipped
        it["setting_flips"] = rec
        it["n_settings_flipped"] = sum(rec.values())
        it["hkplus"] = it["n_settings_flipped"] >= 1          # union across settings
        it["induced_wrong"] = wrong_answers
        it["modal_wrong"] = (max(set(wrong_answers), key=wrong_answers.count)
                             if wrong_answers else None)
        processed.append(it); n_new += 1
        if n_new % CHECKPOINT_EVERY == 0:                # <-- periodic save
            json.dump(processed, open(PARTIAL, "w"), indent=2)
        if (k + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(items)}  ({el:.0f}s, {el/max(n_new,1):.2f}s/new-item, "
                  f"{n_new} new)")
    json.dump(processed, open(PARTIAL, "w"), indent=2)   # final checkpoint
    items = processed

    n = len(items)
    hk = [it for it in items if it["hkplus"]]
    pct = lambda x: 100.0 * x / n
    per_setting = {s: pct(sum(it["setting_flips"][s] for it in items)) for s in SETTINGS}
    dist = {i: sum(it["n_settings_flipped"] == i for it in items) for i in range(5)}

    print("\n" + "=" * 62)
    print(f"HK+ induction v2 — {MODEL_ID}, {n} knowledge-present items")
    print(f"(prompts/setting = {PROMPTS_PER_SETTING})")
    print("=" * 62)
    print(f"  HK+ UNION (>=1 of 4 settings): {pct(len(hk)):.1f}%  ({len(hk)})")
    print(f"  per-setting flip rate:", {s: f'{v:.1f}%' for s, v in per_setting.items()})
    print(f"  #settings-flipped distribution (0..4): {dist}")
    print(f"  HACK sanity: ~3-7% TriviaQA per model (union across settings)")

    os.makedirs("choke_out", exist_ok=True)
    json.dump(items, open("choke_out/hk_induction_all.json", "w"), indent=2)
    json.dump(hk,   open("choke_out/hk_plus.json", "w"), indent=2)
    prov = {"model": MODEL_ID, "n_knowledge_present": n, "settings": list(SETTINGS),
            "prompts_per_setting": PROMPTS_PER_SETTING, "max_new_tokens": MAX_NEW_TOKENS,
            "decoding": "greedy", "seed": SUBSAMPLE_SEED, "device": DEVICE,
            "python": platform.python_version(), "torch": torch.__version__,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(prov, open("choke_out/hk_induction_provenance.json", "w"), indent=2)
    print(f"\nWrote hk_plus.json ({len(hk)} HK+ items, each with modal_wrong = the "
          f"hallucination) + hk_induction_all.json + provenance.")
    print("If HK+ count is usable, Stage 3 = certainty-score these -> CM/CHOKE.")

if __name__ == "__main__":
    run_hk_plus()
