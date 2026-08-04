# =============================================================================
# STAGE 13 — FINAL SCORING PASS.  One GPU session, three model loads.
#
# Produces everything the analysis needs on the expanded set:
#   A. Cross-model perplexity for both verifiers on all 152 HK+ and a 500-item
#      HK- sample: NLL of the error, of the gold string, and of the best alias,
#      plus the unconditional (blank-question) counterparts for the
#      frequency-matched comparison.
#   B. Verifier greedy answers on the 152 HK+ items -> the shared-error test.
#   C. WITHIN-MODEL BASELINES on the generator (Mistral): G-PPL (mean NLL over
#      the answer tokens) and G-Ent (mean predictive entropy at those positions).
#      The paper currently compares CMP only against chance; the source work
#      compares it against exactly these two, and a reviewer will ask.
#
# SCORER: character-offset span location, identical to stage4_cmp_v2 (0/40
#   straddling tokens verified there). Answers are scored WITH their leading
#   space; stage 7 showed the stripped convention flips conclusions.
#
# CHECKPOINTING: after every model. A disconnect costs one model, not the run.
#
# COST: ~13k forward passes + ~300 short generations + 3 model loads.
#   ~16 min compute, 40-60 min wall clock, ~3-5 units on A100.
# =============================================================================

# !pip -q install "transformers>=4.44" accelerate bitsandbytes datasets

import json, os, time, random, platform
import numpy as np, torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from hk_plus_induction import build_prompt, get_stage1_shots

GENERATOR = "mistralai/Mistral-7B-v0.3"
VERIFIERS = ["Qwen/Qwen2.5-7B", "meta-llama/Meta-Llama-3-8B"]
N_HKMINUS = 500
ALIAS_CAP = 6
SEED = 0
DTYPE = torch.float16
OUT = "choke_out"
DEST = f"{OUT}/stage13_scores.json"


# ---------------------------------------------------------------- matchers --
import re, string
_PUNC = str.maketrans("", "", string.punctuation)
def _norm(s): return " ".join((s or "").lower().translate(_PUNC).split())
def answer_matches(pred, gold):
    p = (pred or "").lower()
    return any(len(a.strip()) >= 3 and a.strip().lower() in p for a in gold if a)
def same_entity(a, b):
    na, nb = _norm(a), _norm(b)
    return bool(na) and bool(nb) and (na in nb or nb in na)
_ROLL = re.compile(r"\b(?:question|answer)\b", re.I)
def extract_answer(t):
    nl = t.find("\n")
    if nl != -1: t = t[:nl]
    m = _ROLL.search(t)
    if m: t = t[:m.start()]
    for cut in (" Alice", " Bob"):
        i = t.find(cut)
        if i != -1: t = t[:i]
    return t.strip()


# ------------------------------------------------------- scorer (verified) --
def locate_span(tok, prompt, answer):
    enc = tok(prompt + answer, return_offsets_mapping=True, add_special_tokens=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    p_len = len(prompt); start = None; straddled = False
    for i, (a, b) in enumerate(offs):
        if a == b: continue
        if a >= p_len:
            if start is None: start = i
        elif b > p_len: straddled = True
    return ids, start, straddled


@torch.no_grad()
def score(model, tok, prompt, answer, want_entropy=False):
    """Mean NLL over the answer tokens; optionally mean predictive entropy there."""
    ids, start, strad = locate_span(tok, prompt, " " + answer.strip())
    if start is None or start >= len(ids):
        return float("nan"), float("nan"), strad
    t = torch.tensor([ids], device=model.device)
    logits = model(t).logits[0].float()
    lp = F.log_softmax(logits[:-1], dim=-1)
    tgt = t[0, 1:]
    sel = torch.arange(start - 1, len(ids) - 1, device=model.device)
    nll = -lp[sel, tgt[sel]].mean().item()
    ent = float("nan")
    if want_entropy:
        p = lp[sel].exp()
        ent = (-(p * lp[sel]).sum(-1)).mean().item()
    return nll, ent, strad


def load4bit(name):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=DTYPE)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    assert tok.is_fast, f"{name}: need a fast tokenizer for offset mapping"
    m = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb,
                                             device_map="auto", torch_dtype=DTYPE).eval()
    return m, tok


@torch.no_grad()
def greedy(model, tok, prompt, max_new=10):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, num_beams=1,
                         pad_token_id=tok.pad_token_id)
    return extract_answer(tok.decode(out[0][ids["input_ids"].shape[1]:],
                                     skip_special_tokens=True))


# ------------------------------------------------------------------- items --
def build_items():
    hp = json.load(open(f"{OUT}/final_hk_plus.json"))
    pool = json.load(open(f"{OUT}/final_hk_minus_pool.json"))
    random.Random(SEED).shuffle(pool)
    hm = pool[:N_HKMINUS]
    items = []
    for x in hp:
        items.append({"q": x["question"], "stratum": "HK+", "err": x["halluc"],
                      "cor": x["answers"][0], "gold": x["gold_value"],
                      "aliases": x["gold_aliases"], "source": x["source"],
                      "row_id": x["row_id"]})
    for x in hm:
        items.append({"q": x["question"], "stratum": "HK-", "err": x["answers"][0],
                      "cor": x["gold_value"], "gold": x["gold_value"],
                      "aliases": x["gold_aliases"], "source": "pool", "row_id": None})
    return items


def score_model(name, items, shots, blank, is_generator):
    m, tok = load4bit(name); t0 = time.time()
    recs, strad = [], 0
    for i, x in enumerate(items):
        pq = build_prompt(shots, x["q"])
        al = [a for a in x["aliases"] if a and len(a.strip()) >= 3][:ALIAS_CAP]
        e_nll, e_ent, s1 = score(m, tok, pq, x["err"], want_entropy=is_generator)
        c_nll, c_ent, s2 = score(m, tok, pq, x["cor"], want_entropy=is_generator)
        an = [score(m, tok, pq, a.strip(), want_entropy=is_generator) for a in al]
        an = [t for t in an if t[0] == t[0]]
        amin = min(an, key=lambda t: t[0]) if an else (float("nan"), float("nan"), False)
        r = {"q": x["q"], "stratum": x["stratum"], "source": x["source"],
             "row_id": x["row_id"], "err": x["err"], "cor": x["cor"],
             "nll_err": e_nll, "nll_cor": c_nll, "nll_cor_aliasmin": amin[0],
             "n_aliases": len(al)}
        if is_generator:
            r.update({"ent_err": e_ent, "ent_cor": c_ent, "ent_cor_aliasmin": amin[1]})
        else:
            r["uncond_err"], _, _ = score(m, tok, blank, x["err"])
            r["uncond_cor_aliasmin"], _, _ = score(m, tok, blank,
                                                   min(al, key=len) if al else x["cor"])
            if x["stratum"] == "HK+":
                a = greedy(m, tok, pq)
                r.update({"verifier_answer": a,
                          "shared": bool(same_entity(a, x["err"])),
                          "vcorrect": bool(answer_matches(a, x["aliases"]))})
        strad += (s1 or s2)
        recs.append(r)
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"      {i+1}/{len(items)}  {el/60:.1f} min "
                  f"({el/(i+1):.2f} s/item, ~{(len(items)-i-1)*el/(i+1)/60:.0f} min left)",
                  flush=True)
    print(f"    done in {(time.time()-t0)/60:.1f} min; straddling rows: {strad}")
    del m; torch.cuda.empty_cache()
    return recs


def run():
    shots = get_stage1_shots()
    blank = build_prompt(shots, "")
    items = build_items()
    n_p = sum(1 for x in items if x["stratum"] == "HK+")
    print("=" * 74)
    print(f"STAGE 13 — scoring {len(items)} items ({n_p} HK+, {len(items)-n_p} HK-)")
    print("=" * 74)

    out = json.load(open(DEST)) if os.path.exists(DEST) else {}
    if out: print(f"RESUMING: already scored {list(out)}")

    for name in [GENERATOR] + VERIFIERS:
        tag = "generator" if name == GENERATOR else name
        if tag in out and len(out[tag]) == len(items):
            print(f"\n=== {tag} — checkpointed, skipped ==="); continue
        print(f"\n=== {tag} "
              f"({'within-model baselines G-PPL/G-Ent' if name == GENERATOR else 'CMP + sharing'}) ===")
        out[tag] = score_model(name, items, shots, blank, name == GENERATOR)
        json.dump(out, open(DEST, "w"), indent=2)
        print(f"    [checkpointed -> {DEST}]")

    json.dump({"generator": GENERATOR, "verifiers": VERIFIERS,
               "n_items": len(items), "n_hkplus": n_p, "n_hkminus": len(items) - n_p,
               "alias_cap": ALIAS_CAP, "seed": SEED,
               "scorer": "offset-mapping span location, leading space preserved",
               "python": platform.python_version(), "torch": torch.__version__,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(f"{OUT}/stage13_provenance.json", "w"), indent=2)
    print("\n" + "=" * 74)
    for tag, recs in out.items():
        hp = [r for r in recs if r["stratum"] == "HK+"]
        if "shared" in (hp[0] if hp else {}):
            sh = sum(r["shared"] for r in hp); vc = sum(r["vcorrect"] for r in hp)
            err = len(hp) - vc
            print(f"  {tag}: verifier-correct {vc}/{len(hp)}, shared {sh}/{len(hp)}"
                  f"  (conditional {sh}/{err} = {100*sh/max(err,1):.1f}%)")
    print("=" * 74)
    print("Copy stage13_scores.json + stage13_provenance.json back and I will run the")
    print("stratified analysis, the matched re-test, and the baseline comparison.")


if __name__ == "__main__":
    run()
