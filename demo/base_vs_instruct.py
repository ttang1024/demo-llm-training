"""Same architecture, three trainings: random weights vs a base model vs its instruct version.

    python base_vs_instruct.py OUT.json

Uses Qwen2.5-0.5B (base) and Qwen2.5-0.5B-Instruct (the same network after SFT + preference
training), plus a randomly initialised model built from the same config. Greedy decoding, so the
output is deterministic.
"""
from __future__ import annotations

import json
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BASE, INSTRUCT = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about the ocean.",
    "How do I boil an egg?",
]
MAX_NEW = 60


@torch.no_grad()
def greedy(model, tok, text, max_new=MAX_NEW):
    ids = tok(text, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


@torch.no_grad()
def next_token_top(model, tok, text, k=8):
    ids = tok(text, return_tensors="pt").input_ids
    p = torch.softmax(model(ids).logits[0, -1].float(), -1)
    top = torch.topk(p, k)
    return [{"token": tok.decode([i]), "p": round(v.item(), 4)} for v, i in zip(top.values, top.indices)]


def main(out_path):
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(INSTRUCT)
    res = {"base": BASE, "instruct": INSTRUCT, "max_new_tokens": MAX_NEW, "prompts": []}

    random = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(BASE)).eval()
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).eval()
    inst = AutoModelForCausalLM.from_pretrained(INSTRUCT, torch_dtype=torch.float32).eval()
    res["params"] = sum(p.numel() for p in base.parameters())

    for q in PROMPTS:
        chat = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True)
        res["prompts"].append({
            "prompt": q,
            "random": greedy(random, tok, q, 30),
            "base": greedy(base, tok, q),
            "base_top_next": next_token_top(base, tok, q),
            "instruct_raw": greedy(inst, tok, q),        # instruct model, no chat template
            "chat_template": chat,
            "instruct": greedy(inst, tok, chat),
            "instruct_top_next": next_token_top(inst, tok, chat),
        })
        print(q, "->", repr(res["prompts"][-1]["base"][:80]), "|", repr(res["prompts"][-1]["instruct"][:80]),
              flush=True)

    # the SFT loss mask: which tokens of one example conversation the loss is computed on
    conv = [{"role": "user", "content": PROMPTS[0]}, {"role": "assistant", "content": "Paris."}]
    full = tok.apply_chat_template(conv, tokenize=False)
    prefix = tok.apply_chat_template(conv[:1], tokenize=False, add_generation_prompt=True)
    toks = [tok.decode([i]) for i in tok(full).input_ids]
    n_prefix = len(tok(prefix).input_ids)
    res["sft_example"] = {"tokens": toks, "loss_from": n_prefix}

    # how much each model "likes" a short answer vs a long flattering one (mean log-prob per token)
    cands = {"plain": "The capital of France is Paris.",
             "flattering": "What a brilliant question! You clearly have a wonderful curiosity. "
                           "The capital of France is Paris."}
    res["preference_logprob"] = {}
    for name, model in (("base", base), ("instruct", inst)):
        row = {}
        for k, ans in cands.items():
            conv = [{"role": "user", "content": PROMPTS[0]}, {"role": "assistant", "content": ans}]
            ids = tok(tok.apply_chat_template(conv, tokenize=False), return_tensors="pt").input_ids
            lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
            tgt = ids[0, 1:]
            per = lp[torch.arange(len(tgt)), tgt][n_prefix - 1:]
            row[k] = round(per.mean().item(), 4)
        res["preference_logprob"][name] = row
    res["preference_candidates"] = cands

    with open(out_path, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
