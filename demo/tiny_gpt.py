"""Pretrain a tiny character-level GPT from random weights and record what it says along the way.

    python tiny_gpt.py OUT.json [--steps 5000]

Saves the loss curve, seeded samples at fixed steps (the "growing up" montage) and the model's
predictions for one sentence at the start and the end of training.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus import BOOKS, load

SEED = 1337
BLOCK, N_LAYER, N_HEAD, N_EMBD = 128, 4, 4, 192
BATCH, LR = 64, 1e-3
SAMPLE_AT = [0, 50, 150, 400, 1000, 2500]          # plus the final step
PROMPT = "The "
PROBE = "Alice was beginning to get very tired of sitting by her sister"


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.attn = nn.MultiheadAttention(N_EMBD, N_HEAD, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(), nn.Linear(4 * N_EMBD, N_EMBD))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab, bias=False)

    def forward(self, idx):
        T = idx.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)  # no peeking ahead
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


def loss_fn(logits, y):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


@torch.no_grad()
def sample(model, enc, dec, prompt, n, seed, temperature=0.8, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.tensor([enc(prompt)], device=device)
    for _ in range(n):
        logits = model(idx[:, -BLOCK:])[0, -1] / temperature
        p = F.softmax(logits.float().cpu(), -1)
        idx = torch.cat([idx, torch.multinomial(p, 1, generator=g).to(device)[None]], 1)
    return dec(idx[0].tolist())


@torch.no_grad()
def probe(model, enc, chars, device):
    """For each position of PROBE: the probability given to the true next character, and the top guess."""
    idx = torch.tensor([enc(PROBE)], device=device)
    p = F.softmax(model(idx)[0].float().cpu(), -1)
    out = []
    for i in range(len(PROBE) - 1):
        true = enc(PROBE[i + 1])[0]
        out.append({"ctx": PROBE[:i + 1], "next": PROBE[i + 1], "p_true": round(p[i, true].item(), 4),
                    "top": chars[p[i].argmax().item()], "p_top": round(p[i].max().item(), 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=5000)
    args = ap.parse_args()
    out = Path(args.out)

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    text = load(out.parent / "corpus")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    enc = lambda s: [stoi[c] for c in s]
    dec = lambda ids: "".join(chars[i] for i in ids)
    data = torch.tensor(enc(text))
    n_val = len(data) // 20
    train, val = data[:-n_val], data[-n_val:]   # last 5% (end of A Tale of Two Cities) held out

    model = TinyGPT(len(chars)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=args.steps, pct_start=0.05)
    gen = torch.Generator().manual_seed(SEED)

    def batch(split):
        src = train if split == "train" else val
        ix = torch.randint(len(src) - BLOCK - 1, (BATCH,), generator=gen)
        x = torch.stack([src[i:i + BLOCK] for i in ix])
        y = torch.stack([src[i + 1:i + BLOCK + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def val_loss():
        model.eval()
        ls = [loss_fn(model(x), y).item() for x, y in (batch("val") for _ in range(20))]
        model.train()
        return sum(ls) / len(ls)

    curve, samples, t0 = [], [], time.time()
    probe_start = probe(model.eval(), enc, chars, device)
    model.train()
    for step in range(args.steps + 1):
        if step in SAMPLE_AT or step == args.steps:
            model.eval()
            samples.append({"step": step, "val_loss": round(val_loss(), 4),
                            "tokens_seen": step * BATCH * BLOCK,
                            "text": sample(model, enc, dec, PROMPT, 220, seed=SEED + 1, device=device)})
            model.train()
            print(f"step {step}: val {samples[-1]['val_loss']:.3f}  {samples[-1]['text'][:60]!r}", flush=True)
        if step == args.steps:
            break
        x, y = batch("train")
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            curve.append([step, round(loss.item(), 4)])

    model.eval()
    result = {
        "books": list(BOOKS.values()), "corpus_chars": len(text), "vocab": len(chars),
        "vocab_chars": "".join(chars), "params": n_params, "steps": args.steps, "batch": BATCH,
        "block": BLOCK, "layers": N_LAYER, "heads": N_HEAD, "d_model": N_EMBD,
        "tokens_per_step": BATCH * BLOCK, "device": device, "train_seconds": round(time.time() - t0, 1),
        "loss_at_init_expected": round(math.log(len(chars)), 4),
        "curve": curve, "samples": samples, "prompt": PROMPT,
        "probe": {"text": PROBE, "start": probe_start, "end": probe(model, enc, chars, device)},
        "final_val_loss": round(val_loss(), 4),
    }
    out.write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), out.with_suffix(".pt"))


if __name__ == "__main__":
    main()
