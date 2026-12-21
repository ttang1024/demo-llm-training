"""Memorising vs generalising: the trained tiny GPT on a line it trained on and a line it never saw.

    python probe_tiny.py TINY.json OUT.json

The opening of Alice (in the training split) vs the last line of A Tale of Two Cities (in the
held-out 5%). Greedy continuations of both openings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import tiny_gpt

LINES = {
    "seen": "Alice was beginning to get very tired of sitting by her sister on the bank",
    "unseen": "It is a far, far better thing that I do, than I have ever done",
}


def main(tiny_json, out_path):
    D = json.loads(Path(tiny_json).read_text())
    chars = D["vocab_chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    enc = lambda s: [stoi[c] for c in s]  # noqa: E731
    dec = lambda ids: "".join(chars[i] for i in ids)  # noqa: E731
    model = tiny_gpt.TinyGPT(len(chars))
    model.load_state_dict(torch.load(Path(tiny_json).with_suffix(".pt"), map_location="cpu"))
    model.eval()
    res = {}
    with torch.no_grad():
        for name, line in LINES.items():
            idx = torch.tensor([enc(line)])
            p = F.softmax(model(idx)[0], -1)
            pt = [p[i, idx[0, i + 1]].item() for i in range(len(line) - 1)]
            half = len(line) // 2
            ids = torch.tensor([enc(line[:half])])
            for _ in range(len(line) - half + 30):
                ids = torch.cat([ids, model(ids[:, -tiny_gpt.BLOCK:])[0, -1].argmax()[None, None]], 1)
            res[name] = {"line": line, "mean_p_true": round(sum(pt) / len(pt), 4),
                         "loss": round(-sum(torch.tensor(pt).log()).item() / len(pt), 4),
                         "prompt": line[:half], "greedy": dec(ids[0].tolist())[half:]}
            print(name, res[name]["mean_p_true"], repr(res[name]["greedy"]))
    Path(out_path).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
