import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tiny_gpt  # noqa: E402
from corpus import strip_gutenberg  # noqa: E402


def test_loss_at_init_is_about_ln_vocab():
    torch.manual_seed(0)
    V = 90
    m = tiny_gpt.TinyGPT(V).eval()
    x = torch.randint(V, (4, 64))
    y = torch.randint(V, (4, 64))
    loss = tiny_gpt.loss_fn(m(x), y).item()
    assert abs(loss - math.log(V)) < 0.35


def test_causal_mask_hides_the_future():
    torch.manual_seed(0)
    m = tiny_gpt.TinyGPT(20).eval()
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[1, 2, 3, 9, 9]])
    assert torch.allclose(m(a)[0, :3], m(b)[0, :3], atol=1e-5)


def test_sample_is_seeded():
    torch.manual_seed(0)
    chars = list("abc ")
    enc = lambda s: [chars.index(c) for c in s]  # noqa: E731
    dec = lambda ids: "".join(chars[i] for i in ids)  # noqa: E731
    m = tiny_gpt.TinyGPT(len(chars)).eval()
    s1 = tiny_gpt.sample(m, enc, dec, "ab", 20, seed=5)
    s2 = tiny_gpt.sample(m, enc, dec, "ab", 20, seed=5)
    assert s1 == s2 and len(s1) == 22


def test_strip_gutenberg():
    raw = "header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nHello “world”\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence"
    assert strip_gutenberg(raw) == 'Hello "world"\n'
