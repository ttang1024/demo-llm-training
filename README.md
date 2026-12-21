# demo-llm-training

Code for the video **"How ChatGPT Was Trained: From Autocomplete to AI"** on [A Bit Wiser](https://www.youtube.com/@ABitWiserDev).

Same network, three very different answers: random weights babble, a base model turns your question into a quiz, and an assistant answers it. The only difference is training.

## Run

Python 3.10+. From the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd demo && python <file>.py
```

| file | what it is |
|---|---|
| `demo/base_vs_instruct.py` | Same architecture, three trainings: random weights vs a base model vs its instruct version. |
| `demo/corpus.py` | The pretraining corpus: five public-domain Project Gutenberg books, licence boilerplate removed. |
| `demo/probe_tiny.py` | Memorising vs generalising: the trained tiny GPT on a line it trained on and a line it never saw. |
| `demo/tiny_gpt.py` | Pretrain a tiny character-level GPT from random weights and record what it says along the way. |

Results are measured on one machine; your numbers will differ.
