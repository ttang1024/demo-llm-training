"""The pretraining corpus: five public-domain Project Gutenberg books, licence boilerplate removed."""
from __future__ import annotations

import re
import urllib.request
from pathlib import Path

BOOKS = {  # Gutenberg ID -> title
    11: "Alice's Adventures in Wonderland",
    1661: "The Adventures of Sherlock Holmes",
    1342: "Pride and Prejudice",
    84: "Frankenstein",
    98: "A Tale of Two Cities",
}
URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def strip_gutenberg(text: str) -> str:
    """Keep only the book between the *** START / *** END markers; normalise whitespace."""
    start = re.search(r"\*\*\* ?START OF TH(E|IS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF TH(E|IS) PROJECT GUTENBERG EBOOK", text)
    text = text[start.end() if start else 0:end.start() if end else len(text)]
    text = text.replace("\r\n", "\n").replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"').replace("—", " - ").replace("_", "")
    text = re.sub(r"[^\x20-\x7e\n]", "", text)            # plain ASCII only: a small vocabulary
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def load(cache: Path) -> str:
    """Download once into cache/, return the concatenated clean text."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for bid in BOOKS:
        f = cache / f"pg{bid}.txt"
        if not f.exists():
            urllib.request.urlretrieve(URL.format(id=bid), f)
        parts.append(strip_gutenberg(f.read_text(encoding="utf-8", errors="replace")))
    return "\n".join(parts)
