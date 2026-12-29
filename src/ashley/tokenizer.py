"""Deterministic UTF-8 byte tokenizer used by Ashley's first training stage.

This is intentionally a byte tokenizer (256 IDs), not a learned BPE tokenizer.
It makes the first pipeline reproducible without downloading external vocabularies.
"""
from pathlib import Path

VOCAB_SIZE = 256

def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))

def decode(token_ids: list[int]) -> str:
    return bytes(int(i) for i in token_ids).decode("utf-8", errors="replace")

def save_metadata(path: str | Path) -> None:
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "name": "AshleyByteTokenizer",
        "type": "utf8-byte",
        "vocab_size": VOCAB_SIZE,
        "special_tokens": {},
        "note": "Baseline tokenizer; replace with trained BPE after corpus and compute validation."
    }, indent=2) + "\n", encoding="utf-8")
