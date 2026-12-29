#!/usr/bin/env python3
"""Prepare a plain-text corpus from JSONL or text input.

Accepted JSONL shapes:
  {"text": "..."}
  {"messages": [{"role": "user", "content": "..."}, ...]}
Only records with text content are included. No remote data is downloaded.
"""
import argparse
import json
from pathlib import Path

def record_to_text(row):
    if isinstance(row.get("text"), str):
        return row["text"].strip()
    messages = row.get("messages")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "user")).strip().lower()
            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                parts.append(f"{role}: {content.strip()}")
        return "\n".join(parts)
    prompt, completion = row.get("prompt"), row.get("completion")
    if isinstance(prompt, str) and isinstance(completion, str):
        return f"user: {prompt.strip()}\nassistant: {completion.strip()}"
    return ""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL file")
    parser.add_argument("--output", default="data/train.txt")
    args = parser.parse_args()
    source, target = Path(args.input), Path(args.output)
    if not source.is_file():
        raise SystemExit(f"Input file not found: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open(encoding="utf-8") as inp, target.open("w", encoding="utf-8") as out:
        for line_no, line in enumerate(inp, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {line_no}: {exc}")
            if not isinstance(row, dict):
                continue
            text = record_to_text(row)
            if text:
                out.write(text.replace("\\r", " ").replace("\\x00", " ") + "\\n\n")
                count += 1
    if count == 0:
        raise SystemExit("No usable text records found.")
    print(f"Prepared {count} records -> {target} ({target.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
