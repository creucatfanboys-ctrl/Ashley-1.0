#!/usr/bin/env python3
"""Create tokenizer metadata for the baseline UTF-8 byte tokenizer."""
import argparse
from ashley.tokenizer import save_metadata

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/tokenizer/tokenizer.json")
    args = parser.parse_args()
    save_metadata(args.output)
    print(f"Saved baseline tokenizer metadata to {args.output}")

if __name__ == "__main__":
    main()
