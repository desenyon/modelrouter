# /// script
# requires-python = ">=3.10"
# dependencies = ["duckdb==2.0.1"]
# ///
"""Prepare xRouteBench's generic train/test split for offline replay."""

import hashlib
import json
from pathlib import Path
import urllib.request

import duckdb

DEST = Path(".cache/xroute")
BASE = "https://huggingface.co/datasets/ulab-ai/xRouteBench/resolve/ea4b6e1b29d9a734f55f0a637baf326bad6aa681"
FILES = {
    "train": ("llmrouter_generic/train", "6ae53d6b619396271e345a242bd32c253fc9796a45a75d3c122ad74843f8a7ef"),
    "test": ("llmrouter_generic/test", "cc7f33f03298c734c1f4b3c380d8d9b84dc8723eb0d08f850de033d2645778f4"),
    "prices": ("llm_candidates/train", "ba72146533ae68641e382759c90ff5bc53eb903956d4e748b7f3c0111907541f"),
}


def source(name):
    remote, digest = FILES[name]
    path = DEST / f"{name}.parquet"
    if not path.exists():
        with urllib.request.urlopen(f"{BASE}/{remote}.parquet", timeout=120) as resp:
            data = resp.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {path}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {path}")
    return duckdb.read_parquet(str(path))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    prices = {m: (i, o) for m, i, o in source("prices").project(
        "model_name, input_price_per_1m, output_price_per_1m").fetchall()}
    models = [{"id": f"xroute/{m}", "provider": "xroute", "upstream_id": m, "tier": "terra",
               "context": 128000, "price": {"input": i, "output": o}}
              for m, (i, o) in sorted(prices.items())]
    config = {"models": models, "learning": {"disabled": True}}
    (DEST / "catalog.yaml").write_text(json.dumps(config, indent=2) + "\n")
    seen = set()
    # Reserve test prompts first. Never train on a normalized copy of a test prompt.
    for split in ("test", "train"):
        rows = source(split).project(
            "embedding_id, task_name, query, model_name, performance, input_tokens, output_tokens, response_time"
        ).order("embedding_id, model_name").fetchall()
        matrix = {}
        for idx, task, prompt, m, score, inp, out, seconds in rows:
            i, o = prices[m]
            matrix.setdefault((idx, task, prompt), []).append({
                "model": f"xroute/{m}", "score": score,
                "cost_usd": (inp * i + out * o) / 1e6,
                "latency_ms": seconds * 1000,
            })
        count = 0
        with (DEST / f"{split}.jsonl").open("w") as f:
            for (_, task, prompt), results in matrix.items():
                key = " ".join(prompt.lower().split())
                if key in seen:
                    continue
                seen.add(key)
                if len(results) != len(prices):
                    raise ValueError("incomplete matrix")
                row = {"prompt": prompt, "results": results}
                if split == "train":
                    row["group"] = task
                f.write(json.dumps(row, allow_nan=False) + "\n")
                count += 1
        print(f"{split}: {count} prompts, {len(matrix)-count} duplicates skipped, {len(models)} models")


if __name__ == "__main__":
    main()
