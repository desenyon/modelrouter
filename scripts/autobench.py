#!/usr/bin/env python3
"""Prepare a pinned, complete-case split of AutoBench ARB (CC BY 4.0).

Autobench. Do LLM Routers Pay for Themselves? White paper. 2026.
https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10
No model answers are downloaded. See docs/replay.md for transformations.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import urllib.request

DEST = Path(".cache/autobench")
REVISION = "fd62968b8c7ef21206098c19ac4f8d3db867c044"
BASE = f"https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/resolve/{REVISION}"
FILES = {
    "questions.csv": "c09fff8818218333bb5773e5f96754b41a312c8aa733972cb68f6be024afccb2",
    "matrix.csv": "56d7a5c0a586364c8a0c0d5d737d0a4fde2a311a806b93beee38300e668ba28c",
    "pool.json": "86c83dcbab072a912a1f61f79c76f32d394fad4e2ecccdbc0c80c2a5b40f67a8",
}


def fetch():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = DEST / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {path}")
        if not path.exists():
            path.write_bytes(data)


def prepare():
    fetch()
    members = json.loads((DEST / "pool.json").read_text())["members"]
    models = {
        m["display_id"]: {
            "id": "arb/" + m["openrouter_id"],
            "provider": "arb",
            "upstream_id": m["openrouter_id"],
            "context": m["context_window"],
            "tier": "terra",
            "price": {
                "input": m["input_cost_per_mtok"],
                "output": m["output_cost_per_mtok"],
            },
        }
        for m in members
    }
    config = {"models": list(models.values()), "learning": {"disabled": True}}
    (DEST / "catalog.yaml").write_text(json.dumps(config, indent=2) + "\n")
    matrix = {}
    with (DEST / "matrix.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] != "original" or not r["score"] or not r["cost"]:
                continue
            row = matrix.setdefault(r["prompt_id"], {})
            if r["model"] in row:
                raise ValueError("duplicate cell")
            row[r["model"]] = {
                "model": models[r["model"]]["id"],
                "score": min(1, (float(r["score"]) - 1) / 4),
                "cost_usd": float(r["cost"]),
            }
    with (DEST / "questions.csv").open(newline="") as f:
        questions = {r["prompt_id"]: r["question"] for r in csv.DictReader(f)}
    ids = [key for key in questions if matrix.get(key, {}).keys() == models.keys()]
    ids.sort(key=lambda key: hashlib.sha256(key.encode()).digest())
    cut = len(ids) * 4 // 5
    for name, keys in [("train", ids[:cut]), ("test", ids[cut:])]:
        path = DEST / (name + ".jsonl")
        with path.open("w") as f:
            for key in keys:
                row = {"prompt": questions[key], "results": list(matrix[key].values())}
                print(json.dumps(row), file=f)
        print(f"{path}   {len(keys)} prompts × {len(models)} models")
    print(f"Excluded {len(questions) - len(ids)} incomplete prompts")


    return ids, questions, matrix


def cross_validate(binary, ids, questions, matrix):
    """Repeat replay on five disjoint test folds, with a fresh fit per fold."""
    totals = {}
    with tempfile.TemporaryDirectory() as work:
        train, test = Path(work) / "train", Path(work) / "test"
        for i in range(5):
            start, end = len(ids) * i // 5, len(ids) * (i + 1) // 5
            with train.open("w") as t, test.open("w") as v:
                for j, key in enumerate(ids):
                    row = {"prompt": questions[key], "results": list(matrix[key].values())}
                    print(json.dumps(row), file=v if start <= j < end else t)
            reports = json.loads(subprocess.check_output([
                binary, "-c", DEST / "catalog.yaml", "replay", "--train", train,
                "--test", test, "--json",
            ]))
            for r in reports:
                delta = r["score_delta"]
                totals.setdefault(r["mode"], []).append((r["test_rows"], delta))
                print(f'Fold {i+1}  {r["mode"]:8}  {delta:+.5f}')
    for mode, values in totals.items():
        mean = sum(n * delta for n, delta in values) / len(ids)
        wins = sum(delta > 0 for _, delta in values)
        print(f"{mode:8}  mean matched-budget delta {mean:+.5f}  positive in {wins}/5 folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-validate", metavar="BINARY", help="run five folds with this modelrouter executable")
    args = parser.parse_args()
    data = prepare()
    if args.cross_validate:
        cross_validate(args.cross_validate, *data)
