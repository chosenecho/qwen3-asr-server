"""Summarize M1 trials, matching clips by ID even when batch ordering differs."""

import argparse
import json
from pathlib import Path

from jiwer import process_characters, process_words
from bench import normalize, score
from compare import compare


def errors(row):
    zh = row["lang"] == "zh"
    fn = process_characters if zh else process_words
    counts = fn(normalize(row["ref"], zh), normalize(row["hyp"], zh))
    return counts.substitutions + counts.deletions + counts.insertions


def audit(reference, candidate):
    items = candidate["rows"]
    keys = [r["key"] for r in items]
    base = [reference[k] for k in keys]
    metrics = candidate["metrics"]
    if len(set(keys)) != len(items) or metrics["n"] != len(items):
        raise ValueError("Duplicate or missing rows")
    if any(not x["hyp"].strip() or not x["words"] for x in items):
        raise ValueError("Incomplete transcription")
    if abs(metrics["seconds"] - sum(x["seconds"] for x in items)) > 1e-5:
        raise ValueError("Incorrect duration")
    if (
        abs(metrics["rtfx"] - metrics["seconds"] / (metrics["asr_s"] + metrics["fa_s"]))
        > 1e-6
    ):
        raise ValueError("Incorrect speed")
    result = compare({"rows": base}, candidate)
    if any(metrics[k] != v for k, v in score(items).items()):
        raise ValueError("Score mismatch")
    result["reference"] = score(base)
    result["full_set"] = len(reference) == len(items)
    result["worse_clips"] = sum(
        errors(x) > errors(y) for x, y in zip(items, base, strict=True)
    )
    result["better_clips"] = sum(
        errors(x) < errors(y) for x, y in zip(items, base, strict=True)
    )
    result["nonmonotone"] = sum(
        any(
            b["start_time"] < a["start_time"]
            for a, b in zip(r["words"], r["words"][1:])
        )
        for r in items
    )
    result["same_normalized"] = sum(
        normalize(x["hyp"], x["lang"] == "zh") == normalize(y["hyp"], y["lang"] == "zh")
        for x, y in zip(items, base, strict=True)
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = {r["key"]: r for r in json.loads(args.reference.read_text())["rows"]}
    print(
        json.dumps(
            {
                p.stem: audit(baseline, json.loads(p.read_text()))
                for p in args.candidates
            },
            indent=2,
        )
    )
