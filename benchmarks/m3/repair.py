"""Try a different pause for a failed fixed cut. Keep the raw run unchanged."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import soundfile as sf

from app.amd.worker import Worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        raise FileExistsError(args.destination)
    run = json.loads(args.source.read_text())
    manifest = {r["key"]: r for r in json.loads(Path("long.json").read_text())}
    records = run["records"]
    worker = Worker(Path.cwd().parent, dual_align=False)
    changes = []
    start = perf_counter()
    for issue in run["anomalies"]:
        i = issue["index"]
        if issue["fixed"] or i + 1 >= len(records):
            continue
        a, b = records[i : i + 2]
        if a["key"] != b["key"] or a["end"] != b["start"]:
            continue
        row = manifest[a["key"]]
        old = a["end"]
        choices = [
            v
            for v in row["plans"]["vad"]["cuts"]
            if 0 < abs(v - old) <= 3 * 16000
            and a["start"] < v < b["end"]
            and max(v - a["start"], b["end"] - v) <= 32 * 16000
        ]
        if not choices:
            continue
        new = min(choices, key=lambda v: abs(v - old))
        bounds = [(a["start"], new), (new, b["end"])]
        clips = [
            sf.read(row["path"], start=lo, stop=hi, dtype="float32")[0]
            for lo, hi in bounds
        ]
        try:
            result, _ = worker.transcribe(clips)
        except ValueError:
            continue
        revised = []
        for (lo, hi), (text, words) in zip(bounds, result, strict=True):
            revised.append(
                dict(
                    key=a["key"],
                    start=lo,
                    end=hi,
                    hyp=text,
                    words=[
                        dict(
                            text=w["text"],
                            start_time=lo / 16000 + w["start_time"],
                            end_time=lo / 16000 + w["end_time"],
                        )
                        for w in words
                    ],
                )
            )
        records[i : i + 2] = revised
        changes.append(dict(key=a["key"], old=old, new=new))
        issue["fixed"] = True
    run["recuts"] = changes
    run["repair_s"] = perf_counter() - start
    run["elapsed"] += run["repair_s"]
    args.destination.write_text(json.dumps(run, ensure_ascii=False))
    print(changes, run["repair_s"])


if __name__ == "__main__":
    main()
