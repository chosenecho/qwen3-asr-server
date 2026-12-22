"""Audit raw replays on the worker, exporting aggregate metrics only."""

import argparse
import json
from pathlib import Path

from audit import audit
from bench import score


def bucket(label):
    if label.startswith("shuffle"):
        return label.split("-")[1]
    if label.startswith("memory"):
        return label
    return label.split("-")[0]


def summarize(folder, reference):
    summary = json.loads((folder / "summary.json").read_text())
    groups = {}
    for label, timing in summary["runs"].items():
        raw = json.loads((folder / (label + ".json")).read_text())
        check = audit(reference, raw)
        if (
            check["invalid"]
            or check["nonmonotone"]
            or any(
                not 0 <= w["start_time"] <= w["end_time"] <= row["seconds"] + 0.1
                for row in raw["rows"]
                for w in row["words"]
            )
        ):
            raise ValueError(f"Invalid timestamp: {label}")
        if abs(timing["wall_s"] * check["rtfx"] - check["seconds"]) > 1e-5:
            raise ValueError(f"Timing mismatch: {label}")
        # Older replay files used asr_s for the timed recognition stage.
        timing.setdefault("asr_stage_s", timing["asr_s"])
        timing["asr_s"] = check["asr_s"]
        offsets = []
        for row in raw["rows"]:
            a, b = reference[row["key"]]["words"], row["words"]
            if [w["text"] for w in a] == [w["text"] for w in b]:
                offsets.append(
                    max(
                        abs(x[k] - y[k])
                        for x, y in zip(a, b, strict=True)
                        for k in ("start_time", "end_time")
                    )
                )
        timing["over_240ms"] = sum(delta > 0.240001 for delta in offsets)
        group = groups.setdefault(bucket(label), [])
        group.append((timing, raw["rows"]))
    output = {}
    for group, records in groups.items():
        timing, items = zip(*records, strict=True)
        rows = [row for batch in items for row in batch]
        seconds = sum(t["seconds"] for t in timing)
        wall = sum(t["wall_s"] for t in timing)
        output[group] = dict(
            requests=len(items),
            clips=len(rows),
            unique=len({r["key"] for r in rows}),
            seconds=seconds,
            wall_s=wall,
            rtfx=seconds / wall,
            align_s=sum(t["fa_s"] for t in timing),
            asr_max=max(t["asr_max"] for t in timing),
            align_max=max(t["align_max"] for t in timing),
            retries=sum(t["oom_retries"] for t in timing),
            peak_gib=max(t["peak_gib"] for t in timing),
            reserved_peak_gib=max(t["reserved_peak_gib"] for t in timing),
            worse=sum(t["worse_clips"] for t in timing),
            better=sum(t["better_clips"] for t in timing),
            matching=sum(t["matching_clips"] for t in timing),
            over_240ms=sum(t["over_240ms"] for t in timing),
            zero_duration=sum(
                w["start_time"] == w["end_time"] for r in rows for w in r["words"]
            ),
            baseline_zero_duration=sum(
                w["start_time"] == w["end_time"]
                for r in rows
                for w in reference[r["key"]]["words"]
            ),
            word_count=sum(len(r["words"]) for r in rows),
            max_delta_ms=max(t["max_delta_ms"] for t in timing),
            **score(rows),
            baseline=score([reference[r["key"]] for r in rows]),
        )
        if group in ("short", "long"):
            output[group]["repeat_identical"] = all(
                batch == items[0] for batch in items
            )
    if "memory-0" in groups:
        summary["recovered_output"] = (
            groups["memory-0"][0][1] == groups["memory-4"][0][1]
        )
    if "original" in groups:
        for a, b in zip(groups["original"], groups["group"], strict=True):
            if [(r["key"], r["hyp"]) for r in a[1]] != [
                (r["key"], r["hyp"]) for r in b[1]
            ]:
                raise ValueError("Paired ASR outputs differ")
    if "request16" in groups:
        sets = [
            sorted(r["key"] for _, batch in records for r in batch)
            for records in groups.values()
        ]
        if not all(ids == sets[0] and len(set(ids)) == 256 for ids in sets):
            raise ValueError("Different stream samples")
    summary["groups"] = output
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    ref = {
        r["key"]: r for r in json.loads(Path("allhf-32-8-0.json").read_text())["rows"]
    }
    print(json.dumps({p.name: summarize(p, ref) for p in args.folders}, indent=2))
