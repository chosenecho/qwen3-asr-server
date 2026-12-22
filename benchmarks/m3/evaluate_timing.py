"""Round 3: paired, held-out timing evaluation. Export only aggregate data."""

import json
import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from collections import defaultdict
from statistics import median
from math import ceil

from jiwer import process_characters
from bench import normalize
from app.amd.timing import fuse_times, display_times, SR, KEYS
from prepare import parse_grid
from score_long import anchors, evaluate


def read(file):
    return json.loads(Path(file).read_text())


def stats(errors):
    errors = sorted(errors)
    if not errors:
        return {"n": 0}
    return dict(
        n=len(errors),
        median_ms=median(errors),
        p95_ms=errors[ceil(0.95 * len(errors)) - 1],
        max_ms=max(errors),
        over_1s=sum(x > 1000 for x in errors),
    )


def geometry(words, duration):
    stamps = [round(w[k] * SR) for w in words for k in KEYS]
    lengths = [b - a for a, b in zip(stamps[::2], stamps[1::2])]
    return dict(
        words=len(words),
        zero=lengths.count(0),
        under40=sum(0 < t < 640 for t in lengths),
        at40=lengths.count(640),
        longer_than_1s=sum(t > SR for t in lengths),
        backwards=sum(a > b for a, b in zip(stamps, stamps[1:])),
        out_of_bounds=sum(not 0 <= s <= round(duration * SR) for s in stamps),
    )


def consistency(left, right):
    def chars(words):
        data = [
            (c, w["start_time"], w["end_time"])
            for w in words
            for c in normalize(w["text"], True)
        ]
        return "".join(x[0] for x in data), data

    a, ta = chars(left)
    b, tb = chars(right)
    delta = []
    for segment in process_characters(a, b).alignments[0]:
        length = segment.ref_end_idx - segment.ref_start_idx
        if segment.type == "equal" and length >= 6:
            for i in range(length):
                for side in [1, 2]:
                    delta.append(
                        abs(
                            ta[segment.ref_start_idx + i][side]
                            - tb[segment.hyp_start_idx + i][side]
                        )
                        * 1000
                    )
    return delta


def measure(rows, prefix, shifts):
    movies = prefix == "movie"
    sources = {}
    grids = {}
    for r in rows:
        key = r["key"]
        sources[key] = dict(
            seconds=r["plans"]["20"]["cuts"][-1] / SR,
            frames=r["plans"]["20"]["cuts"][-1],
            cut_s={k: p["cut_s"] for k, p in r["plans"].items()},
        )
        if movies:
            sources[key].update({k: r[k] for k in ("media", "sha256", "decode_s")})
        else:
            raw = Path(key + ".TextGrid").read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["grid_digest"]:
                raise ValueError("Changed reference")
            grids[key] = parse_grid(raw.decode("utf-8-sig"))
            sources[key].update(grid_sha256=r["grid_digest"], turns=len(grids[key]))
    runs = {}
    offsets, display = {}, {}
    words_by_mode = defaultdict(dict)
    for length in ("20", "28"):
        filename = f"{prefix}-{length}.json"
        run = read(filename)
        if run["variant"] != length or set(sources) != {
            p["key"] for p in run["records"]
        }:
            raise ValueError("Recording mismatch")
        seconds = sum(s["seconds"] for s in sources.values())
        trial = dict(
            seconds=seconds,
            wall_s=run["elapsed"],
            rtfx=seconds / run["elapsed"],
            clips=len(run["records"]),
            peak_gib=run["stats"]["peak_gib"],
            generation_retries=len(run["stats"]["generation_retries"]),
            alignment_retries=len(run["anomalies"]),
            oom_retries=run["stats"]["oom_retries"],
            sources={},
            timing={},
        )
        runs[length] = trial
        if not movies:
            trial["cer"] = evaluate(rows, run)["languages"]["zh"]
        for row in rows:
            key = row["key"]
            parts = [p for p in run["records"] if p["key"] == key]
            cuts = row["plans"][length]["cuts"]
            if (
                cuts[0] != 0
                or cuts[-1] != sources[key]["frames"]
                or [(p["start"], p["end"]) for p in parts] != list(zip(cuts, cuts[1:]))
            ):
                raise ValueError("Bad coverage")
            if movies:
                trial["sources"][key] = dict(
                    clips=len(parts),
                    empty=sum(not p["hyp"] for p in parts),
                    chars=sum(len(normalize(p["hyp"], True)) for p in parts),
                )
            else:
                trial["sources"][key] = evaluate([row], dict(run, records=parts))[
                    "languages"
                ]["zh"]
        extra = {ms: read(f"shift{ms}-{filename}") for ms in shifts}
        for ms, payload in extra.items():
            if payload["shift_ms"] != ms or len(payload["times"]) != len(
                run["records"]
            ):
                raise ValueError("Mismatched alignment pass")
        modes = {"raw": [], "dual": [40]}
        if len(shifts) > 1:
            modes["four"] = [20, 40, 60]
        for mode, deltas in modes.items():
            label = f"{length}-{mode}"
            before = perf_counter()
            parts = run["records"]
            if deltas:
                parts = [
                    dict(
                        p, words=fuse_times(p, [extra[ms]["times"][i] for ms in deltas])
                    )
                    for i, p in enumerate(parts)
                ]
            merge = perf_counter() - before
            added = sum(extra[ms]["wall_s"] for ms in deltas)
            elapsed = run["elapsed"] + added + merge
            report = dict(
                extra_align_s=added,
                merge_s=merge,
                rtfx=seconds / elapsed,
                aligned_clips=[extra[ms]["clips"] for ms in deltas],
                sources={},
            )
            trial["timing"][mode] = report
            offsets[label] = {}
            display[label] = {}
            for key, src in sources.items():
                words = [w for p in parts if p["key"] == key for w in p["words"]]
                words_by_mode[mode][length, key] = words
                report["sources"][key] = geometry(words, src["seconds"])
                if not movies:
                    for target, tokens in (
                        (offsets, words),
                        (display, display_times(words, src["seconds"])),
                    ):
                        data = anchors(
                            {"records": [dict(key=key, words=tokens)]},
                            key,
                            grids[key],
                            verify_positions=True,
                        )
                        target[label].update(
                            {(key, edge): val for edge, val in data.items()}
                        )
            report["total"] = {
                k: sum(src[k] for src in report["sources"].values())
                for k in next(iter(report["sources"].values()))
            }
    consistency_stats = {}
    for mode, aligned in words_by_mode.items():
        deltas = []
        for key in sources:
            deltas.extend(consistency(aligned["20", key], aligned["28", key]))
        consistency_stats[mode] = stats(deltas)
    summary = dict(sources=sources, runs=runs, same_text_across_cuts=consistency_stats)
    if not movies:
        if not all(offsets[k].keys() == display[k].keys() for k in offsets):
            raise ValueError("Different utterance edges")
        common = set.intersection(*(set(d) for d in offsets.values()))
        if not common:
            raise ValueError("No common anchors")
        summary["utterance_edges"] = {
            k: stats(abs(v[i]) for i in common) for k, v in offsets.items()
        }
        summary["display_edges"] = {
            k: stats(abs(v[i]) for i in common) for k, v in display.items()
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dual-only", action="store_true")
    parser.add_argument("--meetings-only", action="store_true")
    args = parser.parse_args()
    shifts = [40] if args.dual_only else [20, 40, 60]
    output = {"meetings": measure(read("heldout.json"), "hold", shifts)}
    if not args.meetings_only:
        output["videos"] = measure(read("movies.json"), "movie", shifts)
    print(json.dumps(output, indent=2))
