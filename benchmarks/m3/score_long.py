"""Whole-recording CER/WER. Never reset edit distance at model chunk boundaries."""

import argparse
import json
from pathlib import Path
from statistics import median
from math import ceil
from jiwer import process_characters, process_words
from bench import normalize


def anchors(run, key, turns, *, verify_positions=False):
    """Compare only unique exact six-character turn starts and ends."""
    ref = "".join(normalize(text, True) for _, _, text in turns)
    timeline = [
        (c, w["start_time"], w["end_time"])
        for p in run["records"]
        if p["key"] == key
        for w in p["words"]
        for c in normalize(w["text"], True)
    ]
    hyp = "".join(t[0] for t in timeline)
    mapped = {}
    if verify_positions:
        # Reject apparent matches to a different occurrence of a similar phrase.
        for span in process_characters(ref, hyp).alignments[0]:
            if span.type == "equal":
                for n in range(span.ref_start_idx, span.ref_end_idx - 5):
                    mapped[n] = span.hyp_start_idx + n - span.ref_start_idx
    offsets = {}
    for i, (a, b, text) in enumerate(turns):
        text = normalize(text, True)
        if len(text) < 6:
            continue
        for side, edge, stamp in ((1, text[:6], a), (2, text[-6:], b)):
            if (
                ref.find(edge) != ref.rfind(edge)
                or hyp.find(edge) < 0
                or hyp.find(edge) != hyp.rfind(edge)
            ):
                continue
            location = hyp.index(edge)
            if verify_positions and mapped.get(ref.index(edge)) != location:
                continue
            pos = location + (5 if side == 2 else 0)
            offsets[i, side] = (timeline[pos][side] - stamp) * 1000
    return offsets


def anchor_stats(measurements):
    common = set.intersection(*(set(m) for m in measurements.values()))
    if not common:
        return {}
    result = {}
    for label, offsets in measurements.items():
        errors = sorted(abs(offsets[k]) for k in common)
        result[label] = dict(
            n=len(errors),
            median_ms=median(errors),
            p95_ms=errors[ceil(0.95 * len(errors)) - 1],
            max_ms=max(errors),
        )
    return result


def evaluate(manifest, run):
    records = run["records"]
    if set(r["key"] for r in records) != set(r["key"] for r in manifest):
        raise ValueError("Recording list mismatch")
    output = {}
    for lang in ("zh", "en"):
        zh = lang == "zh"
        sources = [r for r in manifest if r["lang"] == lang]
        if not sources:
            continue
        refs = []
        hyps = []
        cuts_inside = cuts = empty = zero = words = 0
        duplicates = seconds = blanks_inside = invalid = 0
        for source in sources:
            plan = source["plans"][run["variant"]]
            indices = plan["cuts"].copy()
            for change in run.get("recuts", []):
                if change["key"] != source["key"]:
                    continue
                pos = indices.index(change["old"])
                if (
                    not 0 < pos < len(indices) - 1
                    or not indices[pos - 1] < change["new"] < indices[pos + 1]
                ):
                    raise ValueError("Invalid recut")
                indices[pos] = change["new"]
            parts = [p for p in records if p["key"] == source["key"]]
            if [(p["start"], p["end"]) for p in parts] != list(
                zip(indices, indices[1:])
            ):
                raise ValueError("Missing or reordered chunks")
            seconds += indices[-1] / 16000
            cuts += len(parts) - 1
            refs.append(normalize(source["ref"], zh))
            hyps.append(normalize(" ".join(p["hyp"] for p in parts), zh))
            previous = []
            last = 0
            for p in parts:
                if p["start"] and zh:
                    cuts_inside += any(
                        a < p["start"] / 16000 < b for a, b in source["spans"]
                    )
                if not p["hyp"].strip():
                    empty += 1
                    if zh:
                        blanks_inside += any(
                            b > p["start"] / 16000 and a < p["end"] / 16000
                            for a, b in source["spans"]
                        )
                text = normalize(p["hyp"], zh)
                tokens = list(text) if zh else text.split()
                if any(
                    previous[-k:] == tokens[:k]
                    for k in range(4 if zh else 3, min(len(tokens), len(previous)) + 1)
                ):
                    duplicates += 1
                previous = tokens
                lo, hi = p.get("window", (p["start"], p["end"]))
                for w in p["words"]:
                    a, b = w["start_time"], w["end_time"]
                    if not (lo / 16000 <= a <= b <= hi / 16000 + 0.10001 and a >= last):
                        invalid += 1
                    last = a
                    words += 1
                    zero += a == b
        counts = (process_characters if zh else process_words)(refs, hyps)
        n = counts.hits + counts.deletions + counts.substitutions
        output[lang] = dict(
            seconds=seconds,
            reference_units=n,
            rate=(counts.deletions + counts.substitutions + counts.insertions) / n,
            substitutions=counts.substitutions,
            deletions=counts.deletions,
            insertions=counts.insertions,
            cuts=cuts,
            cuts_inside_turn=cuts_inside if zh else None,
            empty_chunks=empty,
            empty_over_turn=blanks_inside if zh else None,
            duplicate_candidates=duplicates,
            words=words,
            invalid_words=invalid,
            zero_duration=zero,
        )
    return dict(
        languages=output,
        rtfx=sum(x["seconds"] for x in output.values()) / run["elapsed"],
        wall_s=run["elapsed"],
        repair_s=run.get("repair_s", 0),
        recuts=run.get("recuts", []),
        peak_gib=run["stats"]["peak_gib"],
        retries=run["stats"]["oom_retries"],
        alignment_retries=len(run.get("anomalies", [])),
        alignment_unresolved=sum(not a["fixed"] for a in run.get("anomalies", [])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path("long.json").read_text())
    from prepare import parse_grid

    meeting = next(r for r in manifest if r["lang"] == "zh")
    turns = parse_grid(
        Path(meeting["key"] + ".TextGrid").read_text(encoding="utf-8-sig")
    )
    measurements = {}
    report = {}
    for path in args.files:
        run = json.loads(path.read_text())
        measurements[path.stem] = anchors(run, meeting["key"], turns)
        report[path.stem] = evaluate(
            [r for r in manifest if not run.get("zh_only") or r["lang"] == "zh"], run
        )
    for label, stats in anchor_stats(measurements).items():
        report[label]["zh_turn_edges"] = stats
    print(json.dumps(report, indent=2))
