"""Compare trials without exporting recordings, transcripts, or speaker data."""

import argparse
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import soundfile as sf
from app.audio import normalize_for_vad, _detect_speech_with_silero

from prepare import parse_grid
from score_long import evaluate, anchors, anchor_stats
from bench import normalize
from windows import word_text, touching, previous, new_repeats, fix_rounding


def describe(row):
    spans = row["spans"]
    overlaps = sum(
        any(i != j and b > c and a < d for j, (c, d) in enumerate(spans))
        for i, (a, b) in enumerate(spans)
    )
    return dict(
        seconds=row["plans"]["20"]["cuts"][-1] / 16000,
        turns=len(spans),
        overlapping_turns=overlaps,
        grid_sha256=row["grid_digest"],
    )


def errors(entry):
    return sum(entry[k] for k in ("substitutions", "deletions", "insertions"))


def speech(part, rows):
    path = next(row["path"] for row in rows if row["key"] == part["key"])
    wave, rate = sf.read(path, start=part["start"], stop=part["end"], dtype="float32")
    spans = _detect_speech_with_silero(normalize_for_vad(wave), rate)
    if spans is None:
        raise RuntimeError("Silero unavailable")
    return bool(spans)


def compare(base, run, rows):
    old, new = base["records"], run["records"]
    before = [normalize(p["hyp"], True) for p in old]
    after = [normalize(p["hyp"], True) for p in new]
    stats = dict(changed=sum(a != b for a, b in zip(before, after, strict=True)))
    if run.get("mode", "").startswith("prev"):
        prompts = previous(old, int(run["mode"].removeprefix("prev")))
        stats["new_prefix_matches"] = sum(
            len(b) >= 4 and b[:4] != a[:4] and b[:4] in normalize(prompt or "", True)
            for a, b, prompt in zip(before, after, prompts, strict=True)
        )
    if "recuts" in run:
        baseline = errors(evaluate(rows, base)["languages"]["zh"])
        for cut in run["recuts"]:
            i = next(
                i
                for i, p in enumerate(old)
                if p["key"] == cut["key"] and p["end"] == cut["old"]
            )
            single = dict(
                base, records=old[:i] + new[i : i + 2] + old[i + 2 :], recuts=[cut]
            )
            cut["errors_avoided"] = baseline - errors(
                evaluate(rows, single)["languages"]["zh"]
            )
    return stats


def compact(manifest, run):
    metrics = evaluate(manifest, run)
    all_zh = metrics.pop("languages")["zh"]
    reports = {}
    for row in manifest:
        key = row["key"]
        parts = [p for p in run["records"] if p["key"] == key]
        zh = evaluate([row], dict(run, records=parts))["languages"]["zh"]
        reports[key] = {
            k: zh[k]
            for k in (
                "rate",
                "reference_units",
                "substitutions",
                "deletions",
                "insertions",
                "empty_over_turn",
                "invalid_words",
            )
        }
    groups = {}
    for label, keys in (
        ("low_overlap", ("S_R004S03C01", "S_R004S04C01")),
        ("high_overlap", ("L_R003S01C02", "M_R003S02C01")),
    ):
        groups[label] = sum(errors(reports[k]) for k in keys) / sum(
            reports[k]["reference_units"] for k in keys
        )
    return dict(**all_zh, **metrics, per_meeting=reports, group_rates=groups)


def metrics(manifest, turns, run):
    result = compact(manifest, run)
    offsets = {}
    for key, grid in turns.items():
        for edge, value in anchors(run, key, grid, verify_positions=True).items():
            offsets[key, edge] = value
    retries = run["stats"].get("generation_retries", [])
    result["generation_retries"] = len(retries)
    result["context_count"] = run.get("context_count", 0)
    result["invalid_windows"] = run.get("invalid_windows")
    result["input_s"] = run.get("input_s", result["seconds"]) + run.get("extra_s", 0)
    result["recut_candidates"] = run.get("attempted", 0)
    result["recut_generation_retries"] = run.get("recut_generation_retries", 0)
    parts = run["records"]
    result["touching"] = sum(touching(a, b) for a, b in zip(parts, parts[1:]))
    result["cross_core"] = sum(
        w["start_time"] < p["start"] / 16000 or w["end_time"] > p["end"] / 16000
        for p in parts
        for w in p["words"]
    )
    if (
        retries
        and not run.get("mode", "").startswith("pad")
        and "recuts" not in run
        and not run.get("guarded")
    ):
        raw = deepcopy(run)
        for issue in retries:
            raw["records"][issue["index"]]["hyp"] = issue["partial"]
        before = evaluate(manifest, raw)["languages"]["zh"]
        result["before_recovery_rate"] = before["rate"]
        result["errors_avoided"] = errors(before) - errors(result)
    return result, offsets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rows = json.loads(Path("expanded.json").read_text())
    for row in rows:
        grid = Path(row["key"] + ".TextGrid").read_bytes()
        if hashlib.sha256(grid).hexdigest() != row["grid_digest"]:
            raise ValueError("Reference changed")
    turns = {
        r["key"]: parse_grid(
            Path(r["key"] + ".TextGrid").read_text(encoding="utf-8-sig")
        )
        for r in rows
    }
    summary = {}
    offsets = {}
    base = json.loads(Path("limits-20.json").read_text())
    for path in args.files:
        run = json.loads(path.read_text())
        summary[path.stem], offsets[path.stem] = metrics(rows, turns, run)
        if path.stem.startswith("limits-") and summary[path.stem]["invalid_words"]:
            rounded = deepcopy(run)
            parts = rounded["records"]
            fixed = sum(fix_rounding(a, b) for a, b in zip(parts, parts[1:]))
            if fixed:
                label = "round-" + run["variant"]
                summary[label], offsets[label] = metrics(rows, turns, rounded)
                summary[label]["adjusted_words"] = fixed
                summary[label]["changed"] = compare(run, rounded, rows)["changed"]
        if path.stem.startswith(("compare-", "repeat-")):
            origin = (
                base
                if run["variant"] == "20"
                else json.loads(Path("limits-" + run["variant"] + ".json").read_text())
            )
            summary[path.stem].update(compare(origin, run, rows))
            if path.stem.startswith("repeat-"):
                summary[path.stem]["words_identical"] = all(
                    a["words"] == b["words"]
                    for a, b in zip(origin["records"], run["records"], strict=True)
                )
        if path.stem == "limits-20":
            control = deepcopy(run)
            for p in control["records"]:
                p["hyp"] = word_text(p["words"])
            control["mode"] = "pad0"
            summary["control-pad0"], _ = metrics(rows, turns, control)
            summary["control-pad0"]["changed"] = compare(base, control, rows)["changed"]
        if path.stem.startswith("compare-prev"):
            rejected = new_repeats(base["records"], run["records"], normalize)
            blanks = [
                i
                for i, (a, b) in enumerate(
                    zip(base["records"], run["records"], strict=True)
                )
                if a["hyp"].strip() and not b["hyp"].strip()
            ]
            voiced = [i for i in blanks if speech(base["records"][i], rows)]
            for prefix, indices in (
                ("guard-", rejected),
                ("guard-full-", rejected + blanks),
                ("guard-vad-", rejected + voiced),
            ):
                guarded = deepcopy(run)
                guarded["guarded"] = True
                for i in indices:
                    guarded["records"][i] = base["records"][i]
                label = path.stem.replace("compare-", prefix)
                summary[label], offsets[label] = metrics(rows, turns, guarded)
                summary[label]["fallback_count"] = len(indices)
                summary[label].update(compare(base, guarded, rows))
    for name, stats in anchor_stats(offsets).items():
        summary[name]["turn_edges"] = stats
    if "limits-20" in summary:
        for label, result in summary.items():
            if label.startswith(("compare-prev", "guard-prev")):
                result["two_pass_rtfx"] = result["seconds"] / (
                    result["wall_s"] + summary["limits-20"]["wall_s"]
                )
    summary["sources"] = {r["key"]: describe(r) for r in rows}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
