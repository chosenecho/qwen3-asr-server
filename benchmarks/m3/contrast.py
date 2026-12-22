"""Controlled overlap and prior-transcript trials on the same VAD cuts."""

import argparse
from pathlib import Path
from time import perf_counter
import json
import soundfile as sf

from app.amd.worker import Worker, valid_times
from recover import recovery
from windows import previous, window, owned, word_text, SR


def trial(worker, waves, base, mode):
    start = perf_counter()
    parts = base["records"]
    context = mode.startswith("prev")
    pad = 0 if context else int(mode.removeprefix("pad")) * SR // 1000
    history = previous(parts, int(mode.removeprefix("prev"))) if context else None
    bounds = [window(p, len(waves[p["key"]]), pad) for p in parts]
    clips = [waves[p["key"]][a:b] for p, (a, b) in zip(parts, bounds, strict=True)]
    retries = []
    output, stats = worker._infer(
        clips,
        allow_silence=True,
        previous_text=history,
        recover=recovery(worker, retries),
    )
    stats["generation_retries"] = retries
    records = []
    invalid = 0
    for p, (lo, hi), (hyp, words) in zip(parts, bounds, output, strict=True):
        invalid += not valid_times(words, (hi - lo) / SR)
        aligned = [
            dict(
                text=w["text"],
                start_time=w["start_time"] + lo / SR,
                end_time=w["end_time"] + lo / SR,
            )
            for w in words
        ]
        item = dict(p, hyp=hyp, words=aligned)
        if pad:
            item["raw_hyp"] = hyp
            item["window"] = [lo, hi]
            retained = owned(
                aligned, p["start"], p["end"], p["end"] == len(waves[p["key"]])
            )
            item["hyp"] = word_text(retained)
            item["words"] = retained
        records.append(item)
    elapsed = perf_counter() - start
    return dict(
        variant=base["variant"],
        elapsed=elapsed,
        records=records,
        stats=stats,
        invalid_windows=invalid,
        mode=mode,
        context_count=sum(bool(t) for t in history or []),
        input_s=sum(hi - lo for lo, hi in bounds) / SR,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "modes", nargs="+", choices=["pad250", "pad500", "pad1000", "prev24", "prev64"]
    )
    parser.add_argument("--prefix", default="compare")
    args = parser.parse_args()
    base = json.loads(Path("limits-20.json").read_text())
    rows = json.loads(Path("expanded.json").read_text())
    waves = {r["key"]: sf.read(r["path"], dtype="float32")[0] for r in rows}
    worker = Worker(Path.cwd().parent, dual_align=False)
    worker.transcribe([next(iter(waves.values()))[: 20 * SR]], allow_silence=True)
    for mode in args.modes:
        path = Path(f"{args.prefix}-{mode}.json")
        if path.exists():
            raise FileExistsError(path)
        print("start", mode, flush=True)
        result = trial(worker, waves, base, mode)
        path.write_text(json.dumps(result, ensure_ascii=False))
        print("done", mode, result["elapsed"], result["invalid_windows"], flush=True)


if __name__ == "__main__":
    main()
