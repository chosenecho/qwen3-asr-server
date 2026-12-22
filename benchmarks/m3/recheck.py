"""Re-cut adjacent clips when both transcripts touch the cut. No references."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
from app.amd.worker import Worker, valid_times
from recover import recovery
from windows import SR, touching, backwards


def alternate(wave, old, start, end):
    width = 3 * SR // 50
    lo = max(start + width, old - 3 * SR // 2, end - 32 * SR)
    hi = min(end - width, old + 3 * SR // 2, start + 32 * SR)
    centers = np.arange(lo, hi + 1, SR // 100)
    centers = centers[np.abs(centers - old) >= 3 * SR // 10]
    if not centers.size:
        return None
    energy = np.cumsum(np.abs(wave[lo - width : hi + width]), dtype=np.float64)
    sums = np.insert(energy, 0, 0.0)
    return int(centers[np.argmin(sums[centers - lo + 2 * width] - sums[centers - lo])])


def retry(worker, waves, source, trigger, path):
    run = json.loads(source.read_text())
    parts = run["records"]
    start = perf_counter()
    candidates = []
    clips = []
    for i, (a, b) in enumerate(zip(parts, parts[1:])):
        if not trigger(a, b) or (candidates and candidates[-1][0] + 1 == i):
            continue
        wave = waves[a["key"]]
        new = alternate(wave, a["end"], a["start"], b["end"])
        if new is None:
            continue
        candidates.append((i, new))
        clips.extend([wave[a["start"] : new], wave[new : b["end"]]])
    if not clips and trigger is backwards:
        return
    if path.exists():
        raise FileExistsError(path)
    changes = []
    if clips:
        retries = []
        output, stats = worker._infer(
            clips, allow_silence=True, recover=recovery(worker, retries)
        )
        run["recut_generation_retries"] = len(retries)
        run["stats"]["peak_gib"] = max(stats["peak_gib"], run["stats"]["peak_gib"])
        run["stats"]["oom_retries"] += stats["oom_retries"]
        for n, (i, new) in enumerate(candidates):
            a, b = parts[i : i + 2]
            pair = []
            for (lo, hi), (hyp, words) in zip(
                [(a["start"], new), (new, b["end"])],
                output[n * 2 : n * 2 + 2],
                strict=True,
            ):
                if (
                    not hyp.strip()
                    or not words
                    or not valid_times(words, (hi - lo) / SR)
                ):
                    break
                shifted = [
                    dict(
                        text=w["text"],
                        start_time=w["start_time"] + lo / SR,
                        end_time=w["end_time"] + lo / SR,
                    )
                    for w in words
                ]
                pair.append(
                    dict(key=a["key"], start=lo, end=hi, hyp=hyp, words=shifted)
                )
            if (
                len(pair) == 2
                and not touching(*pair)
                and not backwards(*pair)
                and not (
                    (i and backwards(parts[i - 1], pair[0]))
                    or (i + 2 < len(parts) and backwards(pair[1], parts[i + 2]))
                )
            ):
                parts[i : i + 2] = pair
                changes.append(dict(key=a["key"], old=a["end"], new=new))
    run["recuts"] = changes
    run["attempted"] = len(candidates)
    run["extra_s"] = sum(map(len, clips)) / SR
    run["repair_s"] = perf_counter() - start
    run["elapsed"] += run["repair_s"]
    path.write_text(json.dumps(run, ensure_ascii=False))
    print("done", path.name, len(candidates), len(changes), run["repair_s"])


def main():
    rows = json.loads(Path("expanded.json").read_text())
    waves = {r["key"]: sf.read(r["path"], dtype="float32")[0] for r in rows}
    worker = Worker(Path.cwd().parent, dual_align=False)
    worker.transcribe([next(iter(waves.values()))[: 20 * SR]], allow_silence=True)
    retry(worker, waves, Path("limits-20.json"), touching, Path("compare-recheck.json"))
    for source in sorted(Path(".").glob("limits-*.json")):
        retry(
            worker,
            waves,
            source,
            backwards,
            Path(source.name.replace("limits-", "compare-time")),
        )


if __name__ == "__main__":
    main()
