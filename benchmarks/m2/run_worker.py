"""Measure the resident worker on exactly the M1 corpus and compare by ID."""

import argparse
import json
from pathlib import Path
import random
import time

from bench import data, score
from audit import audit
from app.amd.worker import Worker
from app.amd.schedule import Limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--regroup", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--name", required=True)
    parser.add_argument("--backlog", type=int, default=256)
    args = parser.parse_args()
    rows, audio = data(409)
    if args.mixed:
        order = list(range(len(audio)))
        random.Random(42).shuffle(order)
        rows = [rows[i] for i in order]
        audio = [audio[i] for i in order]
    reference = {
        r["key"]: r for r in json.loads(Path("allhf-32-8-0.json").read_text())["rows"]
    }
    start = time.perf_counter()
    worker = Worker(
        Path.cwd(),
        Limits(backlog=args.backlog, regroup=args.regroup),
        dual_align=False,
    )
    load = time.perf_counter() - start
    _, warm = worker.transcribe(audio[:128])
    print("load", load, "warmup", warm, flush=True)
    for index in range(args.repeat):
        cpu = time.process_time()
        outputs, stats = worker.transcribe(audio)
        cpu = time.process_time() - cpu
        items = [
            dict(r, hyp=h, words=w) for r, (h, w) in zip(rows, outputs, strict=True)
        ]
        seconds = sum(r["seconds"] for r in rows)
        wall = stats["wall_s"]
        # Count scheduling and validation in the total; retain raw stage times.
        metrics = dict(
            n=len(rows),
            seconds=seconds,
            asr_s=wall - stats["align_s"],
            fa_s=stats["align_s"],
            rtfx=seconds / wall,
            rtf=wall / seconds,
            cpu_s=cpu,
            invalid=sum(
                any(
                    not 0
                    <= word["start_time"]
                    <= word["end_time"]
                    <= row["seconds"] + 0.1
                    for word in row["words"]
                )
                for row in items
            ),
            load_s=load,
            warmup_s=warm["wall_s"],
            worker=stats,
            **score(items),
        )
        candidate = dict(rows=items, metrics=metrics)
        path = Path(f"{args.name}-{index}.json")
        path.write_text(json.dumps(candidate, ensure_ascii=False))
        result = audit(reference, candidate)
        path.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2))
        print(path, result, flush=True)
        if (
            not result["full_set"]
            or result["worse_clips"]
            or result["invalid"]
            or result["nonmonotone"]
        ):
            raise ValueError("Quality check failed. See per-clip output.")


if __name__ == "__main__":
    main()
