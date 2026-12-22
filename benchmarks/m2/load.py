"""Resident-worker replay. Run from the M1 model and corpus directory."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from audit import audit
from bench import data, score
from app.amd.schedule import Limits
from app.amd.worker import Worker


def workloads(rows, case):
    original = list(range(len(rows)))
    by_length = sorted(original, key=lambda i: rows[i]["seconds"])
    if case == "pairs":
        for seed, variants in [(42, (False, True)), (87, (True, False))]:
            ids = original.copy()
            random.Random(seed).shuffle(ids)
            for regroup in variants:
                yield (
                    f"shuffle{seed}-{'group' if regroup else 'original'}",
                    ids,
                    Limits(backlog=1024, regroup=regroup),
                    None,
                )
    elif case == "lengths":
        for j in range(3):
            for label, ids in [("short", by_length[:128]), ("long", by_length[-128:])]:
                yield f"{label}-{j}", ids, Limits(regroup=True), None
    elif case == "memory":
        ids = by_length[-128:]
        for j, cap in enumerate((None, 11, 9, 11, None)):
            yield f"memory-{j}", ids, Limits(regroup=True), cap
    elif case == "stream":
        sample = by_length[::3][:256]
        for n in (16, 64, 256):
            requests = len(sample) // n
            for i in range(requests):
                yield (
                    f"request{n}-{i * n}",
                    sample[i::requests],
                    Limits(regroup=True),
                    None,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["pairs", "lengths", "memory", "stream"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    rows, audio = data(409)
    reference = {
        r["key"]: r for r in json.loads(Path("allhf-32-8-0.json").read_text())["rows"]
    }
    worker = Worker(Path.cwd(), dual_align=False)
    worker.transcribe(audio[:128])
    total = torch.cuda.get_device_properties(0).total_memory
    pending = []
    begin = perf_counter()
    for label, ids, limits, cap in workloads(rows, args.case):
        if args.case == "memory":
            torch.cuda.empty_cache()
            torch.cuda.memory.set_per_process_memory_fraction(
                cap * 2**30 / total if cap else 1.0
            )
        worker.limits = limits
        free, _ = torch.cuda.mem_get_info()
        allocated = torch.cuda.memory_allocated()
        fraction = torch.cuda.memory.get_per_process_memory_fraction()
        output, stats = worker.transcribe([audio[i] for i in ids])
        stats.update(
            cap_gib=cap,
            allocator_limit_gib=total * fraction / 2**30,
            free_before_gib=free / 2**30,
            allocated_before_gib=allocated / 2**30,
            allocated_after_gib=torch.cuda.memory_allocated() / 2**30,
            reserved_peak_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        pending.append((label, ids, output, stats))
        print(
            label,
            stats["wall_s"],
            stats["asr_batches"],
            stats["oom_retries"],
            flush=True,
        )
    elapsed = perf_counter() - begin
    results = {}
    for label, ids, output, stats in pending:
        items = [
            dict(rows[i], hyp=h, words=w) for i, (h, w) in zip(ids, output, strict=True)
        ]
        seconds = sum(r["seconds"] for r in items)
        invalid = sum(
            any(
                not 0 <= w["start_time"] <= w["end_time"] <= r["seconds"] + 0.1
                for w in r["words"]
            )
            for r in items
        )
        metrics = dict(
            n=len(items),
            seconds=seconds,
            asr_s=stats["wall_s"] - stats["align_s"],
            fa_s=stats["align_s"],
            rtfx=seconds / stats["wall_s"],
            invalid=invalid,
            **score(items),
        )
        candidate = dict(metrics=metrics, rows=items)
        (args.out / (label + ".json")).write_text(
            json.dumps(candidate, ensure_ascii=False)
        )
        result = audit(reference, candidate)
        for stage in ("asr", "align"):
            sizes = stats.pop(stage + "_batches")
            stats[stage + "_max"] = max(sizes)
            stats[stage + "_calls"] = len(sizes)
        stats["asr_stage_s"] = stats.pop("asr_s")
        result.update(stats)
        results[label] = result
        print(
            "audit",
            label,
            round(result["rtfx"], 2),
            result["worse_clips"],
            round(result["max_delta_ms"] or 0),
        )
    summary = dict(
        elapsed_s=elapsed,
        rtfx=sum(x["seconds"] for x in results.values()) / elapsed,
        runs=results,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
