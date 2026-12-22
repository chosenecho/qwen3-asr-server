"""Re-align frozen transcripts with small leading silence. Never re-run ASR."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import soundfile as sf
import torch

from app.amd.worker import Worker

SR = 16000


def align(worker, waves, run, delta):
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    parts = run["records"]
    shifted = [None] * len(parts)
    samples = delta * SR // 1000
    indices = [
        i
        for i, p in enumerate(parts)
        if p["words"] and p["end"] - p["start"] + samples <= 32 * SR
    ]
    indices.sort(key=lambda i: parts[i]["end"] - parts[i]["start"])
    for j in range(0, len(indices), worker.limits.align):
        ids = indices[j : j + worker.limits.align]
        clips = [parts[i] for i in ids]
        audio = [
            np.pad(waves[p["key"]][p["start"] : p["end"]], (samples, 0)) for p in clips
        ]
        inputs = worker.fa_processor.prepare_forced_aligner_inputs(
            audio=audio, transcript=[p["hyp"] for p in clips]
        )
        aligned = worker._execute("align", inputs)
        for i, p, words in zip(ids, clips, aligned, strict=True):
            if [w["text"] for w in words] != [w["text"] for w in p["words"]]:
                raise ValueError("Word sequence changed")
            shifted[i] = [
                round(w[k] * 1000) - delta
                for w in words
                for k in ("start_time", "end_time")
            ]
    torch.cuda.synchronize()
    return dict(
        shift_ms=delta,
        wall_s=perf_counter() - start,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        clips=len(indices),
        times=shifted,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--shifts", type=int, nargs="+", default=[40])
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    waves = {r["key"]: sf.read(r["path"], dtype="float32")[0] for r in rows}
    worker = Worker(Path.cwd().parent, dual_align=False)
    for path in args.runs:
        run = json.loads(path.read_text())
        if path == args.runs[0]:
            warm = [p for p in run["records"] if p["words"]][:8]
            align(worker, waves, dict(records=warm), 0)
        for delta in args.shifts:
            dest = Path(f"shift{delta}-{path.name}")
            if dest.exists():
                raise FileExistsError(dest)
            result = align(worker, waves, run, delta)
            dest.write_text(json.dumps(result))
            print("done", dest, result["clips"], result["wall_s"], flush=True)
