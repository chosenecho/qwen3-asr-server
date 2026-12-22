"""Run long-form segmentation variants with a resident M2 worker."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from app.amd.worker import Worker, valid_times
from recover import recovery


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("long.json"))
    parser.add_argument(
        "--channels",
        action="store_true",
        help="Compare meeting inputs with the same VAD cuts",
    )
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    if args.channels:
        rows = [r for r in rows if r["lang"] == "zh"]
    wave = {r["key"]: sf.read(r["path"], dtype="float32")[0] for r in rows}
    worker = Worker(Path.cwd().parent, dual_align=False)
    worker.transcribe(
        [wave[rows[0]["key"]][i * 320000 : (i + 1) * 320000] for i in range(8)],
        allow_silence=True,
    )
    for variant in args.variants:
        plan = "vad" if args.channels else variant
        dest = Path(f"{args.prefix}-{variant}.json")
        if dest.exists():
            raise FileExistsError(dest)
        chunks = []
        keys = []
        start = perf_counter()
        for row in rows:
            cuts = row["plans"][plan]["cuts"]
            audio = wave[row["key"]]
            if args.channels:
                if variant == "mean":
                    audio = sf.read(row["key"] + "-mean.wav", dtype="float32")[0]
                elif variant == "peak":
                    audio = audio * (0.95 / max(float(np.abs(audio).max()), 1e-6))
                elif variant != "channel0":
                    raise ValueError(variant)
            if cuts[0] != 0 or cuts[-1] != len(audio):
                raise ValueError("Missing samples")
            for a, b in zip(cuts, cuts[1:]):
                chunks.append(audio[a:b])
                keys.append((row["key"], a, b))
        print("start", variant, len(chunks), flush=True)
        retries = []
        out, stats = worker._infer(
            chunks, allow_silence=True, recover=recovery(worker, retries)
        )
        stats["generation_retries"] = retries
        anomalies = []
        for i, (text, words) in enumerate(out):
            seconds = len(chunks[i]) / 16000
            if not valid_times(words, seconds):
                prepared = worker.fa_processor.prepare_forced_aligner_inputs(
                    audio=[chunks[i]], transcript=[text]
                )
                retry = worker._execute("align", prepared)[0]
                fixed = bool(retry) and valid_times(retry, seconds)
                anomalies.append(dict(index=i, words=words, fixed=fixed))
                if fixed:
                    out[i] = (text, retry)
                print("alignment", i, seconds, words[-1]["end_time"], fixed, flush=True)
        records = []
        for (key, a, b), (text, words) in zip(keys, out, strict=True):
            aligned = [
                dict(
                    text=w["text"],
                    start_time=w["start_time"] + a / 16000,
                    end_time=w["end_time"] + a / 16000,
                )
                for w in words
            ]
            records.append(dict(key=key, start=a, end=b, hyp=text, words=aligned))
        elapsed = perf_counter() - start
        dest.write_text(
            json.dumps(
                dict(
                    variant=plan,
                    anomalies=anomalies,
                    zh_only=args.channels,
                    stats=stats,
                    elapsed=elapsed,
                    records=records,
                ),
                ensure_ascii=False,
            )
        )
        print("done", variant, elapsed, sum(not r["hyp"] for r in records), flush=True)


if __name__ == "__main__":
    main()
