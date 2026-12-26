"""Run M5 with benchmark-only instrumentation, from either checkout.

Use a private data directory, run one client at a time, and use a fresh log.
No response text, request body, path or credential is logged.
"""

import hashlib
import json
import os
import resource
import sys
import threading
import time
import wave
from pathlib import Path
from contextvars import ContextVar

from app.amd import long_audio, service
from app.amd.worker import Worker
from app.amd.__main__ import main
from app.store import TaskStore
import torch
import uvicorn

clock = time.perf_counter
log_lock = threading.Lock()
request = ContextVar("request", default=None)


def record(event, **data):
    with log_lock, Path(os.environ["ASR_BENCH_LOG"]).open("a", encoding="utf8") as out:
        print(
            json.dumps(
                dict(
                    event=event,
                    at=clock(),
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    **data,
                ),
                allow_nan=False,
            ),
            file=out,
        )


def instrument():
    transcribe = service.transcribe_file
    worker_call = Worker.transcribe
    execute = Worker._execute
    complete = TaskStore.complete_task
    lookup = TaskStore.get_task
    run = uvicorn.run

    if os.environ.get("ASR_BENCH_PCM") == "1":
        plan = long_audio._plan

        def observed_plan(wav, frames, settings):
            # Read the already-decoded output only in dedicated E08a trials.
            started = clock()
            with wave.open(str(wav), "rb") as stream:
                if (
                    stream.getframerate(),
                    stream.getnchannels(),
                    stream.getsampwidth(),
                    stream.getnframes(),
                ) != (16000, 1, 2, frames):
                    raise ValueError("Unexpected decoded PCM format")
                digest = hashlib.sha256()
                size = 0
                while block := stream.readframes(524288):
                    digest.update(block)
                    size += len(block)
                if size != 2 * frames:
                    raise ValueError("Truncated decoded PCM")
            record(
                "pcm", sha=digest.hexdigest(), frames=frames, seconds=clock() - started
            )
            return plan(wav, frames, settings)

        long_audio._plan = observed_plan

    def measured(worker, path, **kwargs):
        start = clock()
        counters = {"asr": 0, "fa": 0}
        worker.bench_batches = []
        worker.bench_stages = []

        def hook(name):
            def count(*_):
                counters[name] += 1

            return count

        handles = [
            getattr(worker, k).register_forward_pre_hook(hook(k)) for k in counters
        ]
        try:
            result = transcribe(worker, path, **kwargs)
            stop = clock()
            record(
                "file",
                task=path.name,
                start=start,
                elapsed=stop - start,
                forward=counters,
                batches=worker.bench_batches,
                stages=worker.bench_stages,
                duration=result["duration_sec"],
                words=len(result.get("words", [])),
            )
            return result
        finally:
            for handle in handles:
                handle.remove()

    def batch(worker, audio, **kwargs):
        start = clock()
        rows, stats = worker_call(worker, audio, **kwargs)
        worker.bench_batches.append(
            dict(start=start, end=clock(), clips=len(audio), stats=stats)
        )
        return rows, stats

    def stage(worker, name, data):
        start = clock()
        inputs = data if name == "asr" else data[0]
        try:
            return execute(worker, name, data)
        finally:
            worker.bench_stages.append([name, len(inputs.input_ids), clock() - start])

    async def commit(store, key, result):
        start = clock()
        ok = await complete(store, key, result)
        record("commit", task=key, seconds=clock() - start, ok=ok)
        return ok

    async def read(store, key):
        start = clock()
        row = await lookup(store, key)
        info = request.get()
        if info is not None and row:
            info.update(task=key, lookup=clock() - start, status=row["status"])
        return row

    def serve(app, **options):
        async def timed(scope, receive, send):
            if (
                scope["type"] != "http"
                or scope["method"] != "GET"
                or scope["path"] == "/health"
            ):
                return await app(scope, receive, send)
            info = {}
            token = request.set(info)
            start = clock()

            async def response(message):
                if message["type"] == "http.response.start":
                    info["ready"] = clock() - start
                elif message["type"] == "http.response.body":
                    info["bytes"] = info.get("bytes", 0) + len(message.get("body", b""))
                await send(message)

            try:
                return await app(scope, receive, response)
            finally:
                request.reset(token)
                record("get", seconds=clock() - start, **info)

        record(
            "environment",
            python=sys.version,
            torch=torch.__version__,
            hip=torch.version.hip,
            device=torch.cuda.get_device_name(),
            total=torch.cuda.get_device_properties(0).total_memory,
        )
        return run(timed, **options)

    service.transcribe_file = measured
    Worker.transcribe = batch
    Worker._execute = stage
    TaskStore.complete_task = commit
    TaskStore.get_task = read
    uvicorn.run = serve


if __name__ == "__main__":
    instrument()
    main()
