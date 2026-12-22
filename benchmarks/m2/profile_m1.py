"""Instrument the frozen M1 candidate. Run with M1 scripts on PYTHONPATH."""

import json
import time
from collections import defaultdict
from concurrent.futures import Future

import torch
from transformers import AutoModelForTokenClassification, AutoModelForMultimodalLM

import bench


def main():
    events = defaultdict(list)
    waits = []
    original_reset = torch.cuda.reset_peak_memory_stats
    original_result = Future.result

    def reset(*args, **kwargs):
        events.clear()
        waits.clear()
        return original_reset(*args, **kwargs)

    def result(self, *args, **kwargs):
        start = time.perf_counter()
        value = original_result(self, *args, **kwargs)
        waits.append(time.perf_counter() - start)
        return value

    def attach(module, label):
        def begin(*args):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            events[label].append((start, torch.cuda.Event(enable_timing=True)))

        def end(*args):
            events[label][-1][1].record()

        module.register_forward_pre_hook(begin)
        module.register_forward_hook(end)

    def instrument(factory, label):
        original = factory.from_pretrained

        def load(*args, **kwargs):
            net = original(*args, **kwargs)
            tower = net.model.audio_tower
            attach(tower, label + "_encoder")
            for name in ("conv2d1", "conv2d2", "conv2d3"):
                attach(getattr(tower, name), label + "_" + name)
            return net

        factory.from_pretrained = load

    instrument(AutoModelForMultimodalLM, "asr")
    instrument(AutoModelForTokenClassification, "fa")
    torch.cuda.reset_peak_memory_stats = reset
    Future.result = result
    try:
        bench.main()
        torch.cuda.synchronize()
        timings = {
            label: dict(
                calls=len(pairs),
                seconds=sum(a.elapsed_time(b) for a, b in pairs) / 1000,
            )
            for label, pairs in events.items()
        }
        print(
            "profile",
            json.dumps(
                dict(events=timings, future_wait_s=sum(waits), future_count=len(waits))
            ),
        )
    finally:
        torch.cuda.reset_peak_memory_stats = original_reset
        Future.result = original_result


if __name__ == "__main__":
    main()
