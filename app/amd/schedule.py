"""Single-owner GPU schedule. Only feature preparation runs off-thread."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from .language import Transcript
from .timing import AlignmentFailure


def batch_scale(device_available, allocator_available):
    """GiB available above live tensors. Leave 1 GiB for temporary allocations."""
    # Keep the existing continuous estimate for pressure on the shared device.
    scale = min(1.0, max(0.0, (device_available - 1) / 8))
    # Follow the same steps as OOM recovery for an explicit process cap.
    cap = 1.0
    while cap > 1 / 128 and 8 * cap + 1 > allocator_available:
        cap /= 2
    return min(scale, cap)


@dataclass(frozen=True)
class Limits:
    asr: int = 128
    align: int = 8
    padded_seconds: float = 2304
    backlog: int = 256
    regroup: bool = False

    def __post_init__(self):
        if min(self.asr, self.align, self.padded_seconds, self.backlog) <= 0:
            raise ValueError("Batch limits must be positive")


def batches(indices, durations, count, seconds):
    group = []
    longest = 0
    for i in indices:
        width = max(longest, durations[i])
        if group and (len(group) >= count or width * (len(group) + 1) > seconds):
            yield group
            group = []
            longest = 0
        group.append(i)
        longest = max(longest, durations[i])
    if group:
        yield group


def schedule(durations, limits, prepare, execute, *, allow_silence=False):
    """Return (text, words) in caller order, even when ASR runs out of order."""
    order = sorted(range(len(durations)), key=durations.__getitem__)
    groups = list(batches(order, durations, limits.asr, limits.padded_seconds))
    align = list(batches(range(len(order)), durations, limits.align, limits.align * 32))
    padded = sum(max(durations[i] for i in ids) * len(ids) for ids in align)
    regroup = limits.regroup and padded > 1.2 * sum(durations)
    texts = [None] * len(order)
    stamps = [None] * len(order)
    languages = [()] * len(order)
    stats = {
        "clip_languages": languages,
        "wait_s": 0.0,
        "asr_s": 0.0,
        "align_s": 0.0,
        "asr_batches": [],
        "align_batches": [],
    }

    def run(stage, chunks):
        if stage == "align" and allow_silence:
            chunks = [[i for i in chunk if texts[i]] for chunk in chunks]
            chunks = [chunk for chunk in chunks if chunk]
            if not chunks:
                return

        def submit(ids):
            return pool.submit(
                prepare,
                stage,
                ids,
                [texts[i] for i in ids] if stage == "align" else None,
            )

        start = perf_counter()
        pending = submit(chunks[0])
        for j, ids in enumerate(chunks):
            tick = perf_counter()
            ready = pending.result()
            stats["wait_s"] += perf_counter() - tick
            if j + 1 < len(chunks):
                pending = submit(chunks[j + 1])
            out = execute(stage, ready)
            target = texts if stage == "asr" else stamps
            for i, item in zip(ids, out, strict=True):
                if stage == "asr" and isinstance(item, Transcript):
                    languages[i] = item.languages if item.text.strip() else ()
                    item = item.text
                if (
                    allow_silence
                    and stage == "asr"
                    and isinstance(item, str)
                    and not item.strip()
                ):
                    texts[i], stamps[i] = "", []
                    continue
                if stage == "align" and item is AlignmentFailure.OUT_OF_BOUNDS:
                    stamps[i] = item
                    continue
                if not item or (stage == "asr" and not item.strip()):
                    raise ValueError(f"Empty {stage} result at clip {i}")
                target[i] = item
            stats[stage + "_batches"].append(len(ids))
            del ready
        stats[stage + "_s"] += perf_counter() - start

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = 0
        queued = 0
        for j, group in enumerate(groups):
            queued += len(group)
            threshold = max(1024, limits.backlog) if regroup else limits.backlog
            if queued < threshold and j + 1 < len(groups):
                continue
            run("asr", groups[first : j + 1])
            if regroup:
                # Use predicted text only. Keep similar tokenization and audio
                # lengths together without exposing reference languages.
                indices = [i for g in groups[first : j + 1] for i in g]
                indices.sort(
                    key=lambda i: (
                        not bool(re.search(r"[\u3400-\u9fff]", texts[i])),
                        durations[i],
                    )
                )
                run(
                    "align",
                    list(batches(indices, durations, limits.align, limits.align * 32)),
                )
                first, queued = j + 1, 0
                align = []
                continue
            first, queued = j + 1, 0
            # Only submit complete alignment groups. Never change their composition
            # because of a different ASR completion order.
            ready, waiting = [], []
            for ids in align:
                (ready if all(texts[i] is not None for i in ids) else waiting).append(
                    ids
                )
            align = waiting
            if ready:
                run("align", ready)
    if align:
        raise RuntimeError("Undrained alignment queue")
    return list(zip(texts, stamps, strict=True)), stats
