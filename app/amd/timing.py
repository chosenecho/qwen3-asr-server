"""Combine forced-alignment passes for the same clip, in sample coordinates."""

from enum import Enum
from math import isfinite
from statistics import median

SR = 16000
TICK = 1280  # 80 ms at 16 kHz
KEYS = ("start_time", "end_time")


class AlignmentFailure(Enum):
    OUT_OF_BOUNDS = "ALIGNMENT_OUT_OF_BOUNDS"


def primary_result(words, seconds, allow_partial):
    """Only a structurally valid primary prediction can be out of bounds."""
    if not words:
        raise ValueError("Empty primary alignment")
    previous = 0.0
    overflow = False
    for index, word in enumerate(words):
        a, b = word["start_time"], word["end_time"]
        if (
            not isinstance(word["text"], str)
            or not word["text"].strip()
            or isinstance(a, bool)
            or isinstance(b, bool)
            or not isfinite(a)
            or not isfinite(b)
            or not previous <= a <= b
        ):
            raise ValueError("Invalid primary alignment before fusion")
        previous = a
        if a > seconds or (
            b > seconds and (index != len(words) - 1 or b > seconds + 0.04 + 1e-9)
        ):
            overflow = True
    if not overflow:
        return words
    if not allow_partial:
        raise ValueError("Invalid primary alignment before fusion")
    return AlignmentFailure.OUT_OF_BOUNDS


def display_times(words, duration):
    """Optional subtitle margins in existing pauses. Keep alignment unchanged."""
    cues = [w.copy() for w in words]
    for i, word in enumerate(words):
        prev = words[i - 1]["end_time"] if i else 0
        following = words[i + 1]["start_time"] if i + 1 < len(words) else duration
        a, b = word["start_time"], word["end_time"]
        if a - prev >= 0.16 - 1e-8:
            cues[i]["start_time"] = a - min(0.20, 0.40 * (a - prev))
        if following - b >= 0.16 - 1e-8:
            cues[i]["end_time"] = b + min(0.30, 0.60 * (following - b))
    return cues


def fuse_times(part, shifts):
    """Shifts contain paired start/end predictions in ms, after removing padding."""
    start, end = part["start"], part["end"]
    words = part["words"]
    original = [round(w[k] * SR) for w in words for k in KEYS]
    if start >= end or original != sorted(original):
        raise ValueError("Expected ordered timestamps on a nonempty clip")
    predictions = [original]
    for shift in shifts:
        if shift is None:
            continue
        if len(shift) != len(original) or list(shift) != sorted(shift):
            raise ValueError("Mismatched or unordered alignment")
        predictions.append([start + ms * 16 for ms in shift])
    # The coordinate-wise median and bounds preserve order. No minimum
    # word duration is imposed when all passes agree on a single instant.
    samples = []
    for values in zip(*predictions, strict=True):
        center = round(median(values))
        bounded = max(values[0] - TICK, min(values[0] + TICK, center))
        samples.append(max(start, min(end, bounded)))
    return [
        dict(w, start_time=a / SR, end_time=b / SR)
        for w, a, b in zip(words, samples[::2], samples[1::2], strict=True)
    ]
