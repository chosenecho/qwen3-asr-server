"""Shared primary word validation and exact PCM boundary policy."""

from enum import Enum
from math import isfinite

from app.alignment import WordTimestamp
from app.audio import SAMPLE_RATE, ChunkSpec

# Half of one 80 ms forced-aligner tick. Never apply to onsets or interior words.
END_MARGIN = 0.040 + 1e-9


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
            b > seconds and (index != len(words) - 1 or b > seconds + END_MARGIN)
        ):
            overflow = True
    if not overflow:
        return words
    if not allow_partial:
        raise ValueError("Invalid primary alignment before fusion")
    return AlignmentFailure.OUT_OF_BOUNDS


def absolute_words(chunk: ChunkSpec, words, adjustments) -> list[WordTimestamp]:
    # A final endpoint may round to the next 80 ms alignment tick. Record
    # that adjustment, never hide an out-of-range onset or an interior word.
    offset = chunk.start_frame / SAMPLE_RATE
    end = chunk.end_frame / SAMPLE_RATE
    duration = (chunk.end_frame - chunk.start_frame) / SAMPLE_RATE
    result = []
    previous = 0.0
    for i, word in enumerate(words):
        a, b = float(word["start_time"]), float(word["end_time"])
        if not previous <= a <= b or a > duration or b > duration + END_MARGIN:
            raise ValueError(f"Invalid word timestamp at chunk {chunk.chunk_index}")
        if b > duration:
            if i + 1 != len(words):
                raise ValueError("Interior word exceeds chunk")
            adjustments.append(
                {"chunk": chunk.chunk_index, "word": i, "local_end_sec": b}
            )
        previous = a
        result.append(WordTimestamp(word["text"], offset + a, min(offset + b, end)))
    return result
