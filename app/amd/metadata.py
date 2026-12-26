"""M5 result metadata for one execution, excluding attempts in earlier processes."""

import json
import logging
import math
import re

from pydantic import ValidationError

from app.schemas import (
    AcceptedStats,
    ExecutionStats,
    TranscriptionResultSchema,
    UnalignedSegmentSchema,
)

log = logging.getLogger(__name__)
API_VERSION = "5.2"
BASE_COUNTS = set(AcceptedStats.model_fields) - {"unaligned_clips"}


def capabilities():
    return dict(
        detected_language=True,
        model_provenance=True,
        inference_stats=True,
        word_timestamps=True,
        partial_alignment=True,
    )


def count(n):
    return type(n) is int and n >= 0


def number(n):
    return type(n) in (int, float) and 0 <= n < math.inf


def accepted(data):
    keys = BASE_COUNTS | (
        {"unaligned_clips"}
        if isinstance(data, dict) and "unaligned_clips" in data
        else set()
    )
    return (
        isinstance(data, dict)
        and all(count(data.get(k)) for k in keys)
        and data["speech_clips"] == sum(data[k] for k in keys if k != "speech_clips")
    )


def valid(key, value):
    if key.endswith("_batches"):
        return isinstance(value, list) and all(count(n) and n > 0 for n in value)
    return number(value) if key in ("wall_s", "peak_gib") else count(value)


def file_stats(batches):
    if not batches:
        return {}
    result = {}
    execution = {}
    for key in ExecutionStats.model_fields:
        values = [stats.get(key) for stats, _ in batches]
        if not all(valid(key, v) for v in values):
            if any(v is not None for v in values):
                log.warning("Incomplete batch statistics for %s", key)
            continue
        if key.endswith("_batches"):
            execution[key] = [n for batch in values for n in batch]
        else:
            execution[key] = max(values) if key == "peak_gib" else sum(values)
    if execution:
        result["execution"] = execution
    if all(
        accepted(stats) and stats["speech_clips"] == speech for stats, speech in batches
    ):
        result["accepted"] = {
            k: sum(stats.get(k, 0) for stats, _ in batches)
            for k in AcceptedStats.model_fields
            if any(k in stats for stats, _ in batches)
        }
    elif any(
        any(k in stats for k in AcceptedStats.model_fields) for stats, _ in batches
    ):
        log.warning("Ignoring inconsistent clip counts")
    return result


PARAMETERS = {
    "language_mode": lambda v: v == "auto",
    "sample_rate": lambda v: count(v) and v > 0,
    "dtype": lambda v: v in ("float16", "bfloat16", "float32"),
    "do_sample": lambda v: type(v) is bool,
    "max_new_tokens": lambda v: count(v) and v > 0,
    "dual_alignment": lambda v: type(v) is bool,
    "alignment_shift_ms": number,
    "chunk_strategy": lambda v: v in ("energy", "vad"),
    "chunk_target_sec": lambda v: number(v) and v > 0,
    "chunk_search_expand_sec": number,
}


def public(value):
    return (
        isinstance(value, str)
        and bool(re.fullmatch(r"[\w.+-]+(?:/[\w.+-]+)?", value))
        and ".." not in value
    )


def optional(result):
    out = {}
    for key in (
        "api_version",
        "model_revision",
        "engine_version",
        "aligner",
        "aligner_revision",
    ):
        if result.get(key) is not None:
            if public(result[key]) and (key == "aligner" or "/" not in result[key]):
                out[key] = result[key]
            else:
                log.warning("Ignoring invalid %s", key)
    for key, checks in (
        ("parameters", PARAMETERS),
        ("capabilities", {k: lambda v: type(v) is bool for k in capabilities()}),
    ):
        data = result.get(key)
        if data is None:
            continue
        filtered = {}
        if isinstance(data, dict):
            for name, check in checks.items():
                if (
                    name in data
                    and type(data[name]) in (int, float, bool, str)
                    and check(data[name])
                ):
                    filtered[name] = data[name]
        if not filtered or len(filtered) != len(data):
            log.warning("Omitted invalid or unsupported %s fields", key)
        if filtered:
            out[key] = filtered
    stats = result.get("inference_stats")
    if stats is not None:
        clean = {}
        if isinstance(stats, dict):
            group = stats.get("accepted")
            if accepted(group):
                clean["accepted"] = {
                    k: group[k] for k in AcceptedStats.model_fields if k in group
                }
            group = stats.get("execution")
            if isinstance(group, dict):
                kept = {
                    k: group[k]
                    for k in ExecutionStats.model_fields
                    if k in group and valid(k, group[k])
                }
                if kept:
                    clean["execution"] = kept
        if not clean or clean != stats:
            log.warning("Ignoring invalid inference statistics")
        if clean:
            out["inference_stats"] = clean
    return out


def times(items, duration):
    last = 0
    for item in items:
        if not item.text.strip() or not last <= item.start <= item.end <= duration:
            raise ValueError("Invalid text or timestamp")
        last = item.start


def ownership(segments, words):
    if any(s.words is None for s in segments):
        raise ValueError("Missing nested words")
    if [w for s in segments for w in s.words] != words:
        raise ValueError("Segment word ownership mismatch")


def check_partial(obj):
    clock = obj.audio_clock
    ends = clock.chunk_ends
    gaps = set()
    previous = -1
    per_clip = {}
    for seg in obj.segments:
        i = seg.chunk
        if i is None or not previous <= i < len(ends) or i in gaps:
            raise ValueError("Invalid segment chunk")
        if isinstance(seg, UnalignedSegmentSchema):
            if i == previous:
                raise ValueError("Mixed alignment within one chunk")
            gaps.add(i)
        else:
            start = ends[i - 1] if i else 0
            if not seg.words or not (
                round(start / 16000, 3)
                <= seg.start
                <= seg.end
                <= round(ends[i] / 16000, 3)
            ):
                raise ValueError("Invalid timed chunk")
            per_clip[i] = per_clip.get(i, 0) + len(seg.words)
        previous = i
    if not gaps or not per_clip:
        raise ValueError("Expected both timed and unaligned speech")
    for edit in clock.end_adjustments:
        if per_clip.get(edit.chunk) != edit.word + 1:
            raise ValueError("Adjustment does not reference a timed final word")
    stats = obj.inference_stats
    if (
        stats
        and stats.accepted
        and (
            stats.accepted.unaligned_clips != len(gaps)
            or stats.accepted.speech_clips != len(gaps) + len(per_clip)
        )
    ):
        raise ValueError("Inconsistent alignment counts")


def checked_result(
    result, include_words, allow_partial_alignment=False, total_chunks=None
):
    if not isinstance(result, dict) or not isinstance(result.get("segments"), list):
        raise ValueError("Missing segments")
    data = {
        k: result[k]
        for k in (
            "model",
            "audio_clock",
            "language",
            "duration_sec",
            "processing_time_sec",
            "rtf",
            "text",
            "segments",
            "words",
        )
        if k in result
    }
    data.update(optional(result))
    partial = result.get("alignment_status") == "partial"
    if allow_partial_alignment:
        if (
            not include_words
            or data.get("api_version") != API_VERSION
            or data.get("capabilities", {}).get("partial_alignment") is not True
            or result.get("alignment_status") not in ("full", "partial")
        ):
            raise ValueError("Missing negotiated alignment response")
        data["alignment_status"] = result["alignment_status"]
    elif "alignment_status" in result:
        raise ValueError("Unrequested alignment response")
    for item in data["segments"]:
        if (
            not isinstance(item, dict)
            or (not partial and ("alignment_error" in item or "chunk" in item))
            or (
                "alignment_error" in item
                and (item.get("start") is not None or item.get("end") is not None)
            )
        ):
            raise ValueError("Invalid segment alignment marker")
    try:
        obj = TranscriptionResultSchema.model_validate(data, strict=True)
    except ValidationError as exc:
        # A malformed optional diagnostic must not mask a bad required field.
        if "audio_clock" not in data or any(
            error["loc"][:1] != ("audio_clock",)
            for error in exc.errors(include_input=False)
        ):
            raise
        log.warning("Ignoring malformed audio_clock")
        del data["audio_clock"]
        obj = TranscriptionResultSchema.model_validate(data, strict=True)
    clock = obj.audio_clock
    if clock:
        ends = clock.chunk_ends
        if (
            clock.sample_rate != 16000
            or not ends
            or ends[-1] != clock.frames
            or any(a >= b for a, b in zip([0] + ends, ends))
            or round(clock.frames / clock.sample_rate, 3) != obj.duration_sec
        ):
            raise ValueError("Invalid decoded audio clock")
        previous = -1
        for edit in clock.end_adjustments:
            if not previous < edit.chunk < len(ends):
                raise ValueError("Invalid adjustment order or chunk")
            start = ends[edit.chunk - 1] if edit.chunk else 0
            duration = (ends[edit.chunk] - start) / clock.sample_rate
            if not duration < edit.local_end_sec <= duration + 0.04 + 1e-9:
                raise ValueError("Invalid recorded word adjustment")
            previous = edit.chunk
    if not public(obj.model) or not obj.language.strip() or not obj.duration_sec > 0:
        raise ValueError("Invalid model, language or duration")
    if not all(number(n) for n in (obj.duration_sec, obj.processing_time_sec, obj.rtf)):
        raise ValueError("Invalid processing time")
    if bool(obj.text) != bool(obj.segments) or (obj.text and not obj.text.strip()):
        raise ValueError("Incomplete or invalid silence result")
    if allow_partial_alignment and (not clock or len(clock.chunk_ends) != total_chunks):
        raise ValueError("Incomplete alignment clock")
    if partial:
        check_partial(obj)
    times(
        [s for s in obj.segments if not isinstance(s, UnalignedSegmentSchema)],
        obj.duration_sec,
    )
    offset = 0
    for i, seg in enumerate(obj.segments):
        start = obj.text.find(seg.text, offset)
        if (
            not seg.text.strip()
            or seg.id != i
            or start < 0
            or obj.text[offset:start].strip()
        ):
            raise ValueError("Invalid segment ID or text coverage")
        offset = start + len(seg.text)
        if not include_words and seg.words is not None:
            raise ValueError("Unexpected nested words")
        if seg.words:
            times(seg.words, obj.duration_sec)
            if any(w.start < seg.start or w.end > seg.end for w in seg.words):
                raise ValueError("Word time outside owning segment")
    if obj.text[offset:].strip():
        raise ValueError("Incomplete segment coverage")
    if include_words:
        if obj.words is None or bool(obj.words) != bool(obj.text):
            raise ValueError("Missing requested words")
        times(obj.words, obj.duration_sec)
        ownership(obj.segments, obj.words)
    elif obj.words is not None:
        raise ValueError("Unexpected words")
    output = obj.model_dump(exclude_unset=True)
    json.dumps(output, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return output
