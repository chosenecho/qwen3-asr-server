"""Single-file transcription, called serially by the owner of the AMD Worker."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Callable

import soundfile as sf

from app.alignment import WordTimestamp, build_segments_from_chunk
from app.audio import SAMPLE_RATE, ChunkSpec, compute_chunks, decode_to_wav_16k
from app.config import Settings, get_settings

from .language import aggregate
from .schedule import Limits
from .timing import AlignmentFailure
from .metadata import API_VERSION, capabilities, file_stats

if TYPE_CHECKING:
    from .worker import Worker


def _plan(wav: Path, frames: int, settings: Settings) -> list[ChunkSpec]:
    target = settings.chunk_target_sec
    search = settings.chunk_search_expand_sec
    if target + 2 * search > 32:
        raise ValueError("AMD requires target + 2 * search <= 32 seconds")
    chunks = compute_chunks(
        wav,
        target_sec=target,
        search_expand_sec=search,
        strategy=settings.chunk_strategy,
        vad_threshold=settings.vad_threshold,
        vad_min_silence_ms=settings.vad_min_silence_ms,
        max_workers=settings.vad_max_workers,
        require_vad=settings.chunk_strategy == "vad",
    )
    cursor = 0
    for i, chunk in enumerate(chunks):
        if (
            chunk.chunk_index != i
            or chunk.start_frame != cursor
            or not 0 < chunk.end_frame - cursor <= 32 * SAMPLE_RATE
        ):
            raise ValueError(f"Invalid audio coverage at chunk {i}")
        cursor = chunk.end_frame
    if cursor != frames:
        raise ValueError("Incomplete audio coverage")
    return chunks


def _absolute_words(chunk: ChunkSpec, words, adjustments) -> list[WordTimestamp]:
    # A final endpoint may round to the next 80 ms alignment tick. Record
    # that adjustment, never hide an out-of-range onset or an interior word.
    offset = chunk.start_frame / SAMPLE_RATE
    end = chunk.end_frame / SAMPLE_RATE
    duration = (chunk.end_frame - chunk.start_frame) / SAMPLE_RATE
    result = []
    previous = 0.0
    for i, word in enumerate(words):
        a, b = float(word["start_time"]), float(word["end_time"])
        if not previous <= a <= b or a > duration or b > duration + 0.04 + 1e-9:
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


def _transcribe_chunks(
    worker,
    audio,
    chunks,
    batch_size,
    progress,
    batches,
    adjustments,
    allow_partial_alignment,
):
    for pos in range(0, len(chunks), batch_size):
        if progress:
            progress(pos, len(chunks), audio.frames / SAMPLE_RATE)
        group = chunks[pos : pos + batch_size]
        clips = []
        for chunk in group:
            size = chunk.end_frame - chunk.start_frame
            clip = audio.read(size, dtype="float32")
            if len(clip) != size:
                raise ValueError(f"Short read at chunk {chunk.chunk_index}")
            clips.append(clip)
        options = {"allow_partial_alignment": True} if allow_partial_alignment else {}
        rows, stats = worker.transcribe(clips, allow_silence=True, **options)
        batches.append((stats, sum(bool(text.strip()) for text, _ in rows)))
        labels = stats.get("clip_languages", [()] * len(group))
        for chunk, (text, stamps), tags in zip(group, rows, labels, strict=True):
            text = text.strip()
            if not text and not stamps:
                continue
            if not text or not stamps:
                raise ValueError(f"Incomplete alignment at chunk {chunk.chunk_index}")
            if stamps is AlignmentFailure.OUT_OF_BOUNDS and allow_partial_alignment:
                yield chunk, text, stamps, tags
            else:
                yield chunk, text, _absolute_words(chunk, stamps, adjustments), tags


def transcribe_file(
    worker: "Worker",
    source: Path,
    *,
    settings: Settings | None = None,
    include_words: bool = True,
    allow_partial_alignment: bool = False,
    batch_size: int = Limits().backlog,
    progress: Callable[[int, int, float], None] | None = None,
    language_trace: list | None = None,
) -> dict:
    """Blocking entry point for a dedicated worker thread or the standalone CLI."""
    # Feed several ASR batches so preparation can overlap GPU execution.
    # The scheduler independently bounds GPU batches by duration and memory.
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    started = perf_counter()
    settings = settings or get_settings()
    settings.temp_audio_dir.mkdir(parents=True, exist_ok=True)
    texts, segments, words = [], [], []
    partial = False
    languages = []
    batches = []
    adjustments = []
    with TemporaryDirectory(dir=settings.temp_audio_dir) as tmp:
        wav = Path(tmp) / "decoded.wav"
        asyncio.run(
            decode_to_wav_16k(
                source.resolve(strict=True),
                wav,
                max_duration_sec=settings.max_async_audio_sec,
                fail_on_decode_error=True,
                local_media_only=True,
            )
        )
        with sf.SoundFile(wav) as audio:
            duration = audio.frames / SAMPLE_RATE
            chunks = _plan(wav, audio.frames, settings)
            for chunk, text, aligned, tags in _transcribe_chunks(
                worker,
                audio,
                chunks,
                batch_size,
                progress,
                batches,
                adjustments,
                allow_partial_alignment,
            ):
                index = chunk.chunk_index
                texts.append(text)
                languages.extend(tags)
                if language_trace is not None:
                    language_trace.append(
                        {
                            "index": chunk.chunk_index,
                            "start_frame": chunk.start_frame,
                            "end_frame": chunk.end_frame,
                            "languages": list(tags),
                        }
                    )
                if aligned is AlignmentFailure.OUT_OF_BOUNDS:
                    partial = True
                    segments.append(
                        dict(
                            id=len(segments),
                            chunk=index,
                            text=text,
                            start=None,
                            end=None,
                            words=[],
                            alignment_error=aligned.value,
                        )
                    )
                    continue
                built = build_segments_from_chunk(
                    text,
                    aligned,
                    chunk.start_frame / SAMPLE_RATE,
                    chunk.end_frame / SAMPLE_RATE,
                    start_segment_id=len(segments),
                )
                for s in built:
                    segment = s.to_dict(include_words)
                    if allow_partial_alignment:
                        segment["chunk"] = index
                    segments.append(segment)
                if include_words:
                    words.extend(w.to_dict() for w in aligned)

    elapsed = perf_counter() - started
    result = {
        "audio_clock": {
            "sample_rate": SAMPLE_RATE,
            "frames": chunks[-1].end_frame,
            "chunk_ends": [chunk.end_frame for chunk in chunks],
            "end_adjustments": adjustments,
        },
        "api_version": API_VERSION,
        "capabilities": capabilities(),
        **getattr(worker, "provenance", {}),
        "parameters": {
            **getattr(worker, "parameters", {}),
            "chunk_strategy": settings.chunk_strategy,
            "chunk_target_sec": settings.chunk_target_sec,
            "chunk_search_expand_sec": settings.chunk_search_expand_sec,
        },
        "model": settings.served_model_name,
        "language": aggregate(languages),
        "duration_sec": round(duration, 3),
        "processing_time_sec": round(elapsed, 3),
        "rtf": round(elapsed / duration, 4),
        "text": "\n".join(texts),
        "segments": segments,
    }
    if allow_partial_alignment:
        if not include_words or (partial and not words):
            raise ValueError("Partial alignment requires at least one timed clip")
        result["alignment_status"] = "partial" if partial else "full"
        if not partial:
            for segment in segments:
                del segment["chunk"]
    if settings.engine_version:
        result["engine_version"] = settings.engine_version
    stats = file_stats(batches)
    if stats:
        result["inference_stats"] = stats
    if include_words:
        result["words"] = words
    return result
