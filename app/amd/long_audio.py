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


def _absolute_words(chunk: ChunkSpec, words) -> list[WordTimestamp]:
    # Allow the same quantization error as Worker, without spilling into the next clip.
    offset = chunk.start_frame / SAMPLE_RATE
    end = chunk.end_frame / SAMPLE_RATE
    duration = (chunk.end_frame - chunk.start_frame) / SAMPLE_RATE
    result = []
    previous = 0.0
    for word in words:
        a, b = float(word["start_time"]), float(word["end_time"])
        if not previous <= a <= b <= duration + 0.1:
            raise ValueError(f"Invalid word timestamp at chunk {chunk.chunk_index}")
        previous = a
        result.append(
            WordTimestamp(word["text"], min(offset + a, end), min(offset + b, end))
        )
    return result


def _transcribe_chunks(worker, audio, chunks, batch_size, progress):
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
        rows, _ = worker.transcribe(clips, allow_silence=True)
        for chunk, (text, stamps) in zip(group, rows, strict=True):
            text = text.strip()
            if not text and not stamps:
                continue
            if not text or not stamps:
                raise ValueError(f"Incomplete alignment at chunk {chunk.chunk_index}")
            yield chunk, text, _absolute_words(chunk, stamps)


def transcribe_file(
    worker: "Worker",
    source: Path,
    *,
    settings: Settings | None = None,
    include_words: bool = True,
    batch_size: int = 64,
    progress: Callable[[int, int, float], None] | None = None,
) -> dict:
    """Blocking entry point for a dedicated worker thread or the standalone CLI."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    started = perf_counter()
    settings = settings or get_settings()
    settings.temp_audio_dir.mkdir(parents=True, exist_ok=True)
    texts, segments, words = [], [], []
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
            for chunk, text, aligned in _transcribe_chunks(
                worker, audio, chunks, batch_size, progress
            ):
                built = build_segments_from_chunk(
                    text,
                    aligned,
                    chunk.start_frame / SAMPLE_RATE,
                    chunk.end_frame / SAMPLE_RATE,
                    start_segment_id=len(segments),
                )
                texts.append(text)
                segments.extend(s.to_dict(include_words) for s in built)
                if include_words:
                    words.extend(w.to_dict() for w in aligned)

    elapsed = perf_counter() - started
    result = {
        "model": settings.served_model_name,
        "language": "unknown",
        "duration_sec": round(duration, 3),
        "processing_time_sec": round(elapsed, 3),
        "rtf": round(elapsed / duration, 4),
        "text": "\n".join(texts),
        "segments": segments,
    }
    if include_words:
        result["words"] = words
    return result
