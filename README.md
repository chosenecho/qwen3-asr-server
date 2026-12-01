# qwen3-asr-server

FastAPI ASR service wrapping **Qwen3-ASR-1.7B** (`vllm` / `transformers` / `mock`) and **Qwen3-ForcedAligner-0.6B** for long-audio transcription with timestamps and multi-GPU worker dispatch.

## Architecture
- `app/main.py` — FastAPI routes: `/health`, `/v1/models`, `/v1/asr/transcribe` (sync), `/v1/audio/transcriptions` (OpenAI-compatible), `/v1/asr/tasks*` (async SQLite tasks + subtitles).
- `app/jobs.py` — upload staging, ffmpeg 16 kHz mono WAV transcode (`app/audio.py`), concurrency semaphore, and temp cleanup.
- `app/audio.py` — Silero VAD / energy long-audio chunking keeping every chunk `< 180 s` (`CHUNK_TARGET_SEC + 2 * CHUNK_SEARCH_EXPAND_SEC <= 170`).
- `app/dispatcher.py` & `app/worker.py` — one spawned worker process per GPU (`GPU_IDS`), fair round-robin chunk batching, and word/sentence alignment (`app/alignment.py`).
- `deploy/modal_app.py` — Modal L4 GPU deployment with GPU memory snapshot, `ENABLE_ASYNC_TASKS=false`, and `MAX_SYNC_AUDIO_SEC=3600`.

## Quick Start

```bash
cp .env.example .env
python scripts/download_models.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Modal Serverless Deploy

```bash
modal run deploy/modal_app.py::download_models
modal deploy deploy/modal_app.py
```

## Tests

```bash
python -m pytest -v
```
