# AGENTS.md — qwen3-asr-server

Python 3.12 FastAPI + vLLM/ForcedAligner ASR server (`ASR_BACKEND=mock` for CPU tests).

## Key Invariants
1. **ForcedAligner window bound**: `CHUNK_TARGET_SEC + 2 * CHUNK_SEARCH_EXPAND_SEC <= 170` in `app/config.py` so no audio chunk reaches ForcedAligner's 180s hard limit.
2. **Sync vs async split**: Modal serverless (`deploy/modal_app.py`) sets `ENABLE_ASYNC_TASKS=false` and `MAX_SYNC_AUDIO_SEC=3600`; persistent GPU hosts keep async `/v1/asr/tasks` enabled with SQLite `tasks.db`.
3. **Temp file ownership**: `app/jobs.py` stages each request in `temp_audio_dir/job_<hex>` and deletes it in `_run`'s `finally` block after `dispatcher.cancel_job(...)` reaps any active readers.

## Verification
```bash
python -m pytest -v
```
