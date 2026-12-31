"""Job orchestration: stage uploads, decode WAVs, dispatch GPU chunks, clean temp files."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import HTTPException, UploadFile

from app.audio import decode_to_wav_16k, save_upload_file
from app.config import Settings
from app.dispatcher import DualGPUDispatcher
from app.store import TaskStore

logger = logging.getLogger("asr.jobs")
_TERMINAL = {"completed", "failed", "cancelled"}


@dataclass
class _Job:
    task_id: str
    work_dir: Path
    src_path: Path
    wav_path: Path
    persistent: bool
    language: Optional[str]
    context: str
    return_timestamps: bool
    include_words: bool
    allow_partial_alignment: bool = False
    webhook_url: Optional[str] = None
    task: Optional[asyncio.Task[Any]] = None


class JobCoordinator:
    def __init__(self, settings: Settings, store: TaskStore, dispatcher: DualGPUDispatcher) -> None:
        self.settings = settings
        self.store = store
        self.dispatcher = dispatcher
        self._sem = asyncio.Semaphore(settings.max_concurrent_jobs)
        self._decode_sem = asyncio.Semaphore(settings.max_concurrent_decodes)
        self._jobs: dict[str, _Job] = {}
        self._maintenance: Optional[asyncio.Task[Any]] = None

    @property
    def active_background_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.persistent)

    async def start(self) -> None:
        interrupted = await self.store.mark_interrupted_tasks_failed()
        if interrupted:
            logger.warning("Marked %d interrupted jobs failed", interrupted)
        await asyncio.to_thread(self._cleanup_orphans)
        await self.store.cleanup_expired_tasks(self.settings.task_retention_hours)
        self._maintenance = asyncio.create_task(self._maintain(), name="asr-maintenance")

    def _cleanup_orphans(self) -> None:
        root = self.settings.temp_audio_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        for entry in root.iterdir():
            if re.fullmatch(r"job_[0-9a-f]{32}", entry.name) and entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)

    async def _maintain(self) -> None:
        while True:
            await asyncio.sleep(60)
            try:
                await self.store.cleanup_expired_tasks(self.settings.task_retention_hours)
            except Exception:
                logger.exception("Task retention cleanup failed")

    async def stop(self) -> None:
        if self._maintenance:
            self._maintenance.cancel()
            await asyncio.gather(self._maintenance, return_exceptions=True)
        tasks = [job.task for job in list(self._jobs.values()) if job.persistent and job.task is not None]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _stage(self, upload: UploadFile, persistent: bool, **options: Any) -> _Job:
        task_id = uuid.uuid4().hex
        work_dir = self.settings.temp_audio_dir / f"job_{task_id}"
        suffix = Path(upload.filename or "audio.bin").suffix or ".bin"
        src_path = work_dir / f"input{suffix}"
        wav_path = work_dir / "audio_16k.wav"
        try:
            await save_upload_file(upload, src_path, self.settings.max_upload_bytes)
        except BaseException:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        return _Job(task_id, work_dir, src_path, wav_path, persistent, **options)

    async def submit(
        self,
        upload: UploadFile,
        *,
        language: Optional[str] = None,
        context: str = "",
        return_timestamps: bool = True,
        include_words: bool = True,
        webhook_url: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.settings.enable_async_tasks:
            await upload.close()
            raise HTTPException(
                503,
                detail={
                    "code": "ASYNC_TASKS_DISABLED",
                    "message": "This deployment provides synchronous transcription only.",
                },
            )
        job = await self._stage(
            upload,
            True,
            language=language,
            context=context,
            return_timestamps=return_timestamps,
            include_words=include_words,
            webhook_url=webhook_url,
        )
        try:
            record = await self.store.create_task(
                task_id=job.task_id,
                filename=upload.filename or "audio",
                language_requested=language,
                context=context,
                return_timestamps=return_timestamps,
                include_words=include_words,
                webhook_url=webhook_url,
            )
            self._jobs[job.task_id] = job
            job.task = asyncio.create_task(self._run(job), name=f"asr-job-{job.task_id}")
            return record
        except BaseException:
            self._jobs.pop(job.task_id, None)
            shutil.rmtree(job.work_dir, ignore_errors=True)
            raise

    async def transcribe(
        self,
        upload: UploadFile,
        *,
        language: Optional[str] = None,
        context: str = "",
        return_timestamps: bool = True,
        include_words: bool = True,
        allow_partial_alignment: bool = False,
    ) -> dict[str, Any]:
        job = await self._stage(
            upload,
            False,
            language=language,
            context=context,
            return_timestamps=return_timestamps,
            include_words=include_words,
            allow_partial_alignment=allow_partial_alignment,
        )
        self._jobs[job.task_id] = job
        job.task = asyncio.current_task()
        return await self._run(job)

    async def cancel(self, task_id: str) -> dict[str, Any]:
        record = await self.store.get_task(task_id)
        if record is None:
            raise HTTPException(404, "Task not found.")
        if record["status"] in ("cancelling", "cancelled"):
            return record
        if record["status"] in _TERMINAL:
            raise HTTPException(409, "Task has already reached a terminal state.")
        if not await self.store.request_cancel(task_id):
            latest = await self.store.get_task(task_id)
            if latest is not None and latest["status"] in ("cancelling", "cancelled"):
                return latest
            raise HTTPException(409, "Task has already reached a terminal state.")
        job = self._jobs.get(task_id)
        if job and job.task:
            job.task.cancel()
        return (await self.store.get_task(task_id)) or record

    async def _run(self, job: _Job) -> dict[str, Any]:
        outcome = "failed"
        error: Optional[BaseException] = None
        result: dict[str, Any] = {}
        try:
            async with self._sem:
                if job.persistent:
                    await self.store.update_status(job.task_id, status="decoding", progress=0.02)
                max_dur = (
                    self.settings.max_async_audio_sec
                    if job.persistent
                    else self.settings.max_sync_audio_sec
                )
                async with self._decode_sem:
                    duration = await decode_to_wav_16k(
                        job.src_path,
                        job.wav_path,
                        max_duration_sec=max_dur,
                        allow_soundfile_fallback=(self.settings.asr_backend == "mock"),
                    )
                if job.persistent:
                    await self.store.update_status(
                        job.task_id, status="processing", duration_sec=duration, progress=0.05
                    )
                last_progress = -1.0

                async def progress(done: int, total: int) -> None:
                    nonlocal last_progress
                    now = time.monotonic()
                    if job.persistent and (done in (0, total) or now - last_progress >= 0.25):
                        await self.store.update_status(
                            job.task_id,
                            status="processing",
                            total_chunks=total,
                            completed_chunks=done,
                            progress=0.05 + 0.94 * done / max(1, total),
                        )
                        last_progress = now

                result = await self.dispatcher.transcribe_wav_file(
                    job.wav_path,
                    duration,
                    job_id=job.task_id,
                    language=job.language,
                    context=job.context,
                    return_timestamps=job.return_timestamps,
                    include_words=job.include_words,
                    allow_partial_alignment=job.allow_partial_alignment,
                    on_progress=progress,
                )
                outcome = "completed"
        except asyncio.CancelledError as exc:
            outcome, error = "cancelled", exc
        except Exception as exc:
            error = exc
            logger.warning("Job %s failed: %s", job.task_id, exc)
        finally:
            try:
                await self.dispatcher.cancel_job(job.task_id)
            except Exception:
                logger.warning("Dispatcher cancel failed for %s", job.task_id, exc_info=True)
            shutil.rmtree(job.work_dir, ignore_errors=True)
            self._jobs.pop(job.task_id, None)
            if job.persistent:
                if outcome == "completed":
                    if not await self.store.complete_task(job.task_id, result):
                        await self.store.cancel_task(job.task_id)
                elif outcome == "cancelled":
                    await self.store.request_cancel(job.task_id)
                    await self.store.cancel_task(job.task_id)
                else:
                    await self.store.fail_task(job.task_id, str(error))

        if job.webhook_url and job.persistent:
            await self._deliver_webhook(job.task_id, job.webhook_url)

        if not job.persistent and error is not None:
            if isinstance(error, asyncio.CancelledError):
                raise error
            if isinstance(error, HTTPException):
                raise error
            if isinstance(error, ValueError):
                raise HTTPException(400, f"{error} Use POST /v1/asr/tasks for longer audio.") from error
            raise HTTPException(
                503,
                detail={"code": getattr(error, "code", "INFERENCE_FAILED"), "message": str(error)},
            ) from error
        return result

    async def _deliver_webhook(self, task_id: str, url: str) -> None:
        record = await self.store.get_task(task_id)
        if record is None:
            return
        try:
            async with httpx.AsyncClient(timeout=self.settings.webhook_timeout_sec) as client:
                response = await client.post(url, json=record)
                response.raise_for_status()
        except Exception:
            logger.warning("Best-effort webhook delivery failed for %s", task_id, exc_info=True)
