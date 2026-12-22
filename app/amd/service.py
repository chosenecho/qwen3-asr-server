"""One durable FIFO, one model owner. SQLite is the source of truth on restart."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import logging
import os
from pathlib import Path
import re
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from filelock import FileLock

from app.audio import save_upload_file
from app.auth import verify_api_key
from app.config import Settings, get_settings
from app.schemas import TaskStatusSchema
from app.store import TaskStore
from .long_audio import transcribe_file

log = logging.getLogger(__name__)
TERMINAL = {"cancelled", "completed", "failed"}


def _sync_input(path: Path):
    with path.open("rb+") as f:
        os.fsync(f.fileno())
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class _Interrupted(Exception):
    """Stop at the next batch boundary on cancellation or server shutdown."""


class FileQueue:
    def __init__(self, settings: Settings):
        self.root = settings.data_dir / "amd"
        self.inputs = self.root / "inputs"
        self.scratch = self.root / "scratch"
        self.settings = settings.model_copy(update={"temp_dir": str(self.scratch)})
        self.store = TaskStore(self.root / "tasks.db", durable=True)
        self.wake = asyncio.Event()
        self.stopping = False
        self.current = None

    def cleanup(self, task_id):
        try:
            (self.inputs / task_id).unlink(missing_ok=True)
        except OSError:
            log.exception("Deferred input cleanup for %s", task_id)

    async def recover(self):
        self.inputs.mkdir(parents=True, exist_ok=True)
        pending = await self.store.recover_queue()
        for path in self.inputs.iterdir():
            if path.name not in pending and re.fullmatch("[0-9a-f]{32}", path.name):
                self.cleanup(path.name)
        # This directory belongs exclusively to the locked single worker.
        for folder in self.scratch.glob("tmp*"):
            if folder.is_dir() and not folder.is_symlink():
                (folder / "decoded.wav").unlink(missing_ok=True)
                if not any(folder.iterdir()):
                    folder.rmdir()
        self.wake.set()

    async def submit(self, upload, include_words):
        key = uuid4().hex
        path = self.inputs / key
        try:
            await save_upload_file(upload, path, self.settings.max_upload_bytes)
            await asyncio.to_thread(_sync_input, path)
            row = await self.store.create_task(
                task_id=key,
                filename=upload.filename or "audio",
                language_requested=None,
                context="",
                return_timestamps=True,
                include_words=include_words,
                webhook_url=None,
            )
        except Exception:
            self.cleanup(key)
            raise
        finally:
            # Even if the HTTP client leaves during commit, pick up any committed row.
            self.wake.set()
        return row

    async def get(self, key):
        row = await self.store.get_task(key)
        if row is None:
            raise HTTPException(404, "Task not found")
        return row

    async def cancel(self, key):
        if await self.store.request_cancel(key) and self.current != key:
            await self.store.cancel_task(key)
            self.cleanup(key)
        return await self.get(key)

    async def _process(self, row, worker, executor):
        key = row["task_id"]
        loop = asyncio.get_running_loop()

        def progress(done, total, seconds):
            update = self.store.update_status(
                key,
                status="processing",
                completed_chunks=done,
                total_chunks=total,
                duration_sec=seconds,
                progress=done / total,
            )
            if (
                not asyncio.run_coroutine_threadsafe(update, loop).result()
                or self.stopping
            ):
                raise _Interrupted

        if not await self.store.update_status(key, status="decoding"):
            await self.store.cancel_task(key)
            self.cleanup(key)
            return
        try:
            result = await loop.run_in_executor(
                executor,
                partial(
                    transcribe_file,
                    worker,
                    self.inputs / key,
                    settings=self.settings,
                    include_words=row["include_words"],
                    batch_size=8,
                    progress=progress,
                ),
            )
        except _Interrupted:
            if self.stopping:
                return  # recover_queue will resume or finalize cancellation.
            await self.store.cancel_task(key)
        except Exception as exc:
            log.exception("Transcription failed for %s", key)
            if not await self.store.fail_task(
                key, f"{type(exc).__name__}: {str(exc)[:512]}", active_only=True
            ):
                await self.store.cancel_task(key)
        else:
            if not await self.store.complete_task(key, result):
                await self.store.cancel_task(key)
        self.cleanup(key)

    async def run(self, worker, executor):
        while not self.stopping:
            self.wake.clear()
            row = await self.store.next_queued()
            if row is None:
                await self.wake.wait()
                continue
            self.current = row["task_id"]
            try:
                await self._process(row, worker, executor)
            finally:
                self.current = None


def create_app(load_worker, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    queue = FileQueue(settings)

    @asynccontextmanager
    async def lifespan(app):
        queue.root.mkdir(parents=True, exist_ok=True)
        with (
            FileLock(queue.root / "owner.lock", timeout=0),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            await queue.store.start()
            try:
                await queue.recover()
                worker = await asyncio.get_running_loop().run_in_executor(
                    pool, load_worker
                )
                task = asyncio.create_task(queue.run(worker, pool))
                app.state.consumer = task
                try:
                    yield
                finally:
                    queue.stopping = True
                    queue.wake.set()
                    await task
            finally:
                await queue.store.close()

    app = FastAPI(
        lifespan=lifespan,
        dependencies=[Depends(verify_api_key)],
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health")
    async def health():
        if app.state.consumer.done():
            raise HTTPException(503, "Worker unavailable")
        return {
            "status": "ok",
            "readiness": True,
            "model": settings.served_model_name,
            "backend": "amd",
            "busy": queue.current is not None,
        }

    @app.post("/v1/asr/tasks", status_code=202, response_model=TaskStatusSchema)
    async def submit(
        file: UploadFile = File(...),
        include_words: bool = Form(False),
        return_timestamps: bool = Form(True),
        language: str | None = Form(None),
    ):
        await health()
        if language or not return_timestamps:
            raise HTTPException(
                422,
                "AMD uses automatic language detection and always returns timestamps",
            )
        return await queue.submit(file, include_words)

    @app.get("/v1/asr/tasks/{task_id}", response_model=TaskStatusSchema)
    async def get_task(task_id: str):
        return await queue.get(task_id)

    @app.post(
        "/v1/asr/tasks/{task_id}/cancel",
        status_code=202,
        response_model=TaskStatusSchema,
    )
    async def cancel(task_id: str):
        return await queue.cancel(task_id)

    @app.delete("/v1/asr/tasks/{task_id}")
    async def delete(task_id: str):
        row = await queue.get(task_id)
        if row["status"] not in TERMINAL:
            raise HTTPException(409, "Cancel the task before deleting it")
        await queue.store.delete_task(task_id)
        queue.cleanup(task_id)
        return {"deleted": True, "task_id": task_id}

    return app
