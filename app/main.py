"""FastAPI application for Qwen3-ASR-1.7B + ForcedAligner long-audio API."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse, PlainTextResponse

from app.alignment import format_srt, format_vtt
from app.auth import verify_api_key
from app.config import Settings, get_settings
from app.dispatcher import DualGPUDispatcher
from app.jobs import JobCoordinator
from app.schemas import (
    HealthResponseSchema,
    OpenAIModelItem,
    OpenAIModelListResponse,
    TaskStatusSchema,
    TranscriptionResultSchema,
    to_openai_verbose_json,
)
from app.store import TaskStore


def _validate_webhook_url(webhook_url: Optional[str]) -> Optional[str]:
    """Validate optional webhook URL and block non-HTTP(S) or private/loopback targets."""
    if not webhook_url or not webhook_url.strip():
        return None
    url = webhook_url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="webhook_url must be a valid http(s) URL.")
    host = parsed.hostname
    if host.lower() in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="webhook_url cannot target loopback addresses.")
    try:
        for info in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80)):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="webhook_url cannot target private or internal network addresses.",
                )
    except HTTPException:
        raise
    except OSError:
        pass
    return url


def create_app(settings_override: Optional[Settings] = None) -> FastAPI:
    settings = settings_override or get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = TaskStore(settings.db_path)
        dispatcher = DualGPUDispatcher(settings=settings)
        jobs = JobCoordinator(settings, store, dispatcher)
        try:
            await store.start()
            await dispatcher.start()
            await jobs.start()
            app.state.settings = settings
            app.state.store = store
            app.state.dispatcher = dispatcher
            app.state.jobs = jobs
            yield
        finally:
            try:
                await jobs.stop()
            finally:
                try:
                    await dispatcher.stop()
                finally:
                    await store.close()

    app = FastAPI(
        title="Qwen3-ASR-1.7B API Service",
        description="FastAPI service for Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B long-audio transcription.",
        version="1.0.0",
        lifespan=lifespan,
    )

    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings_override

    def _get_dispatcher(request: Request) -> DualGPUDispatcher:
        return request.app.state.dispatcher

    def _get_store(request: Request) -> TaskStore:
        return request.app.state.store

    def _get_jobs(request: Request) -> JobCoordinator:
        return request.app.state.jobs

    @app.get("/health", response_model=HealthResponseSchema, tags=["System"])
    async def health_check(
        request: Request,
        response: Response,
        dispatcher: DualGPUDispatcher = Depends(_get_dispatcher),
    ) -> Dict[str, Any]:
        info = dispatcher.health_info()
        info["active_background_jobs"] = request.app.state.jobs.active_background_jobs
        if info["status"] != "ok":
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return info

    @app.get(
        "/v1/models",
        response_model=OpenAIModelListResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["OpenAI Compatible"],
    )
    async def list_models() -> OpenAIModelListResponse:
        return OpenAIModelListResponse(data=[OpenAIModelItem(id=settings.served_model_name)])

    @app.post(
        "/v1/asr/tasks",
        response_model=TaskStatusSchema,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(verify_api_key)],
        tags=["Long-Audio Async Tasks"],
    )
    async def create_transcription_task(
        file: UploadFile = File(...),
        language: Optional[str] = Form(default=None),
        context: str = Form(default=""),
        return_timestamps: bool = Form(default=True),
        include_words: bool = Form(default=True),
        webhook_url: Optional[str] = Form(default=None),
        jobs: JobCoordinator = Depends(_get_jobs),
    ) -> Dict[str, Any]:
        clean_webhook = await asyncio.to_thread(_validate_webhook_url, webhook_url)
        return await jobs.submit(
            file,
            language=language,
            context=context,
            return_timestamps=return_timestamps,
            include_words=include_words,
            webhook_url=clean_webhook,
        )

    @app.get(
        "/v1/asr/tasks",
        response_model=List[TaskStatusSchema],
        dependencies=[Depends(verify_api_key)],
        tags=["Long-Audio Async Tasks"],
    )
    async def list_tasks(
        limit: int = Query(default=50, ge=1, le=200),
        task_status: Optional[str] = Query(default=None, alias="status"),
        store: TaskStore = Depends(_get_store),
    ) -> List[Dict[str, Any]]:
        return await store.list_tasks(limit=limit, status=task_status)

    @app.get(
        "/v1/asr/tasks/{task_id}",
        response_model=TaskStatusSchema,
        dependencies=[Depends(verify_api_key)],
        tags=["Long-Audio Async Tasks"],
    )
    async def get_task(task_id: str, store: TaskStore = Depends(_get_store)) -> Dict[str, Any]:
        task = await store.get_task(task_id)
        if not task:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
        return task

    @app.get(
        "/v1/asr/tasks/{task_id}/subtitle",
        dependencies=[Depends(verify_api_key)],
        tags=["Long-Audio Async Tasks"],
    )
    async def get_task_subtitle(
        task_id: str,
        format: Literal["srt", "vtt"] = Query(default="srt"),
        store: TaskStore = Depends(_get_store),
    ) -> PlainTextResponse:
        task = await store.get_task(task_id)
        if not task:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
        if task["status"] != "completed" or not task.get("result"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Task is not completed yet (status={task['status']}).",
            )
        segments = task["result"].get("segments", [])
        if format == "vtt":
            return PlainTextResponse(content=format_vtt(segments), media_type="text/vtt; charset=utf-8")
        return PlainTextResponse(content=format_srt(segments), media_type="application/x-subrip; charset=utf-8")

    @app.delete(
        "/v1/asr/tasks/{task_id}",
        dependencies=[Depends(verify_api_key)],
        tags=["Long-Audio Async Tasks"],
    )
    async def delete_task(task_id: str, store: TaskStore = Depends(_get_store)) -> Dict[str, Any]:
        task = await store.get_task(task_id)
        if not task:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
        if task["status"] in ("queued", "decoding", "processing", "cancelling"):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Cannot delete a task while it is still running.")
        await store.delete_task(task_id)
        return {"deleted": True, "task_id": task_id}

    @app.post(
        "/v1/asr/tasks/{task_id}/cancel",
        response_model=TaskStatusSchema,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(verify_api_key)],
        tags=["Long-Audio Async Tasks"],
    )
    async def cancel_task(task_id: str, jobs: JobCoordinator = Depends(_get_jobs)) -> Dict[str, Any]:
        return await jobs.cancel(task_id)

    @app.post(
        "/v1/asr/transcribe",
        response_model=TranscriptionResultSchema,
        dependencies=[Depends(verify_api_key)],
        tags=["Synchronous ASR"],
    )
    async def transcribe_sync(
        file: UploadFile = File(...),
        language: Optional[str] = Form(default=None),
        context: str = Form(default=""),
        return_timestamps: bool = Form(default=True),
        include_words: bool = Form(default=True),
        allow_partial_alignment: bool = Form(default=False),
        response_format: Literal["json", "text", "srt", "vtt"] = Form(default="json"),
        jobs: JobCoordinator = Depends(_get_jobs),
    ) -> Response:
        if allow_partial_alignment and not (return_timestamps and include_words and response_format == "json"):
            await file.close()
            raise HTTPException(400, "Partial alignment requires JSON with word timestamps")
        result = await jobs.transcribe(
            file,
            language=language,
            context=context,
            return_timestamps=return_timestamps,
            include_words=include_words,
            allow_partial_alignment=allow_partial_alignment,
        )
        if response_format == "text":
            return PlainTextResponse(result["text"])
        if response_format == "srt":
            return PlainTextResponse(format_srt(result["segments"]), media_type="application/x-subrip; charset=utf-8")
        if response_format == "vtt":
            return PlainTextResponse(format_vtt(result["segments"]), media_type="text/vtt; charset=utf-8")
        return JSONResponse(content=result)

    @app.post(
        "/v1/audio/transcriptions",
        dependencies=[Depends(verify_api_key)],
        tags=["OpenAI Compatible"],
    )
    async def openai_audio_transcriptions(
        file: UploadFile = File(...),
        model: str = Form(default="qwen3-asr-1.7b"),
        language: Optional[str] = Form(default=None),
        prompt: str = Form(default=""),
        response_format: Literal["json", "text", "srt", "vtt", "verbose_json"] = Form(default="json"),
        timestamp_granularities: Optional[List[str]] = Form(default=None, alias="timestamp_granularities[]"),
        jobs: JobCoordinator = Depends(_get_jobs),
    ) -> Response:
        del model
        granularities = set(timestamp_granularities or [])
        need_ts = response_format in ("srt", "vtt", "verbose_json") or bool(granularities)
        need_words = ("word" in granularities) or (response_format == "verbose_json" and not granularities)
        result = await jobs.transcribe(
            file,
            language=language,
            context=prompt,
            return_timestamps=need_ts,
            include_words=need_words,
        )
        if response_format == "text":
            return PlainTextResponse(result["text"])
        if response_format == "srt":
            return PlainTextResponse(format_srt(result["segments"]), media_type="application/x-subrip; charset=utf-8")
        if response_format == "vtt":
            return PlainTextResponse(format_vtt(result["segments"]), media_type="text/vtt; charset=utf-8")
        if response_format == "verbose_json":
            return JSONResponse(content=to_openai_verbose_json(result, include_words=need_words))
        return JSONResponse(content={"text": result["text"]})

    return app


app = create_app()
