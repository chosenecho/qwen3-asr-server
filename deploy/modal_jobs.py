"""Authenticated async Modal endpoint for the standalone Pipeline CLI."""

import os
import time

import modal

from deploy.modal_app import API_SECRET_NAME, GPU_OPTIONS, SERVER_PORT, start_runtime

NAME = os.getenv("ASR_JOBS_APP", "qwen3-asr-jobs")
LABEL = os.getenv("ASR_JOBS_LABEL", NAME)
app = modal.App(NAME)
cache = modal.Volume.from_name(NAME + "-cache", create_if_missing=True)
jobs = modal.Dict.from_name(NAME + "-tasks-v2", create_if_missing=True)
parts = modal.Dict.from_name(NAME + "-parts-v2", create_if_missing=True)
options = dict(
    GPU_OPTIONS, timeout=7200, volumes={**GPU_OPTIONS["volumes"], "/cache": cache}
)


@app.cls(**options)
class Worker:
    @modal.enter(snap=True)
    def start(self):
        start_runtime(self, cache, 28800)

    @modal.method()
    def recognize(self, data, suffix, language, allow_partial_alignment=False):
        import httpx

        fields = {"include_words": "true", "return_timestamps": "true"}
        if allow_partial_alignment:
            fields["allow_partial_alignment"] = "true"
        if language:
            fields["language"] = language
        with httpx.Client(timeout=6900, trust_env=False) as client:
            response = client.post(
                f"http://127.0.0.1:{SERVER_PORT}/v1/asr/transcribe",
                headers={"Authorization": "Bearer " + self.key},
                files={"file": ("audio" + suffix, data, "application/octet-stream")},
                data=fields,
            )
            response.raise_for_status()
            return time.time(), response.content

    @modal.exit()
    def stop(self):
        self._proc.terminate()


edge = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]")
    .env(
        {
            "ASR_JOBS_APP": NAME,
            "ASR_JOBS_LABEL": LABEL,
            "ASR_JOBS_LANGUAGE": os.getenv("ASR_JOBS_LANGUAGE", ""),
        }
    )
)


@app.function(
    image=edge,
    secrets=[modal.Secret.from_name(API_SECRET_NAME)],
    timeout=900,
    max_containers=2,
    scaledown_window=30,
    memory=4096,
)
@modal.asgi_app(requires_proxy_auth=True, label=LABEL)
def gateway():
    import asyncio
    import hashlib
    import hmac
    import json
    import re
    from fastapi import FastAPI, HTTPException, Header, Depends, Request
    from fastapi.responses import Response

    secret = next(
        os.getenv(k)
        for k in ("API_KEYS", "SGLANG_API_KEY", "QWEN_API_KEY", "API_KEY")
        if os.getenv(k)
    )

    def authorize(authorization: str = Header("")):
        if not any(
            hmac.compare_digest(authorization, "Bearer " + k.strip())
            for k in secret.split(",")
            if k.strip()
        ):
            raise HTTPException(401)

    web = FastAPI(
        dependencies=[Depends(authorize)],
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @web.get("/health")
    def health():
        return {
            "status": "ok",
            "readiness": True,
            "backend": "modal",
            "api_version": "5.2",
            "capabilities": {"chunk_upload_v1": True, "partial_alignment": True},
        }

    @web.put("/parts/{upload}/{digest}")
    async def put(upload: str, digest: str, request: Request):
        data = await request.body()
        if (
            not re.fullmatch("[0-9a-f]{32}", upload)
            or not 0 < len(data) <= 1048576
            or hashlib.sha256(data).hexdigest() != digest
        ):
            raise HTTPException(400)
        await parts.put.aio((upload, digest), data)
        return {"ok": True}

    @web.post("/assemble/{upload}")
    async def assemble(
        upload: str,
        digests: list[str],
        suffix: str,
        sha256: str,
        allow_partial_alignment: bool = False,
    ):
        if (
            not re.fullmatch("[0-9a-f]{32}", upload)
            or not 0 < len(digests) <= 500
            or not re.fullmatch(r"\.[a-z0-9]{1,12}", suffix)
        ):
            raise HTTPException(400)
        data = bytearray()
        for i in range(0, len(digests), 8):
            bodies = await asyncio.gather(
                *(parts.get.aio((upload, d)) for d in digests[i : i + 8])
            )
            if not all(bodies):
                raise HTTPException(409)
            for body in bodies:
                data.extend(body)
        if hashlib.sha256(data).hexdigest() != sha256:
            raise HTTPException(400)
        call = await Worker().recognize.spawn.aio(
            bytes(data), suffix, os.getenv("ASR_JOBS_LANGUAGE"), allow_partial_alignment
        )
        await jobs.put.aio(upload, (call.object_id, allow_partial_alignment))
        for i in range(0, len(digests), 8):
            await asyncio.gather(
                *(parts.pop.aio((upload, d), None) for d in digests[i : i + 8]),
                return_exceptions=True,
            )
        return {"task_id": upload, "allow_partial_alignment": allow_partial_alignment}

    def lookup(key):
        entry = jobs.get(key)
        if not entry:
            raise HTTPException(404)
        # Old in-flight calls predate negotiation.
        return (entry, False) if isinstance(entry, str) else entry

    @web.get("/v1/asr/tasks/{key}")
    def result(key: str):
        call, requested = lookup(key)
        try:
            completed, raw = modal.FunctionCall.from_id(call).get(timeout=0)
        except TimeoutError:
            return {"task_id": key, "status": "processing"}
        except Exception as exc:
            return {"task_id": key, "status": "failed", "error": type(exc).__name__}
        payload = json.loads(raw)
        envelope = dict(
            task_id=key,
            status="completed",
            completed_at=completed,
            include_words=True,
            return_timestamps=True,
            progress=1,
            allow_partial_alignment=requested,
        )
        if "audio_clock" in payload:
            count = len(payload["audio_clock"]["chunk_ends"])
            envelope.update(total_chunks=count, completed_chunks=count)
        prefix = json.dumps(envelope).encode()[:-1] + b',"result":'
        return Response(prefix + raw + b"}", media_type="application/json")

    @web.post("/v1/asr/tasks/{key}/cancel")
    def cancel(key: str):
        call, _ = lookup(key)
        modal.FunctionCall.from_id(call).cancel()
        return {"task_id": key, "status": "cancelled"}

    @web.delete("/v1/asr/tasks/{key}")
    def cleanup(key: str):
        jobs.pop(key, None)
        return {"status": "deleted"}

    return web
