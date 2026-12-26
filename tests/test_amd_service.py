"""Single-owner, real HTTP handlers and SQLite. GPU work is deterministic here."""

import asyncio
from io import BytesIO
import threading
import time
from uuid import uuid4

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from filelock import Timeout

from app.amd import service
from app.amd.recovery import GenerationLimit, split_retry
from app.amd.language import Transcript
from app.config import Settings
from app.store import TaskStore

ROUTE = "/v1/asr/tasks"


@pytest.fixture
def cfg(tmp_path):
    return Settings(
        _env_file=None, data_dir=tmp_path, api_keys="sample", max_upload_size_mb=1
    )


def submit(client, data=b"audio"):
    response = client.post(ROUTE, files={"file": ("test.wav", data)})
    assert response.status_code == 202, response.text
    return response.json()["task_id"]


def wait(client, key, status):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        row = client.get(f"{ROUTE}/{key}").json()
        if row["status"] == status:
            return row
        time.sleep(0.01)
    pytest.fail(str(row))


def connect(cfg, load=lambda: object()):
    return TestClient(
        service.create_app(load, cfg), headers={"Authorization": "Bearer sample"}
    )


def answer(text):
    return dict(
        text=text,
        model="test",
        language="unknown",
        duration_sec=1,
        processing_time_sec=1,
        rtf=1,
        segments=[dict(id=0, start=0, end=1, text=text)] if text else [],
    )


def test_auth_limits_lock_and_cleanup(cfg):
    with connect(cfg) as c:
        assert c.get("/health").json()["readiness"]
        assert c.get("/health", headers={"Authorization": "bad"}).status_code == 401
        assert c.get(ROUTE + "/missing").status_code == 404
        assert c.post(ROUTE, files={"file": ("empty", b"")}).status_code == 400
        assert (
            c.post(ROUTE, files={"file": ("large", b"x" * (1024**2 + 1))}).status_code
            == 413
        )
        assert (
            c.post(
                ROUTE, files={"file": ("x", b"x")}, data={"language": "en"}
            ).status_code
            == 422
        )
        with pytest.raises(Timeout):
            with connect(cfg):
                pass
    assert not list((cfg.data_dir / "amd/inputs").iterdir())


def test_fifo_progress_cancel_isolation_and_delete(cfg, monkeypatch):
    calls = []
    thread = []
    gate = threading.Event()

    def load():
        thread.append(threading.get_ident())
        return object()

    def run(worker, path, *, progress, **kwargs):
        assert thread == [threading.get_ident()]
        name = path.read_text()
        calls.append(name)
        progress(1, 2, 1)
        if name == "first":
            assert gate.wait(5)
            progress(2, 3, 1)
            pytest.fail("cancelled work continued")
        if name == "bad":
            raise ValueError("bad input")
        return answer(name)

    monkeypatch.setattr(service, "transcribe_file", run)
    with connect(cfg, load) as c:
        a, b, d, e = [
            submit(c, name) for name in [b"first", b"queued", b"bad", b"last"]
        ]
        try:
            assert wait(c, a, "processing")["progress"] == 0.5
            assert c.delete(f"{ROUTE}/{a}").status_code == 409
            assert c.post(f"{ROUTE}/{b}/cancel").json()["status"] == "cancelled"
            assert c.post(f"{ROUTE}/{a}/cancel").json()["status"] == "cancelling"
        finally:
            gate.set()
        assert wait(c, a, "cancelled")["result"] is None
        assert "bad input" in wait(c, d, "failed")["error"]
        assert wait(c, e, "completed")["result"]["text"] == "last"
        assert calls == ["first", "bad", "last"]
        assert c.post(f"{ROUTE}/{e}/cancel").json()["status"] == "completed"
        assert c.delete(f"{ROUTE}/{e}").status_code == 200
        assert c.get(f"{ROUTE}/{e}").status_code == 404
    assert not list((cfg.data_dir / "amd/inputs").iterdir())


def test_restart_recovers_only_unfinished_files(cfg, monkeypatch):
    root = cfg.data_dir / "amd"
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    ids = [uuid4().hex for _ in range(6)]

    async def seed():
        store = TaskStore(root / "tasks.db")
        await store.start()
        for key in ids:
            await store.create_task(
                task_id=key,
                filename="file",
                language_requested=None,
                context="",
                return_timestamps=True,
                include_words=False,
                webhook_url=None,
            )
            (inputs / key).write_text(key)
        await store.update_status(ids[0], status="processing", progress=0.7)
        await store.update_status(ids[1], status="decoding")
        await store.complete_task(ids[3], answer("preserved"))
        await store.request_cancel(ids[4])
        (inputs / ids[5]).unlink()
        await store.close()

    asyncio.run(seed())
    (inputs / uuid4().hex).write_text("orphan")
    tmp = root / "scratch/tmpabc"
    tmp.mkdir(parents=True)
    (tmp / "decoded.wav").write_bytes(b"interrupted")
    calls = []

    def resume(worker, path, **kw):
        calls.append(path.read_text())
        return dict(answer(path.name), engine_version=kw["settings"].engine_version)

    monkeypatch.setattr(service, "transcribe_file", resume)
    for _ in range(2):
        with connect(cfg.model_copy(update={"engine_version": "new-build"})) as c:
            for key in ids[:3]:
                assert (
                    wait(c, key, "completed")["result"]["engine_version"] == "new-build"
                )
                assert wait(c, key, "completed")["result"]["text"] == key
            assert wait(c, ids[3], "completed")["result"]["text"] == "preserved"
            assert "engine_version" not in wait(c, ids[3], "completed")["result"]
            assert wait(c, ids[4], "cancelled")["result"] is None
            assert wait(c, ids[5], "failed")["error"]
    assert calls == ids[:3]
    assert not list(inputs.iterdir()) and not tmp.exists()


def test_real_decoder_and_serialized_results(cfg):
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required")

    class Stub:
        def transcribe(self, clips, allow_silence):
            assert len(clips) == 1 and len(clips[0]) == 16000
            return [("one.", [dict(text="one", start_time=0.1, end_time=0.9)])], {
                "clip_languages": [("en",)]
            }

    buf = BytesIO()
    sf.write(buf, np.zeros(16000), 16000, format="WAV")
    with connect(cfg, Stub) as c:
        key = submit(c, buf.getvalue())
        row = wait(c, key, "completed")
        assert row["total_chunks"] == row["completed_chunks"] == 1
        assert row["progress"] == 1
        assert row["result"]["segments"][0]["text"] == "one."
        assert row["result"]["language"] == "en"
        assert row["result"].get("words") is None


def test_retry_recognizes_only_truncated_parts():
    audio = np.arange(16000 * 10, dtype=np.float32)
    calls = []

    def recognize(parts):
        calls.append(parts)
        if len(calls) == 1:
            raise GenerationLimit([1], ["keep", "discard"])
        return ["second", "third"]

    assert split_retry(audio, recognize) == "keep second third"
    np.testing.assert_array_equal(np.concatenate(calls[0]), audio)
    np.testing.assert_array_equal(np.concatenate(calls[1]), calls[0][1])
    with pytest.raises(ValueError, match="short audio"):
        split_retry(audio[:100], recognize)


def test_language_only_from_accepted_leaves():
    calls = iter(
        [
            GenerationLimit(
                [1], [Transcript("甲", ("zh",)), Transcript("bad", ("de",))]
            ),
            GenerationLimit(
                [0], [Transcript("draft", ("fr",)), Transcript("end", ("en",))]
            ),
            [Transcript("乙", ("zh",)), Transcript("  ", ("de",))],
        ]
    )

    def recognize(parts):
        result = next(calls)
        if isinstance(result, GenerationLimit):
            raise result
        return result

    assert split_retry(np.zeros(16000 * 30), recognize) == Transcript(
        "甲 乙 end", ("zh", "zh", "en")
    )
