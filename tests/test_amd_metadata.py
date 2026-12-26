import hashlib
import json
import sqlite3
import time

import pytest
from test_amd_service import ROUTE, answer, connect, submit, wait

from app.amd import metadata, models, service
from app.config import Settings
from app.store import TaskStore


def test_per_weight_identity(tmp_path, monkeypatch):
    pins = {}
    for k in ("asr", "fa"):
        (tmp_path / k).mkdir()
        (tmp_path / k / "model.safetensors").write_bytes(k.encode())
        pins[k] = (k, "version", hashlib.sha256(k.encode()).hexdigest())
    monkeypatch.setattr(models, "PINS", pins)

    def inspect():
        return models.identify(tmp_path, models.snapshot(tmp_path))

    assert inspect()["aligner_revision"] == inspect()["model_revision"] == "version"
    (tmp_path / "asr/model.safetensors").write_bytes(b"new")
    assert inspect() == {"aligner": "Qwen/fa", "aligner_revision": "version"}
    (tmp_path / "fa/adapter_config.json").touch()
    assert not inspect()


def test_file_counts_omit_unobserved():
    batch = dict(
        speech_clips=3,
        dual_align_clips=1,
        dual_align_fallbacks=1,
        dual_align_skipped=1,
        generation_retries=2,
        oom_retries=1,
        peak_gib=7.0,
        asr_batches=[2, 1],
        wall_s=2,
    )
    data = metadata.file_stats([(batch, 3), ({**batch, "peak_gib": 4}, 3)])
    assert data["execution"] == dict(
        generation_retries=4,
        oom_retries=2,
        peak_gib=7,
        asr_batches=[2, 1, 2, 1],
        wall_s=4,
    )
    assert data["accepted"] == dict(
        speech_clips=6, dual_align_clips=2, dual_align_fallbacks=2, dual_align_skipped=2
    )
    assert metadata.file_stats([(batch, 3), ({}, 0)]) == {}
    assert "accepted" not in metadata.file_stats([(batch, 4)])


@pytest.fixture
def cfg(tmp_path):
    return Settings(
        _env_file=None, data_dir=tmp_path, api_keys="sample", engine_version="one"
    )


def test_bad_result_then_restart(cfg, monkeypatch):
    def transcribe(worker, path, settings, **kw):
        result = answer("ok")
        result.update(
            engine_version=settings.engine_version,
            parameters={"api_key": "private", "sample_rate": 16000, "dtype": object()},
            inference_stats={
                "execution": {"oom_retries": "0", "generation_retries": 2}
            },
        )
        if path.read_bytes() == b"bad":
            result["segments"][0]["end"] = float("nan")
        return result

    monkeypatch.setattr(service, "transcribe_file", transcribe)
    with connect(cfg) as c:
        wait(c, submit(c, b"bad"), "failed")
        key = submit(c)
        row = wait(c, key, "completed")
        r = row["result"]
        assert r["parameters"] == {"sample_rate": 16000}
        assert r["inference_stats"] == {"execution": {"generation_retries": 2}}
        with sqlite3.connect(cfg.data_dir / "amd/tasks.db") as db:
            assert (
                json.loads(
                    db.execute(
                        "select result_json from tasks where task_id=?", (key,)
                    ).fetchone()[0]
                )
                == r
            )
    with connect(cfg.model_copy(update={"engine_version": "two"})) as c:
        assert c.get(f"{ROUTE}/{key}").json() == row
        assert wait(c, submit(c), "completed")["result"]["engine_version"] == "two"


@pytest.mark.parametrize("committed", [True, False])
def test_unconfirmed_completion(cfg, monkeypatch, committed):
    attempts = []
    calls = []

    def execute(*a, **kw):
        calls.append(1)
        return answer("ok")

    original = TaskStore.complete_task

    async def fail(store, key, r):
        attempts.append(key)
        if len(attempts) == 1:
            if committed:
                await original(store, key, r)
            raise sqlite3.OperationalError("unconfirmed")
        return await original(store, key, r)

    monkeypatch.setattr(service, "transcribe_file", execute)
    monkeypatch.setattr(TaskStore, "complete_task", fail)
    with connect(cfg) as c:
        key = submit(c)
        for _ in range(100):
            if c.get("/health").status_code == 503:
                break
            time.sleep(0.005)
        assert (cfg.data_dir / "amd/inputs" / key).exists()
        assert c.get("/health").status_code == 503
        assert wait(c, key, "completed")["result"]["text"] == "ok"
        assert calls == [1] and len(attempts) == (1 if committed else 2)


def test_word_checks():
    w = dict(text="USA", start=0, end=0.5)
    data = dict(
        answer("U.S.A."),
        words=[w],
        segments=[
            dict(id=i, text=t + ".", start=0, end=0.5, words=[w])
            for i, t in enumerate("USA")
        ],
    )
    with pytest.raises(ValueError,match="ownership"):
        metadata.checked_result(data, True)
    data["words"] = [dict(w, text="xyz")]
    with pytest.raises(ValueError):
        metadata.checked_result(data, True)
    with pytest.raises(ValueError):
        metadata.checked_result(data, False)


def test_db_outage_pauses_fifo(cfg, monkeypatch):
    import threading

    release = threading.Event()
    entered = threading.Event()
    restored = threading.Event()
    outage = threading.Event()
    seen = []

    def transcribe(worker, path, **kw):
        seen.append(path.read_text())
        entered.set()
        assert release.wait(5)
        return answer("ok")

    save = TaskStore.complete_task

    async def unavailable(store, key, r):
        if not restored.is_set():
            outage.set()
            raise sqlite3.OperationalError("database unavailable")
        return await save(store, key, r)

    monkeypatch.setattr(service, "transcribe_file", transcribe)
    monkeypatch.setattr(TaskStore, "complete_task", unavailable)
    with connect(cfg) as c:
        try:
            first = submit(c, b"first")
            assert entered.wait(3)
            second = submit(c, b"second")
            release.set()
            assert outage.wait(3)
            time.sleep(0.55)
            assert c.get("/health").status_code == 503
            assert (
                c.post(ROUTE, files={"file": ("unavailable.wav", b"extra")}).status_code
                == 503
            )
            assert (cfg.data_dir / "amd/inputs" / first).exists()
            assert seen == ["first"]
        finally:
            release.set()
            restored.set()
        wait(c, first, "completed")
        wait(c, second, "completed")
        assert seen == ["first", "second"] and c.get("/health").status_code == 200


def test_acknowledgement_lost_on_create(cfg, monkeypatch):
    original = TaskStore.create_task

    async def lost(store, **kwargs):
        await original(store, **kwargs)
        raise sqlite3.OperationalError("ack lost")

    monkeypatch.setattr(TaskStore, "create_task", lost)
    monkeypatch.setattr(
        service, "transcribe_file", lambda worker, path, **kw: answer(path.read_text())
    )
    with connect(cfg) as c:
        assert wait(c, submit(c), "completed")["result"]["text"] == "audio"
