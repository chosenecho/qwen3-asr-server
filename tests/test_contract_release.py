"""Release gates for optional M5 fields, before and after persistence."""

import json
import sqlite3

import pytest
from test_amd_service import ROUTE, answer, connect, submit, wait

from app.amd import metadata, service
from app.config import Settings


def clock():
    return dict(
        sample_rate=16000,
        frames=16000,
        chunk_ends=[8000, 16000],
        end_adjustments=[dict(chunk=1, word=0, local_end_sec=0.52)],
    )


@pytest.mark.parametrize(
    "extension", [{}, {"audio_clock": None}, {"audio_clock": "wrong"}]
)
def test_clock_is_optional(extension):
    data = metadata.checked_result({**answer("ok"), **extension}, False)
    assert data["text"] == "ok" and data.get("audio_clock") is None


@pytest.mark.parametrize(
    "change",
    [
        dict(chunk_ends=[8000, 8000, 16000]),
        dict(frames=12000),
        dict(end_adjustments=[dict(chunk=0, word=0, local_end_sec=0.55)]),
        dict(end_adjustments=[dict(chunk=2, word=0, local_end_sec=0.51)]),
    ],
)
def test_contradictory_clock_cannot_be_published(change):
    with pytest.raises(ValueError):
        metadata.checked_result(
            dict(answer("ok"), audio_clock={**clock(), **change}), False
        )


def test_release_roundtrip_and_bad_task_isolation(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, data_dir=tmp_path, api_keys="sample")
    extras = dict(
        api_version="5.1",
        capabilities=metadata.capabilities(),
        audio_clock=clock(),
        aligner="Qwen/FA",
        aligner_revision="fa",
        model_revision="asr",
        engine_version="release",
        parameters=dict(do_sample=False, dual_alignment=True, sample_rate=16000),
        inference_stats=dict(
            execution=dict(
                oom_retries=0,
                generation_retries=0,
                peak_gib=6.3,
                wall_s=1.5,
                asr_batches=[1],
                align_batches=[1],
            ),
            accepted=dict(
                speech_clips=1,
                dual_align_clips=1,
                dual_align_fallbacks=0,
                dual_align_skipped=0,
            ),
        ),
    )
    calls = []

    def run(worker, path, **kwargs):
        calls.append(path.name)
        data = {**answer("ok"), **extras}
        if path.read_bytes() == b"bad":
            data.update(audio_clock=["invalid"], duration_sec="1.0")
        return data

    monkeypatch.setattr(service, "transcribe_file", run)
    with connect(settings) as client:
        failed = wait(client, submit(client, b"bad"), "failed")
        assert not failed.get("result")
        task = submit(client)
        saved = wait(client, task, "completed")
        for key, value in extras.items():
            assert saved["result"][key] == value
    with sqlite3.connect(tmp_path / "amd/tasks.db") as db:
        row = db.execute(
            "SELECT result_json,completed_at FROM tasks WHERE task_id=?", (task,)
        ).fetchone()
        assert json.loads(row[0]) == saved["result"] and row[1] == saved["completed_at"]
    with connect(settings.model_copy(update={"engine_version": "other"})) as client:
        assert client.get(f"{ROUTE}/{task}").json() == saved
        assert len(calls) == 2
