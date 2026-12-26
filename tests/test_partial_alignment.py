"""S5: strict requests stay strict. Only verified clip overflow can be isolated."""

import copy
import json
import sqlite3
from types import SimpleNamespace

import pytest
from test_amd_service import ROUTE, cfg, connect, wait  # noqa: F401

from app.amd import long_audio, metadata
from app.amd.timing import AlignmentFailure, primary_result

GAP = AlignmentFailure.OUT_OF_BOUNDS


def word(a, b):
    return {"text": "字", "start_time": a, "end_time": b}


@pytest.mark.parametrize(
    "words",
    [
        [word(0, 1.041)],
        [word(0, 1.001), word(1, 1.01)],
        [word(1.001, 1.01)],
        [word(28, 28.16)] * 21,
    ],
)
def test_only_opted_in_overflow(words):
    assert primary_result(words, 1, True) is GAP
    with pytest.raises(ValueError):
        primary_result(words, 1, False)
    exact = [word(0, 1.04)]
    assert primary_result(exact, 1, True) == exact


@pytest.mark.parametrize(
    "words",
    [
        [],
        [word(-1, 5)],
        [word(2, 1)],
        [word(1, 3), word(0, 4)],
        [word(1, float("nan"))],
        [word(1, float("inf"))],
        [word(1, 3), dict(word(1, 4), text="")],
    ],
)
def test_corruption_is_not_local_overflow(words):
    with pytest.raises(ValueError):
        primary_result(words, 1, True)


def example():
    w = {"text": "好", "start": 0, "end": 0.5}
    return {
        "text": "好\n问",
        "words": [w],
        "model": "test",
        "language": "zh",
        "duration_sec": 1,
        "processing_time_sec": 1,
        "api_version": "5.2",
        "capabilities": metadata.capabilities(),
        "alignment_status": "partial",
        "audio_clock": {
            "sample_rate": 16000,
            "frames": 16000,
            "chunk_ends": [8000, 16000],
            "end_adjustments": [],
        },
        "segments": [
            dict(w, id=0, chunk=0, words=[w]),
            {
                "id": 1,
                "chunk": 1,
                "text": "问",
                "start": None,
                "end": None,
                "words": [],
                "alignment_error": GAP.value,
            },
        ],
    }


@pytest.mark.parametrize(
    "change",
    [
        {"chunk": 0},
        {"chunk": 2},
        {"chunk": True},
        {"words": None},
        {"alignment_error": None},
        {"alignment_error": "other"},
        {"start": 0},
        {"start": 0.5, "end": 1.0},
    ],
)
def test_malformed_gap(change):
    data = example()
    data["segments"][1].update(change)
    with pytest.raises(ValueError):
        metadata.checked_result(data, True, True, 2)


def test_completion_and_stats():
    data = example()
    with pytest.raises(ValueError):
        metadata.checked_result(data, True)
    for key in (
        "api_version",
        "capabilities",
        "alignment_status",
        "audio_clock",
        "words",
    ):
        bad = copy.deepcopy(data)
        del bad[key]
        with pytest.raises(ValueError):
            metadata.checked_result(bad, True, True, 2)
    stats = {
        "speech_clips": 1,
        "dual_align_clips": 1,
        "dual_align_fallbacks": 0,
        "dual_align_skipped": 0,
    }
    result = metadata.file_stats(
        [(stats, 1), (dict(stats, dual_align_clips=0, unaligned_clips=1), 1)]
    )
    assert result["accepted"] == dict(stats, speech_clips=2, unaligned_clips=1)
    data["inference_stats"] = result
    assert metadata.checked_result(data, True, True, 2)["segments"] == data["segments"]
    data["audio_clock"]["end_adjustments"] = [
        {"chunk": 1, "word": 0, "local_end_sec": 0.52}
    ]
    with pytest.raises(ValueError):
        metadata.checked_result(data, True, True, 2)


@pytest.mark.parametrize("form", [{}, {"allow_partial_alignment": "false"}])
def test_capability_does_not_opt_in_legacy_requests(cfg, monkeypatch, form):  # noqa: F811
    from app.amd import service

    def run(worker, path, *, allow_partial_alignment, progress, **kwargs):
        assert allow_partial_alignment is False
        progress(0, 1, 1)
        result = example()
        del result["alignment_status"]
        result["text"] = "好"
        result["segments"] = [dict(result["words"][0], id=0, words=result["words"])]
        result["audio_clock"]["chunk_ends"] = [16000]
        return result

    monkeypatch.setattr(service, "transcribe_file", run)
    with connect(cfg) as client:
        health = client.get("/health").json()
        assert health["api_version"] == "5.2"
        assert health["capabilities"]["partial_alignment"] is True
        response = client.post(
            ROUTE, files={"file": ("x", b"x")}, data={"include_words": "true", **form}
        )
        assert response.status_code == 202
        assert response.json()["allow_partial_alignment"] is False
        saved = wait(client, response.json()["task_id"], "completed")
        assert saved["allow_partial_alignment"] is False
        assert "alignment_status" not in saved["result"]
        assert "chunk" not in saved["result"]["segments"][0]
    with sqlite3.connect(cfg.data_dir / "amd/tasks.db") as db:
        [(flag, raw)] = db.execute(
            "SELECT allow_partial_alignment,result_json FROM tasks"
        )
        assert flag == 0 and json.loads(raw) == saved["result"]
    with connect(cfg) as client:
        assert client.get(ROUTE + "/" + saved["task_id"]).json() == saved


def test_real_handler_and_queue(cfg, monkeypatch):  # noqa: F811
    from app.amd import service

    def run(worker, path, *, allow_partial_alignment, progress, **kwargs):
        assert allow_partial_alignment
        progress(0, 2, 1)
        return example()

    monkeypatch.setattr(service, "transcribe_file", run)
    with connect(cfg) as client:
        assert client.get("/health").json()["capabilities"]["partial_alignment"] is True
        for flags in ({}, {"include_words": "true", "return_timestamps": "false"}):
            assert (
                client.post(
                    ROUTE,
                    files={"file": ("x", b"x")},
                    data={"allow_partial_alignment": "true", **flags},
                ).status_code
                == 422
            )
        post = client.post(
            ROUTE,
            files={"file": ("x", b"x")},
            data={"allow_partial_alignment": "true", "include_words": "true"},
        )
        assert post.status_code == 202 and post.json()["allow_partial_alignment"]
        key = post.json()["task_id"]
        saved = wait(client, key, "completed")
        assert saved["result"]["segments"] == example()["segments"]
        assert saved["completed_chunks"] == saved["total_chunks"] == 2
    with sqlite3.connect(cfg.data_dir / "amd/tasks.db") as db:
        [(flag, raw)] = db.execute(
            "SELECT allow_partial_alignment,result_json FROM tasks"
        )
        assert flag == 1 and json.loads(raw) == saved["result"]
    with connect(cfg) as client:
        assert client.get(ROUTE + "/" + key).json() == saved


def test_real_file_adapter(tmp_path, monkeypatch):
    import soundfile as sf

    from app.config import Settings

    source = tmp_path / "clips.wav"
    sf.write(source, [0.0] * 16000, 16000)
    chunks = [
        SimpleNamespace(chunk_index=i, start_frame=3200 * i, end_frame=3200 * (i + 1))
        for i in range(5)
    ]
    monkeypatch.setattr(long_audio, "_plan", lambda *args: chunks)
    rows = [
        ("甲", GAP),
        ("", []),
        ("乙", [dict(word(0, 0.1), text="乙")]),
        ("丙", GAP),
        ("丁", GAP),
    ]

    def transcribe(clips, **kwargs):
        assert kwargs["allow_partial_alignment"]
        return rows, {}

    def run():
        return long_audio.transcribe_file(
            SimpleNamespace(transcribe=transcribe),
            source,
            settings=Settings(_env_file=None, data_dir=tmp_path),
            allow_partial_alignment=True,
        )

    data = metadata.checked_result(run(), True, True, 5)
    assert [s["chunk"] for s in data["segments"]] == [0, 2, 3, 4]
    assert data["text"] == "甲\n乙\n丙\n丁"
    assert len(data["words"]) == 1
    rows[2] = ("乙", GAP)
    with pytest.raises(ValueError):
        run()


def test_markers_survive_duration_regrouping():
    from app.amd.schedule import Limits, schedule

    lengths = [29, 1, 3, 27, 4, 1, 2, 30]

    def prepare(stage, ids, texts):
        if stage == "align":
            assert texts == [str(i) for i in ids]
        return ids

    def execute(stage, ids):
        if stage == "asr":
            return [str(i) for i in ids]
        return [GAP if i in (1, 7) else [i] for i in ids]

    rows, _ = schedule(lengths, Limits(asr=2, align=3, regroup=True), prepare, execute)
    assert rows == [(str(i), GAP if i in (1, 7) else [i]) for i in range(len(lengths))]


@pytest.mark.asyncio
async def test_old_store_migration_and_recovery(tmp_path):
    from app.store import TaskStore

    path = tmp_path / "tasks.db"
    store = TaskStore(path)
    await store.start()
    opts = {
        "filename": "x",
        "language_requested": None,
        "context": "",
        "return_timestamps": True,
        "include_words": True,
        "webhook_url": None,
    }
    await store.create_task(task_id="old", **opts)
    await store.close()
    with sqlite3.connect(path) as db:
        db.execute("alter table tasks drop column allow_partial_alignment")
    store = TaskStore(path)
    await store.start()
    try:
        assert not (await store.next_queued())["allow_partial_alignment"]
        await store.create_task(task_id="new", allow_partial_alignment=True, **opts)
        await store.update_status("new", status="decoding")
        assert await store.recover_queue() == {"new", "old"}
        assert (await store.get_task("new"))["allow_partial_alignment"] is True
    finally:
        await store.close()
