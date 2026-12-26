"""Exercise FFmpeg and the real file adapter without requiring a ROCm GPU."""

import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from app import audio
from app.amd import long_audio
from app.config import Settings
from app.schemas import TranscriptionResultSchema

SR = audio.SAMPLE_RATE
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        temp_dir=str(tmp_path / "decode"),
        chunk_target_sec=28,
        chunk_search_expand_sec=2,
        chunk_strategy="vad",
        vad_max_workers=1,
    )


class RecordingWorker:
    def __init__(self):
        self.batches = []

    def transcribe(self, clips, *, allow_silence):
        assert allow_silence
        self.batches.append(clips)
        rows = []
        for clip in clips:
            assert clip.ndim == 1 and clip.dtype == np.float32
            assert 0 < len(clip) <= 32 * SR
            if not clip.any():
                rows.append(("", []))
            else:
                rows.append(
                    (
                        "你好。",
                        [
                            dict(text="你", start_time=0.01, end_time=0.1),
                            dict(
                                text="好",
                                start_time=0.1,
                                end_time=len(clip) / SR + 0.04,
                            ),
                        ],
                    )
                )
        return rows, {}


def test_file_coverage_offsets_and_batches(tmp_path, settings, monkeypatch):
    source = tmp_path / "连续 音频.flac"
    samples = np.random.default_rng(12).integers(
        -5000, 5000, 93 * SR + 571, dtype=np.int16
    )
    samples[30 * SR : 54 * SR] = 0
    sf.write(source, samples, SR)
    original = source.read_bytes()
    windows = []

    def vad(waves, sr, **kwargs):
        windows.extend(map(len, waves))
        return [[] for _ in waves]

    monkeypatch.setattr(audio, "_detect_speech_batch_onnx", vad)
    worker = RecordingWorker()
    result = long_audio.transcribe_file(worker, source, settings=settings, batch_size=2)
    assert windows == [4 * SR] * 3
    assert list(map(len, worker.batches)) == [2, 2]
    clips = sum(worker.batches, [])
    np.testing.assert_array_equal(
        np.concatenate(clips), samples.astype(np.float32) / 32768
    )
    cuts = np.cumsum([0] + list(map(len, clips))) / SR
    assert all(abs(cuts[i] - i * 28) <= 2 for i in range(1, 4))
    assert result["text"] == "\n".join(["你好。"] * 4)
    assert result["duration_sec"] == round(len(samples) / SR, 3)
    assert len(result["words"]) == 8
    clock = result["audio_clock"]
    assert clock["sample_rate"] == SR
    assert clock["chunk_ends"][-1] == clock["frames"] == len(samples)
    assert len(clock["end_adjustments"]) == 4
    assert len(result["segments"]) == 4
    for i, segment in enumerate(result["segments"]):
        assert segment["id"] == i
        assert segment["start"] == round(float(cuts[i]) + 0.01, 3)
        assert segment["end"] == round(float(cuts[i + 1]), 3)
        assert segment["words"] == result["words"][2 * i : 2 * i + 2]
    TranscriptionResultSchema.model_validate_json(json.dumps(result, allow_nan=False))
    assert not list(settings.temp_audio_dir.iterdir())
    assert source.read_bytes() == original


def test_real_silero_silence(tmp_path, settings):
    pytest.importorskip("silero_vad")
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(65 * SR), SR)
    worker = RecordingWorker()
    result = long_audio.transcribe_file(worker, path, settings=settings)
    assert len(worker.batches[0]) == 3
    assert result["duration_sec"] == 65
    assert result["text"] == "" and result["segments"] == result["words"] == []
    assert result["language"] == "unknown"


def test_language_across_file_batches(tmp_path, settings):
    class Mixed(RecordingWorker):
        def transcribe(self, clips, *, allow_silence):
            rows, _ = super().transcribe(clips, allow_silence=allow_silence)
            tags = [("zh",), ("unknown", "en")] if len(self.batches) == 1 else [("zh",)]
            return rows, {"clip_languages": tags}

    path = tmp_path / "speech.wav"
    sf.write(path, np.full(65 * SR, 0.1), SR)
    trace = []
    result = long_audio.transcribe_file(
        Mixed(),
        path,
        settings=settings.model_copy(update={"chunk_strategy": "energy"}),
        batch_size=2,
        language_trace=trace,
    )
    assert result["language"] == "mul"
    assert [x["index"] for x in trace] == [0, 1, 2]
    assert trace[1]["languages"] == ["unknown", "en"]
    assert trace[0]["start_frame"] == 0 and trace[-1]["end_frame"] == 65 * SR


def test_short_stereo_resample_without_words(tmp_path, settings):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.full((44100, 2), 0.1), 44100)
    worker = RecordingWorker()
    result = long_audio.transcribe_file(
        worker, path, settings=settings, include_words=False
    )
    assert len(worker.batches[0][0]) == SR
    assert result["duration_sec"] == 1
    assert "words" not in result
    assert result["segments"] == [
        {"id": 0, "text": "你好。", "start": 0.01, "end": 1.0}
    ]


def test_missing_vad_does_not_silently_change_strategy(tmp_path, settings, monkeypatch):
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(40 * SR), SR)
    monkeypatch.setattr(audio, "_get_silero_vad_model", lambda: None)
    with pytest.raises(RuntimeError, match="Silero"):
        long_audio.transcribe_file(RecordingWorker(), path, settings=settings)
    assert not list(settings.temp_audio_dir.iterdir())


@pytest.mark.parametrize("bad", ["missing", "invalid", "empty", "exception"])
def test_failed_second_batch_never_returns_partial_result(tmp_path, settings, bad):
    path = tmp_path / "long.wav"
    sf.write(path, np.ones(SR * 45), SR)
    settings.chunk_strategy = "energy"

    class Broken(RecordingWorker):
        def transcribe(self, clips, **kwargs):
            if not self.batches:
                return super().transcribe(clips, **kwargs)
            if bad == "exception":
                raise ValueError("generation limit")
            if bad == "missing":
                return [], {}
            if bad == "empty":
                return [("text", [])], {}
            return [("x", [dict(text="x", start_time=1, end_time=40)])], {}

    worker = Broken()
    with pytest.raises(ValueError):
        long_audio.transcribe_file(worker, path, settings=settings, batch_size=1)
    assert len(worker.batches) == 1
    assert path.exists() and not list(settings.temp_audio_dir.iterdir())


def test_corrupt_input_and_duration_limit(tmp_path, settings):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not audio")
    worker = RecordingWorker()
    with pytest.raises(ValueError, match="ffmpeg"):
        long_audio.transcribe_file(worker, path, settings=settings)
    settings.max_async_audio_sec = 1
    sf.write(path, np.zeros(2 * SR), SR)
    with pytest.raises(ValueError, match="duration"):
        long_audio.transcribe_file(worker, path, settings=settings)
    assert not worker.batches and not list(settings.temp_audio_dir.iterdir())


def test_invalid_plan_rejected_before_inference(tmp_path, settings, monkeypatch):
    path = tmp_path / "test.wav"
    sf.write(path, np.ones(SR), SR)
    worker = RecordingWorker()
    for plan in [[], [audio.ChunkSpec(0, 1, SR, 0, 1)]]:
        monkeypatch.setattr(long_audio, "compute_chunks", lambda *a, **kw: plan)
        with pytest.raises(ValueError, match="coverage"):
            long_audio.transcribe_file(worker, path, settings=settings)
    settings.chunk_target_sec = 30
    with pytest.raises(ValueError, match="32 seconds"):
        long_audio.transcribe_file(worker, path, settings=settings)
    assert not worker.batches


def test_video_cli_preserves_silent_gap(tmp_path, settings, monkeypatch, capsys):
    """Use a real video container, FFmpeg, Silero and the CLI. Replace only the GPU."""
    pytest.importorskip("silero_vad")
    from app.amd import __main__ as cli

    video = tmp_path / "movie.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=32x32:rate=1:duration=80",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=300:sample_rate=48000:duration=80",
            "-af",
            "volume=enable='between(t,25,60)':volume=0",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            str(video),
        ],
        check=True,
    )
    worker = RecordingWorker()
    monkeypatch.setitem(
        sys.modules, "app.amd.worker", SimpleNamespace(Worker=lambda *a, **kw: worker)
    )
    monkeypatch.setattr(long_audio, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["amd", str(tmp_path), "--file", str(video)])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    first, silent, last = worker.batches[0]
    assert first.any() and not silent.any() and last.any()
    assert result["duration_sec"] == 80
    assert result["text"] == "你好。\n你好。"
    a, b = result["segments"]
    assert [a["id"], b["id"]] == [0, 1]
    assert b["start"] == round((len(first) + len(silent)) / SR + 0.01, 3)
    assert b["start"] - a["end"] > 23
    assert not list(settings.temp_audio_dir.iterdir())
