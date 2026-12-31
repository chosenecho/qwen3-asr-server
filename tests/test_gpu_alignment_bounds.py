import time
from types import SimpleNamespace

import pytest

from app.audio import ChunkSpec
from app.dispatcher import DualGPUDispatcher
from app.schemas import TranscriptionResultSchema


def assemble(groups, partial=False):
    chunks, items = [], []
    for i, group in enumerate(groups):
        chunks.append(ChunkSpec(i, i * 16000, (i + 1) * 16000, float(i), float(i + 1)))
        items.append(
            dict(
                chunk_index=i,
                start_sec=i,
                end_sec=i + 1,
                language="Chinese",
                text="字" * len(group),
                words=[dict(text="字", start=i + a, end=i + b) for a, b in group],
            )
        )
    dispatcher = SimpleNamespace(settings=SimpleNamespace(served_model_name="test"))
    result = DualGPUDispatcher._assemble(
        dispatcher,
        items[::-1],
        len(groups),
        time.perf_counter(),
        True,
        True,
        chunks,
        partial,
    )
    TranscriptionResultSchema.model_validate(result)
    return result


@pytest.mark.parametrize("end", [1.001, 1.018, 1.04])
def test_end_adjustment_both_word_lists(end):
    r = assemble([[(0, 0.7)], [(0.1, end)]])
    assert r["segments"][-1]["end"] == r["words"][-1]["end"] == 2
    assert r["segments"][-1]["words"] == r["words"][-1:]
    assert r["audio_clock"]["end_adjustments"] == [
        dict(chunk=1, word=0, local_end_sec=end)
    ]
    assert "alignment_status" not in r


@pytest.mark.parametrize(
    "bad", [[(0, 1.041)], [(1.001, 1.002)], [(0, 1.01), (0.9, 0.95)]]
)
def test_gap_requires_opt_in_and_other_valid_times(bad):
    good = [(0, 0.8)]
    with pytest.raises(ValueError):
        assemble([good, bad])
    with pytest.raises(ValueError):
        assemble([bad], True)
    r = assemble([good, bad, good], True)
    assert r["alignment_status"] == "partial"
    assert r["segments"][1]["start"] is None and r["segments"][1]["words"] == []
    assert r["segments"][2]["start"] == 2
    assert r["text"] == "字" * (2 + len(bad))
    assert len(r["words"]) == 2


@pytest.mark.parametrize(
    "bad", [[(-0.1, 1.05)], [(0.7, 0.9), (0.1, 1.05)], [(0.1, float("nan"))]]
)
def test_bad_structure_is_not_a_gap(bad):
    with pytest.raises(ValueError):
        assemble([[(0, 0.8)], bad], True)
