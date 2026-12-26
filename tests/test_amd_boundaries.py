from types import SimpleNamespace

import pytest

from app.alignment import WordTimestamp, build_segments_from_chunk
from app.amd.long_audio import _absolute_words


@pytest.mark.parametrize(
    "surface,token",
    [("F.1.", "F1"), ("W.T.O.", "WTO"), ("U.S.A.", "USA"), ("U,S,A.", "USA")],
)
def test_only_cut_between_units(surface, token):
    words = [
        WordTimestamp(token, 0, 0),
        WordTimestamp("好", 2, 2),
        WordTimestamp("好", 2, 2),
    ]
    segments = build_segments_from_chunk(
        "！" + surface + "好好！！", words, 0, 3, 7, max_segment_chars=1
    )
    assert [s.text for s in segments] == ["！" + surface, "好好！！"]
    assert [s.id for s in segments] == [7, 8]
    assert [id(w) for s in segments for w in s.words] == list(map(id, words))


def test_no_guess_on_mismatch():
    with pytest.raises(ValueError):
        build_segments_from_chunk("甲。乙", [WordTimestamp("甲", 0, 1)], 0, 1)


@pytest.mark.parametrize(
    "a,b", [(0.99, 1.041), (1.01, 1.02), (-0.001, 1), (0, float("nan"))]
)
def test_clock_rejects_overflow(a, b):
    chunk = SimpleNamespace(start_frame=16000, end_frame=32000, chunk_index=1)
    with pytest.raises(ValueError):
        _absolute_words(chunk, [dict(text="a", start_time=a, end_time=b)], [])


@pytest.mark.parametrize(
    "frames,start,end,repeats",
    [(464086, 28.96, 29.2, 16), (397268, 28.0, 28.16, 20), (397268, 28.6, 29.64, 23)],
)
def test_p5_overflow_cannot_be_clipped_to_last_sample(frames, start, end, repeats):
    # Real clip lengths from the whole-file run. Never use the final-word
    # correction to hide a run of out-of-range alignment units.
    chunk = SimpleNamespace(start_frame=0, end_frame=frames, chunk_index=0)
    words = [dict(text="x", start_time=start, end_time=end)]
    words.extend(dict(text="x", start_time=end, end_time=end) for _ in range(repeats))
    edits = []
    with pytest.raises(ValueError):
        _absolute_words(chunk, words, edits)
    assert edits == []
