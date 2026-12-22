import pytest

from benchmarks.m3.windows import (
    SR,
    backwards,
    fix_rounding,
    new_repeats,
    owned,
    previous,
    touching,
    window,
    word_text,
)


def test_context_is_contiguous_and_from_same_recording():
    segments = [
        dict(key="a", start=0, end=1, hyp="第一句话。 "),
        dict(key="a", start=1, end=2, hyp=" "),
        dict(key="a", start=2, end=3, hyp="第三句"),
        dict(key="b", start=3, end=4, hyp="新录音"),
        dict(key="b", start=5, end=6, hyp="不连续"),
    ]
    assert previous(segments, 3) == [None, "句话。", None, None, None]
    with pytest.raises(ValueError):
        previous(segments, 0)


def test_padding_is_bounded_by_source_and_worker():
    assert window(dict(start=0, end=SR), 2 * SR, SR // 2) == (0, 3 * SR // 2)
    assert window(dict(start=SR, end=2 * SR), 2 * SR, SR // 2) == (SR // 2, 2 * SR)
    with pytest.raises(ValueError):
        window(dict(start=SR, end=32 * SR), 33 * SR, SR)
    with pytest.raises(ValueError):
        window(dict(start=0, end=SR + 1), SR, SR)


def test_midpoint_at_boundary_goes_right_and_file_end_is_included():
    words = [
        dict(text="甲", start_time=0.8, end_time=1.1),
        dict(text="乙", start_time=0.9, end_time=1.1),
        dict(text="丙", start_time=2, end_time=2),
    ]
    assert word_text(owned(words, 0, SR, False)) == "甲"
    assert word_text(owned(words, SR, 2 * SR, True)) == "乙丙"


def test_touching_cut_requires_two_neighbors():
    a = dict(key="a", end=SR, words=[dict(end_time=0.92)])
    b = dict(key="a", start=SR, words=[dict(start_time=1.08)])
    assert touching(a, b)
    assert not touching(a, dict(b, start=SR + 1))
    assert not touching(a, dict(b, key="b"))
    assert not touching(a, dict(b, words=[]))
    assert not touching(dict(a, words=[dict(end_time=0.91)]), b)


def test_tiny_backwards_step_detected_at_join_only():
    a = dict(key="a", end=SR, words=[dict(start_time=1.005)])
    b = dict(key="a", start=SR, words=[dict(start_time=1)])
    assert backwards(a, b)
    assert not backwards(a, dict(b, key="b"))
    assert not backwards(a, dict(b, words=[dict(start_time=1.005)]))
    assert not backwards(a, dict(b, words=[]))


def test_fallback_preserves_repeats_already_present_in_first_pass():
    parts = [
        dict(key="a", start=0, end=1, hyp="甲乙丙丁"),
        dict(key="a", start=1, end=2, hyp="甲乙丙丁下一句话"),
        dict(key="a", start=2, end=3, hyp="正常"),
        dict(key="b", start=3, end=4, hyp="开头"),
    ]
    result = [
        parts[0],
        parts[1],
        dict(parts[2], hyp="下一句话正常"),
        dict(parts[3], hyp="下一句话开头"),
    ]
    assert new_repeats(parts, result, lambda s, zh: s) == [2]
    with pytest.raises(ValueError):
        new_repeats(parts, result[::-1], lambda s, zh: s)


def test_only_zero_length_tail_within_one_tick_can_be_clamped():
    a = dict(key="a", end=SR, words=[dict(start_time=1.005, end_time=1.005)] * 2)
    b = dict(key="a", start=SR, words=[dict(start_time=1)])
    assert fix_rounding(a, b) == 2
    assert not backwards(a, b)
    assert fix_rounding(a, b) == 0
    for word in (
        dict(start_time=1.01, end_time=1.02),
        dict(start_time=1.09, end_time=1.09),
    ):
        assert fix_rounding(dict(a, words=[word]), b) == 0
