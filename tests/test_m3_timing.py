from app.amd.timing import display_times, fuse_times


def test_display_margins_use_only_existing_pauses():
    words = [
        dict(text="甲", start_time=1.0, end_time=1.08),
        dict(text="乙", start_time=1.40, end_time=1.48),
    ]
    result = display_times(words, 2)
    assert result[0]["start_time"] == 0.8
    assert result[0]["end_time"] == 1.272
    assert result[1]["start_time"] == 1.272
    assert result[1]["end_time"] == 1.78


def test_fuse_times_keeps_order_and_bounds():
    part = dict(
        start=0,
        end=32000,
        words=[
            dict(text="甲", start_time=0.10, end_time=0.10),
            dict(text="乙", start_time=0.20, end_time=0.28),
        ],
    )
    result = fuse_times(part, [[120, 220, 260, 380]])
    assert [w["text"] for w in result] == ["甲", "乙"]
    assert result[0]["start_time"] <= result[0]["end_time"] <= result[1]["start_time"]
    assert result[-1]["end_time"] <= 2
