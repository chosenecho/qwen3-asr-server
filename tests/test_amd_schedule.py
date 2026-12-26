import pytest

from app.amd.language import Transcript, aggregate
from app.amd.schedule import Limits, batch_scale, batches, schedule


def test_parse_once_and_order_labels_across_regroup():
    calls = []

    class Processor:
        def decode(self, ids, return_format):
            calls.append((ids, return_format))
            return [
                {
                    "language": ["English", "Chinese", "French"][i],
                    "transcription": ["one", "二", " "][i],
                }
                for i in ids
            ]

    def prepare(stage, ids, texts):
        if stage == "align":
            assert texts == [["one", "二"][i] for i in ids]
        return ids

    rows, stats = schedule(
        [16, 2, 1],
        Limits(regroup=True),
        prepare,
        lambda stage, ids: (
            Transcript.parse(Processor(), ids) if stage == "asr" else [[i] for i in ids]
        ),
        allow_silence=True,
    )
    assert calls == [([2, 1, 0], "parsed")]
    assert rows == [("one", [0]), ("二", [1]), ("", [])]
    assert stats["clip_languages"] == [("en",), ("zh",), ()]


@pytest.mark.parametrize(
    "labels, expected",
    [
        (["Chinese", "zh", "Mandarin", "zh_CN", "zh-Hant", None], "zh"),
        (["English", "EN", "en-US", "unknown"], "en"),
        (["Chinese", "English"], "mul"),
        ([None, " ", "unknown", "und", "Chinese/English"], "unknown"),
        ([], "unknown"),
    ],
)
def test_language_aggregation(labels, expected):
    assert aggregate(labels) == expected


def test_process_cap_and_device_pressure_are_independent():
    assert [batch_scale(10, cap - 5.61) for cap in (16, 11, 9, 11, 16)] == [
        1,
        0.5,
        0.25,
        0.5,
        1,
    ]
    assert batch_scale(4, 10) == 0.375
    assert batch_scale(0, 10) == 0
    assert batch_scale(10, 0) == 1 / 128


def test_limits_include_padding_and_tail():
    assert list(batches(range(5), [2, 3, 5, 5, 12], 3, 10)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError):
        Limits(asr=0)


@pytest.mark.parametrize("backlog", [1, 3, 8, 128])
def test_restore_and_pairing(backlog):
    durations = [9, 8, 3, 4, 1, 2, 7, 6, 5]
    seen = []

    def prepare(stage, ids, texts):
        if stage == "align":
            assert texts == [f"clip{i}" for i in ids]
        return ids

    def execute(stage, ids):
        seen.append((stage, ids))
        return [f"clip{i}" if stage == "asr" else [i] for i in ids]

    out, stats = schedule(
        durations, Limits(asr=2, align=2, backlog=backlog), prepare, execute
    )
    assert out == [(f"clip{i}", [i]) for i in range(len(durations))]
    assert sorted(ids for stage, ids in seen if stage == "align") == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [8],
    ]
    assert [i for stage, ids in seen if stage == "asr" for i in ids] == sorted(
        range(9), key=durations.__getitem__
    )
    assert sum(stats["align_batches"]) == len(out)
    if backlog == 1:
        assert seen[1] == ("align", [4, 5])


@pytest.mark.parametrize("bad", [[], [""], ["extra", "value"]])
def test_reject_incomplete_or_duplicate_results(bad):
    with pytest.raises(ValueError):
        schedule([1], Limits(), lambda *args: None, lambda *args: bad)


@pytest.mark.parametrize("regroup", [False, True])
def test_long_audio_silence_keeps_position_and_skips_alignment(regroup):
    def execute(stage, ids):
        if stage == "asr":
            return ["语音" if i == 2 else "  " for i in ids]
        assert ids == [2]
        return [["word"]]

    output, stats = schedule(
        [1, 17, 2, 5],
        Limits(align=2, regroup=regroup),
        lambda stage, ids, texts: ids,
        execute,
        allow_silence=True,
    )
    assert output == [("", []), ("", []), ("语音", ["word"]), ("", [])]
    assert stats["align_batches"] == [1]


def test_empty_input_and_prefetch_failure():
    assert schedule([], Limits(), None, None)[0] == []

    def fail(*args):
        raise RuntimeError("feature error")

    with pytest.raises(RuntimeError, match="feature error"):
        schedule([1], Limits(), fail, None)


def test_regroup_by_predicted_script_and_duration():
    durations = [10, 1, 11, 2, 12]
    texts = ["one", "甲", "乙", "two", "three"]
    aligned = []

    def execute(stage, ids):
        if stage == "asr":
            return [texts[i] for i in ids]
        aligned.append(ids)
        return [[i] for i in ids]

    out, _ = schedule(
        durations,
        Limits(asr=2, align=2, backlog=2, regroup=True),
        lambda stage, ids, hyp: ids,
        execute,
    )
    assert aligned == [[1, 2], [3, 0], [4]]
    assert out == [(t, [i]) for i, t in enumerate(texts)]


def test_regroup_skips_low_padding():
    ids_seen = []

    def execute(stage, ids):
        if stage == "asr":
            return ["汉字" if i % 2 else "text" for i in ids]
        ids_seen.append(ids)
        return [[i] for i in ids]

    schedule(
        [10, 11, 10, 11],
        Limits(align=2, regroup=True),
        lambda stage, ids, texts: ids,
        execute,
    )
    assert ids_seen == [[0, 1], [2, 3]]


def test_regroup_drains_multiple_windows_with_tail():
    durations = [1, 17] * 1030 + [12]

    def execute(stage, ids):
        if stage == "asr":
            return [str(i) for i in ids]
        return [[i] for i in ids]

    rows, stats = schedule(
        durations, Limits(regroup=True), lambda stage, ids, texts: ids, execute
    )
    assert rows == [(str(i), [i]) for i in range(len(durations))]
    assert sum(stats["align_batches"]) == len(rows)
