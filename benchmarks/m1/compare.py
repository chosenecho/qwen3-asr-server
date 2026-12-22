"""Compare identical benchmark clips. Timing deltas are relative, not ground truth."""

import json
import sys
from pathlib import Path
from statistics import mean


def compare(base, candidate):
    original, current = base["rows"], candidate["rows"]
    if [(r["file"], r["seconds"], r["ref"]) for r in original] != [
        (r["file"], r["seconds"], r["ref"]) for r in current
    ]:
        raise ValueError("Different clips or order")
    offsets = []
    matches = 0
    for old, new in zip(original, current, strict=True):
        if [w["text"] for w in old["words"]] != [w["text"] for w in new["words"]]:
            continue
        matches += 1
        for a, b in zip(old["words"], new["words"], strict=True):
            offsets.extend(abs(a[k] - b[k]) * 1000 for k in ("start_time", "end_time"))
    return dict(
        **candidate["metrics"],
        matching_clips=matches,
        same_text=sum(
            x["hyp"] == y["hyp"] for x, y in zip(original, current, strict=True)
        ),
        mean_delta_ms=mean(offsets) if offsets else None,
        max_delta_ms=max(offsets, default=None),
    )


if __name__ == "__main__":
    reference = json.loads(Path(sys.argv[1]).read_text())
    for name in sys.argv[1:]:
        print(name, json.dumps(compare(reference, json.loads(Path(name).read_text()))))
