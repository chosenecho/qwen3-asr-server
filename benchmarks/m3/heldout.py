"""Four complete meetings disjoint from the M3 selection recordings."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from expand import fetch
from prepare import plan
from app.audio import warmup_silero_vad

MEETINGS = {
    "L_R004S06C01": (
        262230503,
        "62d2f85b5f21ef21db848e4e3f5d5c20e0832d753010a12487b1ceeaeec8b393",
    ),
    "M_R003S05C01": (
        270608479,
        "b908ce1df99adf32753a4b544b346aebf37c4ce9efddccf99d19afd16a8dc90f",
    ),
    "S_R003S03C01": (
        247236065,
        "209648e4364e623398d7fe0c87dc7d48fa9f2ad23f4c39526297a583043c94cc",
    ),
    "S_R004S02C01": (
        247234592,
        "0222db219625c7834a63f9f8d3a556a04d2ebe3a0c3eb4cadecd0bd41cc7aaba",
    ),
}


def cut(row):
    for seconds, search in [(20, 3), (28, 2)]:
        row["plans"][str(seconds)] = plan(row, "vad", seconds, search=search)
    print(row["key"], [len(p["cuts"]) - 1 for p in row["plans"].values()], flush=True)
    return row


def prepare_meeting(key):
    return cut(fetch(key, MEETINGS))


if __name__ == "__main__":
    if not warmup_silero_vad(3):
        raise RuntimeError("Silero missing")
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(prepare_meeting, MEETINGS))
    Path("heldout.json").write_text(json.dumps(rows, ensure_ascii=False))
