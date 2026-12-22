"""Prepare four full AISHELL-4 meetings. Do not use TextGrid to choose cuts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json
import hashlib
import soundfile as sf
from fetch import AISHELL, FILES, download


SOURCES = {
    "S_R004S03C01": FILES[0][1:],
    "L_R003S01C02": (
        286036324,
        "93125b2c8f9f73c042ccd63178d1fec6db2d3047af4078834da7c6c1aa118e72",
    ),
    "M_R003S02C01": (
        258267458,
        "b74f2c00c374b899c7b0154a1b492a9429b0dd270e0f236d83abff0f7a2c7e0f",
    ),
    "S_R004S04C01": (
        243229853,
        "5b092f0ef888e34f0441adaada35a56ac51fd4814887f2afe7eac7e647a26140",
    ),
}


def fetch(key, sources=SOURCES):
    from prepare import parse_grid

    grid = Path(key + ".TextGrid")
    with urlopen(AISHELL + "TextGrid/" + grid.name, timeout=60) as f:
        data = f.read()
    turns = parse_grid(data.decode("utf-8-sig"))
    if grid.exists() and grid.read_bytes() != data:
        raise ValueError("Grid changed")
    if not grid.exists():
        grid.write_bytes(data)
    download((AISHELL + "wav/" + key + ".flac", *sources[key]))
    path = Path(key + "-first.wav")
    with sf.SoundFile(key + ".flac") as src:
        assert src.samplerate == 16000 and src.channels == 8
        with sf.SoundFile(
            path, "w", samplerate=16000, channels=1, subtype="FLOAT"
        ) as dst:
            for wave in src.blocks(16000 * 30, dtype="float32"):
                dst.write(wave[:, 0])
    print(key, sf.info(path).duration, len(turns), flush=True)
    return dict(
        key=key,
        lang="zh",
        path=str(path),
        ref="".join(t for _, _, t in turns),
        spans=[(s, e) for s, e, _ in turns],
        grid_digest=hashlib.sha256(data).hexdigest(),
        plans={},
    )


if __name__ == "__main__":
    from prepare import plan
    from app.audio import warmup_silero_vad

    with ThreadPoolExecutor(3) as pool:
        pending = [pool.submit(fetch, key) for key in SOURCES]
        if not warmup_silero_vad(3):
            raise RuntimeError("Silero missing")
        rows = [f.result() for f in pending]
        for length in [20, 26, 16, 24, 28, 30]:

            def cuts(row):
                return plan(row, "vad", length, search=min(3, (32 - length) / 2))

            for row, p in zip(rows, pool.map(cuts, rows), strict=True):
                row["plans"][str(length)] = p
            print(
                length,
                sum(len(r["plans"][str(length)]["cuts"]) - 1 for r in rows),
                flush=True,
            )
    Path("expanded.json").write_text(json.dumps(rows, ensure_ascii=False))
