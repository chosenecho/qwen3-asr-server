"""Extract whole recordings before cutting. Reference boundaries never guide cuts."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from app.audio import compute_chunks, warmup_silero_vad

SR = 16000


def parse_grid(grid):
    intervals = []
    entries = re.findall(
        r'intervals \[\d+\]:\s+xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"',
        grid,
    )
    for a, b, text in entries:
        content = re.sub(r"<[^>]*>", "", text).strip()
        if content:
            intervals.append((float(a), float(b), content))
    if not intervals or grid.count("intervals [") != len(entries):
        raise ValueError("Unparsed TextGrid intervals")
    return sorted(intervals)


def meeting():
    stem = "S_R004S03C01"
    intervals = parse_grid(Path(stem + ".TextGrid").read_text(encoding="utf-8-sig"))
    paths = []
    with sf.SoundFile(stem + ".flac") as f:
        assert f.channels == 8 and f.samplerate == SR
        for name in ("channel0", "mean"):
            path = Path(f"{stem}-{name}.wav")
            paths.append(path)
            f.seek(0)
            with sf.SoundFile(
                path, "w", samplerate=SR, channels=1, subtype="FLOAT"
            ) as out:
                for block in f.blocks(blocksize=SR * 30, dtype="float32"):
                    out.write(
                        block[:, 0] if name == "channel0" else np.mean(block, axis=1)
                    )
    return dict(
        key=stem,
        lang="zh",
        path=str(paths[0]),
        ref="".join(i[2] for i in intervals),
        spans=[i[:2] for i in intervals],
    )


def talk(row):
    name = row["speaker_id"]
    wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if rate != SR or wave.ndim != 1 or not re.fullmatch(r"\w+", name):
        raise ValueError(name)
    sf.write(name + ".wav", wave, SR, subtype="FLOAT")
    return dict(key=name, lang="en", path=name + ".wav", ref=row["text"])


def plan(row, method, seconds=20, *, search=3):
    start = perf_counter()
    path = Path(row["path"])
    size = sf.info(path).frames
    if method == "fixed":
        cuts = list(range(0, size, seconds * SR)) + [size]
    else:
        chunks = compute_chunks(
            path,
            target_sec=seconds,
            search_expand_sec=search,
            strategy=method,
            max_workers=3,
        )
        cuts = [0]
        for c in chunks:
            if c.start_frame != cuts[-1]:
                raise ValueError("Skipped or repeated samples")
            cuts.append(c.end_frame)
    if cuts[-1] != size or not all(
        0 < b - a <= 32 * SR for a, b in zip(cuts, cuts[1:])
    ):
        raise ValueError("Bad chunk boundaries")
    return dict(cuts=cuts, cut_s=perf_counter() - start)


if __name__ == "__main__":
    if not warmup_silero_vad(3):
        raise RuntimeError("Silero unavailable")
    with ThreadPoolExecutor(max_workers=3) as pool:
        zh = pool.submit(meeting)
        ted = pq.read_table("validation-00000-of-00001-9ed099229d0cbe10.parquet")
        rows = [*pool.map(talk, ted.to_pylist()), zh.result()]
        for row in rows:
            row["plans"] = {}
        for name, method, seconds in [
            ("fixed", "fixed", 20),
            ("energy", "energy", 20),
            ("vad", "vad", 20),
            ("vad26", "vad", 26),
        ]:
            for row, p in zip(
                rows, pool.map(lambda r: plan(r, method, seconds), rows), strict=True
            ):
                row["plans"][name] = p
            print(name, sum(len(r["plans"][name]["cuts"]) - 1 for r in rows))
    Path("long.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(len(rows), sum(sf.info(r["path"]).duration for r in rows))
