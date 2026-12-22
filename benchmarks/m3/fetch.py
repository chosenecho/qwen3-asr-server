"""Pinned public recordings. Verify downloaded bytes before decoding."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen

AISHELL = "https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/aada72727856313b19d4a030383c426364931dbf/test/"
TED = "https://huggingface.co/datasets/distil-whisper/tedlium-long-form/resolve/ea3a78479fb5337761f359abcd4e883d2d6e3c5b/data/"
FILES = [
    (
        AISHELL + "wav/S_R004S03C01.flac",
        235113956,
        "c21ce5ce455b87926ca6b486431db2889de5d14be91b55f8cffea31cd94c1262",
    ),
    (
        TED + "validation-00000-of-00001-9ed099229d0cbe10.parquet",
        180076488,
        "239c4a2874de535f3be7d498bf98abbe7db74512d00a92dda8e14e05c86ade40",
    ),
]


def download(entry):
    url, size, digest = entry
    target = Path(url.split("/")[-1])
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(target)
        return
    step = 4 * 1024 * 1024

    def piece(start):
        end = min(start + step, size) - 1
        part = Path(f"{target}.{start}.part")
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        for attempt in range(5):
            try:
                req = Request(
                    url + f"?download=true&part={start}",
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with urlopen(req, timeout=45) as response:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError("Range mismatch")
                    data = response.read()
                    if len(data) != end - start + 1:
                        raise ValueError("Short read")
                part.write_bytes(data)
                return part
            except OSError as exc:
                print(target, start, attempt, exc, flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(piece, range(0, size, step)))
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as f:
        for p in parts:
            f.write(p.read_bytes())
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(target)
    tmp.replace(target)
    for p in parts:
        p.unlink()
    print(target, size, "verified", flush=True)


if __name__ == "__main__":
    grid = Path("S_R004S03C01.TextGrid")
    with urlopen(AISHELL + "TextGrid/" + grid.name, timeout=30) as response:
        payload = response.read()
        if (
            hashlib.sha256(payload).hexdigest()
            != "ca515d60e370362aebbf481c465dadc0b8f0f0dc6eeb125845edd09f17cee3d3"
        ):
            raise ValueError("Unexpected TextGrid")
        grid.write_bytes(payload)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download, FILES))
