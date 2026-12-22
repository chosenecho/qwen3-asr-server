"""Decode public WebM interviews, preserve audio clock and validate frame counts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
from time import perf_counter
import soundfile as sf

from app.audio import warmup_silero_vad
from heldout import cut

SOURCES = {
    "f1-240": (
        "4e",
        "【东西问】周冠宇：如何通过F1让世界更了解中国.webm",
        "a0d5c9c89254fd254d13092751e965e74b57ef91658603fa821ee35831d7f2c1",
    ),
    "talk-240": (
        "89",
        "專訪胡德華1_改革方向與社會穩定.webm",
        "a1c2f67be4444ec75847e15a9bc5746529c26cb7156b4b1d16e2b4ec33d6e388",
    ),
}


def prepare(key):
    folder, name, digest = SOURCES[key]
    video = Path(key + ".webm")
    if not video.exists():
        from urllib.parse import quote
        from urllib.request import urlopen, Request

        filename = quote(name)
        url = f"https://upload.wikimedia.org/wikipedia/commons/transcoded/{folder[0]}/{folder}/{filename}/{filename}.240p.vp9.webm"
        with urlopen(
            Request(url, headers={"User-Agent": "QASR-M3-Evaluation/1.0"}), timeout=120
        ) as source:
            from http.client import IncompleteRead

            try:
                data = source.read()
            except IncompleteRead as exc:
                data = exc.partial
                req = Request(
                    url,
                    headers={
                        "User-Agent": "QASR-M3-Evaluation/1.0",
                        "Range": f"bytes={len(data)}-",
                    },
                )
                with urlopen(req, timeout=60) as tail:
                    if tail.status != 206:
                        raise ValueError("Download truncated")
                    data += tail.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Video changed")
        video.write_bytes(data)
    if hashlib.sha256(video.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected source")
    metadata = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,codec_type,width,height,sample_rate,channels,start_time:format=duration",
                "-of",
                "json",
                str(video),
            ]
        )
    )
    if {s["codec_type"] for s in metadata["streams"]} != {"video", "audio"}:
        raise ValueError("Expected a video and an audio track")
    wav = key + ".wav"
    t = perf_counter()
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-c:a",
            "pcm_f32le",
            wav,
        ],
        check=True,
    )
    decode_s = perf_counter() - t
    info = sf.info(wav)
    if (
        info.samplerate != 16000
        or abs(info.duration - float(metadata["format"]["duration"])) > 0.1
    ):
        raise ValueError("Check video timebase")
    return cut(
        dict(
            key=key,
            path=wav,
            lang="zh",
            plans={},
            decode_s=decode_s,
            sha256=digest,
            media=metadata,
        )
    )


if __name__ == "__main__":
    if not warmup_silero_vad(3):
        raise RuntimeError("Silero missing")
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(prepare, SOURCES))
    Path("movies.json").write_text(json.dumps(rows))
