"""Transcribe a media file or read JSON arrays of pre-cut WAV paths from stdin."""

import argparse
import json
import os
from pathlib import Path
import sys

import soundfile as sf


def load_clip(path):
    with sf.SoundFile(path) as f:
        if f.samplerate != 16000 or f.channels != 1 or not 0 < len(f) <= 32 * 16000:
            raise ValueError(f"Expected 16 kHz mono clip up to 32 seconds: {path}")
        return f.read(dtype="float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--serve", action="store_true", help="Serve asynchronous jobs on loopback"
    )
    mode.add_argument(
        "--file", type=Path, help="Transcribe one complete audio or video file"
    )
    parser.add_argument(
        "model_root", type=Path, help="Local directory containing asr/ and fa/"
    )
    parser.add_argument(
        "--standard",
        action="store_true",
        help="Use smaller batches without experimental model adapters",
    )
    parser.add_argument(
        "--regroup",
        action="store_true",
        help="Experimentally regroup alignment when padding exceeds 20%%",
    )
    parser.add_argument(
        "--dual-align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fuse a second alignment pass shifted by 40 ms (default: enabled)",
    )
    args = parser.parse_args()
    for name, value in {
        "MIOPEN_FIND_MODE": "FAST",
        "OMP_NUM_THREADS": "3",
        "TOKENIZERS_PARALLELISM": "false",
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1",
    }.items():
        os.environ.setdefault(name, value)
    from .worker import Worker
    from .models import source_version
    from .schedule import Limits

    if not os.environ.get("ENGINE_VERSION"):
        os.environ["ENGINE_VERSION"] = source_version()

    limits = Limits(asr=64 if args.standard else 128, regroup=args.regroup)

    def load():
        return Worker(
            args.model_root, limits, fast=not args.standard, dual_align=args.dual_align
        )

    if args.serve:
        import uvicorn
        from app.config import get_settings
        from .service import create_app

        settings = get_settings()
        uvicorn.run(create_app(load, settings), host="127.0.0.1", port=settings.port)
        return
    worker = load()
    if args.file is not None:
        from .long_audio import transcribe_file

        result = transcribe_file(worker, args.file)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return
    for line in sys.stdin:
        try:
            paths = json.loads(line)
            if (
                not isinstance(paths, list)
                or not paths
                or not all(isinstance(p, str) for p in paths)
            ):
                raise ValueError("Expected a non-empty array of file paths")
            rows, stats = worker.transcribe([load_clip(path) for path in paths])
            response = {
                "results": [
                    {"path": path, "text": text, "words": words}
                    for path, (text, words) in zip(paths, rows, strict=True)
                ],
                "stats": stats,
            }
        except (ValueError, OSError, sf.LibsndfileError) as exc:
            response = {"error": str(exc)}
        print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
