"""Fetch pinned FLEURS/ASR inputs in a dedicated working directory."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.amd.models import PINS


def verify(path, digest):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Bad SHA256: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm", action="store_true")
    args = parser.parse_args()
    models = [
        (key, name, revision, [digest])
        for key, (name, revision, digest) in PINS.items()
    ]
    if args.vllm:
        models.append(
            (
                "original",
                "Qwen3-ASR-1.7B",
                "7278e1e70fe206f11671096ffdd38061171dd6e5",
                [
                    "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
                    "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
                ],
            )
        )
    for folder, model, revision, digests in models:
        if not Path(folder, "config.json").exists() or len(
            list(Path(folder).glob("*.safetensors"))
        ) != len(digests):
            snapshot_download("Qwen/" + model, revision=revision, local_dir=folder)
        for path, digest in zip(
            sorted(Path(folder).glob("*.safetensors")), digests, strict=True
        ):
            verify(path, digest)
    for lang, digest in [
        (
            "cmn_hans_cn",
            "18698ffdd46c36c54af641821684d3f0313a7b64e0a49615597ec61a98f2b57e",
        ),
        ("en_us", "7c3eeb11a9597bd52cdc1b0d637e85389fe094cfd8763913e7bf4fdf7a853959"),
    ]:
        path = Path(lang + ".parquet")
        if not path.exists():
            url = (
                "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data/"
                + lang
                + "/validation-00000-of-00001.parquet"
            )
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-o", str(path), url], check=True
            )
        verify(path, digest)


if __name__ == "__main__":
    main()
