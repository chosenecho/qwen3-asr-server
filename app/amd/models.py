"""Pinned AMD weight manifest shared by provisioning and model startup."""

import hashlib
import logging
from pathlib import Path

PINS = {
    "asr": (
        "Qwen3-ASR-1.7B-hf",
        "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        "2db53c7d81bd9b8cbc6a074e89be2c968a0d373fb4ee68bb1b1e14f7042dfee1",
    ),
    "fa": (
        "Qwen3-ForcedAligner-0.6B-hf",
        "c07281df297b9905d24a508279258cccf987a064",
        "00568245ceca5af1991d28562a75fe1ddc9bfeb041c27fda66947ea05c47fb86",
    ),
}


def snapshot(root: Path):
    # Check both the directory entries and the resolved weight identities.
    files = {}
    for folder in PINS:
        for file in (root / folder).iterdir():
            if file.is_file():
                st = file.stat()
                files[file] = (
                    st.st_dev,
                    st.st_ino,
                    st.st_size,
                    st.st_mtime_ns,
                    st.st_ctime_ns,
                )
    return files


def identify(root: Path, before):
    metadata = {}
    for folder, (model, revision, digest) in PINS.items():
        files = [p for p in before if p.parent == root / folder]
        weights = [
            p.name
            for p in files
            if p.name.endswith((".safetensors", ".bin", ".index.json"))
        ]
        if weights == ["model.safetensors"] and not any(
            p.name == "adapter_config.json" for p in files
        ):
            with (root / folder / weights[0]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                    if folder == "asr":
                        metadata["model_revision"] = revision
                    else:
                        metadata.update(
                            aligner="Qwen/" + model, aligner_revision=revision
                        )
                    continue
        logging.getLogger(__name__).warning(
            "Unverified %s weights, omitting provenance", folder
        )
    return metadata


def source_version():
    """Build identifier for a copied deployment without a Git checkout."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*.py")):
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return "amd-" + digest.hexdigest()[:20]
