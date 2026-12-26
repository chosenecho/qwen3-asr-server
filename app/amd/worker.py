"""Single-process ROCm inference. Input is mono 16 kHz float32 PCM."""

import gc
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForMultimodalLM,
    AutoModelForTokenClassification,
    AutoProcessor,
)

from .language import Transcript
from .models import identify, snapshot
from .optimizations import reserved_cache, split_encoder, varlen_windows
from .recovery import GenerationLimit, split_retry
from .schedule import Limits, batch_scale, schedule
from .timing import AlignmentFailure, fuse_times, primary_result

SR = 16000
MAX_SAMPLES = 32 * SR
DUAL_ALIGN_SHIFT_MS = 40
GENERATION = {"max_new_tokens": 256, "do_sample": False}


class Worker:
    """One instance per GPU. Call transcribe serially to reuse both models."""

    def __init__(self, root: Path, limits=Limits(), *, fast=True, dual_align=True):
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("Requires ROCm PyTorch with a visible AMD GPU")
        self.fast = fast
        self.dual_align = dual_align
        self.limits = limits
        before = snapshot(root)
        self.provenance = identify(root, before)
        self.asr_processor = AutoProcessor.from_pretrained(root / "asr")
        self.fa_processor = AutoProcessor.from_pretrained(root / "fa")
        self.asr = (
            AutoModelForMultimodalLM.from_pretrained(root / "asr", dtype=torch.float16)
            .eval()
            .to("cuda")
        )
        self.fa = (
            AutoModelForTokenClassification.from_pretrained(
                root / "fa", dtype=torch.float16
            )
            .eval()
            .to("cuda")
        )
        if snapshot(root) != before:
            raise RuntimeError("Model files changed during loading")
        self.parameters = {
            **GENERATION,
            "language_mode": "auto",
            "sample_rate": SR,
            "dtype": str(self.asr.dtype).removeprefix("torch."),
            "dual_alignment": dual_align,
        }
        if dual_align:
            self.parameters["alignment_shift_ms"] = DUAL_ALIGN_SHIFT_MS
        if fast:
            for net in (self.asr, self.fa):
                torch.nn.utils.convert_conv2d_weight_memory_format(
                    net, torch.channels_last
                )
                varlen_windows(net)
        split_encoder(self.asr, 16)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def _execute(self, stage, ready):
        if stage == "asr":
            inputs = ready.to("cuda", torch.float16)
            if self.fast:
                inputs["cache"] = reserved_cache(self.asr.config)
            ids = self.asr.generate(**inputs, **GENERATION)[
                :, inputs.input_ids.shape[1] :
            ]
            texts = Transcript.parse(self.asr_processor, ids)
            if ids.shape[1] >= GENERATION["max_new_tokens"]:
                eos = self.asr.generation_config.eos_token_id
                stops = set(eos if isinstance(eos, list) else [eos])
                unfinished = [
                    i for i, row in enumerate(ids.tolist()) if stops.isdisjoint(row)
                ]
                if unfinished:
                    raise GenerationLimit(unfinished, list(texts))
            return texts
        inputs, words = ready
        inputs = inputs.to("cuda", torch.float16)
        logits = self.fa(**inputs).logits
        return self.fa_processor.decode_forced_alignment(
            logits=logits,
            input_ids=inputs.input_ids,
            word_lists=words,
            timestamp_token_id=self.fa.config.timestamp_token_id,
        )

    def transcribe(self, audio, *, allow_silence=False, allow_partial_alignment=False):
        start = time.perf_counter()
        retries = 0

        def recognize(parts):
            features = self.asr_processor.apply_transcription_request(audio=parts)
            return self._execute("asr", features)

        def recover(index, clip, partial):
            nonlocal retries
            retries += 1
            return split_retry(clip, recognize)

        rows, stats = self._infer(
            audio,
            allow_silence=allow_silence,
            recover=recover,
            allow_partial_alignment=allow_partial_alignment,
        )
        stats["generation_retries"] = retries
        for i, (_, words) in enumerate(rows):
            if allow_partial_alignment and words is AlignmentFailure.OUT_OF_BOUNDS:
                continue
            if not valid_times(words, len(audio[i]) / 16000):
                raise ValueError(f"Invalid timestamp at clip {i}")
        stats["wall_s"] = time.perf_counter() - start
        return rows, stats

    def _infer(
        self,
        audio,
        *,
        allow_silence=False,
        previous_text=None,
        recover=None,
        allow_partial_alignment=False,
    ):
        start = time.perf_counter()
        if previous_text is not None and len(previous_text) != len(audio):
            raise ValueError("Expected one previous transcript per clip")
        for i, x in enumerate(audio):
            if (
                not isinstance(x, np.ndarray)
                or x.ndim != 1
                or x.dtype != np.float32
                or not 0 < len(x) <= MAX_SAMPLES
                or not np.isfinite(x).all()
            ):
                raise ValueError(
                    f"Expected finite mono float32 PCM up to 32s at clip {i}"
                )
        lengths = [len(x) / 16000 for x in audio]

        def features(stage, ids, texts):
            wavs = [audio[i] for i in ids]
            if stage == "asr":
                if previous_text is not None:
                    return self.asr_processor.apply_transcription_request(
                        audio=wavs, prompt=[previous_text[i] for i in ids]
                    )
                return self.asr_processor.apply_transcription_request(audio=wavs)
            return self.fa_processor.prepare_forced_aligner_inputs(
                audio=wavs, transcript=texts
            )

        dual_counts = {"clips": 0, "fallbacks": 0}

        def prepare(stage, ids, texts):
            inputs = features(stage, ids, texts)
            if stage != "align" or not self.dual_align:
                return ids, (inputs, None, None, 0)

            shift_samples = DUAL_ALIGN_SHIFT_MS * SR // 1000
            positions = [
                pos
                for pos, i in enumerate(ids)
                if len(audio[i]) + shift_samples <= MAX_SAMPLES
            ]
            shifted_inputs = None
            prep_failures = 0
            if positions:
                try:
                    shifted_inputs = self.fa_processor.prepare_forced_aligner_inputs(
                        audio=[
                            np.pad(
                                audio[ids[pos]],
                                (shift_samples, 0),
                            )
                            for pos in positions
                        ],
                        transcript=[texts[pos] for pos in positions],
                    )
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception:
                    prep_failures = len(positions)
                    positions = []
            return ids, (inputs, positions, shifted_inputs, prep_failures)

        attempted = {"asr_batches": [], "align_batches": []}

        def execute(stage, ready):
            ids, (inputs, positions, shifted_inputs, prep_failures) = ready
            attempted[stage + "_batches"].append(len(ids))
            if stage == "asr":
                try:
                    return self._execute(stage, inputs)
                except GenerationLimit as exc:
                    if recover is None:
                        raise
                    result, failed = exc.texts, exc.indices
                for pos in failed:
                    result[pos] = recover(ids[pos], audio[ids[pos]], result[pos])
                return result

            result = [
                primary_result(ws, lengths[i], allow_partial_alignment)
                for i, ws in zip(ids, self._execute(stage, inputs), strict=True)
            ]
            # Keep the original shifted batch intact, including its indices.
            eligible = sum(
                result[pos] is not AlignmentFailure.OUT_OF_BOUNDS
                for pos in positions or ()
            )
            if prep_failures:
                dual_counts["fallbacks"] += sum(
                    row is not AlignmentFailure.OUT_OF_BOUNDS
                    and len(audio[i]) + DUAL_ALIGN_SHIFT_MS * SR // 1000 <= MAX_SAMPLES
                    for i, row in zip(ids, result, strict=True)
                )
            if not positions or shifted_inputs is None:
                return result
            try:
                shifted = self._execute(stage, shifted_inputs)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception:
                dual_counts["fallbacks"] += eligible
                return result
            if len(shifted) != len(positions):
                dual_counts["fallbacks"] += eligible
                return result

            for pos, shifted_words in zip(positions, shifted, strict=True):
                try:
                    original = result[pos]
                    if original is AlignmentFailure.OUT_OF_BOUNDS:
                        continue
                    if len(shifted_words) != len(original) or any(
                        a["text"] != b["text"]
                        for a, b in zip(original, shifted_words, strict=True)
                    ):
                        raise ValueError("Word sequence changed")
                    times = [
                        round(word[key] * 1000) - DUAL_ALIGN_SHIFT_MS
                        for word in shifted_words
                        for key in ("start_time", "end_time")
                    ]
                    result[pos] = fuse_times(
                        {
                            "start": 0,
                            "end": len(audio[ids[pos]]),
                            "words": original,
                        },
                        [times],
                    )
                except (KeyError, TypeError, ValueError):
                    dual_counts["fallbacks"] += 1
                    continue
                dual_counts["clips"] += 1
            return result

        torch.cuda.reset_peak_memory_stats()
        free, _ = torch.cuda.mem_get_info()
        allocated = torch.cuda.memory_allocated()
        reusable = torch.cuda.memory_reserved() - allocated
        fraction = torch.cuda.memory.get_per_process_memory_fraction()
        total = torch.cuda.get_device_properties(0).total_memory
        scale = batch_scale(
            (free + reusable) / 2**30, (total * fraction - allocated) / 2**30
        )
        base = self.limits
        attempts = 0
        while True:
            dual_counts["clips"] = 0
            dual_counts["fallbacks"] = 0
            limits = Limits(
                max(1, int(base.asr * scale)),
                max(1, int(base.align * scale)),
                max(1, base.padded_seconds * scale),
                base.backlog,
                base.regroup,
            )
            try:
                rows, stats = schedule(
                    lengths, limits, prepare, execute, allow_silence=allow_silence
                )
                torch.cuda.synchronize()
                break
            except torch.cuda.OutOfMemoryError:
                if max(limits.asr, limits.align) == 1:
                    raise
            # Leave the exception scope before releasing the failed forward's tensors.
            gc.collect()
            torch.cuda.empty_cache()
            attempts += 1
            scale /= 2
        speech = sum(bool(text.strip()) for text, _ in rows)
        missing = sum(ws is AlignmentFailure.OUT_OF_BOUNDS for _, ws in rows)
        if missing:
            stats["unaligned_clips"] = missing
        stats.update(
            **attempted,
            speech_clips=speech,
            dual_align_skipped=speech
            - missing
            - dual_counts["clips"]
            - dual_counts["fallbacks"],
            wall_s=time.perf_counter() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            oom_retries=attempts,
            asr_limit=limits.asr,
            align_limit=limits.align,
            dual_align=self.dual_align,
            dual_align_clips=dual_counts["clips"],
            dual_align_fallbacks=dual_counts["fallbacks"],
        )
        return rows, stats


def valid_times(words, seconds):
    previous = 0.0
    for w in words:
        if (
            not previous <= w["start_time"] <= w["end_time"] <= seconds + 0.04 + 1e-9
            or w["start_time"] > seconds
            or (w["end_time"] > seconds and w is not words[-1])
        ):
            return False
        previous = w["start_time"]
    return True
