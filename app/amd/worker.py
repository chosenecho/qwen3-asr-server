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

from .optimizations import reserved_cache, split_encoder, varlen_windows
from .schedule import Limits, batch_scale, schedule
from .timing import fuse_times
from .recovery import GenerationLimit, split_retry

SR = 16000
MAX_SAMPLES = 32 * SR
DUAL_ALIGN_SHIFT_MS = 40


class Worker:
    """One instance per GPU. Call transcribe serially to reuse both models."""

    def __init__(
        self, root: Path, limits=Limits(), *, fast=True, dual_align=True
    ):
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("Requires ROCm PyTorch with a visible AMD GPU")
        self.fast = fast
        self.dual_align = dual_align
        self.limits = limits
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
            ids = self.asr.generate(**inputs, max_new_tokens=256, do_sample=False)[
                :, inputs.input_ids.shape[1] :
            ]
            texts = self.asr_processor.decode(ids, return_format="transcription_only")
            if ids.shape[1] >= 256:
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

    def transcribe(self, audio, *, allow_silence=False):
        start = time.perf_counter()
        retries = 0

        def recognize(parts):
            features = self.asr_processor.apply_transcription_request(audio=parts)
            return self._execute("asr", features)

        def recover(index, clip, partial):
            nonlocal retries
            retries += 1
            return split_retry(clip, recognize)

        rows, stats = self._infer(audio, allow_silence=allow_silence, recover=recover)
        stats["generation_retries"] = retries
        for i, (_, words) in enumerate(rows):
            if not valid_times(words, len(audio[i]) / 16000):
                raise ValueError(f"Invalid timestamp at clip {i}")
        stats["wall_s"] = time.perf_counter() - start
        return rows, stats

    def _infer(self, audio, *, allow_silence=False, previous_text=None, recover=None):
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
                    shifted_inputs = (
                        self.fa_processor.prepare_forced_aligner_inputs(
                            audio=[
                                np.pad(
                                    audio[ids[pos]],
                                    (shift_samples, 0),
                                )
                                for pos in positions
                            ],
                            transcript=[texts[pos] for pos in positions],
                        )
                    )
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception:
                    prep_failures = len(positions)
                    positions = []
            return ids, (inputs, positions, shifted_inputs, prep_failures)

        def execute(stage, ready):
            ids, (inputs, positions, shifted_inputs, prep_failures) = ready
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

            result = self._execute(stage, inputs)
            dual_counts["fallbacks"] += prep_failures
            if not positions or shifted_inputs is None:
                return result
            try:
                shifted = self._execute(stage, shifted_inputs)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception:
                dual_counts["fallbacks"] += len(positions)
                return result
            if len(shifted) != len(positions):
                dual_counts["fallbacks"] += len(positions)
                return result

            for pos, shifted_words in zip(positions, shifted, strict=True):
                try:
                    original = result[pos]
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
        stats.update(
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
        if not previous <= w["start_time"] <= w["end_time"] <= seconds + 0.1:
            return False
        previous = w["start_time"]
    return True
