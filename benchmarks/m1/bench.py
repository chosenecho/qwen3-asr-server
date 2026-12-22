"""AMD M1: FLEURS validation -> ASR -> word alignment, excluding model load and file I/O."""

import argparse
import io
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np


def prepare():
    import pyarrow.parquet as pq
    import soundfile as sf

    rows = []
    Path("audio").mkdir(exist_ok=True)
    for language, source in [("zh", "cmn_hans_cn"), ("en", "en_us")]:
        table = pq.read_table(
            source + ".parquet", columns=["audio", "transcription", "path"]
        )
        for i in range(table.num_rows):
            samples, rate = sf.read(
                io.BytesIO(table["audio"][i].as_py()["bytes"]), dtype="float32"
            )
            assert rate == 16000 and samples.ndim == 1 and len(samples)
            key = f"{language}-{i}"
            np.save(f"audio/{key}.npy", samples)
            rows.append(
                dict(
                    key=key,
                    lang=language,
                    file=table["path"][i].as_py(),
                    ref=table["transcription"][i].as_py(),
                    seconds=len(samples) / rate,
                )
            )
    Path("manifest.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(len(rows), sum(r["seconds"] for r in rows))


def normalize(text, zh):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return ("" if zh else " ").join(text.split())


def score(rows):
    from jiwer import cer, wer

    result = {}
    for lang, fn in [("zh", cer), ("en", wer)]:
        items = [r for r in rows if r["lang"] == lang]
        result[fn.__name__] = fn(
            *[
                [normalize(r[field], lang == "zh") for r in items]
                for field in ["ref", "hyp"]
            ]
        )
    return result


def data(count, sort_duration=False):
    rows = json.loads(Path("manifest.json").read_text())
    items = []
    for lang in ("zh", "en"):
        selected = [r for r in rows if r["lang"] == lang][:count]
        items.extend(sorted(selected, key=lambda r: r["seconds"]))
    if sort_duration:
        items.sort(key=lambda r: r["seconds"])
    return items, [np.load("audio/" + r["key"] + ".npy") for r in items]


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--count", type=int, default=16, help="first N validation clips per language"
    )
    parser.add_argument("--pairs", default="1:1,4:4,8:8,16:16,16:8")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--compile", choices=["asr", "fa", "both"])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--name", default="base")
    parser.add_argument("--from-asr", type=Path)
    parser.add_argument("--vllm", action="store_true")
    parser.add_argument("--seqs", type=int, default=16)
    windows = parser.add_mutually_exclusive_group()
    windows.add_argument("--batch-windows", action="store_true")
    windows.add_argument("--varlen", action="store_true")
    parser.add_argument("--encoder", type=int)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--reserve", action="store_true")
    parser.add_argument("--gpu-mel", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    ordering = parser.add_mutually_exclusive_group()
    ordering.add_argument("--sort-duration", action="store_true")
    ordering.add_argument("--sort-asr", action="store_true")
    args = parser.parse_args()
    if args.sort_asr and args.from_asr:
        parser.error("sort-asr requires live ASR")
    if args.reserve and (args.graph or args.from_asr or args.vllm):
        parser.error("reserve requires native dynamic decoding")
    if (args.vllm or args.from_asr) and (args.graph or args.encoder):
        parser.error("graph and encoder require native ASR")
    if args.vllm and (args.from_asr or args.compile in ("asr", "both")):
        parser.error("vLLM needs live ASR without torch.compile on the ASR model")
    if args.count < 1 or args.repeat < 1 or args.seqs < 1:
        parser.error("count, repeat and seqs must be positive")
    if args.prepare:
        prepare()
        return

    import torch
    import transformers
    from transformers import (
        AutoProcessor,
        AutoModelForMultimodalLM,
        AutoModelForTokenClassification,
    )

    rows, audio = data(args.count, args.sort_duration)
    seconds = sum(r["seconds"] for r in rows)
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        transformers.__version__,
        vars(args),
        flush=True,
    )
    dtype = getattr(torch, args.dtype)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "3")))

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    start = now()
    # Resolve the HF config before vLLM registers its legacy Qwen3ASRConfig.
    fp = AutoProcessor.from_pretrained("fa")
    align = AutoModelForTokenClassification.from_pretrained("fa", dtype=dtype).eval()
    if args.vllm:
        from run_vllm import make_engine

        generate = make_engine(args.dtype, args.seqs)
    elif not args.from_asr:
        ap = AutoProcessor.from_pretrained("asr")
        model = (
            AutoModelForMultimodalLM.from_pretrained("asr", dtype=dtype)
            .eval()
            .to("cuda")
        )
        if args.compile in ("asr", "both"):
            model.forward = torch.compile(model.forward)
    else:
        external = json.loads(args.from_asr.read_text())
        assert external["keys"] == [r["key"] for r in rows]
    if args.graph:
        from decode_graph import enable_graph

        enable_graph(model)
    if args.encoder:
        from windows_sdpa import split_encoder

        split_encoder(model, args.encoder)
    align.to("cuda")
    if args.gpu_mel:
        for proc in [fp] if args.vllm or args.from_asr else [ap, fp]:
            fe = proc.feature_extractor

            def on_gpu(
                waveform, device=None, *, extract=fe._torch_extract_fbank_features
            ):
                return extract(waveform, device="cuda")

            fe._torch_extract_fbank_features = on_gpu
    if args.channels_last:
        for net in [align] if args.vllm or args.from_asr else [model, align]:
            torch.nn.utils.convert_conv2d_weight_memory_format(net, torch.channels_last)
    if args.batch_windows or args.varlen:
        from windows_sdpa import batch_windows, varlen_windows

        configure = varlen_windows if args.varlen else batch_windows
        configure(align)
        if not args.vllm and not args.from_asr:
            configure(model)
    if args.compile in ("fa", "both"):
        align.forward = torch.compile(align.forward)
    print("load_s", now() - start, flush=True)

    @torch.inference_mode()
    def recognize(wavs, prepared=None):
        if args.vllm:
            return generate(wavs)
        inputs = (
            prepared
            if prepared is not None
            else ap.apply_transcription_request(audio=wavs)
        )
        inputs = inputs.to("cuda", dtype)
        if args.reserve:
            from reserve import reserved_cache

            inputs["cache"] = reserved_cache(model.config)
        ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)[
            :, inputs.input_ids.shape[1] :
        ]
        if ids.shape[1] >= 256:
            raise ValueError("generation limit reached")
        return ap.decode(ids, return_format="transcription_only")

    @torch.inference_mode()
    def stamp(wavs, texts, prepared=None):
        inputs, words = (
            prepared
            if prepared is not None
            else fp.prepare_forced_aligner_inputs(audio=wavs, transcript=texts)
        )
        inputs = inputs.to("cuda", dtype)
        logits = align(**inputs).logits
        return fp.decode_forced_alignment(
            logits=logits,
            input_ids=inputs["input_ids"],
            word_lists=words,
            timestamp_token_id=align.config.timestamp_token_id,
        )

    def process(groups, prepare, execute):
        if not args.prefetch or prepare is None:
            return [v for group in groups for v in execute(*group)]
        from concurrent.futures import ThreadPoolExecutor

        # At most one future ahead. CPU features never survive the timed run.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(prepare, *groups[0])
            result = []
            for i, group in enumerate(groups):
                ready = pending.result()
                if i + 1 < len(groups):
                    pending = pool.submit(prepare, *groups[i + 1])
                result.extend(execute(*group, prepared=ready))
            return result

    def run(a, b, n):
        t = now()
        if args.from_asr:
            hyp = external["hyp"][:n]
        else:
            order = list(range(n))
            if args.sort_asr:
                order.sort(key=lambda i: len(audio[i]))
            groups = [(batch,) for batch in batches([audio[i] for i in order], a)]
            hyp = process(
                groups,
                None
                if args.vllm
                else lambda x: ap.apply_transcription_request(audio=x),
                recognize,
            )
            if args.sort_asr:
                restored = [None] * n
                for i, text in zip(order, hyp, strict=True):
                    restored[i] = text
                hyp = restored
        mid = now()
        if len(hyp) != n or any(not h.strip() for h in hyp):
            raise ValueError("missing transcript")
        groups = [(audio[i : min(i + b, n)], hyp[i : i + b]) for i in range(0, n, b)]
        stamps = process(
            groups,
            lambda x, y: fp.prepare_forced_aligner_inputs(audio=x, transcript=y),
            stamp,
        )
        end = now()
        if len(stamps) != n or not all(stamps):
            raise ValueError("missing timestamps")
        return hyp, stamps, mid - t, end - mid

    for pair in args.pairs.split(","):
        a, b = map(int, pair.split(":"))
        if min(a, b) < 1:
            parser.error("positive batch sizes required")
        print("warmup", pair, flush=True)
        run(a, b, min(len(rows), max(a, b)))
        for index in range(args.repeat):
            torch.cuda.reset_peak_memory_stats()
            cpu_start = time.process_time()
            hyp, stamps, ta, tb = run(a, b, len(rows))
            cpu_s = time.process_time() - cpu_start
            out = [
                dict(r, hyp=h, words=w)
                for r, h, w in zip(rows, hyp, stamps, strict=True)
            ]
            invalid = sum(
                any(
                    not 0 <= w["start_time"] <= w["end_time"] <= r["seconds"] + 0.1
                    for w in r["words"]
                )
                for r in out
            )
            metrics = dict(
                n=len(rows),
                seconds=seconds,
                asr_s=ta if not args.from_asr else None,
                fa_s=tb,
                rtf=(ta + tb) / seconds if not args.from_asr else None,
                rtfx=seconds / (ta + tb) if not args.from_asr else None,
                cpu_s=cpu_s,
                fa_rtfx=seconds / tb,
                asr_rtfx=seconds / ta if not args.from_asr else None,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                invalid=invalid,
                **(score(out) if not args.from_asr or "asr_s" in external else {}),
            )
            tag = f"{args.name}-{a}-{b}-{index}"
            Path(tag + ".json").write_text(
                json.dumps(dict(metrics=metrics, rows=out), ensure_ascii=False)
            )
            print(tag, json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
