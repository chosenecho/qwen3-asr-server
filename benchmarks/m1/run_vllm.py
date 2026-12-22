"""Run the same FLEURS clips using vLLM's original-format Qwen checkpoint."""

import json
import time
from pathlib import Path
from bench import data


def make_engine(dtype, seqs):
    from vllm import LLM, SamplingParams

    engine = LLM(
        model="original",
        dtype=dtype,
        max_model_len=1024,
        max_num_seqs=seqs,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        limit_mm_per_prompt={"audio": 1},
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
    )
    prompt = (
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
        "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    )
    sampling = SamplingParams(temperature=0, max_tokens=256)

    def generate(audio):
        requests = [
            dict(prompt=prompt, multi_modal_data={"audio": (x, 16000)}) for x in audio
        ]
        out = engine.generate(requests, sampling, use_tqdm=False)
        if any(r.outputs[0].finish_reason != "stop" for r in out):
            raise ValueError("generation incomplete")
        return [r.outputs[0].text.split("<asr_text>")[-1].strip() for r in out]

    return generate


def main():
    rows, audio = data(16)
    generate = make_engine("float16", 16)
    generate(audio[:4])
    start = time.perf_counter()
    hyp = generate(audio)
    elapsed = time.perf_counter() - start
    assert len(hyp) == len(rows) and all(hyp)
    print("ASR RTFx", sum(r["seconds"] for r in rows) / elapsed)
    Path("vllm-output.json").write_text(
        json.dumps(dict(keys=[r["key"] for r in rows], hyp=hyp, asr_s=elapsed))
    )


if __name__ == "__main__":
    main()
