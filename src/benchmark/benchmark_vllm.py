"""Benchmark transformers vs vLLM (latency, TTFT, throughput, and GPU VRAM)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
GEN_CFG_PATH = ROOT_DIR / "configs" / "generation.json"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test.parquet"
OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"


def load_gen_config() -> dict:
    with GEN_CFG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def query_nvidia_smi_mem_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def load_prompts(n: int, seed: int) -> list[str]:
    df = pd.read_parquet(TEST_PATH, columns=["instruction"])
    return df["instruction"].sample(n=min(n, len(df)), random_state=seed).tolist()


def benchmark_transformers(prompts: list[str], gen_cfg: dict, adapter_mode: str | None) -> dict:
    from peft import PeftModel
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    use_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )
    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model_kwargs = {dtype_key: dtype}
    if use_cuda:
        model_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(gen_cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(gen_cfg["model_id"], **model_kwargs)
    if adapter_mode is not None:
        adapter_path = OUTPUTS_DIR / adapter_mode / "adapter"
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    def run_one(question: str) -> tuple[float, float, int]:
        messages = [
            {"role": "system", "content": gen_cfg["system_prompt"]},
            {"role": "user", "content": question},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        gen_kwargs = {
            **inputs,
            "max_new_tokens": gen_cfg["max_new_tokens"],
            "do_sample": gen_cfg["do_sample"],
            "pad_token_id": tokenizer.eos_token_id,
            "streamer": streamer,
        }
        t0 = time.perf_counter()
        thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        first_tok_t = None
        chunks = []
        for piece in streamer:
            if piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                chunks.append(piece)
        thread.join()
        end_t = time.perf_counter()

        ttft_ms = ((first_tok_t or end_t) - t0) * 1000.0
        total_s = end_t - t0
        out_tokens = len(tokenizer.encode("".join(chunks), add_special_tokens=False))
        return ttft_ms, total_s, out_tokens

    # Warm-up (excluded from metrics)
    run_one(prompts[0])
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    wall_t0 = time.perf_counter()
    results = [run_one(q) for q in prompts]
    wall_s = time.perf_counter() - wall_t0

    ttfts = [r[0] for r in results]
    latencies = [r[1] for r in results]
    total_tokens = sum(r[2] for r in results)
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0

    return {
        "backend": f"transformers ({adapter_mode or 'base'})",
        "concurrency": 1,
        "requests": len(prompts),
        "mean_ttft_ms": round(float(np.mean(ttfts)), 1),
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 1),
        "mean_latency_s": round(float(np.mean(latencies)), 3),
        "throughput_tok_s": round(total_tokens / wall_s, 1),
        "vram_mb": round(peak_vram, 1),
    }


def benchmark_vllm(
    prompts: list[str],
    gen_cfg: dict,
    base_url: str,
    served_model: str,
    concurrency: int,
) -> dict:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="not-needed")

    def run_one(question: str) -> tuple[float, float, int]:
        messages = [
            {"role": "system", "content": gen_cfg["system_prompt"]},
            {"role": "user", "content": question},
        ]
        t0 = time.perf_counter()
        first_tok_t = None
        chunks = []
        usage_tokens = None

        stream = client.chat.completions.create(
            model=served_model,
            messages=messages,
            max_tokens=gen_cfg["max_new_tokens"],
            temperature=0.0 if not gen_cfg["do_sample"] else 0.7,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"repetition_penalty": 1.1},
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                chunks.append(chunk.choices[0].delta.content)
            if getattr(chunk, "usage", None) is not None:
                usage_tokens = chunk.usage.completion_tokens

        end_t = time.perf_counter()
        ttft_ms = ((first_tok_t or end_t) - t0) * 1000.0
        total_s = end_t - t0
        out_tokens = usage_tokens if usage_tokens is not None else len("".join(chunks).split())
        return ttft_ms, total_s, out_tokens

    # Warm-up request
    run_one(prompts[0])

    wall_t0 = time.perf_counter()
    if concurrency <= 1:
        results = [run_one(q) for q in prompts]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(run_one, prompts))
    wall_s = time.perf_counter() - wall_t0

    ttfts = [r[0] for r in results]
    latencies = [r[1] for r in results]
    total_tokens = sum(r[2] for r in results)

    return {
        "backend": f"vllm ({served_model})",
        "concurrency": concurrency,
        "requests": len(prompts),
        "mean_ttft_ms": round(float(np.mean(ttfts)), 1),
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 1),
        "mean_latency_s": round(float(np.mean(latencies)), 3),
        "throughput_tok_s": round(total_tokens / wall_s, 1),
        "vram_mb": query_nvidia_smi_mem_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark transformers vs vLLM inference.")
    parser.add_argument("--backend", choices=["transformers", "vllm"], required=True)
    parser.add_argument("--adapter-mode", choices=["lora", "qlora"], default=None)
    parser.add_argument("--num-prompts", type=int, default=20)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--served-model", default="support-bot")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8])
    args = parser.parse_args()

    gen_cfg = load_gen_config()
    prompts = load_prompts(args.num_prompts, gen_cfg["seed"])

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = METRICS_DIR / "serving_benchmark.csv"

    new_rows = []
    if args.backend == "transformers":
        new_rows.append(benchmark_transformers(prompts, gen_cfg, args.adapter_mode))
    else:
        for c in args.concurrency:
            new_rows.append(benchmark_vllm(prompts, gen_cfg, args.base_url, args.served_model, c))

    new_df = pd.DataFrame(new_rows)
    if out_csv.exists():
        prev_df = pd.DataFrame(pd.read_csv(out_csv))
        combined_df = pd.concat([prev_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    combined_df.to_csv(out_csv, index=False)
    print(combined_df.to_string(index=False))
    print(f"\nSaved serving benchmark to {out_csv}")


if __name__ == "__main__":
    main()
