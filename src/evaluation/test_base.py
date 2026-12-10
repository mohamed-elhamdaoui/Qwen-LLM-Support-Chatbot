"""Run a deterministic smoke test of the base Qwen2.5-1.5B-Instruct model on validation examples."""
import json
from pathlib import Path
import time

import pandas as pd
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "generation.json"
VAL_PATH = ROOT_DIR / "data" / "processed" / "val.parquet"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def select_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    torch.manual_seed(seed)

    val_df = pd.read_parquet(VAL_PATH)
    sample_df = (
        val_df.groupby("intent", group_keys=False)
        .sample(n=1, random_state=seed)
        .sample(n=cfg["smoke_test_samples"], random_state=seed)
        .reset_index(drop=True)
    )

    dtype = select_dtype()
    use_cuda = torch.cuda.is_available()
    model_kwargs = {
        "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": dtype,
    }
    if use_cuda:
        model_kwargs["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **model_kwargs)
    model.eval()

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    rows = []
    total_tokens = 0
    total_time = 0.0

    for _, row in sample_df.iterrows():
        messages = [
            {"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": row["instruction"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=cfg["max_new_tokens"],
                do_sample=cfg["do_sample"],
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - t0

        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        n_tokens = int(len(gen_ids))
        total_tokens += n_tokens
        total_time += elapsed

        rows.append({
            "intent": row["intent"],
            "instruction": row["instruction"],
            "reference": row["response"],
            "base_prediction": prediction,
            "generated_tokens": n_tokens,
            "latency_sec": round(elapsed, 3),
        })

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = METRICS_DIR / "base_smoke_test.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0

    print(f"Device: {gpu_name} | dtype: {dtype}")
    print(f"torch: {torch.__version__} | transformers: {transformers.__version__}")
    print(f"Peak GPU memory: {peak_mem_mb:.1f} MB")
    print(f"Samples: {len(rows)} | Avg latency: {total_time / len(rows):.2f}s | Speed: {total_tokens / total_time:.1f} tok/s")
    print(f"Saved results to {out_csv}\n")

    for i, item in enumerate(rows[:3]):
        print(f"=== Sample {i + 1} ({item['intent']}) ===")
        print(f"User      : {item['instruction']}")
        print(f"Reference : {item['reference'][:160]}...")
        print(f"Base model: {item['base_prediction'][:160]}...\n")


if __name__ == "__main__":
    main()
