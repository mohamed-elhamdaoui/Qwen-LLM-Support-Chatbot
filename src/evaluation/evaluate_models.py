"""Compare Base, LoRA, and QLoRA models on the test set with identical generation settings."""
import argparse
import gc
import json
from pathlib import Path
import time

import evaluate
import numpy as np
import pandas as pd
from peft import PeftModel
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT_DIR = Path(__file__).resolve().parents[2]
GEN_CFG_PATH = ROOT_DIR / "configs" / "generation.json"
TRAIN_CFG_PATH = ROOT_DIR / "configs" / "training.json"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test.parquet"
OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def select_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_variant_model(variant: str, gen_cfg: dict, train_cfg: dict, compute_dtype: torch.dtype):
    use_cuda = torch.cuda.is_available()
    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    base_kwargs = {dtype_key: compute_dtype}
    if use_cuda:
        base_kwargs["device_map"] = "auto"

    if variant == "qlora":
        q_cfg = train_cfg["qlora"]
        base_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=q_cfg["load_in_4bit"],
            bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=q_cfg["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(gen_cfg["model_id"], **base_kwargs)
    if variant in ("lora", "qlora"):
        adapter_path = OUTPUTS_DIR / variant / "adapter"
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter not found at {adapter_path}. Train {variant} first.")
        model = PeftModel.from_pretrained(model, str(adapter_path))

    model.eval()
    return model


def generate_batched(
    model,
    tokenizer: AutoTokenizer,
    instructions: list[str],
    gen_cfg: dict,
    batch_size: int,
) -> tuple[list[str], float]:
    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": gen_cfg["system_prompt"]},
                {"role": "user", "content": q},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in instructions
    ]

    preds = []
    t0 = time.perf_counter()
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=gen_cfg["max_length"],
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=gen_cfg["max_new_tokens"],
                do_sample=gen_cfg["do_sample"],
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_tokens = outputs[:, prompt_len:]
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        preds.extend(text.strip() for text in decoded)
        print(f"  {len(preds)}/{len(prompts)}", flush=True)

    elapsed = time.perf_counter() - t0
    return preds, elapsed


def compute_metrics(
    predictions: list[str],
    references: list[str],
    sacrebleu,
    rouge,
    bertscore,
) -> dict:
    bleu_res = sacrebleu.compute(predictions=predictions, references=references)
    rouge_res = rouge.compute(predictions=predictions, references=references)
    bert_res = bertscore.compute(predictions=predictions, references=references, lang="en")
    return {
        "bleu": round(float(bleu_res["score"]), 2),
        "rouge1": round(float(rouge_res["rouge1"]) * 100, 2),
        "rouge2": round(float(rouge_res["rouge2"]) * 100, 2),
        "rougeL": round(float(rouge_res["rougeL"]) * 100, 2),
        "bertscore_f1": round(float(np.mean(bert_res["f1"])) * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base, LoRA, and QLoRA on test set.")
    parser.add_argument("--models", nargs="+", default=["base", "lora", "qlora"], choices=["base", "lora", "qlora"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional stratified test subset size.")
    args = parser.parse_args()

    gen_cfg = load_json(GEN_CFG_PATH)
    train_cfg = load_json(TRAIN_CFG_PATH)
    seed = gen_cfg["seed"]
    torch.manual_seed(seed)

    test_df = pd.read_parquet(TEST_PATH)
    if args.max_samples is not None and args.max_samples < len(test_df):
        per_intent = max(1, args.max_samples // test_df["intent"].nunique())
        test_df = pd.concat(
            [g.sample(n=min(len(g), per_intent), random_state=seed) for _, g in test_df.groupby("intent")],
            ignore_index=True,
        )

    # Trial runs write to separate folders so they never mix with the full results
    suffix = "_smoke" if args.max_samples else ""
    eval_dir = OUTPUTS_DIR / f"eval{suffix}"
    metrics_dir = METRICS_DIR / f"evaluation{suffix}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(gen_cfg["model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    sacrebleu = evaluate.load("sacrebleu")
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")

    compute_dtype = select_dtype()
    use_cuda = torch.cuda.is_available()
    instructions = test_df["instruction"].tolist()
    references = test_df["response"].tolist()
    meta_df = test_df[["category", "intent", "instruction", "response"]].reset_index(drop=True)

    for variant in args.models:
        print(f"== {variant}: loading", flush=True)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        model = load_variant_model(variant, gen_cfg, train_cfg, compute_dtype)
        print(model.generation_config)
        footprint_mb = round(model.get_memory_footprint() / (1024 ** 2), 1)
        preds, elapsed = generate_batched(model, tokenizer, instructions, gen_cfg, args.batch_size)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0

        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # Save predictions before computing metrics
        preds_df = meta_df.copy()
        preds_df["prediction"] = preds
        preds_df.to_csv(eval_dir / f"preds_{variant}.csv", index=False)

        scores = compute_metrics(preds, references, sacrebleu, rouge, bertscore)

        summary_path = METRICS_DIR / f"{variant}_run_summary.json"
        train_meta = load_json(summary_path) if summary_path.exists() else {}

        row = {
            "model": variant,
            "test_samples": len(preds),
            **scores,
            "eval_time_sec": round(elapsed, 1),
            "ms_per_sample": round(elapsed / len(preds) * 1000, 1),
            "model_footprint_mb": footprint_mb,
            "eval_peak_vram_mb": round(peak_vram_mb, 1),
            "train_time_sec": train_meta.get("train_time_sec"),
            "train_peak_vram_mb": train_meta.get("peak_vram_mb"),
            "best_eval_loss": train_meta.get("best_eval_loss"),
        }
        (metrics_dir / f"{variant}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(row, flush=True)

    # Build the final files from every variant finished so far
    done = [v for v in ["base", "lora", "qlora"] if (metrics_dir / f"{v}.json").exists()]
    comp_df = pd.DataFrame([load_json(metrics_dir / f"{v}.json") for v in done])
    comp_df.to_csv(metrics_dir / "model_comparison.csv", index=False)

    # Human evaluation: same examples for each model (one per intent + 13 extra), one row per answer
    sheets = []
    for v in done:
        df = pd.read_csv(eval_dir / f"preds_{v}.csv", keep_default_na=False)
        per_intent_rows = df.groupby("intent").sample(n=1, random_state=seed)
        rest = df.drop(per_intent_rows.index)
        sample = pd.concat([per_intent_rows, rest.sample(n=min(13, len(rest)), random_state=seed)])
        sample.insert(0, "model", v)
        sheets.append(sample)

    human_sheet = pd.concat(sheets).rename_axis("example_id").reset_index().sort_values(["example_id", "model"])
    for col in ["relevance_1_5", "accuracy_1_5", "coherence_1_5", "quality_1_5", "hallucination_flag", "notes"]:
        human_sheet[col] = ""
    human_sheet.to_csv(metrics_dir / "human_eval_sheet.csv", index=False)

    print(comp_df.to_string(index=False))
    print(f"\nPredictions: {eval_dir}\nMetrics and human sheet: {metrics_dir}")


if __name__ == "__main__":
    main()
