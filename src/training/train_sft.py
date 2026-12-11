"""Unified LoRA and QLoRA fine-tuning script using shared hyperparameters."""
import argparse
import inspect
import json
from pathlib import Path
import time

from datasets import Dataset
import pandas as pd
import peft
from peft import LoraConfig, prepare_model_for_kbit_training
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import trl
from trl import SFTConfig, SFTTrainer

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "configs" / "training.json"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_latest_checkpoint(ckpt_dir: Path) -> str | None:
    if not ckpt_dir.exists():
        return None
    ckpts = sorted(
        [p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    return str(ckpts[-1]) if ckpts else None


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def build_sft_config(
    cfg: dict, ckpt_dir: Path, bf16: bool, fp16: bool, max_steps: int, grad_ckpt: bool
) -> SFTConfig:
    sft = cfg["sft"]
    sig_params = inspect.signature(SFTConfig.__init__).parameters

    kwargs = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": sft["num_train_epochs"],
        "max_steps": max_steps,
        "per_device_train_batch_size": sft["per_device_train_batch_size"],
        "per_device_eval_batch_size": sft["per_device_eval_batch_size"],
        "gradient_accumulation_steps": sft["gradient_accumulation_steps"],
        "gradient_checkpointing": grad_ckpt,
        "learning_rate": sft["learning_rate"],
        "lr_scheduler_type": sft["lr_scheduler_type"],
        "weight_decay": sft["weight_decay"],
        "logging_steps": sft["logging_steps"],
        "save_strategy": sft["save_strategy"],
        "save_total_limit": sft["save_total_limit"],
        "load_best_model_at_end": sft["load_best_model_at_end"] if max_steps <= 0 else False,
        "metric_for_best_model": sft["metric_for_best_model"],
        "greater_is_better": sft["greater_is_better"],
        "packing": sft["packing"],
        "bf16": bf16,
        "fp16": fp16,
        "seed": cfg["seed"],
        "report_to": "none",
    }

    # Handle version differences cleanly across trl and transformers releases
    if "dataset_text_field" in sig_params:
        kwargs["dataset_text_field"] = "text"
    kwargs["max_length" if "max_length" in sig_params else "max_seq_length"] = cfg["max_length"]
    kwargs["eval_strategy" if "eval_strategy" in sig_params else "evaluation_strategy"] = (
        sft["eval_strategy"] if max_steps <= 0 else "no"
    )
    if "warmup_ratio" in sig_params:
        kwargs["warmup_ratio"] = sft["warmup_ratio"]
    else:
        kwargs["warmup_steps"] = sft["warmup_ratio"]

    return SFTConfig(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-1.5B-Instruct with LoRA or QLoRA.")
    parser.add_argument("--mode", choices=["lora", "qlora"], required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Override num_train_epochs from config.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Run a short timed test if > 0.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if available.")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing for faster training on 24GB+ GPUs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per_device_train_batch_size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps.")
    args = parser.parse_args()

    cfg = load_config()
    if args.epochs is not None:
        cfg["sft"]["num_train_epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["sft"]["per_device_train_batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["sft"]["gradient_accumulation_steps"] = args.grad_accum

    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    fp16 = use_cuda and not bf16
    compute_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)

    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet", columns=["text"])
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet", columns=["text"])
    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    val_ds = Dataset.from_pandas(val_df, preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model_kwargs = {dtype_key: compute_dtype}
    if use_cuda:
        model_kwargs["device_map"] = "auto"

    if args.mode == "qlora":
        import bitsandbytes as bnb

        q_cfg = cfg["qlora"]
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=q_cfg["load_in_4bit"],
            bnb_4bit_quant_type=q_cfg["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=q_cfg["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=compute_dtype,
        )
        bnb_version = bnb.__version__
    else:
        bnb_version = "not_used"

    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **model_kwargs)
    model.config.use_cache = False

    grad_ckpt = not args.no_grad_ckpt
    if args.mode == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )

    run_dir = OUTPUTS_DIR / args.mode
    ckpt_dir = run_dir / "checkpoints"
    adapter_dir = run_dir / "adapter"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    sft_args = build_sft_config(
        cfg, ckpt_dir, bf16=bf16, fp16=fp16, max_steps=args.max_steps, grad_ckpt=grad_ckpt
    )

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    tok_key = "processing_class" if "processing_class" in trainer_sig else "tokenizer"
    extra_trainer_kwargs = {tok_key: tokenizer}
    if "dataset_text_field" in trainer_sig and "dataset_text_field" not in inspect.signature(SFTConfig.__init__).parameters:
        extra_trainer_kwargs["dataset_text_field"] = "text"

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        **extra_trainer_kwargs,
    )

    trainable_params, total_params = count_parameters(trainer.model)
    resume_ckpt = find_latest_checkpoint(ckpt_dir) if args.resume else None

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_sec = time.perf_counter() - t0

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    history_df = pd.DataFrame(trainer.state.log_history)
    history_df.to_csv(METRICS_DIR / f"{args.mode}_history.csv", index=False)

    eval_losses = history_df["eval_loss"].dropna().tolist() if "eval_loss" in history_df else []
    summary = {
        "mode": args.mode,
        "model_id": cfg["model_id"],
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else "CPU",
        "compute_dtype": str(compute_dtype),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_params / total_params * 100, 3),
        "train_time_sec": round(elapsed_sec, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0,
        "train_loss": round(float(train_result.training_loss), 4),
        "best_eval_loss": round(float(min(eval_losses)), 4) if eval_losses else None,
        "resumed_from": resume_ckpt,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
            "bitsandbytes": bnb_version,
        },
    }

    with (METRICS_DIR / f"{args.mode}_run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
