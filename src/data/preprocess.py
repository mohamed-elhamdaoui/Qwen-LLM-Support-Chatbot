"""Clean raw Bitext data, create leakage-free 80/10/10 splits, and format with Qwen Chat Template."""
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

SEED = 42
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LENGTH = 512
SYSTEM_PROMPT = "You are a helpful e-commerce customer support assistant."

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "bitext.parquet"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"


def clean_text(text: str, preserve_newlines: bool = False) -> str:
    """Apply moderate cleaning: keep case, punctuation, and placeholders intact."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_newlines:
        text = re.sub(r"[ \t]+", " ", text)
        return "\n".join(line.strip() for line in text.split("\n")).strip()
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_grouping(text: str) -> str:
    """Build a lowercase single-spaced key to keep identical instructions together."""
    return " ".join(text.lower().split())


def format_chat(tokenizer: AutoTokenizer, instruction: str, response: str) -> str:
    """Format one turn pair with the Qwen2.5 Chat Template and shared system prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def main() -> None:
    df = pd.read_parquet(RAW_PATH).copy()

    # 1. Moderate text cleaning
    df["instruction"] = df["instruction"].astype(str).apply(
        lambda s: clean_text(s, preserve_newlines=False)
    )
    df["response"] = df["response"].astype(str).apply(
        lambda s: clean_text(s, preserve_newlines=True)
    )
    df["norm_instruction"] = df["instruction"].apply(normalize_for_grouping)

    # Verify zero label conflicts inside each normalized instruction group
    intent_per_group = df.groupby("norm_instruction")["intent"].nunique()
    assert (intent_per_group == 1).all(), "Found normalized instruction with multiple intents!"

    # 2. Group-aware stratified split (80 / 10 / 10)
    groups = (
        df.groupby("norm_instruction", sort=False)["intent"]
        .first()
        .reset_index()
    )
    train_groups, temp_groups = train_test_split(
        groups,
        test_size=0.20,
        stratify=groups["intent"],
        random_state=SEED,
    )
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.50,
        stratify=temp_groups["intent"],
        random_state=SEED,
    )

    train_keys = set(train_groups["norm_instruction"])
    val_keys = set(val_groups["norm_instruction"])
    test_keys = set(test_groups["norm_instruction"])

    # Assert zero leakage across splits
    assert train_keys.isdisjoint(val_keys), "Leakage between train and val!"
    assert train_keys.isdisjoint(test_keys), "Leakage between train and test!"
    assert val_keys.isdisjoint(test_keys), "Leakage between val and test!"

    splits = {
        "train": df[df["norm_instruction"].isin(train_keys)].copy(),
        "val": df[df["norm_instruction"].isin(val_keys)].copy(),
        "test": df[df["norm_instruction"].isin(test_keys)].copy(),
    }
    assert sum(len(s) for s in splits.values()) == len(df), "Row count mismatch after split!"

    # 3. Format with Qwen2.5 Chat Template and compute token lengths
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    cols_to_save = ["flags", "category", "intent", "instruction", "response", "text", "chat_tokens"]

    for name, split_df in splits.items():
        split_df["text"] = [
            format_chat(tokenizer, q, a)
            for q, a in zip(split_df["instruction"], split_df["response"])
        ]
        split_df["chat_tokens"] = [
            len(ids)
            for ids in tokenizer(split_df["text"].tolist(), add_special_tokens=False)["input_ids"]
        ]

        out_path = PROCESSED_DIR / f"{name}.parquet"
        split_df[cols_to_save].to_parquet(out_path, index=False)

        summary_rows.append({
            "split": name,
            "rows": len(split_df),
            "percent": round(len(split_df) / len(df) * 100, 2),
            "unique_norm_instructions": split_df["norm_instruction"].nunique(),
            "unique_intents": split_df["intent"].nunique(),
            "mean_tokens": round(split_df["chat_tokens"].mean(), 1),
            "max_tokens": int(split_df["chat_tokens"].max()),
            "pct_over_512": round((split_df["chat_tokens"] > MAX_LENGTH).mean() * 100, 2),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(METRICS_DIR / "split_summary.csv", index=False)

    print("Leakage check passed: 0 shared normalized instructions across splits.")
    print(summary_df.to_string(index=False))
    print(f"\nSaved processed splits to {PROCESSED_DIR}")
    print(f"Saved split summary to {METRICS_DIR / 'split_summary.csv'}")


if __name__ == "__main__":
    main()
