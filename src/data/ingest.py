"""Download the Bitext dataset and save a raw local copy."""
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "bitext.parquet"


def main() -> None:
    ds = load_dataset(DATASET_ID)
    print(ds)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    ds["train"].to_parquet(str(RAW_PATH))
    print(f"Saved {ds['train'].num_rows} rows to {RAW_PATH}")


if __name__ == "__main__":
    main()