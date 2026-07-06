"""
prepare_dataset_v3.py
──────────────────────
Converts V3 Stage 8 Parquet files into MS-SWIFT JSONL format.

V3 Parquet files (from Stage 8):
  natcomms_thinking_train.parquet
  natcomms_thinking_validation.parquet
  natcomms_thinking_test.parquet

Output:
  <output-dir>/train.jsonl
  <output-dir>/val.jsonl

Usage:
  python -m agents.training.prepare_dataset_v3
  python -m agents.training.prepare_dataset_v3 \
      --parquet-dir /projects/bgjc/cjiang1/OpenReviewer/v3/data/dataset \
      --output-dir  /projects/bgjc/cjiang1/OpenReviewer/v3/data/training/swift
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def parquet_to_jsonl(parquet_path: Path, output_path: Path) -> int:
    """Convert a V3 Parquet file to MS-SWIFT JSONL (messages only)."""
    if not parquet_path.exists():
        logger.warning(f"Skipping missing file: {parquet_path}")
        return 0

    df = pd.read_parquet(parquet_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(output_path, "w", encoding="utf-8") as fout:
        for _, row in df.iterrows():
            messages = json.loads(row["messages"])
            fout.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            n += 1

    avg_tokens = int(df["token_count"].mean()) if "token_count" in df.columns else 0
    logger.info(f"  {parquet_path.name}: {n} samples → {output_path.name} (avg_tokens={avg_tokens})")
    return n


def main():
    parser = argparse.ArgumentParser(description="Prepare V3 dataset for MS-SWIFT training")
    parser.add_argument(
        "--parquet-dir",
        default="/projects/bgjc/cjiang1/OpenReviewer/v3/data/dataset",
        help="Directory containing V3 Stage 8 Parquet files",
    )
    parser.add_argument(
        "--output-dir",
        default="/projects/bgjc/cjiang1/OpenReviewer/v3/data/training/swift",
        help="Output directory for MS-SWIFT JSONL files",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parquet_dir = Path(args.parquet_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Parquet dir : {parquet_dir.resolve()}")
    logger.info(f"Output dir  : {out_dir.resolve()}")

    n_train = parquet_to_jsonl(
        parquet_dir / "natcomms_thinking_train.parquet",
        out_dir / "train.jsonl",
    )
    n_val = parquet_to_jsonl(
        parquet_dir / "natcomms_thinking_validation.parquet",
        out_dir / "val.jsonl",
    )

    logger.info(f"Done: {n_train} train samples, {n_val} val samples → {out_dir}/")


if __name__ == "__main__":
    main()
