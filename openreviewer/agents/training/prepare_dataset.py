"""
prepare_dataset.py
──────────────────
Converts the OpenReviewer training JSONL files into the format expected by
MS-SWIFT: each line is {"messages": [{"role": ..., "content": ...}, ...]}.

The source files have extra fields (paper_id, domain, reviewer_id, etc.) that
MS-SWIFT ignores but can cause issues with strict parsers — this script strips
them cleanly.

Combines single_round + multi_round into merged train/val splits.

Usage (run from project root):
  python -m agents.training.prepare_dataset
  python -m agents.training.prepare_dataset --data-dir /path/to/training \
      --output-dir /path/to/output

Output:
  <output-dir>/train.jsonl   — 1198 samples (991 single + 207 multi-round)
  <output-dir>/val.jsonl     —  133 samples (110 single +  23 multi-round)
"""

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _convert_to_swift(record: dict) -> dict:
    """Extract the 'messages' key and discard all other metadata."""
    messages = record["messages"]
    # Basic sanity check
    assert messages and messages[-1]["role"] == "assistant", \
        f"Last message must be assistant turn, got: {messages[-1]['role']}"
    return {"messages": messages}


def merge_and_write(
    sources: list[Path],
    output_path: Path,
    split_name: str,
) -> int:
    """Merge multiple JSONL source files into one MS-SWIFT-compatible file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(output_path, "w", encoding="utf-8") as fout:
        for src in sources:
            if not src.exists():
                logger.warning(f"  Skipping missing file: {src}")
                continue
            n = 0
            with open(src, encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    swift_record = _convert_to_swift(record)
                    fout.write(json.dumps(swift_record, ensure_ascii=False) + "\n")
                    n += 1
            logger.info(f"  {src.name}: {n} samples → {split_name}")
            total += n
    return total


def main():
    parser = argparse.ArgumentParser(
        description="Prepare OpenReviewer datasets for MS-SWIFT training"
    )
    parser.add_argument(
        "--data-dir",
        default="data/training",
        help="Directory containing source JSONL files (default: data/training)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/training/swift",
        help="Output directory for MS-SWIFT JSONL files (default: data/training/swift)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Source dir : {data_dir.resolve()}")
    logger.info(f"Output dir : {out_dir.resolve()}")

    # ── Training split ─────────────────────────────────────────────────────────
    # identity_samples.jsonl: teaches the model its name/role (OpenReviewer).
    # Repeated 10× so identity signal is not drowned out by peer-review samples.
    identity_src = data_dir / "identity_samples.jsonl"
    if identity_src.exists():
        repeated_identity = out_dir / "_identity_repeated.jsonl"
        with open(repeated_identity, "w", encoding="utf-8") as fout:
            with open(identity_src, encoding="utf-8") as fin:
                lines = fin.readlines()
            for _ in range(10):
                fout.writelines(lines)
        logger.info(f"  identity_samples × 10 → train")
    else:
        repeated_identity = None
        logger.warning(f"  identity_samples.jsonl not found, skipping identity training")

    train_sources = [
        data_dir / "single_round_train.jsonl",
        data_dir / "multi_round_train.jsonl",
    ]
    if repeated_identity:
        train_sources.append(repeated_identity)

    n_train = merge_and_write(
        sources=train_sources,
        output_path=out_dir / "train.jsonl",
        split_name="train",
    )

    # ── Validation split ───────────────────────────────────────────────────────
    n_val = merge_and_write(
        sources=[
            data_dir / "single_round_val.jsonl",
            data_dir / "multi_round_val.jsonl",
        ],
        output_path=out_dir / "val.jsonl",
        split_name="val",
    )

    logger.info("")
    logger.info(f"Done: {n_train} train samples, {n_val} val samples")
    logger.info(f"Files written to: {out_dir.resolve()}/")


if __name__ == "__main__":
    main()
