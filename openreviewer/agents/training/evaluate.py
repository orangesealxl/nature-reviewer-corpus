"""
evaluate.py
───────────
Generate sample peer reviews from a fine-tuned OpenReviewer checkpoint and
save them alongside the ground-truth reviews for manual inspection.

Usage (on DeltaAI, inside the openreviewer conda env):

  # Evaluate the latest Phase 2 checkpoint:
  python -m agents.training.evaluate \
      --model  /projects/bgjc/cjiang1/OpenReviewer/models/Qwen3.5-35B-A3B \
      --adapter /projects/bgjc/cjiang1/OpenReviewer/checkpoints/phase2/best \
      --data    /projects/bgjc/cjiang1/OpenReviewer/data/training/swift/val.jsonl \
      --output  /projects/bgjc/cjiang1/OpenReviewer/eval/phase2 \
      --n-samples 20

  # Quick sanity check (no adapter — baseline model):
  python -m agents.training.evaluate \
      --model  /path/to/Qwen3.5-35B-A3B \
      --data   /path/to/val.jsonl \
      --n-samples 5

The script uses MS-SWIFT's `PtEngine` for inference (no vLLM required).
"""

import argparse
import json
import logging
import random
import textwrap
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


# ── Inference helper ──────────────────────────────────────────────────────────

def build_engine(model_path: str, adapter_path: str | None, max_length: int):
    """Build a MS-SWIFT PtEngine (PyTorch inference backend)."""
    from swift.llm import PtEngine, RequestConfig, get_model_tokenizer

    engine_kwargs = dict(
        model_id_or_path=model_path,
        max_batch_size=1,
    )
    if adapter_path:
        engine_kwargs["adapters"] = [adapter_path]

    engine = PtEngine(**engine_kwargs)
    return engine


def generate_review(engine, messages: list[dict], max_new_tokens: int = 1024) -> str:
    """Generate a review given a list of messages (system + user context)."""
    from swift.llm import RequestConfig, InferRequest

    # Strip the final assistant turn — that's what we want to generate
    prompt_messages = [m for m in messages if not (
        m["role"] == "assistant" and m is messages[-1]
    )]

    request = InferRequest(messages=prompt_messages)
    config = RequestConfig(
        max_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.05,
    )

    resp = engine.infer([request], request_config=config)
    return resp[0].choices[0].message.content


# ── Scoring utilities ─────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    return len(text.split())


def sentence_count(text: str) -> int:
    import re
    return len(re.findall(r"[.!?]+", text))


def simple_rouge1(hypothesis: str, reference: str) -> float:
    """Word-overlap F1 (approximation of ROUGE-1)."""
    hyp_words = set(hypothesis.lower().split())
    ref_words = set(reference.lower().split())
    if not hyp_words or not ref_words:
        return 0.0
    common = hyp_words & ref_words
    precision = len(common) / len(hyp_words)
    recall = len(common) / len(ref_words)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ── Report writer ─────────────────────────────────────────────────────────────

def write_comparison(
    out_dir: Path,
    idx: int,
    messages: list[dict],
    generated: str,
    rouge1: float,
):
    """Write a side-by-side generated vs. ground-truth comparison file."""
    out_dir.mkdir(parents=True, exist_ok=True)

    ground_truth = messages[-1]["content"]
    paper_text   = next(m["content"] for m in messages if m["role"] == "user")

    report = f"""\
{'=' * 72}
Sample {idx + 1:03d}   ROUGE-1 F1 = {rouge1:.3f}
{'=' * 72}

── PAPER EXCERPT (first 1000 chars) ────────────────────────────────────────
{paper_text[:1000]}...

── GENERATED REVIEW ────────────────────────────────────────────────────────
{generated}

── GROUND TRUTH ────────────────────────────────────────────────────────────
{ground_truth}

{'─' * 72}
Generated words : {word_count(generated)}
Reference words : {word_count(ground_truth)}
"""

    out_path = out_dir / f"sample_{idx + 1:03d}.txt"
    out_path.write_text(report, encoding="utf-8")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate sample reviews from OpenReviewer checkpoint"
    )
    parser.add_argument("--model",     required=True, help="Path to base model")
    parser.add_argument("--adapter",   default=None,  help="Path to LoRA adapter (optional)")
    parser.add_argument("--data",      required=True, help="Validation JSONL file")
    parser.add_argument("--output",    required=True, help="Output directory")
    parser.add_argument("--n-samples", type=int, default=20,
                        help="Number of val samples to evaluate (default: 20)")
    parser.add_argument("--max-new-tokens", type=int, default=1024,
                        help="Max tokens to generate per review (default: 1024)")
    parser.add_argument("--seed",  type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    random.seed(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info(f"Loading validation data from {args.data}")
    with open(args.data, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    n = min(args.n_samples, len(samples))
    chosen = random.sample(samples, n)
    logger.info(f"Evaluating {n} samples")

    # ── Build engine ──────────────────────────────────────────────────────────
    logger.info(f"Loading model: {args.model}")
    if args.adapter:
        logger.info(f"Loading adapter: {args.adapter}")
    engine = build_engine(args.model, args.adapter, max_length=32768)

    # ── Generate & score ──────────────────────────────────────────────────────
    rouge1_scores = []
    results = []

    for i, sample in enumerate(chosen):
        messages = sample["messages"]
        logger.info(f"  [{i+1}/{n}] Generating review…")

        generated = generate_review(engine, messages, args.max_new_tokens)
        ground_truth = messages[-1]["content"]
        score = simple_rouge1(generated, ground_truth)
        rouge1_scores.append(score)

        write_comparison(out_dir, i, messages, generated, score)
        results.append({
            "sample_idx": i,
            "rouge1_f1": round(score, 4),
            "generated_words": word_count(generated),
            "reference_words": word_count(ground_truth),
        })
        logger.info(f"    ROUGE-1: {score:.3f}  gen={word_count(generated)}w  ref={word_count(ground_truth)}w")

    # ── Summary ───────────────────────────────────────────────────────────────
    avg_rouge = sum(rouge1_scores) / len(rouge1_scores)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "adapter": args.adapter,
        "n_samples": n,
        "avg_rouge1_f1": round(avg_rouge, 4),
        "samples": results,
    }

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("")
    logger.info("─" * 50)
    logger.info(f"Evaluation complete: {n} samples")
    logger.info(f"Avg ROUGE-1 F1 : {avg_rouge:.4f}")
    logger.info(f"Results saved  : {out_dir}/")
    logger.info("─" * 50)


if __name__ == "__main__":
    main()
