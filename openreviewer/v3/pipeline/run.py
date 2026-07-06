"""
V3 Pipeline CLI.

Usage:
  python run.py stage7          # CoT generation (resume-safe)
  python run.py stage8          # Dataset assembly
  python run.py stage7 --limit 100   # Test run
"""

import logging
import sys
import click

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


@click.group()
def cli():
    pass


@cli.command()
@click.option("--limit", default=None, type=int, help="Max articles to process (for testing)")
@click.option("--shard-id", default=None, type=int, help="Shard index for parallel jobs (0-based)")
@click.option("--num-shards", default=None, type=int, help="Total number of parallel shards")
def stage7(limit, shard_id, num_shards):
    """Stage 7: Generate CoT via Qwen3 thinking mode."""
    from stages.stage7_cot import run
    result = run(limit=limit, shard_id=shard_id, num_shards=num_shards)
    print(f"Stage 7 done: {result}")


@cli.command()
def stage8():
    """Stage 8: Assemble V3 Parquet dataset."""
    from stages.stage8_assemble import run
    result = run()
    print(f"Stage 8 done: {result}")


if __name__ == "__main__":
    cli()
