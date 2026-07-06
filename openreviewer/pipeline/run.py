"""
NatComms Pipeline Orchestrator CLI
Usage: python run.py [OPTIONS]
"""

import logging
import sys
from pathlib import Path

import click

# Add project root to path so stages can import db, config, utils
sys.path.insert(0, str(Path(__file__).parent))

import db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run")


@click.group()
def cli():
    """NatComms SFT Dataset Pipeline"""
    pass


@cli.command()
@click.option("--limit", default=None, type=int, help="Max DOIs to insert")
def stage0(limit):
    """Stage 0: DOI discovery via CrossRef"""
    from stages.stage0_discover import run
    result = run(limit=limit)
    click.echo(f"Stage 0 done: {result}")


@cli.command()
@click.option("--limit", default=None, type=int, help="Max articles to check")
def stage1(limit):
    """Stage 1: TPR filter (Mac Mini, no GPU)"""
    from stages.stage1_tpr_filter import run
    result = run(limit=limit)
    click.echo(f"Stage 1 done: {result}")


@cli.command()
def stage2():
    """Stage 2: Full-text XML download (OA API, rate-limited)"""
    from stages.stage2_fulltext import run
    result = run()
    click.echo(f"Stage 2 done: {result}")


@cli.command()
@click.option("--limit", default=None, type=int, help="Max PDFs to download")
@click.option("--workers", default=1, type=int, help="Parallel workers")
def stage3(limit, workers):
    """Stage 3: Peer review PDF download"""
    from stages.stage3_review_pdf import run
    result = run(limit=limit, workers=workers)
    click.echo(f"Stage 3 done: {result}")


@cli.command()
@click.option("--limit", default=None, type=int, help="Max PDFs in this SLURM job")
@click.option("--wait", is_flag=True, help="Wait for SLURM job completion")
@click.option("--collect-only", is_flag=True, help="Only collect results from previous job")
def stage4(limit, wait, collect_only):
    """Stage 4: PDF→Markdown via MinerU (SLURM job submission)"""
    from stages.stage4_convert import run, collect
    if collect_only:
        result = collect()
    else:
        result = run(limit=limit, wait_for_completion=wait)
    click.echo(f"Stage 4 done: {result}")


@cli.command()
@click.option("--limit", default=None, type=int, help="Max articles to process")
def stage5(limit):
    """Stage 5: Parse, filter, synthesize summaries"""
    from stages.stage5_parse import run
    result = run(limit=limit)
    click.echo(f"Stage 5 done: {result}")


@cli.command()
def stage6():
    """Stage 6: Assemble final Parquet dataset"""
    from stages.stage6_assemble import run
    result = run()
    click.echo(f"Stage 6 done: {result}")


@cli.command()
def status():
    """Show pipeline status report"""
    db.init_db()
    report = db.status_report()
    click.echo("\n=== NatComms Pipeline Status ===")
    click.echo(f"  Total DOIs discovered:     {report['total_dois']:,}")
    click.echo(f"  TPR confirmed (Stage 1):   {report['tpr_confirmed']:,}")
    click.echo(f"  TPR absent:                {report['tpr_absent']:,}")
    click.echo(f"  TPR unknown:               {report['tpr_unknown']:,}")
    click.echo(f"  Full-text downloaded:      {report['fulltext_downloaded']:,}")
    click.echo(f"  PDF downloaded:            {report['pdf_downloaded']:,}")
    click.echo(f"  PDF converted (MinerU):    {report['pdf_converted']:,}")
    click.echo(f"  Passed quality filter:     {report['passed_filter']:,}")
    click.echo(f"  In final dataset:          {report['in_dataset']:,}")
    click.echo(f"  OA API hits today:         {report['oa_api_hits_today']}/480")
    click.echo("")


@cli.command()
@click.option("--stages", default="2,3", help="Comma-separated stage numbers to run in daemon mode")
def daemon(stages):
    """Daemon mode: run specified stages continuously (respects daily rate limits)"""
    import time
    stage_nums = [int(s.strip()) for s in stages.split(",")]

    stage_runners = {
        2: ("stages.stage2_fulltext", "run", {}),
        3: ("stages.stage3_review_pdf", "run", {}),
    }

    for s in stage_nums:
        if s not in stage_runners:
            click.echo(f"Daemon mode not supported for stage {s}")
            return

    click.echo(f"Daemon mode: running stages {stage_nums} continuously")
    db.init_db()

    while True:
        for s in stage_nums:
            mod_name, fn_name, kwargs = stage_runners[s]
            mod = __import__(mod_name, fromlist=[fn_name])
            fn = getattr(mod, fn_name)
            try:
                result = fn(**kwargs)
                logger.info(f"Daemon stage {s}: {result}")
                if result.get("budget_exhausted"):
                    click.echo(f"Stage {s}: daily budget exhausted, sleeping until midnight...")
            except Exception as e:
                logger.error(f"Daemon stage {s} error: {e}")

        # Sleep 1 hour between cycles
        logger.info("Daemon: sleeping 1 hour")
        time.sleep(3600)


@cli.command()
@click.option("--output", default="data/natcomms_sft_v1", help="Output directory")
def export(output):
    """Export final dataset to specified directory"""
    import shutil
    from config import DATASET_DIR
    out_path = Path(output)
    out_path.mkdir(parents=True, exist_ok=True)

    for parquet_file in DATASET_DIR.glob("*.parquet"):
        dest = out_path / parquet_file.name
        shutil.copy2(parquet_file, dest)
        click.echo(f"Exported: {parquet_file.name} → {dest}")

    click.echo(f"\nDataset exported to: {out_path.resolve()}")


# ── Convenience: run single stage by number ─────────────────────────────────

@cli.command(name="run-stage")
@click.argument("stage_num", type=int)
@click.option("--limit", default=None, type=int)
def run_stage(stage_num, limit):
    """Run a specific stage by number (0-6)"""
    runners = {
        0: lambda: __import__("stages.stage0_discover", fromlist=["run"]).run(limit=limit),
        1: lambda: __import__("stages.stage1_tpr_filter", fromlist=["run"]).run(limit=limit),
        2: lambda: __import__("stages.stage2_fulltext", fromlist=["run"]).run(),
        3: lambda: __import__("stages.stage3_review_pdf", fromlist=["run"]).run(limit=limit),
        4: lambda: __import__("stages.stage4_convert", fromlist=["run"]).run(limit=limit),
        5: lambda: __import__("stages.stage5_parse", fromlist=["run"]).run(limit=limit),
        6: lambda: __import__("stages.stage6_assemble", fromlist=["run"]).run(),
    }
    if stage_num not in runners:
        click.echo(f"Invalid stage: {stage_num} (must be 0–6)")
        return
    db.init_db()
    result = runners[stage_num]()
    click.echo(f"Stage {stage_num} done: {result}")


if __name__ == "__main__":
    cli()
