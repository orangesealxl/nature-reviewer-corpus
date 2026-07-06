"""
Stage 4: PDF → Markdown conversion via MinerU, dispatched as SLURM jobs.

Design:
  1. Detect PDFs ready for conversion (stage3_done=1, stage4_done=0)
  2. Generate a batch manifest file listing PDF paths
  3. Submit a SLURM job via SSH that runs MinerU on the GPU node
  4. Monitor job completion and update DB

This stage does NOT run MinerU locally. It submits work to DeltaAI.
"""

import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import db
from config import (
    PDF_DIR,
    PYMUPDF_OUTPUT_DIR,
    SLURM_USER,
    SLURM_HOST,
    SLURM_REMOTE_PROJECT_DIR,
)

logger = logging.getLogger(__name__)

SLURM_SCRIPT = Path(__file__).parent.parent / "slurm" / "pymupdf_batch.sh"
BATCH_MANIFEST = Path(__file__).parent.parent / "data" / "mineru_batch_manifest.json"


def _check_gpu_available() -> bool:
    """Check if local GPU is available (for sanity warning)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _build_manifest(rows: list) -> list[dict]:
    """Build list of PDF → output path mappings."""
    manifest = []
    for row in rows:
        doi = row["doi"]
        article_id = row["article_id"] or doi.split("/", 1)[-1]
        pdf_path = PDF_DIR / f"{article_id}.pdf"
        out_dir = PYMUPDF_OUTPUT_DIR / article_id

        if not pdf_path.exists():
            logger.warning(f"{doi}: PDF not found at {pdf_path}, skipping")
            continue

        manifest.append({
            "doi": doi,
            "article_id": article_id,
            "pdf_path": str(pdf_path),
            "output_dir": str(out_dir),
        })
    return manifest


def _write_manifest(manifest: list[dict]) -> Path:
    BATCH_MANIFEST.write_text(json.dumps(manifest, indent=2))
    return BATCH_MANIFEST


def _submit_slurm_job(manifest_path: Path, job_name: str = "mineru_batch") -> str:
    """
    SCP manifest to remote, submit SLURM job, return job ID.
    Requires SSH key auth to SLURM_HOST.
    """
    if not all([SLURM_USER, SLURM_HOST, SLURM_REMOTE_PROJECT_DIR]):
        raise RuntimeError(
            "SLURM_USER, SLURM_HOST, SLURM_REMOTE_PROJECT_DIR must be set in .env"
        )

    remote_manifest = f"{SLURM_REMOTE_PROJECT_DIR}/data/mineru_batch_manifest.json"
    remote_script = f"{SLURM_REMOTE_PROJECT_DIR}/slurm/pymupdf_batch.sh"

    # SCP manifest
    scp_cmd = [
        "scp", str(manifest_path),
        f"{SLURM_USER}@{SLURM_HOST}:{remote_manifest}",
    ]
    logger.info(f"Copying manifest to {SLURM_HOST}...")
    result = subprocess.run(scp_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"SCP failed: {result.stderr}")

    # Submit job via SSH
    sbatch_cmd = (
        f"sbatch --job-name={job_name} "
        f"--export=MANIFEST_PATH={remote_manifest},"
        f"OUTPUT_BASE={SLURM_REMOTE_PROJECT_DIR}/data/pymupdf_output "
        f"{remote_script}"
    )
    ssh_cmd = ["ssh", f"{SLURM_USER}@{SLURM_HOST}", sbatch_cmd]
    logger.info(f"Submitting SLURM job on {SLURM_HOST}...")
    result = subprocess.run(ssh_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"sbatch failed: {result.stderr}")

    # Parse job ID from "Submitted batch job 12345"
    output = result.stdout.strip()
    job_id = output.split()[-1] if output else "unknown"
    logger.info(f"SLURM job submitted: {job_id}")
    return job_id


def _check_job_status(job_id: str) -> str:
    """Query SLURM job state via SSH. Returns: RUNNING|COMPLETED|FAILED|UNKNOWN"""
    if not all([SLURM_USER, SLURM_HOST]):
        return "UNKNOWN"
    cmd = f"sacct -j {job_id} --format=State --noheader | tail -1"
    result = subprocess.run(
        ["ssh", f"{SLURM_USER}@{SLURM_HOST}", cmd],
        capture_output=True, text=True, timeout=15,
    )
    state = result.stdout.strip().upper()
    if "COMPLETED" in state:
        return "COMPLETED"
    if "FAILED" in state or "CANCELLED" in state or "TIMEOUT" in state:
        return "FAILED"
    if "RUNNING" in state or "PENDING" in state:
        return "RUNNING"
    return "UNKNOWN"


def _collect_results(manifest: list[dict]) -> tuple[int, int]:
    """
    After SLURM job completes, check each output directory for MinerU results.
    Update DB for completed articles.
    Returns (success_count, fail_count).
    """
    success = 0
    fail = 0
    for entry in manifest:
        doi = entry["doi"]
        out_dir = Path(entry["output_dir"])
        article_id = entry["article_id"]

        # PyMuPDF output: {pymupdf_output}/{article_id}/{article_id}.md
        md_file = out_dir / f"{article_id}.md"

        if md_file.exists() and md_file.stat().st_size > 100:
            db.upsert_article(doi=doi, stage4_done=1)
            success += 1
        else:
            db.append_error(doi, "Stage4: PyMuPDF output not found after job completion")
            fail += 1

    return success, fail


def run(limit: int = None, wait_for_completion: bool = False):
    """
    Run Stage 4:
    1. Build manifest of PDFs to convert
    2. Submit SLURM job
    3. Optionally wait for completion and collect results
    """
    db.init_db()

    if not _check_gpu_available():
        logger.warning(
            "No local GPU detected (expected — Stage 4 runs on DeltaAI via SLURM)"
        )

    rows = db.fetch_articles_for_stage(4, limit=limit)
    if not rows:
        logger.info("Stage 4: no PDFs pending conversion")
        return {"submitted": 0, "manifest_size": 0}

    manifest = _build_manifest(rows)
    if not manifest:
        logger.info("Stage 4: no valid PDFs found in manifest")
        return {"submitted": 0, "manifest_size": 0}

    manifest_path = _write_manifest(manifest)
    logger.info(f"Stage 4: manifest written ({len(manifest)} PDFs) → {manifest_path}")

    try:
        job_id = _submit_slurm_job(manifest_path)
    except RuntimeError as e:
        logger.error(f"Stage 4: SLURM submission failed: {e}")
        return {"submitted": 0, "error": str(e)}

    if not wait_for_completion:
        logger.info(
            f"Stage 4: SLURM job {job_id} submitted. "
            f"Re-run with --collect after job completes to update DB."
        )
        return {"submitted": len(manifest), "job_id": job_id}

    # Wait loop
    logger.info(f"Stage 4: waiting for job {job_id} to complete...")
    while True:
        time.sleep(60)
        status = _check_job_status(job_id)
        logger.info(f"Stage 4: job {job_id} status: {status}")
        if status in ("COMPLETED", "FAILED"):
            break

    if status == "FAILED":
        logger.error(f"Stage 4: SLURM job {job_id} failed")
        return {"submitted": len(manifest), "job_id": job_id, "status": "FAILED"}

    success, fail = _collect_results(manifest)
    logger.info(f"Stage 4 complete: {success} converted, {fail} failed | job {job_id}")
    return {
        "submitted": len(manifest),
        "job_id": job_id,
        "converted": success,
        "failed": fail,
    }


def collect(manifest_path: Path = None):
    """
    Collect results from a previously submitted SLURM job.
    Call this after the job has completed.
    """
    db.init_db()
    mp = manifest_path or BATCH_MANIFEST
    if not mp.exists():
        raise FileNotFoundError(f"Manifest not found: {mp}")

    manifest = json.loads(mp.read_text())
    success, fail = _collect_results(manifest)
    logger.info(f"Stage 4 collect: {success} successful, {fail} failed")
    return {"converted": success, "failed": fail}
