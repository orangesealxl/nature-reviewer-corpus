import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "pipeline.db"))
PDF_DIR = DATA_DIR / "review_pdfs"
XML_DIR = DATA_DIR / "fulltext_xml"
MINERU_OUTPUT_DIR = DATA_DIR / "mineru_output"      # legacy, kept for reference
PYMUPDF_OUTPUT_DIR = DATA_DIR / "pymupdf_output"   # active: PyMuPDF direct extraction
DATASET_DIR = DATA_DIR / "dataset"

for _d in [DATA_DIR, PDF_DIR, XML_DIR, MINERU_OUTPUT_DIR, PYMUPDF_OUTPUT_DIR, DATASET_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── API Keys ───────────────────────────────────────────────────────────────
OPENACCESS_API_KEY = os.getenv("OPENACCESS_API_KEY")
CROSSREF_MAILTO = os.getenv("CROSSREF_MAILTO", "user@example.com")

# ── LLM: Local Mac Mini (Stage 5 summary synthesis) ──────────────────────
# Qwen3.5-9B-IQ4_XS served via Ollama on Mac Mini
# Start: ollama serve  (API at http://localhost:11434, OpenAI-compatible)
# Model: ollama run qwen3.5:9b-iq4-xs
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
LOCAL_LLM_API_KEY  = os.getenv("LOCAL_LLM_API_KEY", "ollama")   # Ollama ignores key, needs non-empty
LOCAL_LLM_MODEL    = os.getenv("LOCAL_LLM_MODEL", "qwen3.5:9b-iq4-xs")

# ── LLM: Remote / fallback (optional, e.g. DeltaAI inference endpoint) ────
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18789/v1")
LLM_API_KEY  = os.getenv("LLM_API_KEY", "")
LLM_MODEL    = os.getenv("LLM_MODEL", "qwen3.5-35b-a3b-instruct")

# ── SLURM (DeltaAI, for Stage 4) ──────────────────────────────────────────
SLURM_USER = os.getenv("SLURM_USER", "")
SLURM_HOST = os.getenv("SLURM_HOST", "")
SLURM_REMOTE_PROJECT_DIR = os.getenv("SLURM_REMOTE_PROJECT_DIR", "")

# ── Nature Communications ─────────────────────────────────────────────────
NATCOMMS_ISSN = "2041-1723"
NATCOMMS_BASE_URL = "https://www.nature.com/articles"
SPRINGER_STATIC_BASE = "https://static-content.springer.com"

# ── Rate Limits ────────────────────────────────────────────────────────────
OA_API_RATE_PER_MIN = 100
OA_API_RATE_PER_DAY = 500
OA_API_DAILY_BUFFER = 20        # stop at 480/day

CROSSREF_RATE_PER_SEC = 1.0     # polite pool
SCRAPER_RATE_PER_SEC = 0.5      # 2s between nature.com requests

# ── Stage 1: TPR Filter (runs on Mac Mini, no GPU) ────────────────────────
STAGE1_BATCH_SIZE = 200

# ── Stage 5: Quality Filters ──────────────────────────────────────────────
MIN_PAPER_WORDS = 3000
MAX_PAPER_WORDS = 25000
MIN_REVIEW_WORDS_PER_REVIEWER = 200
MIN_REVIEWERS = 2
MAX_REVIEWERS = 5
MIN_PARSE_CONFIDENCE = 0.8
MAX_GARBAGE_RATIO = 0.30

# ── Stage 6: Dataset Split ────────────────────────────────────────────────
TEST_SIZE = 400
VAL_SIZE = 1000
RANDOM_SEED = 42

# ── System Prompt ─────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an expert peer reviewer for Nature Communications, a multidisciplinary "
    "open-access journal covering the natural sciences including biology, chemistry, physics, "
    "earth sciences, and medicine. You follow best practices and evaluate manuscripts according "
    "to Nature Communications reviewing standards.\n\n"
    "When reviewing, consider:\n"
    "1. Significance and novelty of the findings relative to the current literature\n"
    "2. Technical soundness: appropriateness of methods, statistical rigor, reproducibility\n"
    "3. Quality and completeness of supporting evidence for all major claims\n"
    "4. Clarity of presentation: figures, writing, data availability\n"
    "5. Appropriate scope for Nature Communications (broad scientific interest required)\n\n"
    "Your review must be written in markdown format and follow the provided review template. "
    "Be critical and constructive. Identify both strengths and specific weaknesses. "
    "Your recommendation should reflect a realistic assessment of publication readiness."
)

REVIEW_TEMPLATE = """\
# Peer Review

## Summary
{summary}

## Major Concerns
{major_concerns}

## Minor Concerns
{minor_concerns}

## Recommendation
{recommendation}

---
{reviewer_sections}
"""
