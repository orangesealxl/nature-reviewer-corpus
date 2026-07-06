import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# ── V2 DB (read-only: fulltext, peer_reviews, articles) ───────────────────
V2_DB_PATH = Path(os.getenv("V2_DB_PATH", "/projects/bgjc/cjiang1/OpenReviewer/v2/data/pipeline.db"))

# ── V3 DB (read-write: CoT progress tracking) ─────────────────────────────
V3_DB_PATH = Path(os.getenv("V3_DB_PATH", BASE_DIR / "../data/pipeline_v3.db"))

# ── Dataset output ─────────────────────────────────────────────────────────
DATASET_DIR = Path(os.getenv("DATASET_DIR", BASE_DIR / "../data/dataset"))
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# ── LLM: vLLM server (Qwen3.5-35B-A3B, thinking mode enabled) ────────────
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:18789/v1")
LOCAL_LLM_API_KEY  = os.getenv("LOCAL_LLM_API_KEY", "dummy")
LOCAL_LLM_MODEL    = os.getenv("LOCAL_LLM_MODEL", "/projects/bgjc/cjiang1/OpenReviewer/models/Qwen3.5-35B-A3B/")

# ── Stage 7: CoT generation limits ────────────────────────────────────────
MAX_PAPER_CHARS = 24000   # ~6000 tokens — leaves room for thinking output
MAX_COT_TOKENS  = None    # no limit, let model finish naturally

# ── Stage 8: Dataset split (same as V2) ───────────────────────────────────
TEST_SIZE   = 400
VAL_SIZE    = 1000
RANDOM_SEED = 42

# ── Token filter (final training sample) ─────────────────────────────────
MAX_TOKENS = 32000

# ── System prompt (same as V2) ────────────────────────────────────────────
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
