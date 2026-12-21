from dotenv import load_dotenv

load_dotenv()

import os

# Base & Root Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Database & Storage Paths
DB_PATH = os.path.join(DATA_DIR, "carriers.db")
CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")
CARRIERS_JSON_PATH = os.path.join(DATA_DIR, "carriers.json")
FEEDBACK_PATH = os.path.join(DATA_DIR, "feedback.json")
CHROMA_COLLECTION_NAME = "freight_carriers"

# Model Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"

# LLM & Search Configuration (centralized env var reads)
DEFAULT_AGENT_MODEL = "qwen/qwen3.8-27b"  # single source of truth for the default Groq model
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
AGENT_MODEL = os.getenv("AGENT_MODEL", DEFAULT_AGENT_MODEL)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
FMCSA_WEB_KEY = os.getenv("FMCSA_WEB_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
def _parse_max_output_tokens(raw: str | None, default: int = 950) -> int:
    """Parse MAX_OUTPUT_TOKENS into a safe positive integer."""
    if raw is None or not raw.strip():
        return default
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return default


MAX_OUTPUT_TOKENS = _parse_max_output_tokens(os.getenv("MAX_OUTPUT_TOKENS"), default=950)

# Retrieval Parameters
SEMANTIC_POOL_SIZE = 15
SEMANTIC_RETRIEVAL_K = 5

# UI & Agent Session Configuration
MAX_QUERIES_PER_SESSION = 10
CONVERSATION_WINDOW = 8
TOOL_TRUNCATION_LIMIT = 12000
