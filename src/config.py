import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Thư mục dữ liệu & log
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
QDRANT_DIR = DATA_DIR / "qdrant_db"
BM25_DIR = PROCESSED_DIR / "bm25_index"
LOGS_DIR = DATA_DIR / "logs"

PARENTS_FILE = PROCESSED_DIR / "parents.jsonl"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
INDEX_MANIFEST_FILE = PROCESSED_DIR / "index_manifest.json"
RAG_TRACE_LOG_FILE = LOGS_DIR / "rag_traces.jsonl"

# Cấu hình Qdrant (ưu tiên Docker/Server qua QDRANT_URL; để trống sẽ dùng QDRANT_DIR cục bộ)
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip()
QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "60"))
COLLECTION_NAME = "vn_legal_rag"

# Mô hình Local (tối ưu cho RTX 3050 4GB VRAM)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "AITeamVN/Vietnamese_Embedding")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "AITeamVN/Vietnamese_Reranker")
DEVICE = os.getenv("DEVICE", "cuda")
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

# Cấu hình Guardrail, Verifier & Dual-Query
OOS_RERANK_THRESHOLD = float(os.getenv("OOS_RERANK_THRESHOLD", "0.0004"))
ENABLE_DUAL_QUERY = os.getenv("ENABLE_DUAL_QUERY", "true").lower() == "true"
ENABLE_PII_MASKING = os.getenv("ENABLE_PII_MASKING", "true").lower() == "true"
ENABLE_VERIFIER = os.getenv("ENABLE_VERIFIER", "true").lower() == "true"
VERIFIER_MAX_RETRIES = int(os.getenv("VERIFIER_MAX_RETRIES", "1"))

# Cấu hình Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Phase 8: Response Cache & Operations
ENABLE_RESPONSE_CACHE = os.getenv("ENABLE_RESPONSE_CACHE", "true").lower() in ("1", "true", "yes")
RESPONSE_CACHE_DB_FILE = Path(os.getenv("RESPONSE_CACHE_DB_FILE", str(DATA_DIR / "cache" / "response_cache.sqlite")))
RESPONSE_CACHE_TTL_DAYS = int(os.getenv("RESPONSE_CACHE_TTL_DAYS", "30"))