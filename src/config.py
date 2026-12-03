import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Thư mục dữ liệu
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
QDRANT_DIR = DATA_DIR / "qdrant_db"
BM25_DIR = PROCESSED_DIR / "bm25_index"

PARENTS_FILE = PROCESSED_DIR / "parents.jsonl"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"

# Cấu hình Qdrant & Mô hình Local (tối ưu cho RTX 3050 4GB VRAM)
COLLECTION_NAME = "vn_legal_rag"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "AITeamVN/Vietnamese_Embedding")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "AITeamVN/Vietnamese_Reranker")
DEVICE = "cuda"

# Cấu hình Gemini API (dùng ở Phase 4)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")