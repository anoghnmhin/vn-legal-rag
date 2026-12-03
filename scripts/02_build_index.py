import sys
import time
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.retrieval.hybrid_retriever import LegalHybridRetriever


def main():
    print("=" * 65)
    print("XÂY DỰNG HYBRID INDEX: QDRANT (DENSE FP16) + BM25S (PHASE 3)")
    print("=" * 65)

    t0 = time.time()
    # Chỉ load Embedding model khi indexing để tiết kiệm VRAM
    retriever = LegalHybridRetriever(load_reranker=False)
    total = retriever.build_indexes(batch_size=16)
    elapsed = time.time() - t0

    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print("-" * 65)
    print(f"[HOÀN TẤT] Đã index {total} chunks trong {elapsed:.1f}s")
    print(f"Peak VRAM khi indexing : {vram_gb:.2f} GB")
    print("=" * 65)


if __name__ == "__main__":
    main()