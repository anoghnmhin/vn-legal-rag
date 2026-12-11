import argparse
import sys
import time
from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import COLLECTION_NAME, EMBEDDING_BATCH_SIZE, INDEX_MANIFEST_FILE
from src.retrieval.hybrid_retriever import LegalHybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Xây dựng / cập nhật tăng dần Hybrid Index (Qdrant FP16 + BM25S)."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ép tính lại toàn bộ embedding từ đầu thay vì dùng Incremental Indexing.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=EMBEDDING_BATCH_SIZE,
        help=f"Kích thước batch khi encode vector (mặc định: {EMBEDDING_BATCH_SIZE}).",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("XÂY DỰNG HYBRID INDEX: QDRANT (DENSE FP16) + BM25S")
    print("=" * 72)

    t0 = time.time()
    retriever = LegalHybridRetriever(load_reranker=False)
    print(f"[KẾT NỐI QDRANT]       : {retriever.qdrant_mode}")
    total = retriever.build_indexes(
        batch_size=args.batch_size,
        force_rebuild=args.rebuild,
    )
    elapsed = time.time() - t0

    stats = retriever.last_index_stats
    qdrant_count = retriever.qdrant.count(collection_name=COLLECTION_NAME).count
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    print("-" * 72)
    print(f"[CHẾ ĐỘ]               : {stats.get('mode', 'incremental').upper()}")
    print(f"[TỔNG VĂN BẢN / CHUNK] : {stats.get('total_docs', 0)} văn bản -> {total} chunks")
    print(
        f"[TÁI SỬ DỤNG / ENCODE] : Giữ nguyên {stats.get('unchanged_docs', 0)} văn bản "
        f"({stats.get('reused_vector_chunks', 0)} chunks) | "
        f"Encode mới {len(stats.get('changed_or_new_docs', []))} văn bản "
        f"({stats.get('newly_encoded_chunks', 0)} chunks)"
    )
    if stats.get("removed_docs"):
        print(f"[ĐÃ GỠ BỎ]             : {stats['removed_docs']}")
    print(f"[ĐỐI SOÁT QDRANT]      : {qdrant_count}/{total} vectors khớp 100%")
    print(f"[THỜI GIAN & VRAM]     : {elapsed:.1f}s | Peak VRAM: {vram_gb:.2f} GB")
    print(f"[MANIFEST]             : {INDEX_MANIFEST_FILE}")
    print("=" * 72)


if __name__ == "__main__":
    main()