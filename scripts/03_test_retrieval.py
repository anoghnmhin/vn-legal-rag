import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.retrieval.hybrid_retriever import LegalHybridRetriever


def main():
    print("Đang khởi tạo LegalHybridRetriever (Embedding + Reranker FP16)...")
    retriever = LegalHybridRetriever(load_reranker=True)

    test_queries = [
        "Đi xe máy vượt đèn đỏ bị phạt bao nhiêu tiền và trừ mấy điểm giấy phép lái xe?",
        "Nồng độ cồn trong khí thở vượt quá 0,25 đến 0,4 miligam/1 lít khí thở khi lái xe ô tô bị xử phạt thế nào?",
        "Giấy phép lái xe hạng B được điều khiển những loại xe nào?",
        "Quy định mới về phương tiện giao thông thông minh theo Điều 34 sửa đổi là gì?",
        "Điều 7 Nghị định 168/2024/NĐ-CP quy định về hành vi gì?",
    ]

    for idx, q in enumerate(test_queries, 1):
        t0 = time.time()
        hits = retriever.search(query=q, top_k=3)
        ms = (time.time() - t0) * 1000

        print("\n" + "=" * 75)
        print(f"[Câu {idx}] ({ms:.0f} ms) {q}")
        for rank, h in enumerate(hits, 1):
            amend_tag = " [+SỬA ĐỔI]" if h["has_amendment"] else ""
            print(
                f"  #{rank} | Score: {h['rerank_score']:.4f} | {h['citation']} "
                f"({h['context_scope']}){amend_tag}"
            )
            preview = h["context_text"].splitlines()[0][:110]
            print(f"      -> {preview}...")
    print("=" * 75)


if __name__ == "__main__":
    main()