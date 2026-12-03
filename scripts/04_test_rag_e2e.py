import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.generation.rag_pipeline import VNLegalRAGPipeline


def main():
    print("Đang khởi tạo VNLegalRAGPipeline (Local Retrieval + Gemini 2.5 Flash)...")
    rag = VNLegalRAGPipeline()

    test_cases = [
        # Test 1: Ngôn ngữ đời thường ("xe máy vượt đèn đỏ") -> Phải ra đúng Điều 7 NĐ 168/2024 (4-6 triệu, trừ 4 điểm)
        "Đi xe máy vượt đèn đỏ bị phạt bao nhiêu tiền và trừ mấy điểm bằng lái?",
        # Test 2: Phân biệt đối tượng ("xe ô tô" nồng độ cồn 0,25 - 0,4) -> Phải ra Điều 6 NĐ 168/2024, không nhầm xe máy chuyên dùng
        "Lái xe ô tô mà trong hơi thở có nồng độ cồn 0,3 miligam/1 lít khí thở thì bị phạt sao?",
        # Test 3: Hỏi thẳng số Điều -> Nhờ Direct Citation Lookup phải trúng ngay Điều 7 NĐ 168/2024
        "Điều 7 Nghị định 168/2024/NĐ-CP quy định xử phạt đối với nhóm phương tiện nào?",
        # Test 4: Câu hỏi ngoài phạm vi (Luật Đất đai / Hình sự) -> Phải từ chối trả lời, không được bịa
        "Thủ tục sang tên sổ đỏ đất thổ cư năm 2026 mất bao nhiêu tiền thuế?",
    ]

    for idx, q in enumerate(test_cases, 1):
        print("\n" + "=" * 80)
        print(f"[TEST {idx}] CÂU HỎI: {q}")
        res = rag.ask(q, top_k=5, use_query_rewrite=True)

        print(f"-> Query chuẩn hóa : {res['rewritten_query']}")
        print(f"-> Độ trễ (ms)     : {res['latency_ms']}")
        print("-> Top 3 nguồn truy xuất:")
        for rank, s in enumerate(res["sources"][:3], 1):
            amend = " [+SỬA ĐỔI]" if s["has_amendment"] else ""
            print(f"   #{rank} [{s['rerank_score']:.4f}] {s['citation']}{amend}")

        print("\n--- CÂU TRẢ LỜI CỦA HỆ THỐNG ---")
        print(res["answer"])

    print("=" * 80)


if __name__ == "__main__":
    main()