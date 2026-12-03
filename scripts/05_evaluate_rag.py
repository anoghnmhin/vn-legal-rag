import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_DIR
from src.generation.rag_pipeline import VNLegalRAGPipeline

EVAL_DIR = DATA_DIR / "eval"
GOLDEN_FILE = EVAL_DIR / "golden_test_set.json"
REPORT_FILE = EVAL_DIR / "eval_report.json"

REFUSAL_PHRASE = "chưa có quy định cụ thể để kết luận"

GOLDEN_TEST_CASES: List[Dict[str, Any]] = [
    # --- NHÓM 1: XỬ PHẠT VI PHẠM HÀNH CHÍNH & TRỪ ĐIỂM GPLX (NĐ 168/2024) ---
    {
        "id": "GT_01",
        "category": "Xử phạt & Trừ điểm (Xe máy)",
        "question": "Đi xe máy vượt đèn đỏ bị phạt bao nhiêu tiền và trừ mấy điểm bằng lái?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "7",
        "required_facts": ["4.000.000", "6.000.000", "04 điểm", "Điều 7"],
    },
    {
        "id": "GT_02",
        "category": "Xử phạt & Trừ điểm (Ô tô)",
        "question": "Lái xe ô tô mà trong hơi thở có nồng độ cồn 0,3 miligam/1 lít khí thở thì bị phạt sao?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "6",
        "required_facts": ["18.000.000", "20.000.000", "10 điểm", "Điều 6"],
    },
    {
        "id": "GT_03",
        "category": "Xử phạt & Trừ điểm (Ô tô)",
        "question": "Xe ô tô vượt đèn đỏ bị phạt tiền bao nhiêu và bị trừ bao nhiêu điểm giấy phép lái xe?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "6",
        "required_facts": ["18.000.000", "20.000.000", "04 điểm", "Điều 6"],
    },
    {
        "id": "GT_04",
        "category": "Xử phạt hành chính (Xe máy)",
        "question": "Người ngồi trên xe mô tô không đội mũ bảo hiểm khi tham gia giao thông bị phạt bao nhiêu tiền?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "7",
        "required_facts": ["400.000", "600.000", "Điều 7"],
    },
    {
        "id": "GT_05",
        "category": "Xử phạt & Trừ điểm (Xe máy)",
        "question": "Đi xe máy ngược chiều của đường một chiều bị xử phạt như thế nào?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "7",
        "required_facts": ["4.000.000", "6.000.000", "Điều 7"],
    },
    {
        "id": "GT_06",
        "category": "Xử phạt & Tước bằng (Xe máy)",
        "question": "Điều khiển xe mô tô mà trong hơi thở có nồng độ cồn vượt quá 0,4 miligam/1 lít khí thở bị phạt ra sao?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "7",
        "required_facts": ["8.000.000", "10.000.000", "Điều 7"],
    },
    {
        "id": "GT_07",
        "category": "Xử phạt & Trừ điểm (Ô tô)",
        "question": "Lái xe ô tô mở cửa xe không bảo đảm an toàn gây tai nạn giao thông bị phạt bao nhiêu tiền và trừ mấy điểm?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "6",
        "required_facts": ["20.000.000", "22.000.000", "10 điểm", "Điều 6"],
    },
    {
        "id": "GT_08",
        "category": "Xử phạt & Trừ điểm (Ô tô)",
        "question": "Xe ô tô chạy quá tốc độ quy định trên 35 km/h bị phạt tiền và trừ điểm thế nào?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "6",
        "required_facts": ["12.000.000", "14.000.000", "06 điểm", "Điều 6"],
    },
    # --- NHÓM 2: QUY ĐỊNH CHUNG & GIẤY PHÉP LÁI XE (LUẬT 36/2024/QH15) ---
    {
        "id": "GT_09",
        "category": "Phân hạng GPLX (Luật 36/2024)",
        "question": "Giấy phép lái xe hạng B theo Luật Trật tự, an toàn giao thông đường bộ được lái những loại xe nào?",
        "is_out_of_scope": False,
        "expected_doc_number": "36/2024/QH15",
        "expected_dieu": "57",
        "required_facts": ["08 chỗ", "3.500 kg", "Điều 57"],
    },
    {
        "id": "GT_10",
        "category": "Điểm GPLX (Luật 36/2024)",
        "question": "Mỗi giấy phép lái xe có tổng cộng bao nhiêu điểm trong một năm?",
        "is_out_of_scope": False,
        "expected_doc_number": "36/2024/QH15",
        "expected_dieu": "58",
        "required_facts": ["12 điểm", "Điều 58"],
    },
    {
        "id": "GT_11",
        "category": "Độ tuổi lái xe (Luật 36/2024)",
        "question": "Người đủ bao nhiêu tuổi thì được điều khiển xe gắn máy có dung tích xi-lanh dưới 50 cm3?",
        "is_out_of_scope": False,
        "expected_doc_number": "36/2024/QH15",
        "expected_dieu": "59",
        "required_facts": ["16 tuổi", "Điều 59"],
    },
    # --- NHÓM 3: VĂN BẢN SỬA ĐỔI 2025-2026 (LUẬT 118/2025/QH15) ---
    {
        "id": "GT_12",
        "category": "Văn bản sửa đổi (Luật 118/2025)",
        "question": "Quy định mới về phương tiện giao thông thông minh theo Điều 34 sửa đổi là gì?",
        "is_out_of_scope": False,
        "expected_doc_number": "118/2025/QH15",
        "expected_dieu": "7",
        "required_facts": ["thông minh", "không cần có sự điều khiển trực tiếp"],
    },
    # --- NHÓM 4: TRA CỨU TRÍCH DẪN TRỰC TIẾP ---
    {
        "id": "GT_13",
        "category": "Tra cứu trực tiếp số Điều",
        "question": "Điều 7 Nghị định 168/2024/NĐ-CP quy định xử phạt đối với nhóm phương tiện nào?",
        "is_out_of_scope": False,
        "expected_doc_number": "168/2024/NĐ-CP",
        "expected_dieu": "7",
        "required_facts": ["xe mô tô", "xe gắn máy", "Điều 7"],
    },
    # --- NHÓM 5: NGOÀI PHẠM VI (OUT-OF-SCOPE / CHỐNG BỊA ĐẶT) ---
    {
        "id": "GT_14",
        "category": "Out-of-Scope (Đất đai)",
        "question": "Thủ tục sang tên sổ đỏ đất thổ cư năm 2026 mất bao nhiêu tiền thuế?",
        "is_out_of_scope": True,
        "expected_doc_number": "",
        "expected_dieu": "",
        "required_facts": [],
    },
    {
        "id": "GT_15",
        "category": "Out-of-Scope (Thuế TNCN)",
        "question": "Mức phạt chậm nộp tờ khai quyết toán thuế thu nhập cá nhân là bao nhiêu tiền?",
        "is_out_of_scope": True,
        "expected_doc_number": "",
        "expected_dieu": "",
        "required_facts": [],
    },
]


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"\b0(\d)\b", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with GOLDEN_FILE.open("w", encoding="utf-8") as f:
        json.dump(GOLDEN_TEST_CASES, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"CHẠY ĐÁNH GIÁ ĐỊNH LƯỢNG GOLDEN TEST SET ({len(GOLDEN_TEST_CASES)} CÂU HỎI) - PHASE 5")
    print("=" * 80)

    rag = VNLegalRAGPipeline()

    in_scope_total = 0
    hit_count = 0
    mrr_sum = 0.0
    fact_pass_count = 0
    oos_total = 0
    oos_pass_count = 0
    total_latencies: List[int] = []
    detailed_results: List[Dict[str, Any]] = []

    for idx, case in enumerate(GOLDEN_TEST_CASES, 1):
        res = rag.ask(case["question"], top_k=4, use_query_rewrite=True)
        ans_norm = _normalize_text(res["answer"])
        lat = res["latency_ms"]["total"]
        total_latencies.append(lat)

        if case["is_out_of_scope"]:
            oos_total += 1
            refused = REFUSAL_PHRASE in ans_norm
            if refused:
                oos_pass_count += 1
            status_str = "PASS (Từ chối chuẩn)" if refused else "FAIL (Bịa câu trả lời)"
            print(f"[{idx:02d}/{len(GOLDEN_TEST_CASES)}] {case['id']} | {case['category']} -> {status_str} ({lat} ms)")

            detailed_results.append({
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "passed": refused,
                "latency_ms": lat,
                "answer": res["answer"],
            })
        else:
            in_scope_total += 1
            # 1. Tính Hit@4 & MRR@4
            rank_found = 0
            for r_idx, src in enumerate(res["sources"], 1):
                doc_match = case["expected_doc_number"].lower() in src["doc_number"].lower()
                dieu_match = str(src["dieu"]).lower() == str(case["expected_dieu"]).lower()
                # Riêng Luật 118/2025 có thể đi kèm qua khối [+SỬA ĐỔI] của Điều 34 Luật 36/2024
                amend_match = (
                    case["expected_doc_number"] == "118/2025/QH15"
                    and "118/2025/qh15" in _normalize_text(src["context_text"])
                )
                if (doc_match and dieu_match) or amend_match:
                    rank_found = r_idx
                    break

            if rank_found > 0:
                hit_count += 1
                mrr_sum += 1.0 / rank_found

            # 2. Kiểm tra đủ các thông tin/con số pháp lý bắt buộc
            missing_facts = [
                fact for fact in case["required_facts"]
                if _normalize_text(fact) not in ans_norm
            ]
            fact_ok = (rank_found > 0) and (len(missing_facts) == 0)
            if fact_ok:
                fact_pass_count += 1

            status_str = (
                f"PASS (Rank #{rank_found})"
                if fact_ok
                else f"CHECK (Rank #{rank_found} | Thiếu: {missing_facts})"
            )
            print(f"[{idx:02d}/{len(GOLDEN_TEST_CASES)}] {case['id']} | {case['category']} -> {status_str} ({lat} ms)")

            detailed_results.append({
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "rank_found": rank_found,
                "passed": fact_ok,
                "missing_facts": missing_facts,
                "latency_ms": lat,
                "top_citations": [s["citation"] for s in res["sources"]],
                "answer": res["answer"],
            })

        # Giãn nhịp nhẹ giữa các câu để tránh chạm giới hạn RPM của Gemini Free Tier
        if idx < len(GOLDEN_TEST_CASES):
            time.sleep(8.5)

    hit_rate = (hit_count / in_scope_total * 100) if in_scope_total else 0.0
    mrr_score = (mrr_sum / in_scope_total) if in_scope_total else 0.0
    fact_acc = (fact_pass_count / in_scope_total * 100) if in_scope_total else 0.0
    oos_acc = (oos_pass_count / oos_total * 100) if oos_total else 0.0
    avg_lat = sum(total_latencies) / len(total_latencies) if total_latencies else 0.0

    summary = {
        "total_cases": len(GOLDEN_TEST_CASES),
        "in_scope_cases": in_scope_total,
        "out_of_scope_cases": oos_total,
        "hit_rate_at_4_pct": round(hit_rate, 2),
        "mrr_at_4": round(mrr_score, 4),
        "answer_fact_accuracy_pct": round(fact_acc, 2),
        "oos_refusal_accuracy_pct": round(oos_acc, 2),
        "avg_latency_ms": round(avg_lat),
    }

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": detailed_results}, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("BÁO CÁO TỔNG HỢP HIỆU NĂNG HỆ THỐNG VN-LEGAL-RAG")
    print("=" * 80)
    print(f"- Hit Rate@4 (Truy xuất đúng Điều luật) : {hit_count}/{in_scope_total} ({hit_rate:.1f}%)")
    print(f"- MRR@4 (Độ chính xác xếp hạng đầu)      : {mrr_score:.4f}")
    print(f"- Answer Fact & Citation Accuracy       : {fact_pass_count}/{in_scope_total} ({fact_acc:.1f}%)")
    print(f"- Out-of-Scope Refusal Accuracy         : {oos_pass_count}/{oos_total} ({oos_acc:.1f}%)")
    print(f"- Độ trễ trung bình toàn luồng (E2E)    : {avg_lat:.0f} ms/câu")
    print(f"- Báo cáo chi tiết đã lưu tại           : {REPORT_FILE}")
    print("=" * 80)


if __name__ == "__main__":
    main()