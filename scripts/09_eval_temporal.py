import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generation.rag_pipeline import VNLegalRAGPipeline
from src.generation.verifier import diagnose_eval_case, export_debug_report
from src.retrieval.hybrid_retriever import LegalHybridRetriever

# 6 cặp đối chứng thời gian phủ trọn 3 chuỗi sửa đổi trong metadata.json
TEMPORAL_PAIRS: List[Dict[str, Any]] = [
    {
        "pair_id": "TEMP_PAIR_01",
        "chain": "ND_168_2024 <- ND_238_2026 (hiệu lực 2026-08-15)",
        "query": "Thẩm quyền phạt tiền của Trưởng Công an cấp xã đối với vi phạm hành chính về trật tự, an toàn giao thông đường bộ là bao nhiêu?",
        "before": {
            "as_of_date": "2026-08-01",
            "expected_doc": "ND_168_2024",
            "forbidden_docs": ["ND_238_2026"],
            "expected_keywords": ["168/2024"],
        },
        "after": {
            "as_of_date": "2026-09-01",
            "expected_doc": "ND_238_2026",
            "forbidden_docs": [],
            "expected_keywords": ["238/2026", "37.500.000"],
        },
    },
    {
        "pair_id": "TEMP_PAIR_02",
        "chain": "ND_168_2024 <- ND_238_2026 (hiệu lực 2026-08-15)",
        "query": "Người điều khiển xe ô tô tải chở hàng vượt phía trước hoặc phía sau thùng xe vượt quá bao nhiêu phần trăm chiều dài toàn bộ của xe thì bị xử phạt?",
        "before": {
            "as_of_date": "2026-05-01",
            "expected_doc": "ND_168_2024",
            "forbidden_docs": ["ND_238_2026"],
            "expected_keywords": ["168/2024", "1,1 lần"],
        },
        "after": {
            "as_of_date": "2026-09-01",
            "expected_doc": "ND_238_2026",
            "forbidden_docs": [],
            "expected_keywords": ["238/2026", "10%"],
        },
    },
    {
        "pair_id": "TEMP_PAIR_03",
        "chain": "LUAT_36_2024 <- LUAT_118_2025 (hiệu lực 2026-07-01)",
        "query": "Xe cứu thương đang làm nhiệm vụ cấp cứu thì có tín hiệu đèn ưu tiên màu gì theo quy định của Luật Trật tự, an toàn giao thông đường bộ?",
        "before": {
            "as_of_date": "2026-06-01",
            "expected_doc": "LUAT_36_2024",
            "forbidden_docs": ["LUAT_118_2025"],
            "expected_keywords": ["36/2024"],
        },
        "after": {
            "as_of_date": "2026-07-15",
            "expected_doc": "LUAT_118_2025",
            "forbidden_docs": [],
            "expected_keywords": ["118/2025", "đỏ"],
        },
    },
    {
        "pair_id": "TEMP_PAIR_04",
        "chain": "LUAT_36_2024 <- LUAT_118_2025 (hiệu lực 2026-07-01)",
        "query": "Cơ quan nào có thẩm quyền quy định dấu hiệu nhận biết xe cơ giới sử dụng năng lượng sạch, năng lượng xanh, thân thiện môi trường theo khoản 6 Điều 34 Luật Trật tự, an toàn giao thông đường bộ?",
        "before": {
            "as_of_date": "2026-06-15",
            "expected_doc": "LUAT_36_2024",
            "forbidden_docs": ["LUAT_118_2025"],
            "expected_keywords": ["36/2024"],
        },
        "after": {
            "as_of_date": "2026-08-01",
            "expected_doc": "LUAT_118_2025",
            "forbidden_docs": [],
            "expected_keywords": ["118/2025", "Xây dựng"],
        },
    },
    {
        "pair_id": "TEMP_PAIR_05",
        "chain": "TT_79_2024_BCA <- TT_51_2025_BCA (hiệu lực 2025-07-01)",
        "query": "Công an cấp xã có thẩm quyền đăng ký những loại xe nào của tổ chức, cá nhân trong nước có trụ sở, cư trú trong tỉnh, thành phố?",
        "before": {
            "as_of_date": "2025-06-01",
            "expected_doc": "TT_79_2024_BCA",
            "forbidden_docs": ["TT_51_2025_BCA"],
            "expected_keywords": ["79/2024"],
        },
        "after": {
            "as_of_date": "2025-08-01",
            "expected_doc": "TT_51_2025_BCA",
            "forbidden_docs": [],
            "expected_keywords": ["51/2025", "cấp xã"],
        },
    },
    {
        "pair_id": "TEMP_PAIR_06",
        "chain": "TT_79_2024_BCA <- TT_13_2025_BCA (hiệu lực 2025-03-01)",
        "query": "Các mẫu chứng nhận đăng ký xe từ ĐKX01 đến ĐKX10 ban hành kèm theo Thông tư 79/2024/TT-BCA được quy định sử dụng như thế nào?",
        "before": {
            "as_of_date": "2025-02-15",
            "expected_doc": "TT_79_2024_BCA",
            "forbidden_docs": ["TT_13_2025_BCA"],
            "expected_keywords": ["79/2024"],
        },
        "after": {
            "as_of_date": "2025-04-01",
            "expected_doc": "TT_13_2025_BCA",
            "forbidden_docs": [],
            "expected_keywords": ["13/2025", "ĐKX01/79"],
        },
    },
]


def run_retrieval_temporal_eval():
    retriever = LegalHybridRetriever(load_reranker=True)
    total = 0
    passed = 0
    zero_leak_count = 0

    print("=== KIỂM THỬ LỌC THỜI GIAN TẦNG RETRIEVAL (12 KỊCH BẢN) ===")
    for pair in TEMPORAL_PAIRS:
        for phase in ("before", "after"):
            total += 1
            spec = pair[phase]
            dt = spec["as_of_date"]
            sources = retriever.search(query=pair["query"], top_k=6, as_of_date=dt)
            retrieved_docs = {s["doc_id"] for s in sources}
            forbidden = set(spec["forbidden_docs"])
            leaked = retrieved_docs & forbidden
            no_leak = len(leaked) == 0
            if no_leak:
                zero_leak_count += 1

            has_expected = spec["expected_doc"] in retrieved_docs
            ok = no_leak and has_expected
            if ok:
                passed += 1

            print(
                f"  [{pair['pair_id']} | {phase:6s} | {dt}] ok={str(ok):5s} | "
                f"expected={spec['expected_doc']} ({has_expected}) | leaked={list(leaked)}"
            )

    print(
        f"\nKết quả Retrieval Temporal: {passed}/{total} đạt ({passed/total:.1%}) | "
        f"Zero-Future-Leak: {zero_leak_count}/{total}"
    )


def run_e2e_temporal_eval(sleep_sec: float = 2.0):
    pipeline = VNLegalRAGPipeline()
    total = 0
    passed = 0
    zero_leak = 0
    verifier_ok = 0
    rows_md: List[str] = []
    details: List[Dict[str, Any]] = []
    debug_items: List[Dict[str, Any]] = []

    print("=== KIỂM THỬ END-TO-END ĐỐI CHỨNG THỜI GIAN (12 KỊCH BẢN) ===")
    for pair in TEMPORAL_PAIRS:
        for phase in ("before", "after"):
            total += 1
            spec = pair[phase]
            dt = spec["as_of_date"]
            res = pipeline.ask(
                user_query=pair["query"],
                top_k=6,
                as_of_date=dt,
                log_trace=True,
            )
            retrieved_docs = {s["doc_id"] for s in res["sources"]}
            leaked = retrieved_docs & set(spec["forbidden_docs"])
            no_leak = len(leaked) == 0
            if no_leak:
                zero_leak += 1

            ver = res.get("verification") or {}
            if ver.get("passed"):
                verifier_ok += 1

            ans_lower = res["answer"].lower()
            kw_hits = [kw for kw in spec["expected_keywords"] if kw.lower() in ans_lower]
            kw_ok = len(kw_hits) == len(spec["expected_keywords"])
            ok = (not res["refused"]) and no_leak and ver.get("passed", False) and kw_ok
            if ok:
                passed += 1

            # Ghi nhận chẩn đoán chi tiết nếu ca trượt hoặc có dấu hiệu đạt ảo/rò rỉ
            diag = diagnose_eval_case(
                case_id=f"{pair['pair_id']} | {phase}",
                query=pair["query"],
                as_of_date=dt,
                expected_doc=spec["expected_doc"],
                expected_keywords=spec["expected_keywords"],
                sources=res.get("sources", []),
                parsed=res.get("structured_answer"),
                final_answer=res["answer"],
                verify_result=ver,
                eval_passed=ok,
            )
            if diag:
                debug_items.append(diag)

            print(
                f"  [{pair['pair_id']} | {phase:6s} | {dt}] ok={str(ok):5s} | "
                f"ver={ver.get('passed')} | kw={kw_hits}/{spec['expected_keywords']} | leaked={list(leaked)}"
            )

            rows_md.append(
                f"| {pair['pair_id']} ({phase}) | `{dt}` | `{spec['expected_doc']}` | "
                f"{'Đạt' if ok else 'Trượt'} | `{', '.join(sorted(retrieved_docs))}` |"
            )
            details.append({
                "pair_id": pair["pair_id"],
                "chain": pair["chain"],
                "phase": phase,
                "as_of_date": dt,
                "query": pair["query"],
                "passed": ok,
                "no_future_leak": no_leak,
                "leaked_docs": list(leaked),
                "keyword_hits": kw_hits,
                "expected_keywords": spec["expected_keywords"],
                "verification": ver,
                "answer": res["answer"],
            })

            if sleep_sec > 0:
                time.sleep(sleep_sec)

    report = f"""# Báo cáo Kiểm thử Hiệu lực Thời gian Tuần 3 (`as_of_date`)

- **Model:** `{pipeline.model_name}`
- **Tổng số kịch bản đối chứng:** `{total}` (6 cặp trước/sau hiệu lực sửa đổi)

| Chỉ số | Giá trị | Ghi chú |
|---|---:|---|
| **Temporal Accuracy** | **{passed/total:.4f}** | {passed}/{total} kịch bản trích dẫn & trả lời đúng hiệu lực tại mốc `as_of_date` |
| **Zero-Future-Leak Rate** | **{zero_leak/total:.4f}** | {zero_leak}/{total} kịch bản không rò rỉ văn bản chưa có hiệu lực |
| **Verifier Temporal Pass** | **{verifier_ok/total:.4f}** | {verifier_ok}/{total} câu trả lời vượt qua kiểm chứng trích dẫn & mốc ngày |

## Chi tiết 6 cặp đối chứng

| Cặp kiểm thử | Mốc `as_of_date` | Văn bản kỳ vọng | Kết quả | Nguồn truy xuất thực tế |
|---|---|---|---|---|
{chr(10).join(rows_md)}
"""
    out_dir = ROOT_DIR / "data" / "eval" / "week3_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "temporal_report.md").write_text(report, encoding="utf-8")
    (out_dir / "temporal_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + report)

    if debug_items:
        debug_path = out_dir / "debug_temporal_issues.md"
        export_debug_report(debug_items, output_path=str(debug_path))
        print(f"[!] Còn {len(debug_items)} ca lỗi/nghi vấn. Xem chi tiết tại: {debug_path}")


def main():
    parser = argparse.ArgumentParser(description="Tuần 3: Đánh giá hiệu lực thời gian as_of_date.")
    parser.add_argument("--retrieval-only", action="store_true", help="Chỉ chạy kiểm thử tầng Retrieval (local)")
    parser.add_argument("--sleep", type=float, default=2.0, help="Thời gian nghỉ giữa các lượt gọi API (giây)")
    args = parser.parse_args()

    if args.retrieval_only:
        run_retrieval_temporal_eval()
    else:
        run_e2e_temporal_eval(sleep_sec=args.sleep)


if __name__ == "__main__":
    main()