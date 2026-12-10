from pathlib import Path
from src.generation.rag_pipeline import VNLegalRAGPipeline
from src.generation.verifier import LegalAnswerVerifier, diagnose_eval_case, export_debug_report

rag = VNLegalRAGPipeline()
verifier = LegalAnswerVerifier()

test_suite = [
    {
        "tag": "10.1_vehicle_routing",
        "query": "Xe máy vượt đèn đỏ bị phạt bao nhiêu tiền và trừ mấy điểm bằng lái?",
        "expected_docs": ["ND_168_2024"],
        "expected_kw": ["điểm"],
    },
    {
        "tag": "10.2_cross_reference",
        "query": "Người đủ bao nhiêu tuổi được điều khiển xe gắn máy theo Luật Trật tự, an toàn giao thông đường bộ?",
        "expected_docs": ["LUAT_36_2024"],
        "expected_kw": ["16 tuổi"],
    },
    {
        "tag": "multi_intent",
        "query": "Đi xe máy không đội mũ bảo hiểm và không có gương chiếu hậu bên trái bị phạt thế nào?",
        "expected_docs": ["ND_168_2024"],
        "expected_kw": ["mũ bảo hiểm"],
    },
    {
        "tag": "temporal_as_of_date",
        "query": "Quy định về độ tuổi lái xe gắn máy năm 2025 là bao nhiêu?",
        "expected_docs": ["LUAT_36_2024"],
        "expected_kw": ["16"],
    },
]

cases = []
for item in test_suite:
    res = rag.ask(item["query"], use_cache=False)
    ver = verifier.verify(res.get("structured_answer") or {}, res["sources"], as_of_date=res.get("as_of_date"))
    diag = diagnose_eval_case(
        question=item["query"],
        expected_doc_ids=item["expected_docs"],
        expected_keywords=item["expected_kw"],
        retrieved_sources=res["sources"],
        llm_output=res.get("structured_answer") or {},
        verification=ver,
    )
    diag["tag"] = item["tag"]
    diag["routing"] = res.get("routing")
    diag["cross_refs_injected"] = sum(1 for s in res["sources"] if s.get("is_cross_ref"))
    cases.append(diag)
    print(f"[{item['tag']}] {diag['diagnosis']} | passed={ver['passed']} | cross_refs={diag['cross_refs_injected']}")

out = export_debug_report(cases, "data/eval/phase10_report.json")
print("Saved report:", out)
