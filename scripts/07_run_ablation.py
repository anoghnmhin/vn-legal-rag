"""
scripts/07_run_ablation.py
Chạy thực nghiệm Ablation 6 bậc cho tầng Retrieval trên dev_60.json hoặc test_100.json.

Cách dùng:
  python scripts/07_run_ablation.py --eval-file data/eval/dev_60.json
  python scripts/07_run_ablation.py --eval-file data/eval/dev_60.json --no-cache
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.hybrid_retriever import LegalHybridRetriever

OUT_DIR = ROOT / "data" / "eval" / "ablation_results"

# 6 cấu hình tăng dần để chứng minh giá trị của từng thành phần kỹ thuật
ABLATION_CONFIGS: List[Tuple[str, Dict[str, Any]]] = [
    ("A1_dense_only", {
        "use_dense": True, "use_bm25": False, "use_direct_lookup": False,
        "use_reranker": False, "attach_tail_penalty": False, "attach_amendments": False,
    }),
    ("A2_bm25_only", {
        "use_dense": False, "use_bm25": True, "use_direct_lookup": False,
        "use_reranker": False, "attach_tail_penalty": False, "attach_amendments": False,
    }),
    ("A3_hybrid_rrf", {
        "use_dense": True, "use_bm25": True, "use_direct_lookup": False,
        "use_reranker": False, "attach_tail_penalty": False, "attach_amendments": False,
    }),
    ("A4_hybrid_direct", {
        "use_dense": True, "use_bm25": True, "use_direct_lookup": True,
        "use_reranker": False, "attach_tail_penalty": False, "attach_amendments": False,
    }),
    ("A5_hybrid_rerank", {
        "use_dense": True, "use_bm25": True, "use_direct_lookup": True,
        "use_reranker": True, "attach_tail_penalty": False, "attach_amendments": False,
    }),
    ("A6_full_pipeline", {
        "use_dense": True, "use_bm25": True, "use_direct_lookup": True,
        "use_reranker": True, "attach_tail_penalty": True, "attach_amendments": True,
    }),
]


def _extract_doc_and_clause(hit: Dict[str, Any]) -> Tuple[str, str, str]:
    chunk_id = hit.get("chunk_id", "")
    parts = chunk_id.split("::")
    doc_id = hit.get("doc_id") or (parts[0] if parts else "")
    dieu = str(hit.get("dieu", "")).lower()
    khoan = str(hit.get("khoan", "")).lower()
    if not khoan and len(parts) >= 3:
        khoan = parts[2].replace("khoan_", "").split("_p")[0].lower()
    return doc_id, dieu, khoan


def _is_article_hit(hit: Dict[str, Any], item: Dict[str, Any]) -> bool:
    doc_id, dieu, _ = _extract_doc_and_clause(hit)
    exp_docs = set(item.get("expected_doc_ids", []))
    exp_arts = {str(a).lower() for a in item.get("expected_articles", [])}
    return (doc_id in exp_docs) and (dieu in exp_arts)


def _is_clause_hit(hit: Dict[str, Any], item: Dict[str, Any]) -> bool:
    if not _is_article_hit(hit, item):
        return False
    exp_clauses = {str(k).lower() for k in item.get("expected_clauses", [])}
    if not exp_clauses:
        return True
    if hit.get("context_scope") == "full_article":
        return True
    _, _, khoan = _extract_doc_and_clause(hit)
    return khoan in exp_clauses


def _number_hit_rate(top_hits: List[Dict[str, Any]], expected_numbers: List[str]) -> float | None:
    if not expected_numbers:
        return None
    joined = "\n".join(h.get("context_text", "") for h in top_hits).lower()
    found = sum(1 for num in expected_numbers if str(num).lower() in joined)
    return found / len(expected_numbers)


def _ndcg_at_k(relevances: List[int], k: int) -> float:
    rel = relevances[:k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sorted(rel, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1)
    return s[max(0, idx)]


def evaluate_config(
    retriever: LegalHybridRetriever,
    eval_items: List[Dict[str, Any]],
    cfg_name: str,
    cfg_flags: Dict[str, Any],
    cache_path: Path,
    use_cache: bool,
) -> Dict[str, Any]:
    if use_cache and cache_path.exists():
        print(f"[{cfg_name}] Đọc từ cache: {cache_path.name}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"[{cfg_name}] Đang chạy trên {len(eval_items)} câu...")
    per_item_logs: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    r1_list, r4_list, r8_list = [], [], []
    clause_r4_list, mrr4_list, ndcg4_list = [], [], []
    num_hit_list: List[float] = []

    in_scope_top1_scores: List[float] = []
    near_oos_top1_scores: List[float] = []
    full_oos_top1_scores: List[float] = []

    for item in eval_items:
        t0 = time.perf_counter()
        hits = retriever.search(
            query=item["question"],
            top_k=8,
            domain="giao_thong",
            only_valid=True,
            **cfg_flags,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        top1_score = hits[0]["rerank_score"] if hits else 0.0
        if item.get("is_in_scope", True):
            in_scope_top1_scores.append(top1_score)
            art_rels = [1 if _is_article_hit(h, item) else 0 for h in hits]
            clause_rels_4 = [1 if _is_clause_hit(h, item) else 0 for h in hits[:4]]

            r1 = 1.0 if any(art_rels[:1]) else 0.0
            r4 = 1.0 if any(art_rels[:4]) else 0.0
            r8 = 1.0 if any(art_rels[:8]) else 0.0
            cr4 = 1.0 if any(clause_rels_4) else 0.0

            mrr4 = 0.0
            for rank, rel in enumerate(art_rels[:4], 1):
                if rel == 1:
                    mrr4 = 1.0 / rank
                    break

            # Relevance bậc 2 cho đúng Khoản, bậc 1 cho đúng Điều
            graded_rels = [
                2 if _is_clause_hit(h, item) else (1 if _is_article_hit(h, item) else 0)
                for h in hits[:4]
            ]
            ndcg4 = _ndcg_at_k(graded_rels, 4)
            nhr = _number_hit_rate(hits[:4], item.get("expected_numbers", []))

            r1_list.append(r1)
            r4_list.append(r4)
            r8_list.append(r8)
            clause_r4_list.append(cr4)
            mrr4_list.append(mrr4)
            ndcg4_list.append(ndcg4)
            if nhr is not None:
                num_hit_list.append(nhr)

            per_item_logs.append({
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "expected": {
                    "doc_ids": item.get("expected_doc_ids"),
                    "articles": item.get("expected_articles"),
                    "clauses": item.get("expected_clauses"),
                    "numbers": item.get("expected_numbers"),
                },
                "art_recall_4": r4,
                "clause_recall_4": cr4,
                "number_hit_rate": nhr,
                "top1_score": top1_score,
                "latency_ms": round(elapsed_ms, 1),
                "retrieved_top4": [
                    {
                        "chunk_id": h["chunk_id"],
                        "citation": h["citation"],
                        "score": h["rerank_score"],
                        "scope": h["context_scope"],
                        "has_amendment": h["has_amendment"],
                    }
                    for h in hits[:4]
                ],
            })
        else:
            if item["category"] == "near_oos":
                near_oos_top1_scores.append(top1_score)
            else:
                full_oos_top1_scores.append(top1_score)

    mean = lambda xs: round(statistics.mean(xs), 4) if xs else 0.0
    summary = {
        "config": cfg_name,
        "flags": cfg_flags,
        "n_in_scope": len(r4_list),
        "article_recall_1": mean(r1_list),
        "article_recall_4": mean(r4_list),
        "article_recall_8": mean(r8_list),
        "clause_recall_4": mean(clause_r4_list),
        "mrr_4": mean(mrr4_list),
        "ndcg_4": mean(ndcg4_list),
        "number_hit_rate_4": mean(num_hit_list),
        "avg_score_in_scope": mean(in_scope_top1_scores),
        "avg_score_near_oos": mean(near_oos_top1_scores),
        "avg_score_full_oos": mean(full_oos_top1_scores),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 1),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 1),
    }

    payload = {"summary": summary, "details": per_item_logs}
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def render_markdown_table(summaries: List[Dict[str, Any]]) -> str:
    header = (
        "| Cấu hình | Art R@1 | Art R@4 | Art R@8 | Clause R@4 | MRR@4 | nDCG@4 | NumHit@4 | InScope / NearOOS / FullOOS | p50 / p95 (ms) |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"
    )
    rows = [header]
    for s in summaries:
        rows.append(
            f"| `{s['config']}` "
            f"| {s['article_recall_1']:.3f} "
            f"| {s['article_recall_4']:.3f} "
            f"| {s['article_recall_8']:.3f} "
            f"| {s['clause_recall_4']:.3f} "
            f"| {s['mrr_4']:.3f} "
            f"| {s['ndcg_4']:.3f} "
            f"| {s['number_hit_rate_4']:.3f} "
            f"| {s['avg_score_in_scope']:.3f} / {s['avg_score_near_oos']:.3f} / {s['avg_score_full_oos']:.3f} "
            f"| {s['latency_p50_ms']:.0f} / {s['latency_p95_ms']:.0f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", type=Path, default=ROOT / "data" / "eval" / "dev_60.json")
    parser.add_argument("--no-cache", action="store_true", help="Bỏ qua cache cũ và chạy lại từ đầu")
    args = parser.parse_args()

    if not args.eval_file.exists():
        raise FileNotFoundError(f"Không thấy file đánh giá: {args.eval_file}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_bytes = args.eval_file.read_bytes()
    eval_hash = hashlib.md5(eval_bytes).hexdigest()[:8]
    eval_items = json.loads(eval_bytes.decode("utf-8"))

    retriever = LegalHybridRetriever(load_reranker=True)

    summaries: List[Dict[str, Any]] = []
    full_details = None

    for cfg_name, cfg_flags in ABLATION_CONFIGS:
        cache_path = OUT_DIR / f"{args.eval_file.stem}_{eval_hash}_{cfg_name}.json"
        res = evaluate_config(
            retriever=retriever,
            eval_items=eval_items,
            cfg_name=cfg_name,
            cfg_flags=cfg_flags,
            cache_path=cache_path,
            use_cache=not args.no_cache,
        )
        summaries.append(res["summary"])
        if cfg_name == "A6_full_pipeline":
            full_details = res["details"]

    md_table = render_markdown_table(summaries)
    print("\n=== KẾT QUẢ ABLATION STUDY ===\n")
    print(md_table)

    report_md = OUT_DIR / f"report_{args.eval_file.stem}.md"
    report_md.write_text(f"# Kết quả Ablation trên `{args.eval_file.name}`\n\n{md_table}\n", encoding="utf-8")

    # Lưu riêng danh sách câu sai ở cấu hình đầy đủ A6 để soi lỗi Tuần 1
    if full_details is not None:
        misses = [d for d in full_details if d["art_recall_4"] < 1.0 or (d["number_hit_rate"] is not None and d["number_hit_rate"] < 1.0)]
        err_path = OUT_DIR / f"errors_{args.eval_file.stem}_A6.json"
        err_path.write_text(json.dumps(misses, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nĐã xuất báo cáo: {report_md}")
        print(f"Đã xuất {len(misses)} ca chưa đạt 100% ở A6 tại: {err_path}")


if __name__ == "__main__":
    main()