import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generation.rag_pipeline import VNLegalRAGPipeline
from src.generation.verifier import extract_deducted_points, extract_vnd_amounts
from src.retrieval.hybrid_retriever import LegalHybridRetriever


def load_eval_items(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "items" in data:
        return data["items"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Định dạng file eval không hỗ trợ: {path}")


def is_oos_item(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Xác định câu hỏi thuộc nhóm InScope / NearOOS / FullOOS."""
    cat = str(item.get("category") or "").lower()
    if "near_oos" in cat or "oos_near" in cat:
        return True, "NearOOS"
    if "full_oos" in cat or "oos_full" in cat or cat == "oos":
        return True, "FullOOS"
    if item.get("is_oos") is True or item.get("out_of_scope") is True or item.get("should_refuse") is True:
        return True, "OOS"
    return False, "InScope"


def get_query_text(item: Dict[str, Any]) -> str:
    return str(item.get("query") or item.get("question") or "").strip()


def compute_refusal_metrics(y_true_oos: List[bool], y_pred_oos: List[bool]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true_oos, y_pred_oos) if t and p)
    fp = sum(1 for t, p in zip(y_true_oos, y_pred_oos) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true_oos, y_pred_oos) if t and (not p))
    tn = sum(1 for t, p in zip(y_true_oos, y_pred_oos) if (not t) and (not p))

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def summarize_scores(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "p10": 0.0, "median": 0.0, "max": 0.0}
    s = sorted(values)
    p10_idx = max(0, min(len(s) - 1, int(0.10 * (len(s) - 1))))
    return {
        "count": len(s),
        "min": round(s[0], 6),
        "p10": round(s[p10_idx], 6),
        "median": round(statistics.median(s), 6),
        "max": round(s[-1], 6),
    }


def calibrate_threshold(eval_path: Path, output_path: Path) -> float:
    items = load_eval_items(eval_path)
    retriever = LegalHybridRetriever(load_reranker=True)

    scores_by_group: Dict[str, List[float]] = {"InScope": [], "NearOOS": [], "FullOOS": []}
    y_true_oos: List[bool] = []
    top_scores: List[float] = []
    per_item: List[Dict[str, Any]] = []

    print(f"Đang quét {len(items)} câu từ {eval_path} để hiệu chỉnh ngưỡng OOS...")
    for idx, item in enumerate(items, 1):
        q = get_query_text(item)
        oos_flag, group = is_oos_item(item)
        results = retriever.search(
            query=q,
            top_k=6,
            domain="giao_thong",
            only_valid=True,
            candidate_pool=40,
            expand_parent=False,
        )
        top1 = float(results[0]["rerank_score"]) if results else 0.0
        scores_by_group.setdefault(group, []).append(top1)
        y_true_oos.append(oos_flag)
        top_scores.append(top1)
        per_item.append({
            "id": item.get("id", idx),
            "group": group,
            "category": item.get("category"),
            "query": q,
            "top1_rerank_score": round(top1, 6),
            "top1_citation": results[0].get("citation") if results else None,
        })

    # Tạo danh sách ứng viên ngưỡng (lưới mịn + điểm giữa các giá trị thật)
    unique_scores = sorted(set(top_scores))
    candidates = [0.002, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    for a, b in zip(unique_scores, unique_scores[1:]):
        candidates.append(round((a + b) / 2.0, 6))
    candidates = sorted(set(c for c in candidates if c > 0))

    # Chọn ngưỡng tối ưu Refusal F1; nếu hòa F1 thì ưu tiên ngưỡng nằm giữa max(OOS) và min(InScope)
    oos_scores = [s for s, flag in zip(top_scores, y_true_oos) if flag]
    in_scores = [s for s, flag in zip(top_scores, y_true_oos) if not flag]
    max_oos = max(oos_scores) if oos_scores else 0.0
    min_in = min(in_scores) if in_scores else 1.0
    ideal_mid = (max_oos + min_in) / 2.0

    best_th = 0.05
    best_metrics: Dict[str, float] = {"f1": -1.0}
    sweep_table: List[Dict[str, Any]] = []

    for th in candidates:
        y_pred = [s < th for s in top_scores]
        m = compute_refusal_metrics(y_true_oos, y_pred)
        sweep_table.append({"threshold": th, **m})
        if (m["f1"] > best_metrics["f1"]) or (
            m["f1"] == best_metrics["f1"] and abs(th - ideal_mid) < abs(best_th - ideal_mid)
        ):
            best_th = th
            best_metrics = m

    print("\n=== PHÂN PHỐI ĐIỂM TOP-1 RERANKER TRÊN DEV ===")
    for grp, vals in scores_by_group.items():
        if vals:
            st = summarize_scores(vals)
            print(
                f"  {grp:8s} (n={st['count']:2d}): min={st['min']:.4f} | p10={st['p10']:.4f} | median={st['median']:.4f} | max={st['max']:.4f}"
            )

    print("\n=== NGƯỠNG TỐI ƯU ĐỀ XUẤT ===")
    print(f"  Best OOS_RERANK_THRESHOLD = {best_th:.4f}")
    print(
        f"  Refusal F1 = {best_metrics['f1']:.4f} (Precision={best_metrics['precision']:.4f}, "
        f"Recall={best_metrics['recall']:.4f}, TP={best_metrics['tp']}, FP={best_metrics['fp']}, FN={best_metrics['fn']})"
    )
    print(f"  Khoảng an toàn: max(OOS)={max_oos:.4f}  <--->  min(InScope)={min_in:.4f}")

    # So sánh trực tiếp với ngưỡng cũ 0.002
    old_m = compute_refusal_metrics(y_true_oos, [s < 0.002 for s in top_scores])
    print(
        f"  (So sánh ngưỡng cũ 0.002: Refusal F1={old_m['f1']:.4f}, FP={old_m['fp']}, FN={old_m['fn']})"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "eval_file": str(eval_path),
        "recommended_threshold": round(best_th, 4),
        "best_metrics": best_metrics,
        "old_threshold_0_002_metrics": old_m,
        "score_distribution": {k: summarize_scores(v) for k, v in scores_by_group.items() if v},
        "items": per_item,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu kết quả hiệu chỉnh tại: {output_path}")
    return best_th


def _extract_gold_articles(item: Dict[str, Any]) -> Set[str]:
    """Đọc danh sách số Điều chuẩn từ nhiều tên trường phổ biến trong tập eval."""
    raw_list = (
        item.get("expected_articles")
        or item.get("gold_articles")
        or item.get("articles")
        or ([item["dieu"]] if item.get("dieu") else [])
    )
    out: Set[str] = set()
    for x in raw_list:
        m = re.search(r"\d+[a-z]?", str(x), flags=re.IGNORECASE)
        if m:
            out.add(m.group(0).lower())
    return out


def _extract_gold_numbers(item: Dict[str, Any]) -> Tuple[Set[int], Set[int]]:
    """Đọc các con số mức phạt/điểm trừ kỳ vọng từ tập eval."""
    raw = (
        item.get("expected_numbers")
        or item.get("gold_numbers")
        or item.get("key_numbers")
        or []
    )
    joined = " ".join(str(x) for x in raw) if isinstance(raw, list) else str(raw)
    return extract_vnd_amounts(joined), extract_deducted_points(joined, require_deduct_verb=False)


def evaluate_e2e(eval_path: Path, threshold: float, limit: int = 0, sleep_sec: float = 1.5):
    items = load_eval_items(eval_path)
    if limit > 0:
        items = items[:limit]

    pipeline = VNLegalRAGPipeline(oos_threshold=threshold)

    y_true_oos: List[bool] = []
    y_pred_oos: List[bool] = []

    citation_hits = 0
    citation_total = 0
    numeric_hits = 0
    numeric_total = 0
    verifier_pass_1st = 0
    verifier_pass_retry = 0
    verifier_failed = 0
    latencies: List[float] = []
    details: List[Dict[str, Any]] = []

    print(f"\nĐang chạy đánh giá End-to-End trên {len(items)} câu (threshold={threshold:.4f})...")
    for idx, item in enumerate(items, 1):
        q = get_query_text(item)
        oos_flag, group = is_oos_item(item)
        res = pipeline.ask(q, top_k=6, use_query_rewrite=True, oos_threshold=threshold, log_trace=True)

        y_true_oos.append(oos_flag)
        y_pred_oos.append(bool(res["refused"]))
        latencies.append(res["latency_ms"]["total"])

        ver = res.get("verification") or {}
        if not res["refused"]:
            if ver.get("passed"):
                if ver.get("retries_used", 0) == 0:
                    verifier_pass_1st += 1
                else:
                    verifier_pass_retry += 1
        elif res.get("refusal_reason") == "verification_failed":
            verifier_failed += 1

        cit_ok = None
        num_ok = None

        if not oos_flag:
            # 1. Citation Accuracy: kiểm tra ít nhất 1 Điều chuẩn nằm trong citations của câu trả lời
            gold_arts = _extract_gold_articles(item)
            if gold_arts:
                citation_total += 1
                ans_arts: Set[str] = set()
                struct = res.get("structured_answer") or {}
                for c in struct.get("citations") or []:
                    m = re.search(r"\d+[a-z]?", str(c.get("dieu") or ""), flags=re.IGNORECASE)
                    if m:
                        ans_arts.add(m.group(0).lower())
                # Fallback regex trực tiếp trên text trả lời
                for m in re.finditer(r"\bđiều\s+(\d+[a-z]?)\b", res.get("answer", ""), flags=re.IGNORECASE):
                    ans_arts.add(m.group(1).lower())

                cit_ok = (not res["refused"]) and bool(gold_arts & ans_arts)
                if cit_ok:
                    citation_hits += 1

            # 2. Numeric Exact Match: kiểm tra mọi con số kỳ vọng xuất hiện trong câu trả lời
            gold_vnd, gold_pts = _extract_gold_numbers(item)
            if gold_vnd or gold_pts:
                numeric_total += 1
                ans_text = res.get("answer", "")
                ans_vnd = extract_vnd_amounts(ans_text)
                ans_pts = extract_deducted_points(ans_text, require_deduct_verb=False)
                vnd_match = gold_vnd.issubset(ans_vnd)
                pts_match = gold_pts.issubset(ans_pts)
                num_ok = (not res["refused"]) and vnd_match and pts_match
                if num_ok:
                    numeric_hits += 1

        print(
            f"  [{idx:02d}/{len(items)}] {group:7s} | refused={str(res['refused']):5s} | "
            f"ver_ok={str(ver.get('passed')):5s} | cit={cit_ok} | num={num_ok} | {res['latency_ms']['total']}ms"
        )

        details.append({
            "id": item.get("id", idx),
            "group": group,
            "category": item.get("category"),
            "query": q,
            "refused": res["refused"],
            "refusal_reason": res["refusal_reason"],
            "citation_ok": cit_ok,
            "numeric_ok": num_ok,
            "verification": ver,
            "latency_ms": res["latency_ms"],
            "token_usage": res["token_usage"],
            "answer": res["answer"],
        })

        if sleep_sec > 0 and idx < len(items):
            time.sleep(sleep_sec)

    refusal_m = compute_refusal_metrics(y_true_oos, y_pred_oos)
    cit_acc = round(citation_hits / citation_total, 4) if citation_total else 0.0
    num_em = round(numeric_hits / numeric_total, 4) if numeric_total else 0.0

    lat_sorted = sorted(latencies)
    p50 = round(statistics.median(lat_sorted)) if lat_sorted else 0
    p95 = round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * (len(lat_sorted) - 1)))]) if lat_sorted else 0

    report_md = f"""# Báo cáo End-to-End Tuần 2 ({eval_path.name})

- **Model:** `{pipeline.model_name}`
- **OOS Rerank Threshold:** `{threshold:.4f}`
- **Số mẫu đánh giá:** `{len(items)}`

| Chỉ số | Giá trị | Ghi chú |
|---|---:|---|
| **Citation Accuracy** | **{cit_acc:.4f}** | {citation_hits}/{citation_total} câu trong phạm vi khớp đúng Điều chuẩn |
| **Numeric Exact Match** | **{num_em:.4f}** | {numeric_hits}/{numeric_total} câu có số liệu khớp 100% mức phạt/điểm trừ |
| **Refusal F1** | **{refusal_m['f1']:.4f}** | Precision={refusal_m['precision']:.4f}, Recall={refusal_m['recall']:.4f} (TP={refusal_m['tp']}, FP={refusal_m['fp']}, FN={refusal_m['fn']}) |
| **Verifier Pass (1st / Retry / Fail)** | **{verifier_pass_1st} / {verifier_pass_retry} / {verifier_failed}** | Số lần kiểm chứng vượt qua ngay, sửa lại thành công, hoặc fallback an toàn |
| **Latency p50 / p95** | **{p50} ms / {p95} ms** | Tổng thời gian End-to-End |
"""

    out_dir = ROOT_DIR / "data" / "eval" / "week2_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"e2e_report_{eval_path.stem}.md"
    details_path = out_dir / f"e2e_details_{eval_path.stem}.json"
    report_path.write_text(report_md, encoding="utf-8")
    details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + report_md)
    print(f"Đã lưu báo cáo tại: {report_path}")
    print(f"Đã lưu chi tiết lỗi tại: {details_path}")


def main():
    parser = argparse.ArgumentParser(description="Tuần 2: Hiệu chỉnh ngưỡng OOS và đánh giá End-to-End.")
    parser.add_argument("--eval-file", type=str, default="data/eval/dev_60.json")
    parser.add_argument("--eval-e2e", action="store_true", help="Chạy thêm đánh giá End-to-End có gọi Gemini + Verifier")
    parser.add_argument("--threshold", type=float, default=None, help="Ghi đè ngưỡng OOS khi chạy --eval-e2e")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số câu khi test nhanh --eval-e2e (0 = tất cả)")
    parser.add_argument("--sleep", type=float, default=1.5, help="Thời gian giãn nhịp giữa các câu gọi API (giây)")
    args = parser.parse_args()

    eval_path = Path(args.eval_file)
    calib_out = ROOT_DIR / "data" / "eval" / "week2_results" / f"calibration_{eval_path.stem}.json"

    if args.eval_e2e:
        if args.threshold is not None:
            th = args.threshold
        elif calib_out.exists():
            th = float(json.loads(calib_out.read_text(encoding="utf-8"))["recommended_threshold"])
            print(f"Sử dụng ngưỡng đã hiệu chỉnh từ {calib_out}: {th:.4f}")
        else:
            th = calibrate_threshold(eval_path, calib_out)
        evaluate_e2e(eval_path, threshold=th, limit=args.limit, sleep_sec=args.sleep)
    else:
        calibrate_threshold(eval_path, calib_out)


if __name__ == "__main__":
    main()