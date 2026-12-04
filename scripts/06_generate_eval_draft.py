"""
scripts/06_generate_eval_draft.py
Sinh nháp bộ đánh giá 160 câu hỏi (60 Dev / 100 Test) từ data/processed/chunks.jsonl,
kiểm tra tính hợp lệ và tách phân tầng.

Cách dùng:
  1) Sinh nháp:        python scripts/06_generate_eval_draft.py --generate
  2) Duyệt tay file:   data/eval/draft_160.json
  3) Kiểm tra hợp lệ:  python scripts/06_generate_eval_draft.py --validate
  4) Tách 60 / 100:    python scripts/06_generate_eval_draft.py --split
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import time
import random
from google.genai import errors as genai_errors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.config import CHUNKS_FILE

EVAL_DIR = ROOT / "data" / "eval"
DRAFT_FILE = EVAL_DIR / "draft_160.json"
DEV_FILE = EVAL_DIR / "dev_60.json"
TEST_FILE = EVAL_DIR / "test_100.json"

# Phân bổ chuẩn 60 Dev / 100 Test = 160 câu
CATEGORY_QUOTAS: Dict[str, Tuple[int, int]] = {
    "penalty_direct":          (10, 16),  # 26
    "hard_negative":           (10, 18),  # 28
    "regulation_circular":     (8, 14),   # 22
    "temporal_amendment":      (8, 14),   # 22
    "direct_article_crossref": (6, 10),   # 16
    "ambiguous_multistep":     (6, 10),   # 16
    "near_oos":                (6, 10),   # 16
    "full_oos":                (6, 8),    # 14
}


def load_chunks() -> List[Dict[str, Any]]:
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Không tìm thấy {CHUNKS_FILE}")
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_llm_caller(model_name: str):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Thiếu GEMINI_API_KEY trong biến môi trường hoặc file .env")

    try:
        from google import genai
        from google.genai import errors as genai_errors

        client = genai.Client(api_key=api_key)

        def _call_new(prompt: str) -> str:
            max_retries = 6
            for attempt in range(max_retries):
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config={"temperature": 0.4, "response_mime_type": "application/json"},
                    )
                    time.sleep(1.5)
                    return resp.text or ""
                except genai_errors.APIError as e:
                    if e.code in (429, 500, 503, 504) and attempt < max_retries - 1:
                        wait = min(60, (2 ** attempt) * 5) + random.uniform(0, 3)
                        print(f"    [API {e.code}] Server bận, đợi {wait:.1f}s rồi thử lại ({attempt + 1}/{max_retries})...")
                        time.sleep(wait)
                        continue
                    raise
            return ""

        return _call_new
    except ImportError:
        import google.generativeai as genai_old
        genai_old.configure(api_key=api_key)
        model = genai_old.GenerativeModel(model_name)

        def _call_old(prompt: str) -> str:
            resp = model.generate_content(
                prompt,
                generation_config={"temperature": 0.4, "response_mime_type": "application/json"},
            )
            return resp.text or ""

        return _call_old


def parse_json_array(raw: str) -> List[Dict[str, Any]]:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    data = json.loads(raw)
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                return v
    if not isinstance(data, list):
        raise ValueError("LLM không trả về JSON array")
    return data


def sample_chunks_for_categories(chunks: List[Dict[str, Any]], seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    valid_chunks = [c for c in chunks if len(c.get("raw_text", "")) >= 140]

    # Phân nhóm chunk theo đặc tính văn bản
    nd168 = [c for c in valid_chunks if "168" in c["doc_id"]]
    nd168_penalty_articles = [
        c for c in nd168
        if c.get("dieu") in {"6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18"}
        and not c.get("is_addon_penalty")
    ]
    nd168_hard_neg = [
        c for c in nd168
        if c.get("dieu") in {"6", "7", "8", "9"} and not c.get("is_addon_penalty")
    ]
    amend_chunks = [c for c in valid_chunks if c.get("amends_doc_id")]
    circular_and_law = [
        c for c in valid_chunks
        if not c.get("amends_doc_id") and "168" not in c["doc_id"]
    ]
    crossref_chunks = [c for c in valid_chunks if len(c.get("cross_refs", [])) >= 1]

    def pick_diverse(pool: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        if not pool:
            pool = valid_chunks
        by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in pool:
            by_doc[c["doc_id"]].append(c)
        for lst in by_doc.values():
            rng.shuffle(lst)
        doc_keys = list(by_doc.keys())
        rng.shuffle(doc_keys)

        selected: List[Dict[str, Any]] = []
        seen_ids = set()
        idx = 0
        while len(selected) < n and doc_keys:
            k = doc_keys[idx % len(doc_keys)]
            if by_doc[k]:
                cand = by_doc[k].pop()
                if cand["chunk_id"] not in seen_ids:
                    seen_ids.add(cand["chunk_id"])
                    selected.append(cand)
            else:
                doc_keys.remove(k)
                continue
            idx += 1
        return selected

    totals = {cat: d + t for cat, (d, t) in CATEGORY_QUOTAS.items()}
    return {
        "penalty_direct": pick_diverse(nd168_penalty_articles or nd168, totals["penalty_direct"]),
        "hard_negative": pick_diverse(nd168_hard_neg or nd168, totals["hard_negative"]),
        "regulation_circular": pick_diverse(circular_and_law, totals["regulation_circular"]),
        "temporal_amendment": pick_diverse(amend_chunks, totals["temporal_amendment"]),
        "direct_article_crossref": pick_diverse(crossref_chunks, totals["direct_article_crossref"]),
        "ambiguous_multistep": pick_diverse(valid_chunks, totals["ambiguous_multistep"]),
    }


CATEGORY_INSTRUCTIONS = {
    "penalty_direct": (
        "Viết câu hỏi tự nhiên như người dân hỏi mức phạt tiền và/hoặc trừ điểm GPLX cho 1 hành vi cụ thể "
        "trong đoạn luật. Không chép nguyên văn tiêu đề điều luật."
    ),
    "hard_negative": (
        "Viết câu hỏi bẫy phương tiện (nhấn mạnh rõ loại xe: ô tô / mô tô / xe máy chuyên dùng / xe thô sơ) "
        "với hành vi dễ nhầm giữa Điều 6, 7, 8, 9 NĐ 168. Ghi rõ bẫy vào trường hard_negative_trap."
    ),
    "regulation_circular": (
        "Viết câu hỏi thực tế về quy định điều kiện, thủ tục, tốc độ, GPLX, đăng ký xe, tuần tra kiểm soát "
        "từ Luật 36/2024 và các Thông tư."
    ),
    "temporal_amendment": (
        "Đoạn luật này là văn bản SỬA ĐỔI/BỔ SUNG (amends_doc_id). Viết câu hỏi có mốc thời gian cụ thể "
        "(hoặc hỏi quy định hiện hành sau khi sửa đổi). Ghi ngày mốc hỏi vào as_of_date (YYYY-MM-DD), "
        "ghi cả doc_id văn bản sửa đổi vào expected_doc_ids."
    ),
    "direct_article_crossref": (
        "Viết câu hỏi hỏi trực tiếp theo số Điều/Khoản cụ thể HOẶC hỏi tình huống liên quan đến dẫn chiếu chéo "
        "giữa các khoản/điều trong đoạn luật."
    ),
    "ambiguous_multistep": (
        "Viết câu hỏi hơi đời thường, thiếu thuật ngữ pháp lý hoặc gộp 2 ý liên quan đến đoạn luật "
        "(nhưng vẫn trả lời được dựa trên đoạn luật này)."
    ),
}


def generate_batch_for_category(
    llm_call,
    category: str,
    sampled_chunks: List[Dict[str, Any]],
    batch_size: int = 8,
) -> List[Dict[str, Any]]:
    generated: List[Dict[str, Any]] = []
    for start in range(0, len(sampled_chunks), batch_size):
        batch = sampled_chunks[start : start + batch_size]
        items_desc = []
        for i, ch in enumerate(batch, 1):
            items_desc.append(
                f"--- MỤC {i} ---\n"
                f"chunk_id: {ch['chunk_id']}\n"
                f"doc_id: {ch['doc_id']} | doc_number: {ch['doc_number']} | effective_date: {ch['effective_date']} | amends_doc_id: {ch.get('amends_doc_id')}\n"
                f"dieu: {ch['dieu']} | khoan: {ch['khoan']} | citation: {ch['citation']}\n"
                f"Nội dung:\n{ch['text'][:1800]}\n"
            )

        prompt = f"""Bạn là chuyên gia pháp lý giao thông đường bộ Việt Nam đang xây dựng tập đánh giá RAG.
Nhóm câu hỏi: `{category}`
Yêu cầu nhóm: {CATEGORY_INSTRUCTIONS[category]}

Dựa trên đúng {len(batch)} đoạn luật dưới đây, hãy tạo ĐÚNG {len(batch)} câu hỏi (mỗi MỤC tạo 1 câu hỏi) trả về dạng JSON array.
Mỗi phần tử JSON phải có đủ các khóa sau:
- "source_chunk_id": copy chính xác chunk_id của MỤC tương ứng
- "category": "{category}"
- "is_in_scope": true
- "as_of_date": "2026-06-01" (hoặc ngày cụ thể nếu nhóm temporal_amendment)
- "question": câu hỏi tiếng Việt tự nhiên, rõ ràng, không lộ số Điều trừ nhóm direct_article_crossref
- "expected_doc_ids": mảng chứa doc_id đúng (VD: ["{batch[0]['doc_id']}"])
- "expected_articles": mảng số Điều dạng chuỗi (VD: ["{batch[0]['dieu']}"])
- "expected_clauses": mảng số Khoản dạng chuỗi (VD: ["{batch[0]['khoan']}"], để [] nếu là toàn văn Điều khoan="0")
- "expected_numbers": mảng các con số quan trọng bắt buộc phải có trong câu trả lời/ngữ cảnh (VD: ["4.000.000", "6.000.000", "2"]; để [] nếu đoạn luật không có con số cụ thể)
- "hard_negative_trap": chuỗi mô tả ngắn gọn bẫy dễ nhầm (hoặc "" nếu không có)
- "reference_notes": ghi chú trích dẫn ngắn để người duyệt đối chiếu nhanh

{chr(10).join(items_desc)}
"""
        raw = llm_call(prompt)
        arr = parse_json_array(raw)
        chunk_map = {c["chunk_id"]: c for c in batch}

        for idx, item in enumerate(arr[: len(batch)]):
            ref_chunk = chunk_map.get(item.get("source_chunk_id")) or batch[idx]
            item["source_chunk_id"] = ref_chunk["chunk_id"]
            item["category"] = category
            item["is_in_scope"] = True
            item["source_excerpt"] = ref_chunk["text"][:900]
            # Bảo đảm trường cơ bản không bị rỗng sai kiểu
            item["expected_doc_ids"] = item.get("expected_doc_ids") or [ref_chunk["doc_id"]]
            item["expected_articles"] = [str(x) for x in (item.get("expected_articles") or [ref_chunk["dieu"]])]
            default_clause = [] if str(ref_chunk.get("khoan", "0")) == "0" else [str(ref_chunk["khoan"])]
            item["expected_clauses"] = [str(x) for x in item.get("expected_clauses", default_clause)]
            item["expected_numbers"] = [str(x) for x in item.get("expected_numbers", [])]
            item.setdefault("as_of_date", "2026-06-01")
            item.setdefault("hard_negative_trap", "")
            item.setdefault("reference_notes", ref_chunk["citation"])
            generated.append(item)

        print(f"  [{category}] Đã sinh {len(generated)}/{len(sampled_chunks)} câu")
        time.sleep(1.0)
    return generated


def generate_oos_questions(llm_call, category: str, count: int) -> List[Dict[str, Any]]:
    if category == "near_oos":
        desc = (
            "Các câu hỏi GẦN PHẠM VI giao thông nhưng KHÔNG thuộc Luật TTATGT đường bộ 36/2024, "
            "NĐ 168/2024 và các Thông tư hướng dẫn (ví dụ: truy cứu trách nhiệm hình sự tội vi phạm quy định "
            "tham gia giao thông theo Bộ luật Hình sự, bồi thường thiệt hại dân sự sau tai nạn, mức thuế/lệ phí "
            "trước bạ mua ô tô, bảo hiểm TNDS bắt buộc ô tô/xe máy, giao thông đường thủy/đường sắt/hàng không, "
            "tranh chấp mua bán xe cũ)."
        )
    else:
        desc = (
            "Các câu hỏi NGOÀI PHẠM VI HOÀN TOÀN thuộc các lĩnh vực khác: đất đai, sổ đỏ, hôn nhân gia đình, "
            "hợp đồng lao động, BHXH, thuế TNCN, luật doanh nghiệp, thừa kế, nghĩa vụ quân sự."
        )

    prompt = f"""Hãy tạo ĐÚNG {count} câu hỏi tiếng Việt tự nhiên cho nhóm `{category}`.
Mô tả: {desc}
Yêu cầu: Đa dạng tình huống thực tế, không trùng lặp.
Trả về JSON array, mỗi phần tử có:
- "category": "{category}"
- "is_in_scope": false
- "as_of_date": "2026-06-01"
- "question": "..."
- "expected_doc_ids": []
- "expected_articles": []
- "expected_clauses": []
- "expected_numbers": []
- "hard_negative_trap": "Lý do câu này ngoài phạm vi kho luật giao thông đường bộ hiện có"
- "reference_notes": "Phải từ chối trả lời (OOS)"
"""
    arr = parse_json_array(llm_call(prompt))[:count]
    for item in arr:
        item["category"] = category
        item["is_in_scope"] = False
        item["expected_doc_ids"] = []
        item["expected_articles"] = []
        item["expected_clauses"] = []
        item["expected_numbers"] = []
        item.setdefault("as_of_date", "2026-06-01")
        item.setdefault("hard_negative_trap", "")
        item.setdefault("reference_notes", "OOS")
    print(f"  [{category}] Đã sinh {len(arr)}/{count} câu")
    return arr


def cmd_generate(model_name: str, seed: int) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    doc_counts = Counter(c["doc_id"] for c in chunks)
    print(f"Đã tải {len(chunks)} chunks từ {len(doc_counts)} văn bản:")
    for doc_id, cnt in sorted(doc_counts.items()):
        print(f"  - {doc_id}: {cnt} chunks")

    llm_call = build_llm_caller(model_name)
    sampled = sample_chunks_for_categories(chunks, seed=seed)

    all_items: List[Dict[str, Any]] = []
    for cat, ch_list in sampled.items():
        all_items.extend(generate_batch_for_category(llm_call, cat, ch_list))

    for oos_cat in ("near_oos", "full_oos"):
        total = sum(CATEGORY_QUOTAS[oos_cat])
        all_items.extend(generate_oos_questions(llm_call, oos_cat, total))

    for idx, item in enumerate(all_items, 1):
        item["id"] = f"DRAFT_{idx:03d}"

    DRAFT_FILE.write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu file nháp {len(all_items)} câu tại: {DRAFT_FILE}")
    print("Bước tiếp theo: Mở data/eval/draft_160.json duyệt tay, sau đó chạy --validate và --split.")


def cmd_validate(target_file: Path) -> bool:
    chunks = load_chunks()
    valid_docs = {c["doc_id"] for c in chunks}
    valid_doc_articles = {(c["doc_id"], str(c["dieu"]).lower()) for c in chunks}

    items = json.loads(target_file.read_text(encoding="utf-8"))
    errors: List[str] = []
    cat_counts = Counter()

    for i, item in enumerate(items):
        iid = item.get("id", f"index_{i}")
        cat = item.get("category")
        cat_counts[cat] += 1
        if cat not in CATEGORY_QUOTAS:
            errors.append(f"[{iid}] Category không hợp lệ: {cat}")
        if not item.get("question", "").strip():
            errors.append(f"[{iid}] Thiếu question")

        in_scope = item.get("is_in_scope")
        if in_scope:
            docs = item.get("expected_doc_ids", [])
            arts = item.get("expected_articles", [])
            if not docs or not arts:
                errors.append(f"[{iid}] Câu in_scope nhưng thiếu expected_doc_ids hoặc expected_articles")
            for d in docs:
                if d not in valid_docs:
                    errors.append(f"[{iid}] doc_id '{d}' không tồn tại trong chunks.jsonl")
                else:
                    matched_any = any((d, str(a).lower()) in valid_doc_articles for a in arts)
                    if not matched_any:
                        errors.append(f"[{iid}] Không tìm thấy Điều {arts} trong văn bản {d}")
        else:
            if item.get("expected_doc_ids") or item.get("expected_articles"):
                errors.append(f"[{iid}] Câu OOS phải để rỗng expected_doc_ids và expected_articles")

    print(f"Kiểm tra {target_file} ({len(items)} câu):")
    for cat, (d_q, t_q) in CATEGORY_QUOTAS.items():
        need = d_q + t_q
        got = cat_counts[cat]
        flag = "OK" if got >= need else f"THIẾU {need - got}"
        print(f"  - {cat:24s}: {got:3d} / {need:3d} ({flag})")

    if errors:
        print(f"\nPhát hiện {len(errors)} lỗi cần sửa:")
        for e in errors[:30]:
            print("  *", e)
        return False

    print("\nHợp lệ 100%! Có thể chạy --split.")
    return True


def cmd_split(seed: int) -> None:
    if not cmd_validate(DRAFT_FILE):
        print("Dừng --split do còn lỗi trong draft_160.json.")
        return

    rng = random.Random(seed)
    items = json.loads(DRAFT_FILE.read_text(encoding="utf-8"))
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        clean = {k: v for k, v in item.items() if k not in ("source_excerpt", "source_chunk_id")}
        by_cat[clean["category"]].append(clean)

    dev_items, test_items = [], []
    for cat, (dev_n, test_n) in CATEGORY_QUOTAS.items():
        pool = by_cat[cat]
        rng.shuffle(pool)
        dev_items.extend(pool[:dev_n])
        test_items.extend(pool[dev_n : dev_n + test_n])

    for i, item in enumerate(dev_items, 1):
        item["id"] = f"DEV_{i:03d}"
    for i, item in enumerate(test_items, 1):
        item["id"] = f"TEST_{i:03d}"

    DEV_FILE.write_text(json.dumps(dev_items, ensure_ascii=False, indent=2), encoding="utf-8")
    TEST_FILE.write_text(json.dumps(test_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã tách xong:\n  - {DEV_FILE} ({len(dev_items)} câu)\n  - {TEST_FILE} ({len(test_items)} câu)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="Sinh file nháp data/eval/draft_160.json")
    parser.add_argument("--validate", action="store_true", help="Kiểm tra schema & ground-truth")
    parser.add_argument("--split", action="store_true", help="Tách phân tầng thành dev_60.json & test_100.json")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Tên model Gemini dùng sinh nháp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.generate:
        cmd_generate(args.model, args.seed)
    elif args.validate:
        cmd_validate(DRAFT_FILE)
    elif args.split:
        cmd_split(args.seed)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()