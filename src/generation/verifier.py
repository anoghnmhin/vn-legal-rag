import re
from typing import Any, Dict, List, Set, Tuple


def _norm_text(text: str) -> str:
    """Chuẩn hóa văn bản để đối chiếu trích dẫn (bỏ dấu câu thừa, chuẩn khoảng trắng)."""
    if not text:
        return ""
    s = text.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_vn_number(num_str: str) -> float:
    """Chuyển số tiếng Việt ('4.000.000' hoặc '4,5') về float."""
    s = num_str.strip()
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "." in s:
        # 4.000.000 -> 4000000; 0.25 -> 0.25
        parts = s.split(".")
        if all(len(p) == 3 for p in parts[1:]):
            s = "".join(parts)
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def extract_vnd_amounts(text: str) -> Set[int]:
    """
    Trích xuất mọi mức tiền phạt (quy đổi về đơn vị VND nguyên) từ văn bản.
    Hỗ trợ các dạng:
    - '4.000.000 đồng', '600.000 VNĐ'
    - 'từ 4 đến 6 triệu đồng', '4-6 triệu', '4,5 triệu đồng'
    - 'từ 400 đến 600 nghìn đồng'
    """
    if not text:
        return set()
    amounts: Set[int] = set()
    lower = text.lower()

    # Dạng khoảng kèm đơn vị triệu/nghìn: "từ 4 đến 6 triệu", "4 - 6 triệu"
    range_unit_re = re.compile(
        r"(\d+(?:[.,]\d+)?)\s*(?:đến|tới|-|–)\s*(\d+(?:[.,]\d+)?)\s*(triệu|nghìn|ngàn)\b"
    )
    for m in range_unit_re.finditer(lower):
        mult = 1_000_000 if m.group(3) == "triệu" else 1_000
        try:
            amounts.add(int(round(_parse_vn_number(m.group(1)) * mult)))
            amounts.add(int(round(_parse_vn_number(m.group(2)) * mult)))
        except ValueError:
            pass

    # Dạng đơn kèm đơn vị triệu/nghìn: "4 triệu", "4,5 triệu", "500 nghìn"
    single_unit_re = re.compile(r"(\d+(?:[.,]\d+)?)\s*(triệu|nghìn|ngàn)\b")
    for m in single_unit_re.finditer(lower):
        mult = 1_000_000 if m.group(2) == "triệu" else 1_000
        try:
            amounts.add(int(round(_parse_vn_number(m.group(1)) * mult)))
        except ValueError:
            pass

    # Dạng đầy đủ có dấu chấm phân tách hàng nghìn: "400.000", "4.000.000", "75.000.000"
    full_vnd_re = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d{3})+)(?!\d)")
    for m in full_vnd_re.finditer(lower):
        try:
            val = int(m.group(1).replace(".", ""))
            if val >= 10_000:
                amounts.add(val)
        except ValueError:
            pass

    return amounts


def extract_deducted_points(text: str, require_deduct_verb: bool = False) -> Set[int]:
    """
    Trích xuất số điểm GPLX bị trừ (1..12 điểm).
    - Với câu trả lời (require_deduct_verb=True): chỉ bắt các con số đi kèm ngữ cảnh 'trừ ... điểm'
      để tránh nhầm tổng quỹ 12 điểm khi giải thích chung.
    - Với ngữ cảnh luật (require_deduct_verb=False): bắt tất cả '02 điểm', '4 điểm', '10 điểm'.
    """
    if not text:
        return set()
    pts: Set[int] = set()
    lower = text.lower()

    if require_deduct_verb:
        patterns = [
            re.compile(r"trừ(?:\s+điểm(?:\s+giấy\s+phép\s+lái\s+xe|\s+gplx)?)?\s*(?:từ\s*)?0?(\d{1,2})\s*điểm\b"),
            re.compile(r"bị\s+trừ\s+0?(\d{1,2})\s*điểm\b"),
        ]
    else:
        patterns = [
            re.compile(r"(?<!\d)0?(\d{1,2})\s*điểm\b"),
        ]

    for pat in patterns:
        for m in pat.finditer(lower):
            val = int(m.group(1))
            if 1 <= val <= 12:
                pts.add(val)
    return pts


def _quote_in_text(quote: str, source_text: str) -> Tuple[bool, float]:
    """
    Kiểm tra exact_quote có tồn tại trong source_text không.
    Hỗ trợ dấu '...' khi LLM rút gọn giữa câu; trả về (is_match, overlap_ratio).
    """
    norm_src = _norm_text(source_text)
    if not norm_src:
        return False, 0.0

    # Tách theo dấu ba chấm nếu LLM nối 2 vế
    segments = [seg.strip() for seg in re.split(r"\.{3,}|…+", quote) if seg.strip()]
    if not segments:
        return False, 0.0

    norm_segments = [_norm_text(seg) for seg in segments if len(_norm_text(seg).split()) >= 3]
    if not norm_segments:
        norm_full = _norm_text(quote)
        return (norm_full in norm_src and len(norm_full) >= 8), 1.0 if norm_full in norm_src else 0.0

    # Khớp nguyên văn từng đoạn
    if all(seg in norm_src for seg in norm_segments):
        return True, 1.0

    # Fallback: tỷ lệ trùng từ vựng cho lỗi dấu câu / OCR nhẹ (yêu cầu >= 85% và >= 5 từ)
    quote_tokens = [tok for seg in norm_segments for tok in seg.split()]
    if len(quote_tokens) < 5:
        return False, 0.0

    src_token_set = set(norm_src.split())
    matched = sum(1 for t in quote_tokens if t in src_token_set)
    ratio = matched / len(quote_tokens)
    return ratio >= 0.85, round(ratio, 3)


class LegalAnswerVerifier:
    """
    Bộ kiểm chứng hậu sinh (Post-Generation Verifier) bằng code Python thuần:
    1. Kiểm tra tính hợp lệ của trích dẫn (source_index, số Điều).
    2. Đối chiếu exact_quote với ngữ cảnh nguồn đã truy xuất.
    3. Đối chiếu 100% con số tiền phạt và số điểm trừ GPLX.
    """

    def verify(self, parsed: Dict[str, Any], sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []

        if not isinstance(parsed, dict):
            return {
                "passed": False,
                "errors": ["Đầu ra LLM không phải đối tượng JSON hợp lệ."],
                "warnings": [],
                "quote_verified_ratio": 0.0,
                "numeric_grounded": False,
                "correction_feedback": "Hãy trả về đúng định dạng JSON theo yêu cầu.",
            }

        is_answerable = bool(parsed.get("is_answerable", True))
        summary = (parsed.get("summary_answer") or "").strip()
        citations = parsed.get("citations") or []
        penalty = parsed.get("penalty_summary") or {}

        # Nếu LLM tự xác nhận không đủ căn cứ -> hợp lệ, không cần verify trích dẫn
        if not is_answerable:
            return {
                "passed": True,
                "errors": [],
                "warnings": [],
                "quote_verified_ratio": 1.0,
                "numeric_grounded": True,
                "correction_feedback": "",
            }

        if not summary:
            errors.append("Thiếu nội dung summary_answer.")

        if not citations:
            errors.append("Câu trả lời thiếu hoàn toàn danh sách căn cứ pháp lý (citations).")

        combined_context = "\n".join(
            f"{s.get('citation', '')}\n{s.get('context_text', '')}" for s in sources
        )

        # --- KIỂM TRA 1 & 2: CĂN CỨ ĐIỀU LUẬT & EXACT QUOTE ---
        verified_quotes = 0
        for idx, cit in enumerate(citations, 1):
            if not isinstance(cit, dict):
                errors.append(f"Trích dẫn #{idx} sai định dạng object.")
                continue

            src_idx = cit.get("source_index")
            target_source = None
            if isinstance(src_idx, int) and 1 <= src_idx <= len(sources):
                target_source = sources[src_idx - 1]
            else:
                warnings.append(f"Trích dẫn #{idx} có source_index={src_idx} nằm ngoài phạm vi 1..{len(sources)}.")

            # Kiểm tra số Điều có tồn tại trong nguồn không
            dieu_raw = str(cit.get("dieu") or "").strip()
            dieu_match = re.search(r"\d+[a-z]?", dieu_raw, flags=re.IGNORECASE)
            if dieu_match:
                dieu_num = dieu_match.group(0)
                scope_blob = (
                    f"{target_source.get('citation', '')} {target_source.get('context_text', '')}"
                    if target_source
                    else combined_context
                )
                if not re.search(rf"\bđiều\s+{re.escape(dieu_num)}\b", scope_blob, flags=re.IGNORECASE):
                    if re.search(rf"\bđiều\s+{re.escape(dieu_num)}\b", combined_context, flags=re.IGNORECASE):
                        warnings.append(f"Điều {dieu_num} tồn tại ở nguồn khác source_index={src_idx}.")
                    else:
                        errors.append(f"Trích dẫn sai căn cứ: Điều {dieu_num} không tồn tại trong các nguồn đã truy xuất.")

            # Kiểm tra exact_quote
            quote = (cit.get("exact_quote") or "").strip()
            if not quote:
                errors.append(f"Trích dẫn #{idx} thiếu exact_quote.")
                continue

            if target_source:
                ok, ratio = _quote_in_text(quote, target_source.get("context_text", ""))
                if not ok:
                    ok_any, ratio_any = _quote_in_text(quote, combined_context)
                    if ok_any:
                        ok = True
                        warnings.append(f"exact_quote #{idx} khớp ở nguồn khác source_index={src_idx} (overlap={ratio_any}).")
                if ok:
                    verified_quotes += 1
                    if ratio < 1.0:
                        warnings.append(f"exact_quote #{idx} khớp gần đúng (overlap={ratio}).")
                else:
                    errors.append(
                        f"Trích dẫn #{idx} có exact_quote không khớp nguyên văn với nguồn [{src_idx}] (overlap={ratio}): '{quote[:80]}...'"
                    )
            else:
                ok_any, ratio_any = _quote_in_text(quote, combined_context)
                if ok_any:
                    verified_quotes += 1
                else:
                    errors.append(f"exact_quote #{idx} không tồn tại trong bất kỳ nguồn nào (overlap={ratio_any}).")

        quote_ratio = round(verified_quotes / len(citations), 3) if citations else 0.0

        # --- KIỂM TRA 3: ĐỐI CHIẾU SỐ TIỀN PHẠT & ĐIỂM TRỪ GPLX ---
        ctx_vnd = extract_vnd_amounts(combined_context)
        ans_vnd = extract_vnd_amounts(summary)

        # Kiểm tra cả 2 trường số học trong penalty_summary nếu LLM điền
        for key in ("fine_min_vnd", "fine_max_vnd"):
            val = penalty.get(key)
            if isinstance(val, (int, float)) and val >= 10_000:
                ans_vnd.add(int(val))

        ungrounded_vnd = sorted(ans_vnd - ctx_vnd)
        if ungrounded_vnd:
            fmt_nums = ", ".join(f"{n:,}".replace(",", ".") + " đồng" for n in ungrounded_vnd)
            errors.append(
                f"Mức phạt tiền trong câu trả lời không xuất hiện trong căn cứ truy xuất: {fmt_nums}."
            )

        ctx_pts = extract_deducted_points(combined_context, require_deduct_verb=False)
        ans_pts = extract_deducted_points(summary, require_deduct_verb=True)
        pts_field = penalty.get("points_deducted")
        if isinstance(pts_field, (int, float)) and 1 <= int(pts_field) <= 12:
            ans_pts.add(int(pts_field))

        ungrounded_pts = sorted(ans_pts - ctx_pts)
        if ungrounded_pts:
            fmt_pts = ", ".join(f"{p} điểm" for p in ungrounded_pts)
            errors.append(
                f"Số điểm GPLX bị trừ không khớp với căn cứ truy xuất: {fmt_pts}."
            )

        passed = len(errors) == 0
        correction_feedback = ""
        if not passed:
            correction_feedback = (
                "Câu trả lời trước bị hệ thống kiểm chứng phát hiện lỗi sau:\n- "
                + "\n- ".join(errors)
                + "\nHãy sửa lại JSON: chỉ sử dụng đúng số tiền phạt, số điểm trừ, số Điều và chép NGUYÊN VĂN exact_quote từ [CĂN CỨ PHÁP LÝ TRUY XUẤT ĐƯỢC]. "
                  "Nếu căn cứ không đủ để trả lời câu hỏi, hãy đặt is_answerable = false."
            )

        return {
            "passed": passed,
            "errors": errors,
            "warnings": warnings,
            "quote_verified_ratio": quote_ratio,
            "numeric_grounded": (not ungrounded_vnd) and (not ungrounded_pts),
            "ungrounded_vnd": ungrounded_vnd,
            "ungrounded_points": ungrounded_pts,
            "correction_feedback": correction_feedback,
        }


def format_verified_answer(parsed: Dict[str, Any], sources: List[Dict[str, Any]]) -> str:
    """Chuyển đổi cấu trúc JSON đã xác minh thành câu trả lời Markdown rõ ràng cho người dùng."""
    if not parsed.get("is_answerable", True):
        return "Cơ sở dữ liệu pháp luật hiện tại chưa có quy định cụ thể để kết luận về vấn đề này."

    def _valid_part(v: Any) -> bool:
        return v is not None and str(v).strip().lower() not in ("", "none", "null", "n/a")

    summary = (parsed.get("summary_answer") or "").strip()
    citations = parsed.get("citations") or []

    # Nếu summary đã có mục căn cứ pháp lý chi tiết thì chỉ đính kèm danh sách trích dẫn chuẩn hóa
    lines = [summary]
    if citations:
        lines.append("\n**Căn cứ pháp lý đã kiểm chứng:**")
        seen = set()
        for cit in citations:
            parts = []
            if _valid_part(cit.get("diem")):
                parts.append(f"Điểm {str(cit['diem']).strip()}")
            if _valid_part(cit.get("khoan")):
                parts.append(f"Khoản {str(cit['khoan']).strip()}")
            if _valid_part(cit.get("dieu")):
                dieu_str = str(cit["dieu"]).strip()
                parts.append(dieu_str if dieu_str.lower().startswith("điều") else f"Điều {dieu_str}")

            doc_id = str(cit["doc_id"]).strip() if _valid_part(cit.get("doc_id")) else ""
            src_idx = cit.get("source_index")
            if not doc_id and isinstance(src_idx, int) and 1 <= src_idx <= len(sources):
                doc_id = str(sources[src_idx - 1].get("citation", "")).strip()
            if doc_id:
                parts.append(doc_id)

            label = ", ".join(parts)
            quote = (cit.get("exact_quote") or "").strip()
            key = (label, quote[:40])
            if label and key not in seen:
                seen.add(key)
                if quote:
                    lines.append(f"- {label}: *\"{quote}\"*")
                else:
                    lines.append(f"- {label}")

    return "\n".join(lines)