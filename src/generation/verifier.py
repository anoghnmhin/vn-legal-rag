import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Các đơn vị không phải tiền tệ để tránh bắt nhầm số liệu đo lường thành VND
_NON_CURRENCY_UNITS_RE = re.compile(
    r"^\s*(?:kg|tấn|tạ|yến|g|gram|km|m|mét|cm|mm|lít|ml|cc|cm3|kw|w|"
    r"người|xe|lần|giờ|phút|giây|ngày|tháng|năm|tuổi|hộ|vụ|trường\s+hợp|"
    r"độ|%|phần\s+trăm|điểm)\b",
    flags=re.IGNORECASE,
)

# Ngữ cảnh đứng ngay trước con số cho thấy đó là mã hiệu/cấu trúc điều luật, không phải tiền/điểm
_LEGAL_REF_PREFIX_RE = re.compile(
    r"(?:điều|khoản|điểm|mục|chương|phần|số|nghị\s+định|thông\s+tư|luật|quyết\s+định)\s*$",
    flags=re.IGNORECASE,
)

# Ngữ cảnh đứng trước số hiệu văn bản hợp lệ (dùng để phân biệt "Thông tư 05/2025" với "tháng 05/2025")
_LEGAL_DOC_PREFIX_RE = re.compile(
    r"(?:số|luật|nghị\s+định|thông\s+tư|quyết\s+định|nghị\s+quyết|pháp\s+lệnh|"
    r"văn\s+bản|sửa\s+đổi|bổ\s+sung|hợp\s+nhất)\s*(?:số\s*)?$",
    flags=re.IGNORECASE,
)

_DATE_PREFIX_RE = re.compile(r"(?:ngày|tháng|quý)\s*$", flags=re.IGNORECASE)


def _is_real_int(val: Any) -> bool:
    """Kiểm tra int thực sự, loại trừ bool (vì isinstance(True, int) == True)."""
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_number(val: Any) -> bool:
    """Kiểm tra int/float thực sự, loại trừ bool."""
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _to_bool(val: Any, default: bool = True) -> bool:
    """Chuyển đổi an toàn giá trị boolean từ JSON LLM (hỗ trợ cả chuỗi 'true'/'false')."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("false", "0", "no", "không", "khong"):
            return False
        if s in ("true", "1", "yes", "có", "co"):
            return True
    return default


def _parse_date(date_val: Any) -> Optional[date]:
    """Chuẩn hóa chuỗi ngày (YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, ISO datetime) về datetime.date."""
    if isinstance(date_val, datetime):
        return date_val.date()
    if isinstance(date_val, date):
        return date_val
    if not isinstance(date_val, str):
        return None

    s = date_val.strip()
    if not s:
        return None

    head = s[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(head, fmt).date()
        except ValueError:
            continue
    return None


def _norm_text(text: str) -> str:
    """Chuẩn hóa văn bản để đối chiếu trích dẫn (bỏ dấu câu thừa, chuẩn khoảng trắng)."""
    if not isinstance(text, str) or not text:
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
        parts = s.split(".")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
            s = "".join(parts)
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def extract_doc_numbers(text: str) -> Set[str]:
    """
    Trích xuất các số hiệu văn bản pháp luật (chuẩn hóa về '<số>/<năm>', vd: '168/2024', '118/2025').
    Hỗ trợ cả định dạng chuẩn ('168/2024/NĐ-CP', 'Luật 118/2025', '13/2025')
    và mã doc_id ('ND_168_2024', 'LUAT_118_2025', 'TT_79_2024_BCA').
    Tránh bắt nhầm ngày/tháng như '01/09/2026' hay 'tháng 08/2025'.
    """
    if not isinstance(text, str) or not text:
        return set()

    docs: Set[str] = set()

    # 1. Dạng mã doc_id: ND_168_2024, LUAT_118_2025, TT_79_2024_BCA
    doc_id_re = re.compile(
        r"\b(?:ND|NĐ|LUAT|LUẬT|TT|QD|QĐ|NQ|PL)[_\-\s]+0*(\d{1,4})[_\-\s]+((?:19|20)\d{2})\b",
        flags=re.IGNORECASE,
    )
    for m in doc_id_re.finditer(text):
        docs.add(f"{int(m.group(1))}/{m.group(2)}")

    # 2. Dạng số/năm trong văn bản: 168/2024/NĐ-CP, 118/2025/QH15, 13/2025
    slash_re = re.compile(
        r"(?<![/\d\-])(0*\d{1,4})/((?:19|20)\d{2})(?:/([a-zđ0-9\-]+))?(?!\d)",
        flags=re.IGNORECASE,
    )
    for m in slash_re.finditer(text):
        raw_num, year_str, suffix = m.group(1), m.group(2), m.group(3)
        prefix = text[max(0, m.start() - 35) : m.start()]

        if _DATE_PREFIX_RE.search(prefix):
            continue

        num_val = int(raw_num)
        if num_val == 0:
            continue

        # Nếu không có hậu tố cơ quan ban hành (vd /TT-BCA) và số nằm trong 1..12 hoặc có số 0 đứng đầu
        # thì bắt buộc phải có từ khóa loại văn bản đứng trước để tránh nhầm với tháng/năm (vd "từ 08/2025")
        if not suffix and (raw_num.startswith("0") or 1 <= num_val <= 12):
            if not _LEGAL_DOC_PREFIX_RE.search(prefix):
                continue

        docs.add(f"{num_val}/{year_str}")

    return docs


def extract_percentages(text: str) -> Set[str]:
    """Trích xuất tỷ lệ phần trăm ('10%', '10,5%', '10 phần trăm') về dạng chuẩn ('10%', '10.5%')."""
    if not isinstance(text, str) or not text:
        return set()

    pcts: Set[str] = set()
    pct_re = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:%|phần\s+trăm\b)", flags=re.IGNORECASE)
    for m in pct_re.finditer(text):
        try:
            val = _parse_vn_number(m.group(1))
            if val.is_integer():
                pcts.add(f"{int(val)}%")
            else:
                pcts.add(f"{val:g}%")
        except ValueError:
            pass
    return pcts


def extract_vnd_amounts(text: str) -> Set[int]:
    """
    Trích xuất mọi mức tiền phạt (quy đổi về đơn vị VND nguyên) từ văn bản.
    Tránh bắt nhầm số hiệu Điều/Khoản hoặc đơn vị đo lường (kg, km, người...).
    """
    if not isinstance(text, str) or not text:
        return set()

    amounts: Set[int] = set()
    lower = text.lower()

    # 1. Dạng khoảng kèm đơn vị triệu/nghìn: "từ 4 đến 6 triệu", "4 - 6 triệu đồng"
    range_unit_re = re.compile(
        r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:đến|tới|-|–)\s*(\d+(?:[.,]\d+)?)\s*(triệu|nghìn|ngàn)\b"
    )
    for m in range_unit_re.finditer(lower):
        prefix = lower[max(0, m.start() - 25) : m.start()]
        suffix = lower[m.end() : m.end() + 25]
        if _LEGAL_REF_PREFIX_RE.search(prefix) or _NON_CURRENCY_UNITS_RE.match(suffix):
            continue
        mult = 1_000_000 if m.group(3) == "triệu" else 1_000
        try:
            amounts.add(int(round(_parse_vn_number(m.group(1)) * mult)))
            amounts.add(int(round(_parse_vn_number(m.group(2)) * mult)))
        except ValueError:
            pass

    # 2. Dạng đơn kèm đơn vị triệu/nghìn: "4 triệu", "4,5 triệu đồng", "500 nghìn"
    single_unit_re = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(triệu|nghìn|ngàn)\b")
    for m in single_unit_re.finditer(lower):
        prefix = lower[max(0, m.start() - 25) : m.start()]
        suffix = lower[m.end() : m.end() + 25]
        if _LEGAL_REF_PREFIX_RE.search(prefix) or _NON_CURRENCY_UNITS_RE.match(suffix):
            continue
        mult = 1_000_000 if m.group(2) == "triệu" else 1_000
        try:
            amounts.add(int(round(_parse_vn_number(m.group(1)) * mult)))
        except ValueError:
            pass

    # 3. Dạng đầy đủ có dấu chấm phân tách hàng nghìn: "400.000", "4.000.000", "37.500.000"
    full_vnd_re = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d{3})+)(?!\d)")
    for m in full_vnd_re.finditer(lower):
        prefix = lower[max(0, m.start() - 25) : m.start()]
        suffix = lower[m.end() : m.end() + 25]
        if _LEGAL_REF_PREFIX_RE.search(prefix) or _NON_CURRENCY_UNITS_RE.match(suffix):
            continue
        try:
            val = int(m.group(1).replace(".", ""))
            if val >= 10_000:
                amounts.add(val)
        except ValueError:
            pass

    # 4. Dạng số nguyên liền không có dấu chấm nhưng đi kèm đơn vị tiền tệ: "500000 đồng"
    plain_range_vnd_re = re.compile(
        r"(?<!\d)(\d{5,9})\s*(?:đến|tới|-|–)\s*(\d{5,9})\s*(?:đồng|vnđ|vnd)\b"
    )
    for m in plain_range_vnd_re.finditer(lower):
        try:
            for grp in (m.group(1), m.group(2)):
                val = int(grp)
                if val >= 10_000:
                    amounts.add(val)
        except ValueError:
            pass

    plain_single_vnd_re = re.compile(r"(?<!\d)(\d{5,9})\s*(?:đồng|vnđ|vnd)\b")
    for m in plain_single_vnd_re.finditer(lower):
        try:
            val = int(m.group(1))
            if val >= 10_000:
                amounts.add(val)
        except ValueError:
            pass

    return amounts


def extract_deducted_points(text: str, require_deduct_verb: bool = False) -> Set[int]:
    """
    Trích xuất số điểm GPLX bị trừ (1..12 điểm).
    - require_deduct_verb=True (câu trả lời): chỉ bắt ngữ cảnh trừ điểm, hỗ trợ cả dạng khoảng.
    - require_deduct_verb=False (nguồn luật): loại bỏ câu mô tả tổng quỹ 12 điểm chung.
    """
    if not isinstance(text, str) or not text:
        return set()

    pts: Set[int] = set()
    lower = text.lower()

    if not require_deduct_verb:
        lower = re.sub(
            r"\b(?:có|gồm|tổng(?:\s+số)?|quỹ|đủ|khôi\s+phục(?:\s+đủ)?)\s+12\s*điểm\b",
            " ",
            lower,
        )

    if require_deduct_verb:
        deduct_prefix = (
            r"(?:bị\s+trừ|trừ|mức\s+trừ)"
            r"(?:\s+điểm(?:\s+giấy\s+phép\s+lái\s+xe|\s+gplx)?)?"
            r"(?:\s*(?:là|:))?"
            r"\s*(?:từ\s*)?"
        )
        range_patterns = [
            re.compile(deduct_prefix + r"0?(\d{1,2})\s*(?:đến|tới|-|–)\s*0?(\d{1,2})\s*điểm\b"),
        ]
        single_patterns = [
            re.compile(deduct_prefix + r"0?(\d{1,2})\s*điểm\b"),
        ]
    else:
        range_patterns = [
            re.compile(r"(?<!\d)0?(\d{1,2})\s*(?:đến|tới|-|–)\s*0?(\d{1,2})\s*điểm\b"),
        ]
        single_patterns = [
            re.compile(r"(?<!\d)0?(\d{1,2})\s*điểm\b"),
        ]

    for pat in range_patterns:
        for m in pat.finditer(lower):
            prefix = lower[max(0, m.start() - 20) : m.start()]
            if not require_deduct_verb and _LEGAL_REF_PREFIX_RE.search(prefix):
                continue
            for grp in (m.group(1), m.group(2)):
                val = int(grp)
                if 1 <= val <= 12:
                    pts.add(val)

    for pat in single_patterns:
        for m in pat.finditer(lower):
            prefix = lower[max(0, m.start() - 20) : m.start()]
            if not require_deduct_verb and _LEGAL_REF_PREFIX_RE.search(prefix):
                continue
            val = int(m.group(1))
            if 1 <= val <= 12:
                pts.add(val)

    return pts


def _best_window_match(
    needle_tokens: List[str], haystack_tokens: List[str], start_pos: int = 0
) -> Tuple[float, int]:
    """Tìm cửa sổ trượt khớp tốt nhất (giữ đúng thứ tự từ) trong haystack_tokens[start_pos:]."""
    n = len(needle_tokens)
    if n == 0 or start_pos >= len(haystack_tokens):
        return 0.0, start_pos

    sub = haystack_tokens[start_pos:]
    if len(sub) < n:
        score = SequenceMatcher(None, needle_tokens, sub).ratio()
        return score, len(haystack_tokens)

    needle_set = set(needle_tokens)
    needle_unique = len(needle_set)
    best_score = 0.0
    best_end = start_pos

    for i in range(len(sub) - n + 1):
        window = sub[i : i + n]
        if len(needle_set.intersection(window)) / needle_unique < 0.7:
            continue
        score = SequenceMatcher(None, needle_tokens, window).ratio()
        if score > best_score:
            best_score = score
            best_end = start_pos + i + n
            if best_score >= 0.96:
                break

    return best_score, best_end


def _quote_in_text(quote: str, source_text: str) -> Tuple[bool, float]:
    """
    Kiểm tra exact_quote có tồn tại trong source_text theo đúng thứ tự từ.
    Hỗ trợ dấu '...' / '…' và không bỏ qua các đoạn ngắn chứa số tiền/tỷ lệ.
    """
    norm_src = _norm_text(source_text)
    if not norm_src or not isinstance(quote, str):
        return False, 0.0

    segments = [_norm_text(seg) for seg in re.split(r"\.{3,}|…+", quote) if _norm_text(seg)]
    if not segments or sum(len(s) for s in segments) < 8:
        return False, 0.0

    # 1. Khớp nguyên văn từng đoạn theo đúng thứ tự
    pos = 0
    exact_all = True
    for seg in segments:
        idx = norm_src.find(seg, pos)
        if idx == -1:
            exact_all = False
            break
        pos = idx + len(seg)

    if exact_all:
        return True, 1.0

    # 2. Fallback: cửa sổ trượt SequenceMatcher giữ thứ tự từ
    src_tokens = norm_src.split()
    token_cursor = 0
    scores: List[float] = []

    for seg in segments:
        seg_tokens = seg.split()
        if len(seg_tokens) < 4:
            found_idx = -1
            seg_len = len(seg_tokens)
            for i in range(token_cursor, len(src_tokens) - seg_len + 1):
                if src_tokens[i : i + seg_len] == seg_tokens:
                    found_idx = i + seg_len
                    break
            if found_idx == -1:
                return False, 0.0
            token_cursor = found_idx
            scores.append(1.0)
        else:
            score, next_cursor = _best_window_match(seg_tokens, src_tokens, token_cursor)
            if score < 0.88:
                return False, round(score, 3)
            token_cursor = next_cursor
            scores.append(score)

    min_score = round(min(scores), 3) if scores else 0.0
    return min_score >= 0.88, min_score


class LegalAnswerVerifier:
    """
    Bộ kiểm chứng hậu sinh (Post-Generation Verifier) bằng code Python thuần:
    1. Kiểm tra định dạng JSON, hiệu lực thời gian (effective_date & expiry_date) tại as_of_date.
    2. Đối chiếu căn cứ Điều/Khoản/Điểm và exact_quote theo đúng thứ tự từ.
    3. Đối chiếu 100% số hiệu văn bản (chặn LLM dùng kiến thức nội tại & phát hiện văn bản hợp nhất rò rỉ).
    4. Đối chiếu 100% số tiền phạt VND, tỷ lệ % và số điểm trừ GPLX theo đúng nguồn trích dẫn.
    """

    @staticmethod
    def _build_result(
        passed: bool,
        errors: List[str],
        warnings: List[str],
        quote_verified_ratio: float,
        numeric_grounded: bool,
        ungrounded_vnd: Optional[List[int]] = None,
        ungrounded_points: Optional[List[int]] = None,
        ungrounded_docs: Optional[List[str]] = None,
        ungrounded_percentages: Optional[List[str]] = None,
        suspicious_embedded_docs: Optional[List[Dict[str, Any]]] = None,
        correction_feedback: str = "",
    ) -> Dict[str, Any]:
        return {
            "passed": passed,
            "errors": errors,
            "warnings": warnings,
            "quote_verified_ratio": quote_verified_ratio,
            "numeric_grounded": numeric_grounded,
            "doc_grounded": not bool(ungrounded_docs),
            "ungrounded_vnd": ungrounded_vnd or [],
            "ungrounded_points": ungrounded_points or [],
            "ungrounded_docs": ungrounded_docs or [],
            "ungrounded_percentages": ungrounded_percentages or [],
            "suspicious_embedded_docs": suspicious_embedded_docs or [],
            "correction_feedback": correction_feedback,
        }

    def verify(
        self,
        parsed: Dict[str, Any],
        sources: List[Dict[str, Any]],
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []

        if not isinstance(parsed, dict):
            return self._build_result(
                passed=False,
                errors=["Đầu ra LLM không phải đối tượng JSON hợp lệ."],
                warnings=[],
                quote_verified_ratio=0.0,
                numeric_grounded=False,
                correction_feedback="Hãy trả về đúng định dạng JSON theo yêu cầu.",
            )

        sources_list = sources if isinstance(sources, list) else []
        as_of_dt = _parse_date(as_of_date) if as_of_date else None
        if as_of_date and as_of_dt is None:
            warnings.append(f"Mốc thời gian as_of_date='{as_of_date}' không đúng định dạng ngày hợp lệ.")

        is_answerable = _to_bool(parsed.get("is_answerable"), default=True)
        raw_summary = parsed.get("summary_answer")
        summary = raw_summary.strip() if isinstance(raw_summary, str) else ""

        raw_citations = parsed.get("citations")
        if raw_citations is None:
            citations: List[Any] = []
        elif isinstance(raw_citations, list):
            citations = raw_citations
        else:
            citations = []
            errors.append("Trường citations phải là danh sách (list).")

        raw_penalty = parsed.get("penalty_summary")
        if raw_penalty is None:
            penalty: Dict[str, Any] = {}
        elif isinstance(raw_penalty, dict):
            penalty = raw_penalty
        else:
            penalty = {}
            warnings.append("Trường penalty_summary không phải đối tượng JSON hợp lệ, đã bỏ qua.")

        if not is_answerable:
            return self._build_result(
                passed=True,
                errors=[],
                warnings=warnings,
                quote_verified_ratio=1.0,
                numeric_grounded=True,
            )

        if not summary:
            errors.append("Thiếu nội dung summary_answer.")

        if not citations:
            errors.append("Câu trả lời thiếu hoàn toàn danh sách căn cứ pháp lý (citations).")

        combined_context = "\n".join(
            f"{s.get('doc_id', '')} {s.get('citation', '')}\n{s.get('context_text', '')}"
            for s in sources_list
            if isinstance(s, dict)
        )

        # Pass 1: Thu thập toàn bộ số hiệu văn bản chính chủ được truy xuất trực tiếp trong sources
        retrieved_own_docs: Set[str] = set()
        for s in sources_list:
            if isinstance(s, dict):
                own_header = f"{s.get('doc_id', '')} {s.get('citation', '')}"
                retrieved_own_docs.update(extract_doc_numbers(own_header))

        # Pass 2: Phát hiện rò rỉ trong văn bản hợp nhất (chỉ báo nếu văn bản mới CHƯA được truy xuất trực tiếp)
        suspicious_embedded_docs: List[Dict[str, Any]] = []
        for s_idx, s in enumerate(sources_list, 1):
            if not isinstance(s, dict):
                continue
            own_header = f"{s.get('doc_id', '')} {s.get('citation', '')}"
            own_docs = extract_doc_numbers(own_header)
            text_docs = extract_doc_numbers(str(s.get("context_text") or ""))
            max_own_year = max((int(d.split("/")[1]) for d in own_docs), default=0)

            for td in sorted(text_docs - own_docs):
                if td in retrieved_own_docs:
                    continue
                td_year = int(td.split("/")[1])
                if (max_own_year and td_year > max_own_year) or (as_of_dt and td_year > as_of_dt.year):
                    suspicious_embedded_docs.append(
                        {
                            "source_index": s_idx,
                            "source_doc_id": s.get("doc_id") or s.get("citation", ""),
                            "embedded_doc_number": td,
                            "reason": "Nội dung chunk văn bản cũ có chứa số hiệu văn bản mới hơn nhưng văn bản mới chưa được truy xuất trực tiếp.",
                        }
                    )

        # --- KIỂM TRA 1 & 2: HIỆU LỰC THỜI GIAN, CĂN CỨ ĐIỀU LUẬT & EXACT QUOTE ---
        verified_quotes = 0
        cited_sources: List[Dict[str, Any]] = []
        cited_source_indices: Set[int] = set()
        citation_doc_numbers: Set[str] = set()

        for idx, cit in enumerate(citations, 1):
            if not isinstance(cit, dict):
                errors.append(f"Trích dẫn #{idx} sai định dạng object.")
                continue

            src_idx = cit.get("source_index")
            target_source: Optional[Dict[str, Any]] = None
            if _is_real_int(src_idx) and 1 <= src_idx <= len(sources_list):
                candidate = sources_list[src_idx - 1]
                if isinstance(candidate, dict):
                    target_source = candidate
                    if src_idx not in cited_source_indices:
                        cited_source_indices.add(src_idx)
                        cited_sources.append(candidate)
            else:
                warnings.append(
                    f"Trích dẫn #{idx} có source_index={src_idx!r} nằm ngoài phạm vi 1..{len(sources_list)}."
                )

            # Kiểm tra hiệu lực thời gian (effective_date & expiry_date) tại as_of_date
            if as_of_dt and target_source:
                src_eff_dt = _parse_date(target_source.get("effective_date"))
                if src_eff_dt and src_eff_dt > as_of_dt:
                    errors.append(
                        f"Vi phạm hiệu lực thời gian: Nguồn [{src_idx}] ({target_source.get('citation', '')}) "
                        f"có hiệu lực từ {src_eff_dt.isoformat()}, sau mốc tra cứu {as_of_dt.isoformat()}."
                    )

                src_exp_dt = _parse_date(
                    target_source.get("expiry_date") or target_source.get("expired_date")
                )
                if src_exp_dt and src_exp_dt <= as_of_dt:
                    errors.append(
                        f"Vi phạm hiệu lực thời gian: Nguồn [{src_idx}] ({target_source.get('citation', '')}) "
                        f"đã hết hiệu lực từ {src_exp_dt.isoformat()}, tại mốc tra cứu {as_of_dt.isoformat()}."
                    )

            # Thu thập & kiểm tra doc_id trong citation
            cit_doc_raw = str(cit.get("doc_id") or "").strip()
            cit_docs = extract_doc_numbers(cit_doc_raw)
            citation_doc_numbers.update(cit_docs)
            if target_source and cit_docs:
                target_own_docs = extract_doc_numbers(
                    f"{target_source.get('doc_id', '')} {target_source.get('citation', '')}"
                )
                if target_own_docs and cit_docs.isdisjoint(target_own_docs):
                    warnings.append(
                        f"Trích dẫn #{idx} khai báo doc_id='{cit_doc_raw}' ({sorted(cit_docs)}) "
                        f"không khớp với nguồn [{src_idx}] ({sorted(target_own_docs)})."
                    )

            scope_blob = (
                f"{target_source.get('citation', '')}\n{target_source.get('context_text', '')}"
                if target_source
                else combined_context
            )

            # Kiểm tra số Điều
            dieu_raw = str(cit.get("dieu") or "").strip()
            dieu_match = re.search(r"\d+[a-zđ]?", dieu_raw, flags=re.IGNORECASE)
            if dieu_match:
                dieu_num = dieu_match.group(0)
                dieu_pat = rf"\bđiều\s+{re.escape(dieu_num)}\b"
                if not re.search(dieu_pat, scope_blob, flags=re.IGNORECASE):
                    if re.search(dieu_pat, combined_context, flags=re.IGNORECASE):
                        warnings.append(f"Điều {dieu_num} tồn tại ở nguồn khác source_index={src_idx}.")
                    else:
                        errors.append(
                            f"Trích dẫn sai căn cứ: Điều {dieu_num} không tồn tại trong các nguồn đã truy xuất."
                        )

            # Kiểm tra nhẹ Khoản và Điểm
            khoan_raw = str(cit.get("khoan") or "").strip()
            khoan_match = re.search(r"\d+[a-zđ]?", khoan_raw, flags=re.IGNORECASE)
            if khoan_match:
                k_num = khoan_match.group(0)
                k_pat = rf"(?:\bkhoản\s+{re.escape(k_num)}\b|(?:^|\n|\s){re.escape(k_num)}\.\s)"
                if not re.search(k_pat, scope_blob, flags=re.IGNORECASE):
                    warnings.append(f"Không tìm thấy dấu hiệu Khoản {k_num} trong nguồn [{src_idx}].")

            diem_raw = str(cit.get("diem") or "").strip()
            diem_match = re.search(r"(?:điểm\s+)?([a-zđ])\b", diem_raw, flags=re.IGNORECASE)
            if diem_match:
                d_char = diem_match.group(1)
                d_pat = rf"(?:\bđiểm\s+{re.escape(d_char)}\b|(?:^|\n|\s){re.escape(d_char)}\)\s)"
                if not re.search(d_pat, scope_blob, flags=re.IGNORECASE):
                    warnings.append(f"Không tìm thấy dấu hiệu Điểm {d_char} trong nguồn [{src_idx}].")

            # Kiểm tra exact_quote
            raw_quote = cit.get("exact_quote")
            quote = raw_quote.strip() if isinstance(raw_quote, str) else ""
            if not quote:
                errors.append(f"Trích dẫn #{idx} thiếu exact_quote.")
                continue

            if target_source:
                ok, ratio = _quote_in_text(quote, str(target_source.get("context_text") or ""))
                matched_elsewhere = False
                if not ok:
                    ok_any, ratio_any = _quote_in_text(quote, combined_context)
                    if ok_any:
                        ok = True
                        ratio = ratio_any
                        matched_elsewhere = True
                        warnings.append(
                            f"exact_quote #{idx} khớp ở nguồn khác source_index={src_idx} (overlap={ratio_any})."
                        )

                if ok:
                    verified_quotes += 1
                    if ratio < 1.0 and not matched_elsewhere:
                        warnings.append(f"exact_quote #{idx} khớp gần đúng (overlap={ratio}).")
                else:
                    errors.append(
                        f"Trích dẫn #{idx} có exact_quote không khớp nguyên văn với nguồn [{src_idx}] "
                        f"(overlap={ratio}): '{quote[:80]}...'"
                    )
            else:
                ok_any, ratio_any = _quote_in_text(quote, combined_context)
                if ok_any:
                    verified_quotes += 1
                    if ratio_any < 1.0:
                        warnings.append(
                            f"exact_quote #{idx} khớp gần đúng trên ngữ cảnh chung (overlap={ratio_any})."
                        )
                else:
                    errors.append(
                        f"exact_quote #{idx} không tồn tại trong bất kỳ nguồn nào (overlap={ratio_any})."
                    )

        quote_ratio = round(verified_quotes / len(citations), 3) if citations else 0.0

        # --- KIỂM TRA 3: ĐỐI CHIẾU SỐ HIỆU VĂN BẢN (CHẶN LLM TỰ BỊA / RÒ RỈ KIẾN THỨC NỘI TẠI) ---
        ctx_all_docs = extract_doc_numbers(combined_context) | retrieved_own_docs
        ans_docs = extract_doc_numbers(summary) | citation_doc_numbers
        ungrounded_docs = sorted(ans_docs - ctx_all_docs)

        if ungrounded_docs:
            errors.append(
                "Câu trả lời nhắc tới số hiệu văn bản không tồn tại trong bất kỳ nguồn truy xuất nào "
                f"(nghi vấn LLM dùng kiến thức nội tại): {', '.join(ungrounded_docs)}."
            )

        # Kiểm tra văn bản mới hơn năm as_of_date xuất hiện trong câu trả lời
        if as_of_dt:
            for d in sorted(ans_docs):
                d_year = int(d.split("/")[1])
                if d_year > as_of_dt.year:
                    errors.append(
                        f"Vi phạm hiệu lực thời gian: Câu trả lời nhắc tới văn bản {d} "
                        f"(ban hành năm {d_year}), sau mốc tra cứu {as_of_dt.isoformat()}."
                    )

        # Chặn nếu LLM sử dụng số hiệu văn bản chỉ nằm ẩn trong chú thích của nguồn cũ (chưa được truy xuất trực tiếp)
        embedded_used = [
            item
            for item in suspicious_embedded_docs
            if item["embedded_doc_number"] in ans_docs
            and item["embedded_doc_number"] not in retrieved_own_docs
        ]
        for item in embedded_used:
            errors.append(
                f"Rò rỉ từ văn bản hợp nhất: Câu trả lời dùng số hiệu {item['embedded_doc_number']} "
                f"chỉ xuất hiện bên trong nội dung nguồn [{item['source_index']}] ({item['source_doc_id']}), "
                f"không phải văn bản được truy xuất trực tiếp."
            )

        # --- KIỂM TRA 4: ĐỐI CHIẾU TIỀN PHẠT VND, TỶ LỆ % & ĐIỂM TRỪ GPLX ---
        if cited_sources:
            grounding_context = "\n".join(
                f"{s.get('citation', '')}\n{s.get('context_text', '')}" for s in cited_sources
            )
        else:
            grounding_context = combined_context
            if citations:
                warnings.append("Không xác định được nguồn trích dẫn hợp lệ; đối chiếu số liệu trên toàn bộ ngữ cảnh.")

        ctx_vnd = extract_vnd_amounts(grounding_context)
        ans_vnd = extract_vnd_amounts(summary)
        for key in ("fine_min_vnd", "fine_max_vnd"):
            val = penalty.get(key)
            if _is_real_number(val) and val >= 10_000:
                ans_vnd.add(int(round(val)))

        ungrounded_vnd = sorted(ans_vnd - ctx_vnd)
        if ungrounded_vnd:
            all_ctx_vnd = extract_vnd_amounts(combined_context)
            in_other_sources = [n for n in ungrounded_vnd if n in all_ctx_vnd]
            fmt_nums = ", ".join(f"{n:,}".replace(",", ".") + " đồng" for n in ungrounded_vnd)
            if in_other_sources and cited_sources:
                errors.append(
                    f"Mức phạt tiền trong câu trả lời không thuộc các nguồn đã trích dẫn "
                    f"(có thể nhầm sang điều khoản/loại phương tiện khác): {fmt_nums}."
                )
            else:
                errors.append(
                    f"Mức phạt tiền trong câu trả lời không xuất hiện trong căn cứ truy xuất: {fmt_nums}."
                )

        ctx_pts = extract_deducted_points(grounding_context, require_deduct_verb=False)
        ans_pts = extract_deducted_points(summary, require_deduct_verb=True)
        pts_field = penalty.get("points_deducted")
        if _is_real_number(pts_field) and 1 <= int(pts_field) <= 12:
            ans_pts.add(int(pts_field))

        ungrounded_pts = sorted(ans_pts - ctx_pts)
        if ungrounded_pts:
            fmt_pts = ", ".join(f"{p} điểm" for p in ungrounded_pts)
            errors.append(
                f"Số điểm GPLX bị trừ không khớp với các căn cứ đã trích dẫn: {fmt_pts}."
            )

        ctx_pcts = extract_percentages(grounding_context)
        ans_pcts = extract_percentages(summary)
        ungrounded_pcts = sorted(ans_pcts - ctx_pcts)
        if ungrounded_pcts:
            errors.append(
                f"Tỷ lệ phần trăm trong câu trả lời không khớp với căn cứ đã trích dẫn: {', '.join(ungrounded_pcts)}."
            )

        passed = len(errors) == 0
        correction_feedback = ""
        if not passed:
            correction_feedback = (
                "Câu trả lời trước bị hệ thống kiểm chứng phát hiện lỗi sau:\n- "
                + "\n- ".join(errors)
                + "\nHãy sửa lại JSON: TUYỆT ĐỐI không dùng kiến thức ngoài ngữ cảnh; chỉ sử dụng đúng số hiệu văn bản, "
                "số tiền phạt, tỷ lệ %, số điểm trừ, số Điều thuộc [CĂN CỨ PHÁP LÝ TRUY XUẤT ĐƯỢC] và chép NGUYÊN VĂN exact_quote. "
                "Nếu căn cứ không đủ để trả lời câu hỏi, hãy đặt is_answerable = false."
            )

        return self._build_result(
            passed=passed,
            errors=errors,
            warnings=warnings,
            quote_verified_ratio=quote_ratio,
            numeric_grounded=(not ungrounded_vnd) and (not ungrounded_pts) and (not ungrounded_pcts),
            ungrounded_vnd=ungrounded_vnd,
            ungrounded_points=ungrounded_pts,
            ungrounded_docs=ungrounded_docs,
            ungrounded_percentages=ungrounded_pcts,
            suspicious_embedded_docs=suspicious_embedded_docs,
            correction_feedback=correction_feedback,
        )


def format_verified_answer(parsed: Dict[str, Any], sources: List[Dict[str, Any]]) -> str:
    """Chuyển đổi cấu trúc JSON đã xác minh thành câu trả lời Markdown rõ ràng cho người dùng."""
    if not isinstance(parsed, dict) or not _to_bool(parsed.get("is_answerable"), default=True):
        return "Cơ sở dữ liệu pháp luật hiện tại chưa có quy định cụ thể để kết luận về vấn đề này."

    def _valid_part(v: Any) -> bool:
        return v is not None and str(v).strip().lower() not in ("", "none", "null", "n/a")

    raw_summary = parsed.get("summary_answer")
    summary = raw_summary.strip() if isinstance(raw_summary, str) else ""
    citations = parsed.get("citations") if isinstance(parsed.get("citations"), list) else []
    sources_list = sources if isinstance(sources, list) else []

    lines = [summary] if summary else []
    if citations:
        citation_lines: List[str] = []
        seen: Set[Tuple[str, str]] = set()

        for cit in citations:
            if not isinstance(cit, dict):
                continue

            parts: List[str] = []
            diem_str = str(cit["diem"]).strip() if _valid_part(cit.get("diem")) else ""
            khoan_str = str(cit["khoan"]).strip() if _valid_part(cit.get("khoan")) else ""
            dieu_str = str(cit["dieu"]).strip() if _valid_part(cit.get("dieu")) else ""

            if diem_str:
                parts.append(diem_str if diem_str.lower().startswith("điểm") else f"Điểm {diem_str}")
            if khoan_str:
                parts.append(khoan_str if khoan_str.lower().startswith("khoản") else f"Khoản {khoan_str}")
            if dieu_str:
                parts.append(dieu_str if dieu_str.lower().startswith("điều") else f"Điều {dieu_str}")

            doc_id = str(cit["doc_id"]).strip() if _valid_part(cit.get("doc_id")) else ""
            src_idx = cit.get("source_index")
            fallback_citation = ""
            if not doc_id and _is_real_int(src_idx) and 1 <= src_idx <= len(sources_list):
                src_obj = sources_list[src_idx - 1]
                if isinstance(src_obj, dict):
                    if _valid_part(src_obj.get("doc_id")):
                        doc_id = str(src_obj["doc_id"]).strip()
                    elif _valid_part(src_obj.get("citation")):
                        fallback_citation = str(src_obj["citation"]).strip()

            if doc_id:
                parts.append(doc_id)
                label = ", ".join(parts)
            elif fallback_citation:
                dieu_norm = _norm_text(dieu_str)
                if dieu_norm and dieu_norm in _norm_text(fallback_citation):
                    label = fallback_citation
                else:
                    parts.append(fallback_citation)
                    label = ", ".join(parts)
            else:
                label = ", ".join(parts)

            raw_quote = cit.get("exact_quote")
            quote = raw_quote.strip() if isinstance(raw_quote, str) else ""
            key = (label, _norm_text(quote))
            if label and key not in seen:
                seen.add(key)
                if quote:
                    citation_lines.append(f'- {label}: *"{quote}"*')
                else:
                    citation_lines.append(f"- {label}")

        if citation_lines:
            lines.append("\n**Căn cứ pháp lý đã kiểm chứng:**")
            lines.extend(citation_lines)

    return "\n".join(lines)


def diagnose_eval_case(
    case_id: str,
    query: str,
    as_of_date: Optional[str],
    expected_doc: str,
    expected_keywords: List[str],
    sources: List[Dict[str, Any]],
    parsed: Optional[Dict[str, Any]],
    final_answer: str,
    verify_result: Dict[str, Any],
    eval_passed: bool,
) -> Optional[Dict[str, Any]]:
    """
    Phân tích nguyên nhân gốc rễ cho từng kịch bản kiểm thử.
    Trả về dict chi tiết nếu ca bị TRƯỢT hoặc có dấu hiệu ĐẠT ẢO / RÒ RỈ; trả về None nếu sạch hoàn toàn.
    """
    sources_list = sources if isinstance(sources, list) else []
    retrieved_doc_ids = sorted(
        {str(s.get("doc_id") or "").strip() for s in sources_list if isinstance(s, dict) and s.get("doc_id")}
    )
    full_context = "\n".join(
        f"{s.get('doc_id', '')} {s.get('citation', '')}\n{s.get('context_text', '')}"
        for s in sources_list
        if isinstance(s, dict)
    )
    ctx_lower = full_context.lower()
    ans_lower = (final_answer or "").lower()

    expected_doc_found = (expected_doc in retrieved_doc_ids) or (
        bool(extract_doc_numbers(expected_doc))
        and not extract_doc_numbers(expected_doc).isdisjoint(extract_doc_numbers(" ".join(retrieved_doc_ids)))
    )

    keyword_audit: List[Dict[str, Any]] = []
    for kw in expected_keywords or []:
        kw_low = kw.lower()
        keyword_audit.append(
            {
                "keyword": kw,
                "in_retrieved_context": kw_low in ctx_lower,
                "in_answer": kw_low in ans_lower,
            }
        )

    root_causes: List[str] = []
    recommended_fixes: List[str] = []

    if not expected_doc_found:
        root_causes.append("RETRIEVAL_DOC_MISS")
        recommended_fixes.append(
            f"Tầng Retrieval không kéo được văn bản kỳ vọng `{expected_doc}`. "
            "Cần kiểm tra bộ lọc thời gian, bổ sung liên kết văn bản sửa đổi (Amendment Linking) "
            "hoặc tăng top-k / cộng điểm ưu tiên thời gian (temporal recency boost)."
        )

    if eval_passed and not expected_doc_found:
        root_causes.append("FALSE_POSITIVE_PASS")
        recommended_fixes.append(
            "Ca này đang ĐẠT ẢO (văn bản kỳ vọng không có trong nguồn truy xuất nhưng câu trả lời vẫn khớp từ khóa). "
            "Kiểm tra mục `suspicious_embedded_docs` và `ungrounded_docs` bên dưới để biết lỗi do LLM tự bịa hay do dữ liệu văn bản hợp nhất."
        )

    if verify_result.get("ungrounded_docs"):
        root_causes.append("LLM_PARAMETRIC_LEAK")
        recommended_fixes.append(
            f"LLM tự sinh số hiệu văn bản không có trong ngữ cảnh: {verify_result['ungrounded_docs']}. "
            "Verifier mới đã chặn lỗi này; cần giữ vòng retry với `correction_feedback`."
        )

    if verify_result.get("suspicious_embedded_docs"):
        root_causes.append("CONSOLIDATED_TEXT_LEAK")
        recommended_fixes.append(
            "Phát hiện nội dung chunk văn bản cũ có chứa chú thích/số hiệu văn bản mới hơn. "
            "Cần làm sạch dữ liệu corpus gốc (tách bản gốc khỏi ghi chú hợp nhất tương lai)."
        )

    missing_in_ctx = [k["keyword"] for k in keyword_audit if not k["in_retrieved_context"]]
    omitted_by_llm = [k["keyword"] for k in keyword_audit if k["in_retrieved_context"] and not k["in_answer"]]

    if missing_in_ctx:
        root_causes.append("RETRIEVAL_CHUNK_MISS")
        recommended_fixes.append(
            f"Từ khóa {missing_in_ctx} KHÔNG xuất hiện trong các chunk đã truy xuất (dù có thể đã trúng tên văn bản). "
            "Cần kiểm tra chiến lược chunking (đặc biệt Phụ lục/biểu mẫu) hoặc nâng cấp Hybrid Search/Reranker."
        )

    if omitted_by_llm:
        root_causes.append("LLM_KEYWORD_OMISSION")
        recommended_fixes.append(
            f"Từ khóa {omitted_by_llm} ĐÃ CÓ trong nguồn truy xuất nhưng LLM diễn đạt khác hoặc tóm tắt bỏ sót. "
            "Cần bổ sung yêu cầu giữ nguyên con số %, mức phạt và mã hiệu biểu mẫu (vd ĐKX01/79) trong System Prompt."
        )

    if not verify_result.get("passed", True):
        root_causes.append("VERIFIER_REJECTED")
        recommended_fixes.append("Xem danh sách lỗi chi tiết của Verifier bên dưới và kiểm tra lại cơ chế retry.")

    # Chỉ xuất chẩn đoán nếu ca trượt, bị verifier từ chối hoặc có nghi vấn đạt ảo/rò rỉ
    if eval_passed and not root_causes and not verify_result.get("errors"):
        return None

    return {
        "case_id": case_id,
        "query": query,
        "as_of_date": as_of_date,
        "expected_doc": expected_doc,
        "eval_passed": eval_passed,
        "verifier_passed": verify_result.get("passed", False),
        "root_causes": root_causes,
        "recommended_fixes": recommended_fixes,
        "retrieved_doc_ids": retrieved_doc_ids,
        "keyword_audit": keyword_audit,
        "verifier_errors": verify_result.get("errors", []),
        "verifier_warnings": verify_result.get("warnings", []),
        "ungrounded_docs": verify_result.get("ungrounded_docs", []),
        "ungrounded_vnd": verify_result.get("ungrounded_vnd", []),
        "ungrounded_points": verify_result.get("ungrounded_points", []),
        "ungrounded_percentages": verify_result.get("ungrounded_percentages", []),
        "suspicious_embedded_docs": verify_result.get("suspicious_embedded_docs", []),
        "sources_preview": [
            {
                "index": i,
                "doc_id": s.get("doc_id", ""),
                "effective_date": s.get("effective_date", ""),
                "citation": s.get("citation", ""),
                "snippet": str(s.get("context_text") or "")[:300].replace("\n", " "),
            }
            for i, s in enumerate(sources_list, 1)
            if isinstance(s, dict)
        ],
        "summary_answer": (parsed.get("summary_answer", "") if isinstance(parsed, dict) else final_answer),
    }


def export_debug_report(diagnostics: List[Dict[str, Any]], output_path: Optional[str] = None) -> str:
    """
    Tạo bản báo cáo Markdown chi tiết cho toàn bộ các ca lỗi hoặc có cảnh báo bất thường.
    Nếu truyền output_path, tự động lưu ra file để tiện đối chiếu và sửa lỗi.
    """
    valid_items = [d for d in diagnostics if isinstance(d, dict)]
    if not valid_items:
        md = "# Báo cáo Chẩn đoán Lỗi Kiểm thử\n\nKhông phát hiện lỗi hay cảnh báo bất thường nào.\n"
    else:
        lines = [
            "# Báo cáo Chẩn đoán Chi tiết Các Ca Lỗi & Nghi vấn",
            f"\n- **Tổng số ca cần xem xét:** `{len(valid_items)}`\n",
        ]
        for item in valid_items:
            lines.append(f"## [{item['case_id']}] Mốc `{item['as_of_date']}` — Nguyên nhân: `{', '.join(item['root_causes'])}`")
            lines.append(f"- **Câu hỏi:** {item['query']}")
            lines.append(f"- **Văn bản kỳ vọng:** `{item['expected_doc']}` | **Nguồn truy xuất thực tế:** `{item['retrieved_doc_ids']}`")
            lines.append(f"- **Eval đạt:** `{item['eval_passed']}` | **Verifier đạt:** `{item['verifier_passed']}`")

            if item["keyword_audit"]:
                lines.append("\n**Đối chiếu từ khóa kỳ vọng (Context vs Câu trả lời):**")
                lines.append("| Từ khóa | Có trong Context truy xuất? | Có trong Câu trả lời? | Kết luận |")
                lines.append("|---|---|---|---|")
                for ka in item["keyword_audit"]:
                    if ka["in_retrieved_context"] and ka["in_answer"]:
                        status = "OK"
                    elif not ka["in_retrieved_context"]:
                        status = "Thiếu từ tầng Retrieval/Chunk"
                    else:
                        status = "LLM bỏ sót khi tóm tắt"
                    lines.append(
                        f"| `{ka['keyword']}` | `{ka['in_retrieved_context']}` | `{ka['in_answer']}` | {status} |"
                    )

            if item["verifier_errors"]:
                lines.append("\n**Lỗi Verifier phát hiện:**")
                for err in item["verifier_errors"]:
                    lines.append(f"- {err}")

            if item["verifier_warnings"]:
                lines.append("\n**Cảnh báo Verifier:**")
                for warn in item["verifier_warnings"]:
                    lines.append(f"- {warn}")

            if item["suspicious_embedded_docs"]:
                lines.append("\n**Nghi vấn rò rỉ trong văn bản hợp nhất (Embedded Future Docs):**")
                for emb in item["suspicious_embedded_docs"]:
                    lines.append(
                        f"- Nguồn `[{emb['source_index']}] {emb['source_doc_id']}` chứa số hiệu `{emb['embedded_doc_number']}`: {emb['reason']}"
                    )

            lines.append("\n**Hướng sửa đề xuất:**")
            for fix in item["recommended_fixes"]:
                lines.append(f"- {fix}")

            lines.append("\n**Các chunk truy xuất (rút gọn 300 ký tự đầu):**")
            for sp in item["sources_preview"]:
                lines.append(
                    f"- `[{sp['index']}] {sp['doc_id']}` (hiệu lực: `{sp['effective_date']}`) — {sp['citation']}: _{sp['snippet']}..._"
                )

            lines.append("\n**Câu trả lời `summary_answer` hiện tại:**")
            lines.append(f"> {str(item['summary_answer']).replace(chr(10), chr(10) + '> ')}\n")
            lines.append("---\n")

        md = "\n".join(lines)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md, encoding="utf-8")

    return md