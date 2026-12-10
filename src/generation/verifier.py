import json
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from typing import Any, Optional


def normalize_doc_number(raw: str) -> str:
    """Chuẩn hóa số hiệu văn bản về dạng '<số>/<năm>' (ví dụ: '36/2024')."""
    cleaned = re.sub(r"\s+", "", (raw or "").strip().upper())
    parts = cleaned.split("/")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{int(parts[0])}/{parts[1]}"
    return cleaned


def _doc_number_from_id(doc_id: str) -> str:
    """Chuyển doc_id dạng 'LUAT_36_2024' hoặc 'ND_168_2024' thành '36/2024', '168/2024'."""
    m = re.search(r"(\d{1,4})[_/\-]((?:19|20)\d{2})", doc_id or "")
    if m:
        return f"{int(m.group(1))}/{m.group(2)}"
    return ""


def extract_doc_numbers(text: str) -> set[str]:
    """Trích xuất các số hiệu văn bản quy phạm pháp luật từ văn bản, loại trừ ngày/tháng."""
    if not text:
        return set()

    results: set[str] = set()
    pattern = re.compile(
        r"(?<!\d/)\b(\d{1,4})\s*/\s*(20\d{2}|19\d{2})(?:/[A-Za-zÀ-ỹĐđ0-9\-]+)?\b"
    )
    for match in pattern.finditer(text):
        start = match.start()
        prefix = text[max(0, start - 15) : start].lower()
        if re.search(r"(?:ngày|tháng|từ|đến)\s*(?:\d{1,2}\s*/\s*)?$", prefix):
            continue
        results.add(f"{int(match.group(1))}/{match.group(2)}")
    return results


def extract_vnd_amounts(text: str) -> set[int]:
    """Trích xuất các mức tiền phạt (đồng) và quy đổi về số nguyên VND."""
    if not text:
        return set()

    amounts: set[int] = set()
    pattern = re.compile(
        r"(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(triệu|nghìn|ngàn|tỷ)?\s*(?:đồng|vnd|vnđ)\b",
        re.IGNORECASE,
    )
    multipliers = {
        None: 1,
        "": 1,
        "nghìn": 1_000,
        "ngàn": 1_000,
        "triệu": 1_000_000,
        "tỷ": 1_000_000_000,
    }
    for match in pattern.finditer(text):
        raw_num = match.group(1)
        unit = match.group(2).lower() if match.group(2) else None
        mult = multipliers.get(unit, 1)

        if unit in ("triệu", "nghìn", "ngàn", "tỷ"):
            try:
                val = round(float(raw_num.replace(",", ".")) * mult)
                if val > 0:
                    amounts.add(val)
            except ValueError:
                continue
        else:
            digits = re.sub(r"[.,]", "", raw_num)
            if digits.isdigit():
                val = int(digits)
                if val >= 1_000:
                    amounts.add(val)
    return amounts


def extract_percentages(text: str) -> set[str]:
    if not text:
        return set()
    matches = re.findall(r"\b\d+(?:[.,]\d+)?\s*%", text)
    return {re.sub(r"\s+", "", m).replace(".", ",") for m in matches}


def extract_deducted_points(text: str) -> set[int]:
    if not text:
        return set()
    points: set[int] = set()
    patterns = [
        r"trừ\s+(\d{1,2})\s+điểm",
        r"bị\s+trừ\s+(\d{1,2})\s+điểm",
        r"(\d{1,2})\s+điểm\s+giấy\s+phép\s+lái\s+xe",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            val = int(m.group(1))
            if 1 <= val <= 12:
                points.add(val)
    return points


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def strip_context_prefix(text: str) -> str:
    return re.sub(r"^\[[^\]]+\]\s*", "", (text or "").strip())


def _normalize_khoan(val: Any) -> Optional[int | str]:
    if val is None or val == "" or val == 0 or val == "0":
        return None
    s = str(val).strip()
    if s.lower() in ("null", "none"):
        return None
    if s.isdigit():
        num = int(s)
        return None if num == 0 else num
    return s.lower()


def _normalize_dieu(val: Any) -> Optional[int | str]:
    if val is None or val == "":
        return None
    s = str(val).strip()
    if s.isdigit():
        return int(s)
    return s.lower()


def _get_source_text(src: dict) -> str:
    return src.get("context_text") or src.get("text") or src.get("raw_text") or ""


def _doc_matches(cit_doc_raw: str, src: dict) -> bool:
    """Khớp linh hoạt doc_id (LUAT_36_2024) lẫn doc_number/tên văn bản (Luật 36/2024/QH15)."""
    c_clean = (cit_doc_raw or "").strip()
    if not c_clean:
        return False
    s_doc_id = str(src.get("doc_id") or "").strip()
    if c_clean.lower() == s_doc_id.lower():
        return True

    c_num = _doc_number_from_id(c_clean) or next(iter(extract_doc_numbers(c_clean)), "")
    s_num = (
        normalize_doc_number(str(src.get("doc_number") or ""))
        or _doc_number_from_id(s_doc_id)
    )
    if c_num and s_num and c_num == s_num:
        return True

    citation_low = str(src.get("citation") or "").lower()
    return bool(citation_low and c_clean.lower() in citation_low)


class LegalAnswerVerifier:
    REQUIRED_KEYS = {"summary_answer", "citations", "penalty_summary", "is_answerable"}

    def __init__(
        self,
        fuzzy_threshold: float = 0.88,
        strict_penalty_check: bool = True,
        as_of_date: Optional[str] = None,
    ):
        self.fuzzy_threshold = fuzzy_threshold
        self.strict_penalty_check = strict_penalty_check
        self.default_as_of_date = (
            datetime.strptime(as_of_date, "%Y-%m-%d").date() if as_of_date else None
        )

    def _resolve_check_date(self, as_of_date: Optional[str]) -> date:
        if as_of_date:
            try:
                return datetime.strptime(str(as_of_date)[:10], "%Y-%m-%d").date()
            except ValueError:
                pass
        return self.default_as_of_date or date.today()

    def _check_temporal_validity(self, src: dict, check_date: date, explicit_date: bool) -> Optional[str]:
        if not explicit_date:
            status = (src.get("status") or "").strip().lower()
            if status and status not in ("còn hiệu lực", "active", "valid"):
                return f"Nguồn '{src.get('doc_id')}' có trạng thái '{src.get('status')}', không còn hiệu lực."

        eff_raw = src.get("effective_date")
        if eff_raw:
            try:
                eff_date = datetime.strptime(str(eff_raw)[:10], "%Y-%m-%d").date()
                if eff_date > check_date:
                    return (
                        f"Nguồn '{src.get('doc_id')}' có hiệu lực từ {eff_date} "
                        f"(sau mốc tra cứu {check_date})."
                    )
            except ValueError:
                pass

        exp_raw = src.get("expiry_date")
        if exp_raw:
            try:
                exp_date = datetime.strptime(str(exp_raw)[:10], "%Y-%m-%d").date()
                if exp_date <= check_date:
                    return f"Nguồn '{src.get('doc_id')}' đã hết hiệu lực từ {exp_date}."
            except ValueError:
                pass

        return None

    def _quote_in_single_text(self, quote: str, source_text: str) -> tuple[bool, float]:
        norm_quote = normalize_whitespace(quote).lower()
        norm_src = normalize_whitespace(source_text).lower()
        if not norm_quote or not norm_src:
            return False, 0.0

        if norm_quote in norm_src:
            return True, 1.0

        segments = [seg.strip() for seg in re.split(r"\.{3,}|…", norm_quote) if seg.strip()]
        if len(segments) > 1:
            cursor = 0
            all_found = True
            for seg in segments:
                pos = norm_src.find(seg, cursor)
                if pos == -1:
                    all_found = False
                    break
                cursor = pos + len(seg)
            if all_found:
                return True, 0.96

        q_len = len(norm_quote)
        s_len = len(norm_src)
        if q_len > s_len + 20:
            ratio = SequenceMatcher(None, norm_quote, norm_src).ratio()
            return ratio >= self.fuzzy_threshold, ratio

        step = max(1, q_len // 6)
        best_ratio = 0.0
        for i in range(0, max(1, s_len - q_len + step), step):
            window = norm_src[i : i + q_len + 15]
            ratio = SequenceMatcher(None, norm_quote, window).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
            if best_ratio >= self.fuzzy_threshold:
                return True, best_ratio

        return best_ratio >= self.fuzzy_threshold, best_ratio

    def _quote_in_source(self, quote: str, src: dict, merged_parent_text: str = "") -> tuple[bool, float]:
        candidates = [
            _get_source_text(src),
            strip_context_prefix(_get_source_text(src)),
            src.get("raw_text") or "",
            merged_parent_text,
        ]
        best_score = 0.0
        seen: set[str] = set()
        for cand in candidates:
            if not cand or cand in seen:
                continue
            seen.add(cand)
            matched, score = self._quote_in_single_text(quote, cand)
            if matched:
                return True, score
            best_score = max(best_score, score)
        return False, best_score

    def verify(
        self,
        llm_output: dict | str,
        sources: list[dict],
        as_of_date: Optional[str] = None,
    ) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        verified_citations: list[dict] = []
        check_date = self._resolve_check_date(as_of_date)
        explicit_date = bool(as_of_date or self.default_as_of_date)

        if isinstance(llm_output, str):
            try:
                data = json.loads(llm_output)
            except json.JSONDecodeError as exc:
                return {
                    "passed": False,
                    "is_valid": False,
                    "errors": [f"Đầu ra không phải JSON hợp lệ: {exc}"],
                    "warnings": [],
                    "verified_citations": [],
                    "quote_verified_ratio": 0.0,
                    "numeric_grounded": False,
                    "correction_feedback": "Hãy trả về duy nhất một đối tượng JSON hợp lệ đúng schema yêu cầu.",
                }
        elif isinstance(llm_output, dict):
            data = llm_output
        else:
            return {
                "passed": False,
                "is_valid": False,
                "errors": ["Kiểu dữ liệu đầu ra không được hỗ trợ."],
                "warnings": [],
                "verified_citations": [],
                "quote_verified_ratio": 0.0,
                "numeric_grounded": False,
                "correction_feedback": "Hãy trả về JSON object hợp lệ.",
            }

        missing_keys = self.REQUIRED_KEYS - set(data.keys())
        if missing_keys:
            errors.append(f"Thiếu các trường bắt buộc trong JSON: {sorted(missing_keys)}")

        is_answerable = bool(data.get("is_answerable", False))
        citations = data.get("citations") or []
        summary_answer = str(data.get("summary_answer") or "")
        penalty_summary = data.get("penalty_summary")

        if not is_answerable:
            if citations:
                warnings.append("is_answerable=False nhưng vẫn kèm danh sách citations.")
            passed = len(errors) == 0
            return {
                "passed": passed,
                "is_valid": passed,
                "errors": errors,
                "warnings": warnings,
                "verified_citations": [],
                "quote_verified_ratio": 1.0,
                "numeric_grounded": True,
                "correction_feedback": "",
            }

        if not citations:
            errors.append("is_answerable=True nhưng danh sách citations rỗng.")

        parent_groups: dict[str, list[dict]] = {}
        for src in sources:
            pid = src.get("parent_id")
            if pid:
                parent_groups.setdefault(pid, []).append(src)

        merged_by_parent: dict[str, str] = {}
        for pid, group in parent_groups.items():
            ordered = sorted(group, key=lambda x: x.get("part_index", 0))
            merged_by_parent[pid] = "\n".join(
                strip_context_prefix(_get_source_text(item)) for item in ordered
            )

        primary_doc_numbers: set[str] = set()
        embedded_doc_numbers: set[str] = set()
        for src in sources:
            if src.get("doc_number"):
                primary_doc_numbers.add(normalize_doc_number(str(src["doc_number"])))
            from_id = _doc_number_from_id(str(src.get("doc_id") or ""))
            if from_id:
                primary_doc_numbers.add(from_id)
            embedded_doc_numbers.update(extract_doc_numbers(_get_source_text(src)))
            for ref in src.get("cross_refs") or []:
                embedded_doc_numbers.update(extract_doc_numbers(str(ref)))

        all_known_doc_numbers = primary_doc_numbers | embedded_doc_numbers

        cited_texts: list[str] = []
        valid_quote_count = 0

        for idx, cit in enumerate(citations):
            if not isinstance(cit, dict):
                errors.append(f"Citation #{idx + 1} không phải object JSON.")
                continue

            c_doc_id = str(cit.get("doc_id") or "").strip()
            c_dieu = _normalize_dieu(cit.get("dieu"))
            c_khoan = _normalize_khoan(cit.get("khoan"))
            c_diem = str(cit.get("diem") or "").strip().lower()
            exact_quote = str(cit.get("exact_quote") or "").strip()
            s_idx = cit.get("source_index")

            if not c_doc_id or c_dieu is None:
                errors.append(f"Citation #{idx + 1} thiếu doc_id hoặc dieu.")
                continue

            # Ưu tiên nguồn theo source_index nếu hợp lệ và khớp doc/dieu, sau đó tìm toàn bộ sources
            ordered_pool: list[dict] = []
            if isinstance(s_idx, int) and 1 <= s_idx <= len(sources):
                ordered_pool.append(sources[s_idx - 1])
            for s in sources:
                if s not in ordered_pool:
                    ordered_pool.append(s)

            def _source_has_khoan(src_item: dict) -> bool:
                if c_khoan is None or src_item.get("context_scope") == "full_article":
                    return True
                if _normalize_khoan(src_item.get("khoan")) == c_khoan:
                    return True
                k_esc = re.escape(str(c_khoan))
                return bool(
                    re.search(
                        rf"(?:kho?n\s+{k_esc}\b|(?:^|\n)\s*{k_esc}\.)",
                        _get_source_text(src_item),
                        re.IGNORECASE,
                    )
                )

            matching_sources = [
                s
                for s in ordered_pool
                if _doc_matches(c_doc_id, s)
                and _normalize_dieu(s.get("dieu")) == c_dieu
                and _source_has_khoan(s)
            ]

            if not matching_sources:
                errors.append(
                    f"Citation #{idx + 1}: Không tìm thấy nguồn khớp với "
                    f"doc_id='{c_doc_id}', Điều {c_dieu}"
                    f"{f', Khoản {c_khoan}' if c_khoan else ''}."
                )
                continue

            if not exact_quote:
                errors.append(f"Citation #{idx + 1}: Thiếu exact_quote.")
                continue

            matched_src = None
            best_score = 0.0
            for cand_src in matching_sources:
                pid = cand_src.get("parent_id") or ""
                ok, score = self._quote_in_source(
                    exact_quote, cand_src, merged_by_parent.get(pid, "")
                )
                if score > best_score:
                    best_score = score
                if ok:
                    matched_src = cand_src
                    break

            if matched_src is None:
                errors.append(
                    f"Citation #{idx + 1} (Điều {c_dieu}"
                    f"{f', Khoản {c_khoan}' if c_khoan else ''}): "
                    f"exact_quote không khớp văn bản nguồn (độ tương đồng cao nhất: {best_score:.2f})."
                )
                continue

            valid_quote_count += 1

            if c_diem and c_diem not in ("null", "none"):
                diem_pattern = re.compile(rf"(?:^|\n|\s){re.escape(c_diem)}\)", re.IGNORECASE)
                src_body = _get_source_text(matched_src)
                if not diem_pattern.search(src_body) and not diem_pattern.search(exact_quote):
                    warnings.append(
                        f"Citation #{idx + 1}: Không xác nhận rõ điểm '{c_diem})' trong đoạn trích."
                    )

            temporal_err = self._check_temporal_validity(matched_src, check_date, explicit_date)
            if temporal_err:
                errors.append(f"Citation #{idx + 1}: {temporal_err}")

            cited_texts.append(_get_source_text(matched_src))
            verified_citations.append({
                **cit,
                "_matched_chunk_id": matched_src.get("chunk_id"),
                "_resolved_doc_number": matched_src.get("doc_number") or matched_src.get("doc_id"),
            })

        generated_full_text = f"{summary_answer}\n{json.dumps(penalty_summary, ensure_ascii=False)}"
        mentioned_docs = extract_doc_numbers(generated_full_text)

        ungrounded_docs = mentioned_docs - all_known_doc_numbers
        if ungrounded_docs:
            errors.append(
                f"Phát hiện số hiệu văn bản không có trong ngữ cảnh truy xuất: {sorted(ungrounded_docs)}"
            )

        suspicious_embedded_docs = (mentioned_docs & embedded_doc_numbers) - primary_doc_numbers
        if suspicious_embedded_docs:
            warnings.append(
                f"Câu trả lời nhắc tới số hiệu văn bản tham chiếu chéo/hợp nhất "
                f"{sorted(suspicious_embedded_docs)} không phải doc_number chính của nguồn."
            )

        numeric_grounded = True
        ground_corpus = "\n".join(cited_texts) if cited_texts else "\n".join(
            _get_source_text(s) for s in sources
        )
        if self.strict_penalty_check and ground_corpus:
            bad_vnd = extract_vnd_amounts(generated_full_text) - extract_vnd_amounts(ground_corpus)
            if bad_vnd:
                numeric_grounded = False
                errors.append(
                    f"Mức tiền phạt {sorted(bad_vnd)} VND không xuất hiện trong văn bản nguồn đã trích dẫn."
                )

            bad_pct = extract_percentages(generated_full_text) - extract_percentages(ground_corpus)
            if bad_pct:
                numeric_grounded = False
                errors.append(
                    f"Tỷ lệ phần trăm {sorted(bad_pct)} không khớp với văn bản nguồn."
                )

            bad_pts = extract_deducted_points(generated_full_text) - extract_deducted_points(ground_corpus)
            if bad_pts:
                numeric_grounded = False
                errors.append(
                    f"Số điểm GPLX bị trừ {sorted(bad_pts)} không khớp với văn bản nguồn."
                )

        quote_ratio = round(valid_quote_count / len(citations), 4) if citations else 0.0
        passed = len(errors) == 0

        correction_feedback = ""
        if not passed:
            bullet_errors = "\n".join(f"- {e}" for e in errors)
            correction_feedback = (
                "Câu trả lời trước chưa đạt kiểm chứng pháp lý vì các lỗi sau:\n"
                f"{bullet_errors}\n"
                "Hãy sửa lại câu trả lời JSON: ghi đúng source_index, doc_id, điều, khoản, "
                "trích dẫn nguyên văn exact_quote từ nguồn tương ứng và giữ nguyên các con số."
            )

        return {
            "passed": passed,
            "is_valid": passed,
            "errors": errors,
            "warnings": warnings,
            "verified_citations": verified_citations,
            "quote_verified_ratio": quote_ratio,
            "numeric_grounded": numeric_grounded,
            "correction_feedback": correction_feedback,
        }


def format_verified_answer(llm_output: dict, sources: list[dict]) -> str:
    """Định dạng câu trả lời JSON đã xác minh thành Markdown kèm căn cứ pháp lý."""
    lines = [str(llm_output.get("summary_answer") or "").strip()]
    penalty = llm_output.get("penalty_summary")
    if isinstance(penalty, dict) and any(penalty.values()):
        label_map = {
            "fine_min_vnd": "Mức phạt tối thiểu (VND)",
            "fine_max_vnd": "Mức phạt tối đa (VND)",
            "points_deducted": "Số điểm GPLX bị trừ",
            "license_suspension_months": "Thời hạn tước GPLX (tháng)",
        }
        lines.append("\n**Tóm tắt chế tài áp dụng:**")
        for k, v in penalty.items():
            if v is not None and v != "":
                lines.append(f"- **{label_map.get(k, k)}:** {v}")

    citations = llm_output.get("citations") or []
    if citations:
        lines.append("\n**Căn cứ pháp lý:**")
        for cit in citations:
            if not isinstance(cit, dict):
                continue
            parts = []
            diem_val = str(cit.get("diem") or "").strip()
            if diem_val and diem_val.lower() not in ("null", "none"):
                parts.append(f"Điểm {diem_val}")
            khoan_norm = _normalize_khoan(cit.get("khoan"))
            if khoan_norm is not None:
                parts.append(f"Khoản {khoan_norm}")
            if cit.get("dieu") is not None:
                parts.append(f"Điều {cit['dieu']}")

            s_idx = cit.get("source_index")
            matched_src = (
                sources[s_idx - 1]
                if isinstance(s_idx, int) and 1 <= s_idx <= len(sources)
                else next((s for s in sources if _doc_matches(str(cit.get("doc_id") or ""), s)), {})
            )
            doc_label = (
                matched_src.get("doc_number")
                or cit.get("_resolved_doc_number")
                or cit.get("doc_id")
                or ""
            )
            loc = ", ".join(parts)
            quote = str(cit.get("exact_quote") or "").strip()
            lines.append(f"- **{loc} ({doc_label}):** *\"{quote}\"*")

    return "\n".join(lines)

def diagnose_eval_case(
    question: str,
    expected_doc_ids: list[str],
    expected_keywords: list[str],
    retrieved_sources: list[dict],
    llm_output: dict,
    verification: dict | Any,
) -> dict[str, Any]:
    """Chẩn đoán nguyên nhân gốc rễ cho một ca kiểm thử đánh giá."""
    is_valid = (
        verification.get("is_valid", verification.get("passed", False))
        if isinstance(verification, dict)
        else bool(getattr(verification, "is_valid", False))
    )
    errors = (
        verification.get("errors", [])
        if isinstance(verification, dict)
        else list(getattr(verification, "errors", []))
    )
    warnings = (
        verification.get("warnings", [])
        if isinstance(verification, dict)
        else list(getattr(verification, "warnings", []))
    )

    retrieved_doc_ids = {str(s.get("doc_id") or "") for s in retrieved_sources}
    missing_docs = set(expected_doc_ids) - retrieved_doc_ids
    retrieved_corpus = "\n".join(_get_source_text(s) for s in retrieved_sources).lower()
    generated_text = (
        f"{llm_output.get('summary_answer', '')}\n"
        f"{json.dumps(llm_output.get('citations', []), ensure_ascii=False)}"
    ).lower()

    if missing_docs:
        label = "RETRIEVAL_DOC_MISS"
        detail = f"Thiếu văn bản kỳ vọng trong top-k truy xuất: {sorted(missing_docs)}"
    elif any("không có trong ngữ cảnh" in e for e in errors):
        label = "LLM_PARAMETRIC_LEAK"
        detail = "LLM tự đưa số hiệu văn bản từ trí nhớ tham số ngoài nguồn truy xuất."
    elif any("tham chiếu chéo/hợp nhất" in w for w in warnings):
        label = "CONSOLIDATED_TEXT_LEAK"
        detail = "LLM trích nhầm số hiệu văn bản nằm trong đoạn tham chiếu chéo/hợp nhất."
    else:
        missing_kw_in_retrieval = [
            kw for kw in expected_keywords if kw.lower() not in retrieved_corpus
        ]
        missing_kw_in_answer = [
            kw for kw in expected_keywords if kw.lower() not in generated_text
        ]
        if missing_kw_in_retrieval:
            label = "RETRIEVAL_CHUNK_MISS"
            detail = f"Các chunk truy xuất thiếu từ khóa trọng tâm: {missing_kw_in_retrieval}"
        elif missing_kw_in_answer:
            label = "LLM_KEYWORD_OMISSION"
            detail = f"Nguồn có đủ thông tin nhưng câu trả lời bỏ sót từ khóa: {missing_kw_in_answer}"
        elif not is_valid:
            label = "VERIFIER_REJECTION"
            detail = "; ".join(errors)
        else:
            label = "PASS"
            detail = "Đạt truy xuất và kiểm chứng."

    return {
        "question": question,
        "diagnosis": label,
        "detail": detail,
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
    }


def export_debug_report(cases: list[dict], output_path: str) -> str:
    """Xuất báo cáo chẩn đoán ra tệp JSON để rà soát lỗi pipeline."""
    summary: dict[str, int] = {}
    for c in cases:
        diag = c.get("diagnosis", "UNKNOWN")
        summary[diag] = summary.get(diag, 0) + 1

    report = {
        "total_cases": len(cases),
        "breakdown": summary,
        "cases": cases,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return output_path
