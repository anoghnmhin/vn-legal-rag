import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.ingestion.chunker import (
    infer_vehicle_scopes,
    split_lines_with_table_headers,
)
from src.ingestion.legal_parser import parse_legal_document

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
META_FILE = RAW_DIR / "metadata.json"

RE_EDITORIAL_NOTE = re.compile(
    r"(?:được\s+sửa\s+đổi|được\s+bổ\s+sung|được\s+thay\s+thế|bị\s+bãi\s+bỏ|"
    r"hết\s+hiệu\s+lực\s+theo|đính\s+chính\s+theo|khoản\s+này\s+được|điểm\s+này\s+được|"
    r"điều\s+này\s+được|cụm\s+từ\s+này\s+được)",
    flags=re.IGNORECASE,
)
RE_DOC_NUM = re.compile(r"(?<![/\d\-])0*(\d{1,4})/((?:19|20)\d{2})(?!\d)")
RE_BRACKET_BLOCK = re.compile(r"\[[^\[\]]{8,2000}\]")
RE_PAREN_BLOCK = re.compile(r"\([^\(\)]{12,2000}\)")
RE_FOOTNOTE_LINE = re.compile(
    r"(?m)^\s*(?:\[\d+\]|\d+\)|\*{1,3})\s*(?:Khoản|Điểm|Điều|Mục|Chương|Cụm\s+từ|Văn\s+bản|Bãi\s+bỏ|Sửa\s+đổi|Bổ\s+sung)[^\n]+$"
)
RE_EDITORIAL_SENTENCE = re.compile(
    r"(?:^|(?<=[.;\n]))\s*(?:\[\d+\]\s*|\d+\)\s*|\*+\s*)?"
    r"(?:Khoản|Điểm|Điều|Mục|Chương|Cụm\s+từ|Văn\s+bản|Nội\s+dung)\s+này\s+"
    r"(?:được\s+(?:sửa\s+đổi|bổ\s+sung|thay\s+thế)|bị\s+bãi\s+bỏ)[^.\n]{5,800}\.",
    flags=re.IGNORECASE,
)

RE_APPENDIX_HEADING = re.compile(
    r"^(?:PHỤ\s+LỤC(?:\s+(?:SỐ\s+)?[A-Z0-9IVXLC]+)?(?:\s*[:.\-–].*)?|"
    r"DANH\s+MỤC\s+(?:BIỂU\s+)?MẪU(?:\s*[:.\-–].*)?|"
    r"MẪU\s+(?:SỐ\s+)?[A-ZĐ0-9/.\-]+(?:\s*[:.\-–].*)?)$",
    flags=re.IGNORECASE,
)
RE_SIGNATURE_END = re.compile(
    r"^(?:Nơi\s+nhận\s*:|KT\.\s*BỘ\s+TRƯỞNG|BỘ\s+TRƯỞNG|THỦ\s+TƯỚNG)\b",
    flags=re.IGNORECASE,
)
RE_BOILERPLATE_POST_SIG = re.compile(
    r"^(?:-\s*Như\s+trên|-\s*Lưu\s*:|-\s*Cổng\s+TTĐT|-\s*Công\s+báo|-\s*Văn\s+phòng|"
    r"-\s*Các\s+đồng\s+chí|-\s*Công\s+an\s+các|-\s*Cục\s+|CỘNG\s+HÒA\s+XÃ\s+HỘI|"
    r"ĐỘC\s+LẬP\s*-\s*TỰ\s+DO|\(Đã\s+ký\)|\d{1,3})$",
    flags=re.IGNORECASE,
)


def _norm_ws(text: str) -> str:
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()
    return re.sub(r"\s*/\s*", "/", s)


def _word_tokens(text: str) -> Set[str]:
    return set(re.findall(r"[a-zA-ZÀ-ỹ0-9_]+", _norm_ws(text).lower()))


def _is_already_covered(
    text: str, existing_blob: str, existing_token_sets: List[Set[str]]
) -> bool:
    if text.startswith("|") and "---" in text:
        return False
    norm = _norm_ws(text).lower()
    if not norm or norm in existing_blob:
        return True
    toks = _word_tokens(norm)
    if len(toks) >= 6:
        for ex_toks in existing_token_sets:
            if len(toks & ex_toks) / len(toks) >= 0.78:
                return True
    return False


def _extract_all_xml_shapes_text(xml_elem) -> List[str]:
    """Trích xuất mọi văn bản trong TextBox (w:txbxContent) và DrawingML shapes (a:t)."""
    lines: List[str] = []
    for txbx in xml_elem.xpath('.//*[local-name()="txbxContent"]'):
        parts = [
            _norm_ws("".join(p.xpath('.//*[local-name()="t"]/text()')))
            for p in txbx.xpath('.//*[local-name()="p"]')
        ]
        joined = _norm_ws(" ".join(p for p in parts if p))
        if joined:
            lines.append(joined)

    for sp in xml_elem.xpath('.//*[local-name()="sp" or local-name()="textbox"]'):
        parts = [
            _norm_ws("".join(ap.xpath('.//*[local-name()="t"]/text()')))
            for ap in sp.xpath('.//*[local-name()="p"]')
        ]
        joined = _norm_ws(" ".join(p for p in parts if p))
        if joined and joined not in lines:
            lines.append(joined)

    return list(dict.fromkeys(lines))


def _extract_table_lines(tbl: Table) -> List[str]:
    """
    Trích xuất bảng Word thành định dạng Markdown Table (| col1 | col2 | + | --- | --- |)
    có khử trùng lặp ô gộp ngang/dọc để giữ nguyên cấu trúc cột khi chia chunk dài.
    """
    rows_cells: List[List[str]] = []
    nested_lines: List[str] = []

    for row in tbl.rows:
        seen_tc = set()
        cells_text: List[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tc:
                continue
            seen_tc.add(tc_id)
            direct_parts = [_norm_ws(p.text) for p in cell.paragraphs if _norm_ws(p.text)]
            shape_parts = _extract_all_xml_shapes_text(cell._tc)
            c_txt = _norm_ws(" ".join(dict.fromkeys(direct_parts + shape_parts)))
            c_txt = c_txt.replace("|", "/")
            cells_text.append(c_txt)
            for sub_tbl in cell.tables:
                nested_lines.extend(_extract_table_lines(sub_tbl))
        if any(cells_text):
            rows_cells.append(cells_text)

    lines: List[str] = []
    if rows_cells:
        max_cols = max(len(r) for r in rows_cells)
        for r_idx, cells in enumerate(rows_cells):
            padded = cells + [""] * (max_cols - len(cells))
            lines.append("| " + " | ".join(padded) + " |")
            if r_idx == 0:
                lines.append("| " + " | ".join(["---"] * max_cols) + " |")

    lines.extend(nested_lines)
    return lines


def extract_missing_tables_and_appendices(
    file_path: Path,
    doc_meta: Dict[str, Any],
    existing_parents: List[Dict[str, Any]],
    existing_chunks: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Trích xuất các Bảng biểu (CT_Tbl), Shape/TextBox và phần Phụ lục/Biểu mẫu
    mà chưa có trong existing_chunks, kèm lặp tiêu đề bảng Markdown khi chia chunk dài.
    """
    doc = Document(str(file_path))
    is_standalone_appendix = (doc_meta.get("doc_type") or "").lower() == "phụ lục"

    existing_blob = _norm_ws(
        " ".join(
            [p.get("text", "") for p in existing_parents]
            + [c.get("raw_text", "") for c in existing_chunks]
        )
    ).lower()
    existing_token_sets = [
        _word_tokens(p.get("text", "")) for p in existing_parents if p.get("text")
    ]

    sections: List[Tuple[str, List[str]]] = []
    default_title = doc_meta.get("doc_title") or f"Phụ lục và biểu mẫu ({doc_meta['doc_number']})"
    cur_title = default_title
    cur_lines: List[str] = []
    in_appendix = is_standalone_appendix
    passed_signature = is_standalone_appendix
    sig_person_skipped = is_standalone_appendix
    tbl_count = 0
    post_sig_images = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            p_txt = _norm_ws(p.text)
            shape_lines = _extract_all_xml_shapes_text(child)

            if passed_signature or in_appendix:
                post_sig_images += len(
                    child.xpath('.//*[local-name()="blip" or local-name()="imagedata"]')
                )

            if p_txt:
                if RE_SIGNATURE_END.match(p_txt) and not is_standalone_appendix:
                    passed_signature = True
                    sig_person_skipped = False
                elif RE_APPENDIX_HEADING.match(p_txt):
                    if cur_lines:
                        sections.append((cur_title, cur_lines))
                        cur_lines = []
                    in_appendix = True
                    cur_title = p_txt[:180]
                    if not _is_already_covered(p_txt, existing_blob, existing_token_sets):
                        cur_lines.append(p_txt)
                elif in_appendix or passed_signature:
                    if (
                        not sig_person_skipped
                        and len(p_txt.split()) <= 6
                        and p_txt.istitle()
                    ):
                        sig_person_skipped = True
                    elif not RE_BOILERPLATE_POST_SIG.match(
                        p_txt
                    ) and not _is_already_covered(
                        p_txt, existing_blob, existing_token_sets
                    ):
                        cur_lines.append(p_txt)

            for shp in shape_lines:
                if (
                    len(shp) >= 4
                    and not RE_BOILERPLATE_POST_SIG.match(shp)
                    and not _is_already_covered(
                        shp, existing_blob, existing_token_sets
                    )
                ):
                    cur_lines.append(shp)

        elif isinstance(child, CT_Tbl):
            tbl_count += 1
            tbl = Table(child, doc)
            tbl_lines = _extract_table_lines(tbl)
            if not tbl_lines:
                continue

            joined_tbl_low = " ".join(tbl_lines).lower()
            if (
                not is_standalone_appendix
                and "nơi nhận:" in joined_tbl_low
                and ("bộ trưởng" in joined_tbl_low or "thủ tướng" in joined_tbl_low)
            ):
                passed_signature = True
                continue

            first_row_low = tbl_lines[0].lower()
            if (
                tbl_count == 1
                and not in_appendix
                and (
                    "cộng hòa xã hội" in first_row_low
                    or "quốc hội" in first_row_low
                    or "bộ công an" in first_row_low
                )
                and "mẫu" not in joined_tbl_low
                and "đkx" not in joined_tbl_low
            ):
                continue

            missing_lines = [
                ln
                for ln in tbl_lines
                if len(ln) >= 4
                and not _is_already_covered(ln, existing_blob, existing_token_sets)
            ]
            # Đảm bảo giữ lại dòng tiêu đề Markdown nếu bảng được đưa vào
            if len(missing_lines) == 1 and "---" in missing_lines[0]:
                missing_lines = []
            if missing_lines:
                cur_lines.extend(missing_lines)

    for shp in _extract_all_xml_shapes_text(doc.element.body):
        if (
            len(shp) >= 4
            and not RE_BOILERPLATE_POST_SIG.match(shp)
            and not _is_already_covered(shp, existing_blob, existing_token_sets)
        ):
            if shp not in cur_lines:
                cur_lines.append(shp)

    for sec in doc.sections:
        for container in (sec.header, sec.footer):
            if not container:
                continue
            for p in container.paragraphs:
                txt = _norm_ws(p.text)
                if txt and re.search(
                    r"(?:mẫu\s+[a-zđ]{2,6}\d+|đkx\d+|phụ\s+lục)",
                    txt,
                    flags=re.IGNORECASE,
                ):
                    if (
                        not _is_already_covered(txt, existing_blob, existing_token_sets)
                        and txt not in cur_lines
                    ):
                        cur_lines.append(txt)

    if cur_lines:
        sections.append((cur_title, cur_lines))

    if not sections and post_sig_images > 0:
        print(
            f"  [CẢNH BÁO PHỤ LỤC ẢNH] {file_path.name} có {post_sig_images} ảnh nhúng "
            f"(biểu mẫu dạng hình ảnh nên không có text XML)."
        )

    new_parents: List[Dict[str, Any]] = []
    new_chunks: List[Dict[str, Any]] = []
    doc_id = doc_meta["doc_id"]
    doc_number = doc_meta["doc_number"]
    doc_title = doc_meta.get("doc_title", "")
    doc_type = doc_meta.get("doc_type", "Phụ lục")
    domain = doc_meta.get("domain", "giao_thong")
    topic_group = doc_meta.get("topic_group", "06_tuan_tra_tai_nan_dang_ky")
    doc_vehicle_scopes = doc_meta.get("vehicle_scopes") or ["tat_ca"]
    parent_doc_id = doc_meta.get("parent_doc_id")
    status = doc_meta.get("status", "còn hiệu lực")
    eff_date = doc_meta.get("effective_date")
    amends_doc_id = doc_meta.get("amends_doc_id")

    for sec_idx, (sec_title, sec_lines) in enumerate(sections, 1):
        # Giữ nguyên thứ tự các dòng bảng (không dùng dict.fromkeys cho dòng gạch ngang | --- |)
        dedup_lines: List[str] = []
        seen_non_sep: Set[str] = set()
        for ln in sec_lines:
            if ln.startswith("|") and "---" in ln:
                if dedup_lines and dedup_lines[-1].startswith("|"):
                    dedup_lines.append(ln)
            elif ln not in seen_non_sep:
                seen_non_sep.add(ln)
                dedup_lines.append(ln)

        raw_section = "\n".join(dedup_lines).strip()
        if len(raw_section) < 12:
            continue

        parent_id = f"{doc_id}_PL_{sec_idx}"
        citation = (
            f"Phụ lục {sec_idx} {doc_number}"
            if len(sections) > 1
            else f"Phụ lục {doc_number}"
        )
        breadcrumb = f"{doc_type} {doc_number} | {sec_title}"
        full_parent_text = f"{breadcrumb}\n{raw_section}"
        sec_vehicles = infer_vehicle_scopes(
            f"{sec_title}\n{raw_section[:600]}", doc_vehicle_scopes
        )

        new_parents.append({
            "parent_id": parent_id,
            "doc_id": doc_id,
            "doc_number": doc_number,
            "doc_title": doc_title,
            "doc_type": doc_type,
            "effective_date": eff_date,
            "status": status,
            "domain": domain,
            "topic_group": topic_group,
            "vehicle_scopes": sec_vehicles,
            "parent_doc_id": parent_doc_id,
            "amends_doc_id": amends_doc_id,
            "chuong": "",
            "muc": "",
            "dieu": f"PL{sec_idx}",
            "dieu_title": sec_title,
            "breadcrumb": breadcrumb,
            "citation": citation,
            "text": full_parent_text,
            "char_len": len(full_parent_text),
        })

        sub_parts = split_lines_with_table_headers(dedup_lines, max_chars=1800)
        part_total = len(sub_parts)
        for p_idx, part_raw in enumerate(sub_parts, 1):
            header = f"[{doc_number} | {sec_title} | Phần {p_idx}/{part_total}]"
            enriched = f"{header}\n{part_raw}"
            part_vehicles = infer_vehicle_scopes(
                f"{sec_title}\n{part_raw}", sec_vehicles
            )
            new_chunks.append({
                "chunk_id": f"{parent_id}_P{p_idx}",
                "parent_id": parent_id,
                "doc_id": doc_id,
                "doc_number": doc_number,
                "doc_title": doc_title,
                "doc_type": doc_type,
                "domain": domain,
                "topic_group": topic_group,
                "vehicle_scopes": part_vehicles,
                "parent_doc_id": parent_doc_id,
                "status": status,
                "effective_date": eff_date,
                "amends_doc_id": amends_doc_id,
                "chuong": "",
                "muc": "",
                "dieu": f"PL{sec_idx}",
                "khoan": str(p_idx),
                "dieu_title": sec_title,
                "citation": citation,
                "text": enriched,
                "raw_text": part_raw,
                "char_len": len(enriched),
                "is_addon_penalty": False,
                "has_table": ("|" in part_raw and "---" in part_raw),
                "cross_refs": [],
                "part_index": p_idx,
                "part_total": part_total,
            })

    return new_parents, new_chunks


def _extract_doc_pairs(text: str) -> Set[Tuple[str, int]]:
    pairs: Set[Tuple[str, int]] = set()
    for m in RE_DOC_NUM.finditer(text or ""):
        num = int(m.group(1))
        year = int(m.group(2))
        if num > 0:
            pairs.add((f"{num}/{year}", year))
    return pairs


def _parse_own_doc_info(doc_meta: Dict[str, Any]) -> Tuple[Optional[str], int]:
    pairs = _extract_doc_pairs(str(doc_meta.get("doc_number") or ""))
    if not pairs:
        return None, 0
    doc_key, year = next(iter(pairs))
    return doc_key, year


def _is_editorial_or_future_note(
    segment: str,
    own_doc_key: Optional[str],
    own_year: int,
    is_square_bracket: bool = False,
) -> bool:
    seg_pairs = _extract_doc_pairs(segment)
    foreign_pairs = {(k, y) for (k, y) in seg_pairs if k != own_doc_key}

    if (
        is_square_bracket
        and not foreign_pairs
        and own_doc_key
        and any(k == own_doc_key for k, _ in seg_pairs)
    ):
        return False
    if own_year and any(y > own_year for _, y in foreign_pairs):
        return True
    if RE_EDITORIAL_NOTE.search(segment):
        return True
    if (
        is_square_bracket
        and re.match(r"^\[\s*\d+\s*\]", segment.strip())
        and foreign_pairs
    ):
        return True
    return False


def strip_consolidation_notes(
    text: str, own_doc_key: Optional[str], own_year: int
) -> Tuple[str, List[str]]:
    if not text:
        return text, []

    removed: List[str] = []
    cleaned = text

    def _replace_bracket(m: re.Match) -> str:
        seg = m.group(0)
        if _is_editorial_or_future_note(
            seg, own_doc_key, own_year, is_square_bracket=True
        ):
            removed.append(seg.strip())
            return " "
        return seg

    def _replace_paren(m: re.Match) -> str:
        seg = m.group(0)
        if _is_editorial_or_future_note(
            seg, own_doc_key, own_year, is_square_bracket=False
        ):
            removed.append(seg.strip())
            return " "
        return seg

    def _replace_footnote(m: re.Match) -> str:
        seg = m.group(0)
        if _is_editorial_or_future_note(
            seg, own_doc_key, own_year, is_square_bracket=False
        ):
            removed.append(seg.strip())
            return ""
        return seg

    cleaned = RE_FOOTNOTE_LINE.sub(_replace_footnote, cleaned)
    cleaned = RE_EDITORIAL_SENTENCE.sub(_replace_footnote, cleaned)
    cleaned = RE_BRACKET_BLOCK.sub(_replace_bracket, cleaned)
    cleaned = RE_PAREN_BLOCK.sub(_replace_paren, cleaned)

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return cleaned, removed


def sanitize_parsed_records(
    parents: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
    doc_meta: Dict[str, Any],
) -> List[Dict[str, str]]:
    own_doc_key, own_year = _parse_own_doc_info(doc_meta)
    audit_logs: List[Dict[str, str]] = []

    for rec in parents:
        if isinstance(rec.get("text"), str):
            new_text, removed = strip_consolidation_notes(
                rec["text"], own_doc_key, own_year
            )
            rec["text"] = new_text
            rec["char_len"] = len(new_text)
            for item in removed:
                audit_logs.append({
                    "doc_id": doc_meta.get("doc_id", ""),
                    "citation": rec.get("citation", ""),
                    "removed": item,
                })

    for rec in chunks:
        if isinstance(rec.get("text"), str):
            new_text, _ = strip_consolidation_notes(
                rec["text"], own_doc_key, own_year
            )
            rec["text"] = new_text
            rec["char_len"] = len(new_text)
        if isinstance(rec.get("raw_text"), str):
            new_raw, _ = strip_consolidation_notes(
                rec["raw_text"], own_doc_key, own_year
            )
            rec["raw_text"] = new_raw

    return audit_logs


def save_jsonl(records: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def resolve_doc_path(doc_meta: Dict[str, Any]) -> Path:
    rel_pattern = doc_meta.get("file_path") or doc_meta.get("filename") or ""
    if "*" in rel_pattern:
        matches = sorted(RAW_DIR.glob(rel_pattern))
        if matches:
            return matches[0]
    return RAW_DIR / rel_pattern


def normalize_doc_meta(raw_meta: Dict[str, Any]) -> Dict[str, Any]:
    meta = dict(raw_meta)
    meta["doc_title"] = meta.get("doc_title") or meta.get("title") or ""
    meta["doc_type"] = meta.get("doc_type") or "Văn bản"
    meta["status"] = meta.get("status") or "còn hiệu lực"
    meta["domain"] = meta.get("domain") or "giao_thong"
    meta["topic_group"] = meta.get("topic_group") or "01_quy_tac_va_xu_phat"
    meta["vehicle_scopes"] = meta.get("vehicle_scopes") or ["tat_ca"]
    return meta


def main() -> None:
    if not META_FILE.exists():
        print(f"[LỖI] Không tìm thấy {META_FILE}. Hãy tạo file metadata.json trước.")
        return

    raw_registry = json.loads(META_FILE.read_text(encoding="utf-8"))
    if isinstance(raw_registry, dict) and "documents" in raw_registry:
        raw_registry = raw_registry["documents"]

    all_parents: List[Dict[str, Any]] = []
    all_chunks: List[Dict[str, Any]] = []
    all_stripped: List[Dict[str, str]] = []
    zero_chunk_docs: List[str] = []
    topic_chunk_counter: Counter = Counter()

    print("=" * 80)
    print("BẮT ĐẦU CHUẨN HÓA & PHÂN TÁCH VĂN BẢN PHÁP LUẬT MỞ RỘNG (PHASE 9.2)")
    print("=" * 80)

    for raw_meta in raw_registry:
        doc_meta = normalize_doc_meta(raw_meta)
        file_path = resolve_doc_path(doc_meta)
        if not file_path.exists():
            legacy_doc = file_path.with_suffix(".doc")
            if legacy_doc.exists():
                print(
                    f"[LỖI ĐỊNH DẠNG] {legacy_doc.name} đang là file .doc cũ. "
                    f"Hãy mở bằng Word và Save As sang .docx!"
                )
            else:
                print(f"[BỎ QUA] Chưa có file: {file_path}")
            zero_chunk_docs.append(doc_meta["doc_id"])
            continue

        parents, chunks = parse_legal_document(file_path, doc_meta)
        extra_parents, extra_chunks = extract_missing_tables_and_appendices(
            file_path, doc_meta, parents, chunks
        )
        parents.extend(extra_parents)
        chunks.extend(extra_chunks)

        stripped = sanitize_parsed_records(parents, chunks, doc_meta)
        all_parents.extend(parents)
        all_chunks.extend(chunks)
        all_stripped.extend(stripped)

        if not chunks:
            zero_chunk_docs.append(doc_meta["doc_id"])

        topic_chunk_counter[doc_meta["topic_group"]] += len(chunks)
        addon_count = sum(1 for c in chunks if c["is_addon_penalty"])
        table_count = sum(1 for c in chunks if c.get("has_table"))
        split_count = sum(1 for c in chunks if c["part_total"] > 1)
        print(
            f"[OK] {doc_meta['doc_number']:<26} | "
            f"{len(parents):>3} Điều/PL | {len(chunks):>4} Chunks | "
            f"Bảng: {table_count:>3} | PL bổ sung: {len(extra_chunks):>2} | "
            f"Trừ điểm: {addon_count:>2} | Tách dài: {split_count:>2}"
        )

    if not all_chunks:
        print("\n[CẢNH BÁO] Chưa parse được chunk nào. Kiểm tra lại tên file trong data/raw/.")
        return

    save_jsonl(all_parents, PROCESSED_DIR / "parents.jsonl")
    save_jsonl(all_chunks, PROCESSED_DIR / "chunks.jsonl")
    if all_stripped:
        save_jsonl(all_stripped, PROCESSED_DIR / "stripped_annotations_audit.jsonl")

    lengths = [c["char_len"] for c in all_chunks]
    total_table_chunks = sum(1 for c in all_chunks if c.get("has_table"))
    print("-" * 80)
    print(
        f"TỔNG CỘNG          : {len(all_parents)} Điều/Mục/Phụ lục -> {len(all_chunks)} Chunks "
        f"(trong đó {total_table_chunks} chunks có bảng Markdown)"
    )
    print(
        f"Độ dài chunk       : Min={min(lengths)} | Median={int(statistics.median(lengths))} "
        f"| Max={max(lengths)} ký tự"
    )
    print("\n--- PHÂN BỔ CHUNKS THEO 6 NHÓM CHUYÊN ĐỀ ---")
    for grp, cnt in sorted(topic_chunk_counter.items()):
        print(f"  {grp:<32}: {cnt:>4} chunks")

    if zero_chunk_docs:
        print(f"\n[CẢNH BÁO] Có {len(zero_chunk_docs)} tài liệu tạo ra 0 chunk: {zero_chunk_docs}")
    else:
        print("\n[ĐẠT CHUẨN] 100% tài liệu trong metadata.json đều trích xuất thành công!")

    if all_stripped:
        print(
            f"Đã lọc sạch        : {len(all_stripped)} ghi chú hợp nhất "
            f"(log: stripped_annotations_audit.jsonl)"
        )
    print(f"Đã lưu tại         : {PROCESSED_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()