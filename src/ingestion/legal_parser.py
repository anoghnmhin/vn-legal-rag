import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.ingestion.chunker import (
    infer_vehicle_scopes,
    is_addon_penalty_clause,
    split_long_khoan,
)

# Regex chuẩn cấu trúc văn bản quy phạm pháp luật Việt Nam
RE_PHAN = re.compile(r"^(?:PHẦN|Phần)\s+([IVXLCDM]+|\d+)[\.\:\s]*(.*)$")
RE_CHUONG = re.compile(r"^(?:CHƯƠNG|Chương)\s+([IVXLCDM]+|\d+)[\.\:\s]*(.*)$")
RE_MUC = re.compile(r"^(?:MỤC|Mục)\s+(\d+|[IVXLCDM]+)[\.\:\s]*(.*)$")
RE_DIEU = re.compile(r"^Điều\s+(\d+[a-zđ]?)[\.\:](?:\s+(.*))?$", re.IGNORECASE)
RE_KHOAN = re.compile(r"^(\d+[a-z]?)\.\s+(.+)$")

# Regex dành riêng cho Quy chuẩn kỹ thuật quốc gia (ví dụ QCVN 41:2024/BGTVT)
RE_QCVN_HEADER = re.compile(r"^(QCVN\s+\d+[:/]\d+(?:/[A-ZĐ0-9\-]+)?)\b", re.IGNORECASE)
RE_QCVN_SECTION = re.compile(r"^(\d+\.\d+)\.?\s+([A-ZĐÀ-Ỹ][^\n]{2,200})$")
RE_QCVN_SUBCLAUSE = re.compile(r"^(\d+\.\d+\.\d+)\.?\s+(.+)$")

# Ranh giới kết thúc thân văn bản để nhường phần Phụ lục cho trình trích xuất bảng/phụ lục
RE_APPENDIX_BOUNDARY = re.compile(
    r"^(?:PHỤ\s+LỤC(?:\s+(?:SỐ\s+)?[A-Z0-9IVXLC]+)?(?:\s*[:.\-–].*)?|"
    r"DANH\s+MỤC\s+(?:BIỂU\s+)?MẪU(?:\s*[:.\-–].*)?)$",
    re.IGNORECASE,
)

# Regex trích xuất dẫn chiếu chéo trong điều luật
RE_CROSS_REF = re.compile(
    r"(?:điểm\s+[a-zđ](?:,\s*(?:điểm\s+)?[a-zđ])*\s+)?"
    r"(?:khoản\s+\d+[a-z]?(?:,\s*(?:khoản\s+)?\d+[a-z]?)*\s+)?"
    r"(?:Điều\s+\d+[a-zđ]?|Điều\s+này)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC và làm sạch khoảng trắng thừa."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _extract_shapes_in_element(xml_elem) -> List[str]:
    """Trích xuất văn bản nằm trong TextBox / DrawingML shapes bên trong đoạn hoặc ô bảng."""
    lines: List[str] = []
    for txbx in xml_elem.xpath('.//*[local-name()="txbxContent"]'):
        parts = [
            normalize_text("".join(p.xpath('.//*[local-name()="t"]/text()')))
            for p in txbx.xpath('.//*[local-name()="p"]')
        ]
        joined = normalize_text(" ".join(p for p in parts if p))
        if joined:
            lines.append(joined)
    return list(dict.fromkeys(lines))


def table_to_markdown(table: Table) -> str:
    """
    Chuyển bảng Word sang Markdown Table, khử trùng lặp ô gộp ngang/dọc (merged cells)
    và giữ nguyên cấu trúc cột/hàng.
    """
    rows_cells: List[List[str]] = []
    for row in table.rows:
        seen_tc = set()
        cells: List[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tc:
                continue
            seen_tc.add(tc_id)
            p_texts = [normalize_text(p.text) for p in cell.paragraphs if normalize_text(p.text)]
            s_texts = _extract_shapes_in_element(cell._tc)
            combined = normalize_text(" ".join(dict.fromkeys(p_texts + s_texts)))
            combined = combined.replace("|", "/").replace("\n", " ")
            cells.append(combined)
        if any(cells):
            rows_cells.append(cells)

    if not rows_cells:
        return ""

    # Bỏ qua bảng khung quốc hiệu đầu trang văn bản
    first_row_join = " ".join(rows_cells[0]).lower()
    if (
        len(rows_cells) <= 3
        and ("cộng hòa xã hội" in first_row_join or "quốc hội" in first_row_join or "bộ công an" in first_row_join)
        and "mẫu" not in first_row_join
    ):
        return ""

    max_cols = max(len(r) for r in rows_cells)
    rows_md: List[str] = []
    for r_idx, cells in enumerate(rows_cells):
        padded = cells + [""] * (max_cols - len(cells))
        rows_md.append("| " + " | ".join(padded) + " |")
        if r_idx == 0:
            rows_md.append("| " + " | ".join(["---"] * max_cols) + " |")
    return "\n".join(rows_md)


def read_document_lines(file_path: Path) -> List[str]:
    """Đọc file .docx hoặc .txt giữ đúng thứ tự đoạn văn và bảng biểu."""
    suffix = file_path.suffix.lower()
    lines: List[str] = []

    if suffix == ".docx":
        doc = Document(str(file_path))
        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                text = normalize_text(Paragraph(child, doc).text)
                if text:
                    lines.append(text)
            elif isinstance(child, CT_Tbl):
                md_table = table_to_markdown(Table(child, doc))
                if md_table:
                    lines.append(md_table)
    elif suffix in (".txt", ".md"):
        raw = file_path.read_text(encoding="utf-8-sig")
        for line in raw.splitlines():
            text = normalize_text(line)
            if text:
                lines.append(text)
    else:
        raise ValueError(f"Chưa hỗ trợ định dạng file: {suffix} (chỉ dùng .docx, .txt, .md)")

    return lines


def extract_cross_refs(text: str) -> List[str]:
    refs = [normalize_text(m.group(0)) for m in RE_CROSS_REF.finditer(text)]
    return list(dict.fromkeys(r for r in refs if len(r) >= 6))


def parse_legal_document(
    file_path: Path,
    doc_meta: Dict[str, Any],
    max_chunk_chars: int = 3600,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Phân tách 1 văn bản luật hoặc quy chuẩn kỹ thuật thành:
      - parents: Toàn văn từng Điều / Mục QCVN (Parent Store)
      - chunks : Các Khoản / Tiểu mục kèm Breadcrumb ngữ cảnh & nhãn phương tiện (Child Store)
    """
    doc_id = doc_meta["doc_id"]
    doc_number = doc_meta["doc_number"]
    doc_title = doc_meta.get("doc_title") or doc_meta.get("title") or ""
    doc_type = doc_meta.get("doc_type") or "Văn bản"
    effective_date = doc_meta.get("effective_date")
    status = doc_meta.get("status") or "còn hiệu lực"
    domain = doc_meta.get("domain") or "giao_thong"
    topic_group = doc_meta.get("topic_group") or "01_quy_tac_va_xu_phat"
    doc_vehicle_scopes = doc_meta.get("vehicle_scopes") or ["tat_ca"]
    parent_doc_id = doc_meta.get("parent_doc_id")
    amends_doc_id = doc_meta.get("amends_doc_id")

    # Tệp phụ lục độc lập sẽ được xử lý chuyên biệt bởi extract_missing_tables_and_appendices
    if doc_type.lower() == "phụ lục":
        return [], []

    lines = read_document_lines(file_path)

    cur_phan = ""
    cur_chuong_num, cur_chuong_title = "", ""
    cur_muc_num, cur_muc_title = "", ""
    pending_title_for: Optional[str] = None

    in_qcvn = doc_type.lower() == "quy chuẩn"
    qcvn_code = doc_number if in_qcvn else ""

    articles: List[Dict[str, Any]] = []
    cur_article: Optional[Dict[str, Any]] = None

    for line in lines:
        # Ngắt khi gặp ranh giới PHỤ LỤC cuối văn bản để tránh dồn phụ lục vào Điều cuối cùng
        if RE_APPENDIX_BOUNDARY.match(line):
            if cur_article:
                articles.append(cur_article)
                cur_article = None
            break

        # Nhận diện điểm bắt đầu Quy chuẩn QCVN (ví dụ QCVN 41:2024/BGTVT nằm sau Thông tư 51/2024)
        m_qcvn = RE_QCVN_HEADER.match(line)
        if m_qcvn and not in_qcvn and len(line) <= 60:
            if cur_article:
                articles.append(cur_article)
                cur_article = None
            in_qcvn = True
            qcvn_code = m_qcvn.group(1).upper()
            cur_phan = ""
            cur_chuong_num, cur_chuong_title = "", ""
            cur_muc_num, cur_muc_title = "", ""
            pending_title_for = None
            continue

        m_phan = RE_PHAN.match(line)
        m_chuong = RE_CHUONG.match(line)
        m_muc = RE_MUC.match(line)
        m_dieu = RE_DIEU.match(line)
        m_qcvn_sec = RE_QCVN_SECTION.match(line) if in_qcvn else None

        if m_phan:
            cur_phan = f"Phần {m_phan.group(1)} - {m_phan.group(2)}".strip(" -")
            cur_chuong_num, cur_chuong_title = "", ""
            cur_muc_num, cur_muc_title = "", ""
            pending_title_for = "phan" if not m_phan.group(2).strip() else None
            continue

        if m_chuong:
            cur_chuong_num = f"Chương {m_chuong.group(1)}"
            cur_chuong_title = m_chuong.group(2).strip()
            cur_muc_num, cur_muc_title = "", ""
            pending_title_for = "chuong" if not cur_chuong_title else None
            continue

        if m_muc:
            cur_muc_num = f"Mục {m_muc.group(1)}"
            cur_muc_title = m_muc.group(2).strip()
            pending_title_for = "muc" if not cur_muc_title else None
            continue

        if m_dieu:
            pending_title_for = None
            if cur_article:
                articles.append(cur_article)
            cur_article = {
                "is_qcvn": False,
                "qcvn_code": "",
                "phan": cur_phan,
                "chuong": f"{cur_chuong_num} - {cur_chuong_title}".strip(" -"),
                "muc": f"{cur_muc_num} - {cur_muc_title}".strip(" -"),
                "dieu_num": m_dieu.group(1),
                "dieu_title": (m_dieu.group(2) or "").strip(),
                "body_lines": [],
            }
            continue

        if m_qcvn_sec:
            pending_title_for = None
            if cur_article:
                articles.append(cur_article)
            cur_article = {
                "is_qcvn": True,
                "qcvn_code": qcvn_code,
                "phan": cur_phan,
                "chuong": f"{cur_chuong_num} - {cur_chuong_title}".strip(" -"),
                "muc": f"{cur_muc_num} - {cur_muc_title}".strip(" -"),
                "dieu_num": m_qcvn_sec.group(1),
                "dieu_title": m_qcvn_sec.group(2).strip(),
                "body_lines": [],
            }
            continue

        if pending_title_for == "phan" and not line.startswith("|"):
            cur_phan = f"{cur_phan} - {line}".strip(" -")
            pending_title_for = None
            continue
        if pending_title_for == "chuong" and not line.startswith("|"):
            cur_chuong_title = line
            pending_title_for = None
            continue
        if pending_title_for == "muc" and not line.startswith("|"):
            cur_muc_title = line
            pending_title_for = None
            continue

        if cur_article is not None:
            if (
                not cur_article["dieu_title"]
                and not RE_KHOAN.match(line)
                and not line.startswith("|")
            ):
                cur_article["dieu_title"] = line
            else:
                cur_article["body_lines"].append(line)

    if cur_article:
        articles.append(cur_article)

    include_articles = doc_meta.get("include_articles")
    if include_articles:
        allowed = {str(x).strip().lower() for x in include_articles}
        articles = [a for a in articles if a["dieu_num"].lower() in allowed]

    parents: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []

    for art in articles:
        dieu_num = art["dieu_num"]
        dieu_title = art["dieu_title"]
        is_qcvn_art = art.get("is_qcvn", False)
        art_qcvn = art.get("qcvn_code", "")

        safe_dieu_id = dieu_num.replace(".", "_")
        parent_id = (
            f"{doc_id}::qcvn_{safe_dieu_id}"
            if is_qcvn_art
            else f"{doc_id}::dieu_{safe_dieu_id}"
        )

        breadcrumb_parts = [f"{doc_type} {doc_number}"]
        if is_qcvn_art and art_qcvn and art_qcvn not in doc_number:
            breadcrumb_parts.append(art_qcvn)
        if art.get("phan"):
            breadcrumb_parts.append(art["phan"])
        if art["chuong"]:
            breadcrumb_parts.append(art["chuong"])
        if art["muc"]:
            breadcrumb_parts.append(art["muc"])

        unit_label = f"Mục {dieu_num}" if is_qcvn_art else f"Điều {dieu_num}"
        breadcrumb_parts.append(f"{unit_label}. {dieu_title}".strip())
        breadcrumb = " | ".join(breadcrumb_parts)

        full_article_body = "\n".join(art["body_lines"]).strip()
        if not full_article_body:
            continue

        art_citation = (
            f"Mục {dieu_num} {art_qcvn} (kèm {doc_type} {doc_number})"
            if is_qcvn_art and art_qcvn and art_qcvn not in doc_number
            else f"{unit_label} {doc_type} {doc_number}"
        )
        art_vehicles = infer_vehicle_scopes(
            f"{dieu_title}\n{full_article_body[:600]}", doc_vehicle_scopes
        )

        parents.append({
            "parent_id": parent_id,
            "doc_id": doc_id,
            "doc_number": doc_number,
            "doc_title": doc_title,
            "doc_type": doc_type,
            "effective_date": effective_date,
            "status": status,
            "domain": domain,
            "topic_group": topic_group,
            "vehicle_scopes": art_vehicles,
            "parent_doc_id": parent_doc_id,
            "amends_doc_id": amends_doc_id,
            "chuong": art["chuong"],
            "muc": art["muc"],
            "dieu": dieu_num,
            "dieu_title": dieu_title,
            "breadcrumb": breadcrumb,
            "citation": art_citation,
            "text": f"{breadcrumb}\n{full_article_body}",
            "char_len": len(full_article_body),
        })

        # Tách các Khoản (hoặc tiểu mục 1.1.1 trong QCVN) bên trong Điều
        khoan_list: List[Tuple[str, List[str]]] = []
        cur_k_num = "0"
        cur_k_lines: List[str] = []

        for line in art["body_lines"]:
            m_k = RE_KHOAN.match(line)
            m_sub = RE_QCVN_SUBCLAUSE.match(line) if is_qcvn_art else None
            if m_k:
                if cur_k_lines:
                    khoan_list.append((cur_k_num, cur_k_lines))
                cur_k_num = m_k.group(1)
                cur_k_lines = [line]
            elif m_sub:
                if cur_k_lines:
                    khoan_list.append((cur_k_num, cur_k_lines))
                cur_k_num = m_sub.group(1)
                cur_k_lines = [line]
            else:
                cur_k_lines.append(line)

        if cur_k_lines:
            khoan_list.append((cur_k_num, cur_k_lines))

        if len(khoan_list) > 1 and khoan_list[0][0] == "0":
            intro = "\n".join(khoan_list[0][1])
            khoan_list = khoan_list[1:]
        else:
            intro = ""

        for k_num, k_lines in khoan_list:
            sub_texts = split_long_khoan(k_lines, max_chars=max_chunk_chars)
            safe_k_id = k_num.replace(".", "_")
            for part_idx, sub_text in enumerate(sub_texts):
                suffix = f"_p{part_idx + 1}" if len(sub_texts) > 1 else ""
                chunk_id = f"{parent_id}::khoan_{safe_k_id}{suffix}"

                if k_num == "0":
                    k_label = f"Toàn văn {unit_label}"
                    citation = art_citation
                elif is_qcvn_art:
                    k_label = f"Tiểu mục {k_num}"
                    citation = f"Mục {k_num} {art_qcvn} (kèm {doc_type} {doc_number})"
                else:
                    k_label = f"Khoản {k_num}"
                    citation = f"Khoản {k_num} Điều {dieu_num} {doc_type} {doc_number}"

                header = f"[{breadcrumb} | {k_label}]"
                body = (
                    f"{intro}\n{sub_text}".strip()
                    if (intro and part_idx == 0 and k_num in ("1", f"{dieu_num}.1"))
                    else sub_text
                )
                indexed_text = f"{header}\n{body}"
                chunk_vehicles = infer_vehicle_scopes(
                    f"{dieu_title}\n{sub_text}", art_vehicles
                )

                chunks.append({
                    "chunk_id": chunk_id,
                    "parent_id": parent_id,
                    "doc_id": doc_id,
                    "doc_number": doc_number,
                    "doc_title": doc_title,
                    "doc_type": doc_type,
                    "effective_date": effective_date,
                    "status": status,
                    "domain": domain,
                    "topic_group": topic_group,
                    "vehicle_scopes": chunk_vehicles,
                    "parent_doc_id": parent_doc_id,
                    "amends_doc_id": amends_doc_id,
                    "chuong": art["chuong"],
                    "muc": art["muc"],
                    "dieu": dieu_num,
                    "dieu_title": dieu_title,
                    "khoan": k_num,
                    "part_index": part_idx + 1,
                    "part_total": len(sub_texts),
                    "citation": citation,
                    "is_addon_penalty": is_addon_penalty_clause(sub_text),
                    "has_table": ("|" in sub_text and "---" in sub_text),
                    "cross_refs": extract_cross_refs(sub_text),
                    "text": indexed_text,
                    "raw_text": sub_text,
                    "char_len": len(indexed_text),
                })

    return parents, chunks