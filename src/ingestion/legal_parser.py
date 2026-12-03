import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple, Any
from docx import Document
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from docx.table import Table
from docx.text.paragraph import Paragraph

# Regex chuẩn cấu trúc văn bản quy phạm pháp luật Việt Nam
RE_CHUONG = re.compile(r"^(?:CHƯƠNG|Chương)\s+([IVXLCDM]+|\d+)[\.\:\s]*(.*)$")
RE_MUC = re.compile(r"^(?:MỤC|Mục)\s+(\d+|[IVXLCDM]+)[\.\:\s]*(.*)$")
# Bắt buộc có dấu "." hoặc ":" sau số Điều để tránh khớp nhầm câu văn mở đầu bằng "Điều 7 quy định..."
RE_DIEU = re.compile(r"^Điều\s+(\d+[a-zđ]?)[\.\:](?:\s+(.*))?$", re.IGNORECASE)
RE_KHOAN = re.compile(r"^(\d+[a-z]?)\.\s+(.+)$")
RE_DIEM = re.compile(r"^([a-zđ])\)\s+(.+)$")

# Regex trích xuất dẫn chiếu chéo trong điều luật
RE_CROSS_REF = re.compile(
    r"(?:điểm\s+[a-zđ](?:,\s*(?:điểm\s+)?[a-zđ])*\s+)?"
    r"(?:khoản\s+\d+[a-z]?(?:,\s*(?:khoản\s+)?\d+[a-z]?)*\s+)?"
    r"(?:Điều\s+\d+[a-zđ]?|Điều\s+này)",
    re.IGNORECASE,
)

# Từ khóa nhận diện Khoản trừ điểm GPLX / phạt bổ sung / khắc phục hậu quả
ADDON_PENALTY_KEYWORDS = (
    "trừ điểm giấy phép lái xe",
    "bị trừ",
    "hình thức xử phạt bổ sung",
    "tước quyền sử dụng giấy phép lái xe",
    "biện pháp khắc phục hậu quả",
)


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC và làm sạch khoảng trắng thừa."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def table_to_markdown(table: Table) -> str:
    """Chuyển bảng Word sang Markdown Table để giữ nguyên cột/hàng."""
    rows_md = []
    for r_idx, row in enumerate(table.rows):
        cells = [normalize_text(cell.text).replace("\n", " ") for cell in row.cells]
        if not any(cells):
            continue
        rows_md.append("| " + " | ".join(cells) + " |")
        if r_idx == 0:
            rows_md.append("| " + " | ".join(["---"] * len(cells)) + " |")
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
    # Loại trùng lặp nhưng giữ thứ tự xuất hiện
    return list(dict.fromkeys(r for r in refs if len(r) >= 6))


def is_addon_penalty_clause(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in ADDON_PENALTY_KEYWORDS)


def split_long_khoan(
    khoan_lines: List[str],
    max_chars: int = 3600,
) -> List[str]:
    """
    Nếu một Khoản quá dài (vượt ngưỡng ~1200-1400 tokens), cắt theo các Điểm (a, b, c...)
    nhưng LUÔN giữ lại câu mở đầu (lead-in) chứa mức phạt tiền ở mọi chunk con.
    """
    full_text = "\n".join(khoan_lines)
    if len(full_text) <= max_chars:
        return [full_text]

    lead_in_lines: List[str] = []
    diem_blocks: List[str] = []
    current_diem: List[str] = []

    for line in khoan_lines:
        if RE_DIEM.match(line):
            if current_diem:
                diem_blocks.append("\n".join(current_diem))
            current_diem = [line]
        else:
            if current_diem:
                current_diem.append(line)
            else:
                lead_in_lines.append(line)

    if current_diem:
        diem_blocks.append("\n".join(current_diem))

    # Nếu không có cấu trúc điểm a) b) c), cắt theo đoạn dòng
    if not diem_blocks:
        parts, buf = [], ""
        for line in khoan_lines:
            if len(buf) + len(line) + 1 > max_chars and buf:
                parts.append(buf.strip())
                buf = line
            else:
                buf = f"{buf}\n{line}" if buf else line
        if buf:
            parts.append(buf.strip())
        return parts

    lead_in = "\n".join(lead_in_lines).strip()
    parts: List[str] = []
    buf_blocks: List[str] = []
    buf_len = len(lead_in)

    for blk in diem_blocks:
        if buf_blocks and (buf_len + len(blk) + 2 > max_chars):
            parts.append((lead_in + "\n" + "\n".join(buf_blocks)).strip())
            buf_blocks = [blk]
            buf_len = len(lead_in) + len(blk) + 2
        else:
            buf_blocks.append(blk)
            buf_len += len(blk) + 2

    if buf_blocks:
        parts.append((lead_in + "\n" + "\n".join(buf_blocks)).strip())

    return parts


def parse_legal_document(
    file_path: Path,
    doc_meta: Dict[str, Any],
    max_chunk_chars: int = 3600,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Phân tách 1 văn bản luật thành:
      - parents: Toàn văn từng Điều (Parent Store)
      - chunks : Các Khoản/sub-Khoản kèm Breadcrumb ngữ cảnh (Child Store để index)
    """
    lines = read_document_lines(file_path)

    cur_chuong_num, cur_chuong_title = "", ""
    cur_muc_num, cur_muc_title = "", ""
    pending_title_for = None  # "chuong" hoặc "muc" khi tiêu đề nằm ở dòng kế tiếp

    articles: List[Dict[str, Any]] = []
    cur_article: Dict[str, Any] | None = None

    for line in lines:
        m_chuong = RE_CHUONG.match(line)
        m_muc = RE_MUC.match(line)
        m_dieu = RE_DIEU.match(line)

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
                "chuong": f"{cur_chuong_num} - {cur_chuong_title}".strip(" -"),
                "muc": f"{cur_muc_num} - {cur_muc_title}".strip(" -"),
                "dieu_num": m_dieu.group(1),
                "dieu_title": (m_dieu.group(2) or "").strip(),
                "body_lines": [],
            }
            continue

        # Bắt tiêu đề Chương / Mục nằm ngay dòng dưới
        if pending_title_for == "chuong" and not line.startswith("|"):
            cur_chuong_title = line
            pending_title_for = None
            continue
        if pending_title_for == "muc" and not line.startswith("|"):
            cur_muc_title = line
            pending_title_for = None
            continue

        if cur_article is not None:
            # Nếu dòng "Điều X." không có tiêu đề trên cùng dòng, lấy dòng đầu tiên làm tiêu đề
            if not cur_article["dieu_title"] and not RE_KHOAN.match(line):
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
    doc_id = doc_meta["doc_id"]

    for art in articles:
        dieu_num = art["dieu_num"]
        dieu_title = art["dieu_title"]
        parent_id = f"{doc_id}::dieu_{dieu_num}"

        breadcrumb_parts = [f"{doc_meta['doc_type']} {doc_meta['doc_number']}"]
        if art["chuong"]:
            breadcrumb_parts.append(art["chuong"])
        if art["muc"]:
            breadcrumb_parts.append(art["muc"])
        breadcrumb_parts.append(f"Điều {dieu_num}. {dieu_title}".strip())
        breadcrumb = " | ".join(breadcrumb_parts)

        full_article_body = "\n".join(art["body_lines"]).strip()
        if not full_article_body:
            continue

        # 1. Lưu Parent (Toàn văn Điều)
        parents.append({
            "parent_id": parent_id,
            "doc_id": doc_id,
            "doc_number": doc_meta["doc_number"],
            "doc_title": doc_meta["doc_title"],
            "doc_type": doc_meta["doc_type"],
            "effective_date": doc_meta["effective_date"],
            "status": doc_meta["status"],
            "domain": doc_meta["domain"],
            "amends_doc_id": doc_meta.get("amends_doc_id"),  # <--- THÊM DÒNG NÀY
            "chuong": art["chuong"],
            "muc": art["muc"],
            "dieu": dieu_num,
            "dieu_title": dieu_title,
            "breadcrumb": breadcrumb,
            "text": f"{breadcrumb}\n{full_article_body}",
            "char_len": len(full_article_body),
        })

        # 2. Tách các Khoản bên trong Điều
        khoan_list: List[Tuple[str, List[str]]] = []
        cur_k_num = "0"
        cur_k_lines: List[str] = []

        for line in art["body_lines"]:
            m_k = RE_KHOAN.match(line)
            if m_k:
                if cur_k_lines:
                    khoan_list.append((cur_k_num, cur_k_lines))
                cur_k_num = m_k.group(1)
                cur_k_lines = [line]
            else:
                cur_k_lines.append(line)

        if cur_k_lines:
            khoan_list.append((cur_k_num, cur_k_lines))

        # Gộp đoạn dẫn nhập ngắn (khoan="0") nếu bên dưới có các khoản đánh số
        if len(khoan_list) > 1 and khoan_list[0][0] == "0":
            intro = "\n".join(khoan_list[0][1])
            khoan_list = khoan_list[1:]
        else:
            intro = ""

        # 3. Sinh Child Chunks (kèm cắt thông minh nếu Khoản quá dài)
        for k_num, k_lines in khoan_list:
            sub_texts = split_long_khoan(k_lines, max_chars=max_chunk_chars)
            for part_idx, sub_text in enumerate(sub_texts):
                suffix = f"_p{part_idx + 1}" if len(sub_texts) > 1 else ""
                chunk_id = f"{parent_id}::khoan_{k_num}{suffix}"

                k_label = f"Khoản {k_num}" if k_num != "0" else "Toàn văn Điều"
                citation = (
                    f"Khoản {k_num} Điều {dieu_num} {doc_meta['doc_type']} {doc_meta['doc_number']}"
                    if k_num != "0"
                    else f"Điều {dieu_num} {doc_meta['doc_type']} {doc_meta['doc_number']}"
                )

                header = f"[{breadcrumb} | {k_label}]"
                body = f"{intro}\n{sub_text}".strip() if (intro and part_idx == 0 and k_num == "1") else sub_text
                indexed_text = f"{header}\n{body}"

                chunks.append({
                    "chunk_id": chunk_id,
                    "parent_id": parent_id,
                    "doc_id": doc_id,
                    "doc_number": doc_meta["doc_number"],
                    "doc_title": doc_meta["doc_title"],
                    "doc_type": doc_meta["doc_type"],
                    "effective_date": doc_meta["effective_date"],
                    "status": doc_meta["status"],
                    "domain": doc_meta["domain"],
                    "amends_doc_id": doc_meta.get("amends_doc_id"),  # <--- THÊM DÒNG NÀY
                    "chuong": art["chuong"],
                    "muc": art["muc"],
                    "dieu": dieu_num,
                    "dieu_title": dieu_title,
                    "khoan": k_num,
                    "part_index": part_idx + 1,
                    "part_total": len(sub_texts),
                    "citation": citation,
                    "is_addon_penalty": is_addon_penalty_clause(sub_text),
                    "cross_refs": extract_cross_refs(sub_text),
                    "text": indexed_text,
                    "raw_text": sub_text,
                    "char_len": len(indexed_text),
                })

    return parents, chunks