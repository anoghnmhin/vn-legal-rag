import re
from typing import List, Optional

RE_DIEM = re.compile(r"^([a-zđ])\)\s+(.+)$")

ADDON_PENALTY_KEYWORDS = (
    "trừ điểm giấy phép lái xe",
    "bị trừ",
    "hình thức xử phạt bổ sung",
    "tước quyền sử dụng giấy phép lái xe",
    "biện pháp khắc phục hậu quả",
)

VEHICLE_PATTERNS = {
    "oto": re.compile(
        r"\b(?:xe\s+ô\s*tô|ô\s*tô|xe\s+tải|xe\s+khách|xe\s+con|xe\s+đầu\s+kéo|rơ\s*moóc|sơ\s*mi\s*rơ\s*moóc)\b",
        re.IGNORECASE,
    ),
    "xe_may": re.compile(
        r"\b(?:xe\s+mô\s*tô|mô\s*tô|xe\s+gắn\s*máy|xe\s+máy\s+điện)\b",
        re.IGNORECASE,
    ),
    "xe_may_chuyen_dung": re.compile(
        r"\b(?:xe\s+máy\s+chuyên\s+dùng|máy\s+kéo)\b",
        re.IGNORECASE,
    ),
    "xe_tho_so": re.compile(
        r"\b(?:xe\s+thô\s+sơ|xe\s+đạp|xe\s+đạp\s+máy|xe\s+đạp\s+điện|xe\s+xích\s+lô)\b",
        re.IGNORECASE,
    ),
    "nguoi_di_bo": re.compile(
        r"\b(?:người\s+đi\s+bộ)\b",
        re.IGNORECASE,
    ),
}


def is_addon_penalty_clause(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in ADDON_PENALTY_KEYWORDS)


def infer_vehicle_scopes(
    text: str, fallback_scopes: Optional[List[str]] = None
) -> List[str]:
    """Nhận diện nhóm phương tiện áp dụng từ tiêu đề và nội dung điều/khoản."""
    matched: List[str] = []
    for scope, pattern in VEHICLE_PATTERNS.items():
        if pattern.search(text or ""):
            matched.append(scope)
    if matched:
        return matched
    if fallback_scopes:
        return list(fallback_scopes)
    return ["tat_ca"]


def split_lines_with_table_headers(
    lines: List[str], max_chars: int = 1800
) -> List[str]:
    """
    Gom các dòng văn bản và dòng bảng Markdown thành các chunk <= max_chars.
    Nếu một bảng Markdown bị tách qua nhiều chunk, tự động lặp lại 2 dòng tiêu đề cột
    (| Header | và | --- |) ở đầu mỗi chunk tiếp theo để giữ nguyên ngữ cảnh cột.
    """
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0

    active_tbl_header: Optional[Tuple[str, str]] = None
    in_table = False

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        is_pipe = line.startswith("|") and line.endswith("|")

        # Phát hiện cặp dòng đầu bảng Markdown: | col1 | col2 | theo sau bởi | --- | --- |
        if (
            is_pipe
            and i + 1 < n
            and lines[i + 1].startswith("|")
            and "---" in lines[i + 1]
        ):
            header_pair = (line, lines[i + 1])
            pair_len = len(header_pair[0]) + len(header_pair[1]) + 2
            if buf and cur_len + pair_len > max_chars:
                chunks.append("\n".join(buf))
                buf = []
                cur_len = 0
            buf.extend(header_pair)
            cur_len += pair_len
            active_tbl_header = header_pair
            in_table = True
            i += 2
            continue

        if not is_pipe:
            in_table = False
            active_tbl_header = None

        add_len = len(line) + (1 if buf else 0)
        if buf and cur_len + add_len > max_chars:
            chunks.append("\n".join(buf))
            if in_table and active_tbl_header:
                buf = [active_tbl_header[0], active_tbl_header[1], line]
            elif len(buf[-1]) < 200 and not buf[-1].startswith("|"):
                buf = [buf[-1], line]
            else:
                buf = [line]
            cur_len = sum(len(x) for x in buf) + len(buf) - 1
        else:
            buf.append(line)
            cur_len += add_len
        i += 1

    if buf:
        chunks.append("\n".join(buf))
    return chunks


def split_long_khoan(
    khoan_lines: List[str],
    max_chars: int = 3600,
) -> List[str]:
    """
    Nếu một Khoản quá dài, cắt theo các Điểm (a, b, c...) và luôn giữ lại câu mở đầu (lead-in).
    Nếu Khoản chứa bảng biểu hoặc không có điểm a) b), cắt thông minh kèm lặp tiêu đề bảng.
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

    if not diem_blocks:
        return split_lines_with_table_headers(khoan_lines, max_chars=max_chars)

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