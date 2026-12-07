import calendar
import re
from datetime import date, timedelta
from typing import Any, Dict, Optional

_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
_DMY_SLASH_RE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[-/](0?[1-9]|1[0-2])[-/](20\d{2})\b")
_DMY_VI_RE = re.compile(
    r"\bngày\s+(0?[1-9]|[12]\d|3[01])\s+tháng\s+(0?[1-9]|1[0-2])\s+năm\s+(20\d{2})\b",
    flags=re.IGNORECASE,
)
_MY_VI_RE = re.compile(
    r"\btháng\s+(0?[1-9]|1[0-2])(?:\s+năm\s+|/|-)(20\d{2})\b",
    flags=re.IGNORECASE,
)


def _end_of_month(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, last_day)


def normalize_as_of_date(raw_date: Optional[str]) -> Optional[str]:
    """
    Chuẩn hóa chuỗi ngày đầu vào thành định dạng ISO 'YYYY-MM-DD'.
    Hỗ trợ: '2026-08-15', '15/08/2026', 'ngày 15 tháng 8 năm 2026', 'tháng 7 năm 2025', '2025-07'.
    """
    if not raw_date:
        return None
    s = str(raw_date).strip()
    if not s:
        return None

    m_iso = _ISO_DATE_RE.search(s)
    if m_iso:
        y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        return date(y, m, d).isoformat()

    m_dmy = _DMY_SLASH_RE.search(s) or _DMY_VI_RE.search(s)
    if m_dmy:
        d, m, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        return date(y, m, d).isoformat()

    m_ym = re.match(r"^(20\d{2})[-/](0?[1-9]|1[0-2])$", s)
    if m_ym:
        y, m = int(m_ym.group(1)), int(m_ym.group(2))
        return _end_of_month(y, m).isoformat()

    m_my = _MY_VI_RE.search(s)
    if m_my:
        m, y = int(m_my.group(1)), int(m_my.group(2))
        return _end_of_month(y, m).isoformat()

    raise ValueError(
        f"Định dạng as_of_date không hợp lệ: '{raw_date}'. Hãy dùng 'YYYY-MM-DD' hoặc 'DD/MM/YYYY'."
    )


def extract_query_as_of_date(query: str) -> Optional[str]:
    """
    Tự động trích xuất mốc thời gian từ câu hỏi nếu người dùng không truyền tham số as_of_date tường minh.
    - 'trước ngày 15/08/2026' -> '2026-08-14' (lùi 1 ngày để lấy trạng thái trước thời điểm sửa đổi)
    - 'trước tháng 7/2026' -> '2026-06-30'
    - 'ngày 15/08/2026' / 'từ ngày 01/07/2026' -> '2026-08-15' / '2026-07-01'
    - 'tháng 7 năm 2025' -> '2025-07-31' (cuối tháng để bao gồm văn bản hiệu lực ngày 01 đầu tháng)
    """
    if not query:
        return None

    # 1. Dạng "trước ngày DD/MM/YYYY" hoặc "trước ngày D tháng M năm YYYY"
    m_before_dmy = re.search(
        r"\btrước\s+(?:ngày\s+)?(0?[1-9]|[12]\d|3[01])[-/](0?[1-9]|1[0-2])[-/](20\d{2})\b",
        query,
        flags=re.IGNORECASE,
    ) or re.search(
        r"\btrước\s+ngày\s+(0?[1-9]|[12]\d|3[01])\s+tháng\s+(0?[1-9]|1[0-2])\s+năm\s+(20\d{2})\b",
        query,
        flags=re.IGNORECASE,
    )
    if m_before_dmy:
        d, m, y = int(m_before_dmy.group(1)), int(m_before_dmy.group(2)), int(m_before_dmy.group(3))
        return (date(y, m, d) - timedelta(days=1)).isoformat()

    # 2. Dạng "trước tháng M/YYYY" hoặc "trước tháng M năm YYYY"
    m_before_my = re.search(
        r"\btrước\s+tháng\s+(0?[1-9]|1[0-2])(?:\s+năm\s+|/|-)(20\d{2})\b",
        query,
        flags=re.IGNORECASE,
    )
    if m_before_my:
        m, y = int(m_before_my.group(1)), int(m_before_my.group(2))
        first_day = date(y, m, 1)
        return (first_day - timedelta(days=1)).isoformat()

    # 3. Ngày cụ thể DD/MM/YYYY hoặc YYYY-MM-DD hoặc "ngày D tháng M năm YYYY"
    m_iso = _ISO_DATE_RE.search(query)
    if m_iso:
        y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        return date(y, m, d).isoformat()

    m_dmy = _DMY_SLASH_RE.search(query) or _DMY_VI_RE.search(query)
    if m_dmy:
        d, m, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        return date(y, m, d).isoformat()

    # 4. Tháng/Năm ("tháng 7 năm 2025", "tháng 8/2026")
    m_my = _MY_VI_RE.search(query)
    if m_my:
        m, y = int(m_my.group(1)), int(m_my.group(2))
        return _end_of_month(y, m).isoformat()

    return None


def is_effective_at(
    item: Dict[str, Any],
    as_of_date: Optional[str],
    doc_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Kiểm tra văn bản/chunk đã có hiệu lực tại mốc as_of_date chưa (effective_date <= as_of_date)."""
    if not as_of_date:
        return True
    eff = item.get("effective_date")
    if not eff and doc_meta_map:
        meta = doc_meta_map.get(item.get("doc_id", ""), {})
        eff = meta.get("effective_date")
    if not eff:
        return True
    return str(eff)[:10] <= as_of_date