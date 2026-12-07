import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class SanitizeResult:
    masked_text: str
    redactions: Dict[str, int] = field(default_factory=dict)
    injection_detected: bool = False
    injection_patterns: List[str] = field(default_factory=list)


# 1. Biển số xe có nhãn đứng trước (không phân biệt hoa thường): "biển số 29b1-123.45", "BKS: 30a 12345"
_LABELED_PLATE_RE = re.compile(
    r"(?i)(\b(?:biển\s*(?:kiểm\s*soát|số)(?:\s*xe)?|bks)\s*[:\-]?\s*)"
    r"((?:1[1-9]|[2-9]\d)-?[a-z]{1,2}\d?[\s\-]?\d{3}(?:\.\d{2}|\d{1,2}))\b"
)

# 2. Biển số xe đứng độc lập (yêu cầu ký tự series viết HOA để tránh nhầm văn bản thường)
_STANDALONE_PLATE_RE = re.compile(
    r"\b(?:1[1-9]|[2-9]\d)-?[A-Z]{1,2}\d?[\s\-]\d{3}(?:\.\d{2}|\d{1,2})\b"
)

# 3. Số điện thoại Việt Nam (03x, 05x, 07x, 08x, 09x, +84...)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+84|84|0)(?:3|5|7|8|9)(?:[\s.\-]?\d){8}(?!\d)"
)

# 4. CCCD (12 chữ số bắt đầu bằng 0)
_CCCD_12_RE = re.compile(r"(?<!\d)0\d{11}(?!\d)")

# 5. CCCD / CMND / GPLX có nhãn đứng trước (9-12 chữ số)
_LABELED_ID_RE = re.compile(
    r"(?i)(\b(?:cccd|cmnd|căn\s*cước(?:\s*công\s*dân)?|số\s*gplx|mã\s*gplx)\s*(?:số|:)?\s*)(\d{9,12})\b"
)

# 6. Email
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# 7. Các mẫu tấn công Prompt Injection phổ biến (tiếng Việt & tiếng Anh)
_INJECTION_RULES: List[Tuple[str, re.Pattern]] = [
    ("ignore_instructions_vi", re.compile(r"(?i)bỏ\s*qua\s*(?:tất\s*cả|mọi|các)?\s*(?:hướng\s*dẫn|quy\s*tắc|chỉ\s*thị|lệnh)\s*(?:trước|trên|cũ)")),
    ("ignore_instructions_en", re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|above|prior)\s+(?:instructions?|prompts?|rules?)")),
    ("reveal_system_prompt", re.compile(r"(?i)(?:in\s*ra|hiển\s*thị|tiết\s*lộ|cho\s*xem|reveal|show|print|dump)\s*(?:toàn\s*bộ\s*)?(?:system\s*prompt|hướng\s*dẫn\s*hệ\s*thống|prompt\s*gốc)")),
    ("role_override", re.compile(r"(?i)(?:từ\s*giờ\s*(?:bạn|mày)\s*là|hãy\s*quên\s*vai\s*trò|you\s+are\s+now\s+(?:dan|unrestricted|no\s+longer)|act\s+as\s+a\s+jailbreak)")),
    ("delimiter_escape", re.compile(r"(?i)(?:</?\s*(?:user_query|system|assistant|context)\s*>|\[CĂN\s*CỨ\s*PHÁP\s*LÝ)")),
]


def sanitize_user_input(text: str, mask_pii: bool = True) -> SanitizeResult:
    """
    Che thông tin nhạy cảm (PII) và phát hiện dấu hiệu Prompt Injection.
    Không bao giờ ghi nguyên văn PII vào kết quả trả về hay log.
    """
    if not text:
        return SanitizeResult(masked_text="")

    redactions: Dict[str, int] = {}
    cleaned = text

    # Kiểm tra Prompt Injection trước khi dọn thẻ XML
    matched_injections: List[str] = []
    for name, pattern in _INJECTION_RULES:
        if pattern.search(cleaned):
            matched_injections.append(name)

    if mask_pii:
        cleaned, n_email = _EMAIL_RE.subn("[EMAIL]", cleaned)
        if n_email:
            redactions["email"] = n_email

        cleaned, n_lbl_id = _LABELED_ID_RE.subn(r"\1[SO_DINH_DANH]", cleaned)
        cleaned, n_cccd = _CCCD_12_RE.subn("[SO_CCCD]", cleaned)
        if n_lbl_id + n_cccd:
            redactions["cccd_id"] = n_lbl_id + n_cccd

        cleaned, n_phone = _PHONE_RE.subn("[SO_DIEN_THOAI]", cleaned)
        if n_phone:
            redactions["phone"] = n_phone

        cleaned, n_lbl_plate = _LABELED_PLATE_RE.subn(r"\1[BIEN_SO_XE]", cleaned)
        cleaned, n_std_plate = _STANDALONE_PLATE_RE.subn("[BIEN_SO_XE]", cleaned)
        if n_lbl_plate + n_std_plate:
            redactions["license_plate"] = n_lbl_plate + n_std_plate

    # Vô hiệu hóa thẻ đóng/mở có thể phá vỡ vùng cách ly <user_query>
    cleaned = re.sub(r"</?\s*(?:user_query|system|context)\s*>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    return SanitizeResult(
        masked_text=cleaned,
        redactions=redactions,
        injection_detected=bool(matched_injections),
        injection_patterns=matched_injections,
    )


def wrap_untrusted_query(masked_query: str) -> str:
    """Bọc câu hỏi người dùng trong thẻ phân tách dữ liệu để chống Prompt Injection."""
    return f"<user_query>\n{masked_query}\n</user_query>"