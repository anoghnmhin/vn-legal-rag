import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class QueryRoutingPlan:
    original_query: str
    vehicle_scopes: List[str] = field(default_factory=list)
    topic_groups: List[str] = field(default_factory=list)
    sub_queries: List[str] = field(default_factory=list)
    is_multi_intent: bool = False
    is_broad_vehicle: bool = False
    is_broad_tier: bool = False
    broad_tier_type: Optional[str] = None
    broad_vehicle_scopes: List[str] = field(default_factory=list)


VEHICLE_QUERY_LABELS: Dict[str, str] = {
    "oto": "Xe ô tô và các loại xe tương tự xe ô tô",
    "xe_may": "Xe mô tô, xe gắn máy",
    "xe_may_chuyen_dung": "Xe máy chuyên dùng",
    "xe_tho_so": "Xe đạp, xe đạp máy, xe thô sơ",
    "nguoi_di_bo": "Người đi bộ",
}

ALL_VEHICLE_SCOPES: List[str] = [
    "oto",
    "xe_may",
    "xe_may_chuyen_dung",
    "xe_tho_so",
    "nguoi_di_bo",
]

TIER_EXPANSION_KEYWORDS: Dict[str, List[str]] = {
    "alcohol": [
        "nồng độ cồn chưa vượt quá 50 miligam/100 mililít máu hoặc chưa vượt quá 0,25 miligam/1 lít khí thở",
        "nồng độ cồn vượt quá 50 miligam đến 80 miligam/100 mililít máu hoặc vượt quá 0,25 miligam đến 0,4 miligam/1 lít khí thở",
        "nồng độ cồn vượt quá 80 miligam/100 mililít máu hoặc vượt quá 0,4 miligam/1 lít khí thở",
    ],
    "speed": [
        "chạy quá tốc độ quy định từ 05 km/h đến dưới 10 km/h",
        "chạy quá tốc độ quy định từ 10 km/h đến 20 km/h",
        "chạy quá tốc độ quy định trên 20 km/h đến 35 km/h hoặc trên 35 km/h",
    ],
    "overload": [
        "chở hàng vượt trọng tải cho phép từ 10% đến 30% hoặc từ 30% đến 50%",
        "chở hàng vượt trọng tải cho phép trên 50% đến 100% hoặc trên 100%",
        "chở quá số người quy định hoặc vượt kích thước bao ngoài",
    ],
}

# Thứ tự ưu tiên bắt cụm từ dài trước để tránh khớp nhầm (vd: "xe máy chuyên dùng" != "xe_may")
ORDERED_VEHICLE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "xe_may_chuyen_dung",
        re.compile(
            r"\b(?:xe\s+máy\s+chuyên\s+dùng|máy\s+kéo|xe\s+lu|máy\s+xúc|xe\s+cẩu\s+chuyên\s+dùng)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "xe_tho_so",
        re.compile(
            r"\b(?:xe\s+thô\s+sơ|xe\s+đạp\s+điện|xe\s+đạp\s+máy|xe\s+đạp|xe\s+xích\s+lô|xe\s+súc\s+vật\s+kéo)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "nguoi_di_bo",
        re.compile(
            r"\b(?:người\s+đi\s+bộ|đi\s+bộ\s+qua\s+đường|đi\s+bộ\s+trên)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "oto",
        re.compile(
            r"\b(?:xe\s+ô\s*tô|ô\s*tô|xe\s+hơi|xe\s+con|xe\s+tải|xe\s+khách|xe\s+bán\s+tải|"
            r"xe\s+đầu\s+kéo|rơ\s*moóc|sơ\s*mi\s*rơ\s*moóc|xe\s+container|xe\s+buýt|xe\s+taxi)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "xe_may",
        re.compile(
            r"\b(?:xe\s+mô\s*tô|mô\s*tô|xe\s+máy|xe\s+gắn\s+máy|xe\s+máy\s+điện|xe\s+tay\s+ga|xe\s+phân\s+khối\s+lớn)\b",
            re.IGNORECASE,
        ),
    ),
]

TOPIC_PATTERNS: Dict[str, re.Pattern] = {
    "01_quy_tac_va_xu_phat": re.compile(
        r"\b(?:xử\s+phạt|mức\s+phạt|phạt\s+tiền|bị\s+phạt|vi\s+phạm|nồng\s+độ\s+cồn|rượu\s+bia|"
        r"vượt\s+đèn|đèn\s+đỏ|đèn\s+vàng|ngược\s+chiều|mũ\s+bảo\s+hiểm|dây\s+đai|trừ\s+điểm|"
        r"tước\s+quyền\s+sử\s+dụng|tạm\s+giữ|nhường\s+đường|làn\s+đường|quay\s+đầu|lùi\s+xe|"
        r"dừng\s+xe|đỗ\s+xe|vượt\s+xe|chuyển\s+hướng|xi\s*nhan|điện\s+thoại|gây\s+tai\s+nạn)\b",
        re.IGNORECASE,
    ),
    "02_ha_tang_va_van_tai": re.compile(
        r"\b(?:tốc\s+độ\s+tối\s+đa|tốc\s+độ\s+cho\s+phép|quá\s+tốc\s+độ|khoảng\s+cách\s+an\s+toàn|"
        r"đường\s+cao\s+tốc|khu\s+đông\s+dân\s+cư|quá\s+tải|quá\s+khổ|kinh\s+doanh\s+vận\s+tải|"
        r"phù\s+hiệu|hợp\s+đồng\s+vận\s+tải|hành\s+lang\s+an\s+toàn\s+đường\s+bộ|kết\s+cấu\s+hạ\s+tầng)\b",
        re.IGNORECASE,
    ),
    "03_bao_hieu_duong_bo": re.compile(
        r"\b(?:biển\s+báo|biển\s+cấm|biển\s+nguy\s+hiểm|biển\s+hiệu\s+lệnh|biển\s+chỉ\s+dẫn|"
        r"vạch\s+kẻ\s+đường|cọc\s+tiêu|rào\s+chắn|qcvn\s*41|báo\s+hiệu\s+đường\s+bộ|"
        r"hiệu\s+lệnh\s+của\s+người\s+điều\s+khiển)\b",
        re.IGNORECASE,
    ),
    "04_dao_tao_sat_hach_gplx": re.compile(
        r"\b(?:giấy\s+phép\s+lái\s+xe|gplx|bằng\s+lái|hạng\s+[abcde]\d?|sát\s+hạch|đào\s+tạo\s+lái\s+xe|"
        r"phục\s+hồi\s+điểm|kiểm\s+tra\s+kiến\s+thức\s+pháp\s+luật|cấp\s+đổi\s+gplx|cấp\s+lại\s+gplx|"
        r"giấy\s+phép\s+lái\s+xe\s+quốc\s+tế)\b",
        re.IGNORECASE,
    ),
    "05_dang_kiem_va_bao_hiem": re.compile(
        r"\b(?:đăng\s+kiểm|kiểm\s+định|chu\s+kỳ\s+kiểm\s+định|tem\s+kiểm\s+định|cải\s+tạo\s+xe|"
        r"bảo\s+hiểm\s+bắt\s+buộc|bảo\s+hiểm\s+tnds|trách\s+nhiệm\s+dân\s+sự|bồi\s+thường\s+bảo\s+hiểm)\b",
        re.IGNORECASE,
    ),
    "06_tuan_tra_tai_nan_dang_ky": re.compile(
        r"\b(?:đăng\s+ký\s+xe|biển\s+số|thu\s+hồi\s+biển\s+số|sang\s+tên|biển\s+số\s+định\s+danh|"
        r"tuần\s+tra|kiểm\s+soát|dừng\s+phương\s+tiện|tai\s+nạn\s+giao\s+thông|khám\s+nghiệm|"
        r"đkx\d+|chứng\s+nhận\s+đăng\s+ký\s+xe)\b",
        re.IGNORECASE,
    ),
}

# Nhận diện câu hỏi về xử phạt / hành vi vi phạm giao thông phụ thuộc loại phương tiện
RE_PENALTY_OR_VIOLATION = re.compile(
    r"\b(?:xử\s+phạt|mức\s+phạt|phạt\s+tiền|bị\s+phạt|phạt\s+bao\s+nhiêu|phạt\s+sao|phạt\s+như\s+thế\s+nào|"
    r"trừ\s+(?:mấy|bao\s+nhiêu)?\s*điểm|tước\s+(?:bằng|gplx|giấy\s+phép)|"
    r"vượt\s+đèn|đèn\s+đỏ|đèn\s+vàng|nồng\s+độ\s+cồn|uống\s+rượu\s+bia|quá\s+tốc\s+độ|"
    r"đi\s+ngược\s+chiều|ngược\s+chiều|lấn\s+làn|sai\s+làn|không\s+đội\s+mũ|không\s+thắt\s+dây\s+đai|"
    r"không\s+xi\s*nhan|không\s+bật\s+đèn|sử\s+dụng\s+điện\s+thoại|dùng\s+điện\s+thoại|"
    r"dừng\s+xe|đỗ\s+xe|quay\s+đầu|lùi\s+xe|vượt\s+ẩu|chở\s+quá\s+tải|chở\s+quá\s+số\s+người|"
    r"không\s+có\s+(?:bằng\s+lái|gplx|giấy\s+phép\s+lái\s+xe|bảo\s+hiểm|giấy\s+tờ|gương))\b",
    re.IGNORECASE,
)

# Nếu người dùng đã hỏi đích danh một số Điều cụ thể thì không bung rộng ra 5 loại xe
RE_EXPLICIT_ARTICLE = re.compile(r"\bđiều\s+\d+[a-zđ]?\b", re.IGNORECASE)

# Phát hiện câu hỏi thuộc chủ đề chia nhiều khung mức độ nhưng không nêu con số cụ thể
RE_ALCOHOL_TOPIC = re.compile(r"\b(?:nồng\s+độ\s+cồn|rượu\s+bia|có\s+cồn|thổi\s+nồng\s+độ\s+cồn)\b", re.IGNORECASE)
RE_ALCOHOL_SPECIFIC = re.compile(
    r"(?:\d+(?:[.,]\d+)?\s*(?:mg|miligam|ml|lít|%)|mức\s*[123]|kịch\s+khung|cao\s+nhất|thấp\s+nhất|tối\s+đa|tối\s+thiểu)",
    re.IGNORECASE,
)

RE_SPEED_TOPIC = re.compile(r"\b(?:quá\s+tốc\s+độ|vượt\s+tốc\s+độ|chạy\s+quá\s+nhanh)\b", re.IGNORECASE)
RE_SPEED_SPECIFIC = re.compile(
    r"(?:\d+\s*km/?h|\b(?:từ|trên|dưới|quá)\s+\d+\b|mức\s+cao\s+nhất|kịch\s+khung)",
    re.IGNORECASE,
)

RE_OVERLOAD_TOPIC = re.compile(
    r"\b(?:quá\s+tải|vượt\s+trọng\s+tải|quá\s+khổ|chở\s+quá\s+số\s+người)\b",
    re.IGNORECASE,
)
RE_OVERLOAD_SPECIFIC = re.compile(r"(?:\d+(?:[.,]\d+)?\s*%|\d+\s*người)", re.IGNORECASE)

# Các liên từ nối nhiều hành vi vi phạm / nhiều tình tiết trong một câu hỏi
RE_MULTI_CONJUNCTION = re.compile(
    r"\s*(?:,?\s*vừa\s+|,?\s*đồng\s+thời\s+|,?\s*kèm\s+theo\s+|,?\s*và\s+(?=không\s+|vượt\s+|chạy\s+|đi\s+|có\s+nồng\s+độ|chở\s+|sử\s+dụng\s+))\s*",
    re.IGNORECASE,
)
RE_QUESTION_TAIL = re.compile(
    r"\b(?:thì\s+)?(?:bị\s+xử\s+phạt|bị\s+phạt|xử\s+lý|mức\s+phạt|như\s+thế\s+nào|ra\s+sao|bao\s+nhiêu).*$",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def detect_vehicle_scopes(query: str) -> List[str]:
    """Trích xuất danh sách nhóm phương tiện được nhắc tới trong câu hỏi."""
    masked = _norm(query)
    detected: List[str] = []
    for scope, pattern in ORDERED_VEHICLE_PATTERNS:
        if pattern.search(masked):
            detected.append(scope)
            # Xóa cụm đã khớp để không kích hoạt nhầm các mẫu ngắn hơn phía sau
            masked = pattern.sub(" ", masked)
    return detected


def detect_topic_groups(query: str) -> List[str]:
    """Xác định nhóm chuyên đề văn bản liên quan nhất tới câu hỏi."""
    norm_q = _norm(query)
    matched: List[str] = []
    for group, pattern in TOPIC_PATTERNS.items():
        if pattern.search(norm_q):
            matched.append(group)
    return matched


def detect_broad_tier(query: str) -> Optional[str]:
    """
    Nhận diện câu hỏi thuộc nhóm vi phạm có nhiều khung định lượng (nồng độ cồn, tốc độ, quá tải)
    nhưng người dùng không nêu con số cụ thể.
    """
    norm_q = _norm(query)
    if RE_ALCOHOL_TOPIC.search(norm_q) and not RE_ALCOHOL_SPECIFIC.search(norm_q):
        return "alcohol"
    if RE_SPEED_TOPIC.search(norm_q) and not RE_SPEED_SPECIFIC.search(norm_q):
        return "speed"
    if RE_OVERLOAD_TOPIC.search(norm_q) and not RE_OVERLOAD_SPECIFIC.search(norm_q):
        return "overload"
    return None


def select_broad_vehicle_scopes(query: str, broad_tier_type: Optional[str]) -> List[str]:
    """
    Chọn tập nhóm phương tiện phù hợp để bung truy xuất khi người dùng hỏi mơ hồ không nêu loại xe.
    """
    norm_q = _norm(query)

    if re.search(r"\bmũ\s+bảo\s+hiểm\b", norm_q, re.IGNORECASE):
        return ["xe_may", "xe_tho_so"]
    if re.search(r"\bdây\s+đai\s+an\s+toàn\b", norm_q, re.IGNORECASE):
        return ["oto"]
    if broad_tier_type == "alcohol" or RE_ALCOHOL_TOPIC.search(norm_q):
        return ["oto", "xe_may", "xe_may_chuyen_dung", "xe_tho_so"]
    if broad_tier_type == "speed" or RE_SPEED_TOPIC.search(norm_q):
        return ["oto", "xe_may", "xe_may_chuyen_dung"]
    if broad_tier_type == "overload" or RE_OVERLOAD_TOPIC.search(norm_q):
        return ["oto", "xe_may_chuyen_dung"]
    if re.search(r"\b(?:bằng\s+lái|gplx|giấy\s+phép\s+lái\s+xe|đăng\s+kiểm|kiểm\s+định)\b", norm_q, re.IGNORECASE):
        return ["oto", "xe_may", "xe_may_chuyen_dung"]

    return list(ALL_VEHICLE_SCOPES)


def decompose_multi_intent_query(query: str, vehicle_scopes: List[str]) -> List[str]:
    """
    Tách câu hỏi chứa nhiều hành vi vi phạm / nhiều tình tiết thành các truy vấn con độc lập,
    giữ nguyên chủ ngữ phương tiện ở đầu mỗi truy vấn con để retrieval không bị mất ngữ cảnh.
    """
    norm_q = _norm(query)
    core = RE_QUESTION_TAIL.sub("", norm_q).strip(" ,;?.")
    parts = [p.strip(" ,;?.") for p in RE_MULTI_CONJUNCTION.split(core) if len(p.strip()) >= 8]

    if len(parts) <= 1:
        return [norm_q]

    vehicle_prefix = ""
    if vehicle_scopes:
        vehicle_prefix = VEHICLE_QUERY_LABELS.get(vehicle_scopes[0], "")

    sub_queries: List[str] = [norm_q]
    for part in parts[:3]:
        has_vehicle = bool(detect_vehicle_scopes(part))
        if vehicle_prefix and not has_vehicle:
            sub_q = f"{vehicle_prefix} {part} bị xử phạt như thế nào?"
        else:
            sub_q = f"{part} quy định như thế nào?"
        if sub_q.lower() != norm_q.lower():
            sub_queries.append(sub_q)

    return list(dict.fromkeys(sub_queries))


def build_broad_sub_queries(
    legal_query: str,
    routing_plan: QueryRoutingPlan,
) -> List[Tuple[str, Optional[str], str]]:
    """
    Sinh danh sách nhánh truy xuất mở rộng dạng (branch_name, vehicle_scope_or_none, query_text)
    cho câu hỏi thiếu phương tiện và/hoặc thiếu khung mức độ.
    """
    branches: List[Tuple[str, Optional[str], str]] = []
    tier_phrases = TIER_EXPANSION_KEYWORDS.get(routing_plan.broad_tier_type or "", [])

    if routing_plan.is_broad_vehicle:
        tier_suffix = f" ({'; '.join(tier_phrases)})" if tier_phrases else ""
        for v_scope in routing_plan.broad_vehicle_scopes:
            v_label = VEHICLE_QUERY_LABELS.get(v_scope, v_scope)
            q_text = f"{v_label}: {legal_query}{tier_suffix}".strip()
            branches.append((f"broad_vehicle_{v_scope}", v_scope, q_text))
        return branches

    if routing_plan.is_broad_tier and tier_phrases:
        v_scope = routing_plan.vehicle_scopes[0] if routing_plan.vehicle_scopes else None
        v_label = VEHICLE_QUERY_LABELS.get(v_scope, "") if v_scope else ""
        for idx, phrase in enumerate(tier_phrases, 1):
            prefix = f"{v_label} " if v_label else ""
            q_text = f"{prefix}{legal_query} — mức {phrase}".strip()
            branches.append((f"broad_tier_{idx}", v_scope, q_text))

    return branches


def build_query_routing_plan(query: str) -> QueryRoutingPlan:
    """Tạo kế hoạch định tuyến hoàn chỉnh cho một truy vấn pháp luật."""
    norm_q = _norm(query)
    vehicles = detect_vehicle_scopes(norm_q)
    topics = detect_topic_groups(norm_q)
    sub_queries = decompose_multi_intent_query(norm_q, vehicles)
    broad_tier_type = detect_broad_tier(norm_q)
    is_broad_tier = broad_tier_type is not None

    # Bung rộng theo từng loại xe khi câu hỏi KHÔNG chỉ định phương tiện, KHÔNG trích đích danh số Điều,
    # nhưng có dấu hiệu hỏi về xử phạt / hành vi vi phạm giao thông
    is_broad_vehicle = (
        not vehicles
        and not RE_EXPLICIT_ARTICLE.search(norm_q)
        and (
            bool(RE_PENALTY_OR_VIOLATION.search(norm_q))
            or is_broad_tier
        )
        and (
            "01_quy_tac_va_xu_phat" in topics
            or "02_ha_tang_va_van_tai" in topics
            or "04_dao_tao_sat_hach_gplx" in topics
            or bool(RE_PENALTY_OR_VIOLATION.search(norm_q))
        )
    )

    broad_vehicle_scopes = (
        select_broad_vehicle_scopes(norm_q, broad_tier_type) if is_broad_vehicle else []
    )

    return QueryRoutingPlan(
        original_query=norm_q,
        vehicle_scopes=vehicles,
        topic_groups=topics,
        sub_queries=sub_queries,
        is_multi_intent=len(sub_queries) > 1,
        is_broad_vehicle=is_broad_vehicle,
        is_broad_tier=is_broad_tier,
        broad_tier_type=broad_tier_type,
        broad_vehicle_scopes=broad_vehicle_scopes,
    )