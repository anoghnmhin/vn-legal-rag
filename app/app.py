import json
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

_HERE = Path(__file__).resolve().parent
ROOT_DIR = _HERE.parent if _HERE.name == "app" else _HERE
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    ENABLE_DUAL_QUERY,
    ENABLE_RESPONSE_CACHE,
    ENABLE_VERIFIER,
    GEMINI_MODEL,
    OOS_RERANK_THRESHOLD,
    RAG_TRACE_LOG_FILE,
)
from src.generation.conversation import ConversationalLegalAssistant

st.set_page_config(
    page_title="VN-Legal-RAG | Trợ lý Pháp luật Giao thông Đường bộ",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Đang khởi tạo mô hình Embedding, Qdrant, BM25 và CrossEncoder Reranker...")
def load_assistant() -> ConversationalLegalAssistant:
    return ConversationalLegalAssistant()


def format_vnd(val: Any) -> str:
    if val is None:
        return "—"
    try:
        return f"{int(val):,}".replace(",", ".") + " đ"
    except (ValueError, TypeError):
        return str(val)


def render_verification_badge(result: Dict[str, Any]) -> None:
    refused = result.get("refused", False)
    reason = result.get("refusal_reason")
    ver = result.get("verification") or {}
    as_of = result.get("as_of_date") or "Hiện hành (mới nhất)"
    as_of_src = result.get("as_of_source", "latest")
    cache_hit = bool(result.get("cache_hit", False))

    col1, col2 = st.columns([2, 1])
    with col1:
        if cache_hit:
            saved = (result.get("cache_meta") or {}).get("saved_tokens", 0)
            hits = (result.get("cache_meta") or {}).get("hit_count", 1)
            st.success(f"⚡ **Phản hồi từ SQLite Cache** (Lượt dùng lại #{hits} · Tiết kiệm **{saved}** token API)")

        if refused:
            if reason == "prompt_injection":
                st.error("🛡️ **Đã chặn yêu cầu không hợp lệ (Prompt Injection)**")
            elif reason == "verification_failed":
                st.warning("⚠️ **Cảnh báo kiểm chứng:** Hệ thống chưa xác minh được 100% số liệu, vui lòng đối chiếu nguyên văn bên dưới.")
            else:
                st.info("🚫 **Ngoài phạm vi dữ liệu (Out-of-Scope):** Không đủ căn cứ pháp lý để kết luận.")
        elif not cache_hit:
            if ver.get("passed", True):
                retries = ver.get("retries_used", 0)
                retry_note = f" (tự sửa sau {retries} vòng)" if retries else " (ngay lần đầu)"
                st.success(f"✅ **Đã kiểm chứng trích dẫn & số liệu{retry_note}**")
            else:
                st.warning("⚠️ **Chưa bật hậu kiểm Verifier**")

    with col2:
        src_label = {
            "explicit": "Chọn thủ công",
            "inferred_from_query": "Nhận diện từ câu hỏi",
            "latest": "Mặc định hiện hành",
        }.get(as_of_src, as_of_src)
        st.info(f"📅 **Mốc hiệu lực:** `{as_of}` ({src_label})")


def render_penalty_metrics(structured: Optional[Dict[str, Any]]) -> None:
    if not structured or not isinstance(structured, dict):
        return
    p = structured.get("penalty_summary")
    if not isinstance(p, dict):
        return

    f_min = p.get("fine_min_vnd")
    f_max = p.get("fine_max_vnd")
    pts = p.get("points_deducted")
    susp = p.get("license_suspension_months")

    if all(v is None for v in (f_min, f_max, pts, susp)):
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Phạt tối thiểu", format_vnd(f_min))
    c2.metric("Phạt tối đa", format_vnd(f_max))
    c3.metric("Trừ điểm GPLX", f"{pts} điểm" if pts is not None else "Không")
    c4.metric("Tước GPLX", f"{susp} tháng" if susp is not None else "Không")


def render_breakdown_table(structured: Optional[Dict[str, Any]]) -> None:
    if not structured or not isinstance(structured, dict):
        return
    items = structured.get("breakdown_items")
    if not isinstance(items, list) or not items:
        return

    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject") or "").strip()
        fine = str(item.get("fine_range") or "").strip()
        if not subject and not fine:
            continue
        rows.append({
            "Phương tiện / Đối tượng": subject or "—",
            "Tình huống / Phân mức": str(item.get("condition") or "—").strip(),
            "Mức phạt tiền": fine or "—",
            "Trừ điểm / Tước GPLX": str(item.get("license_penalty") or "Không").strip(),
            "Căn cứ pháp lý": str(item.get("citation") or "—").strip(),
        })

    if rows:
        st.markdown("#### 📊 Bảng tổng hợp theo từng nhóm phương tiện / phân mức")
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_citations_and_sources(result: Dict[str, Any], key_prefix: str = "main") -> None:
    structured = result.get("structured_answer") or {}
    citations = structured.get("citations") or []
    sources = result.get("sources") or []

    if citations:
        st.markdown("#### 📌 Trích dẫn nguyên văn đã kiểm chứng")
        for idx, cit in enumerate(citations, 1):
            if not isinstance(cit, dict):
                continue
            parts = []
            if cit.get("diem"):
                parts.append(f"Điểm {cit['diem']}")
            if cit.get("khoan"):
                parts.append(f"Khoản {cit['khoan']}")
            if cit.get("dieu"):
                parts.append(f"Điều {cit['dieu']}")
            if cit.get("doc_id"):
                parts.append(str(cit["doc_id"]))
            header = ", ".join(parts) if parts else f"Căn cứ #{idx}"
            quote = cit.get("exact_quote", "").strip()
            st.markdown(f"- **{header}**")
            if quote:
                st.caption(f"“{quote}”")

    if sources:
        with st.expander(f"📚 Xem chi tiết {len(sources)} nguồn văn bản truy xuất được", expanded=False):
            for i, src in enumerate(sources, 1):
                if src.get("is_cross_ref"):
                    badge = "🔗 Dẫn chiếu liên quan"
                elif src.get("is_injected_amendment") or src.get("amends_doc_id"):
                    badge = "🔄 Văn bản sửa đổi/bổ sung"
                else:
                    badge = "📄 Văn bản gốc"
                eff = src.get("effective_date") or "N/A"
                score = src.get("rerank_score", 0.0)
                via = ", ".join(src.get("matched_via", [])) or "hybrid"
                st.markdown(
                    f"**[{i}] {src.get('citation', 'N/A')}** — `{badge}` | "
                    f"Hiệu lực: `{eff}` | Rerank: `{score:.4f}` | Kênh: `{via}`"
                )
                st.text_area(
                    label=f"Nội dung nguồn {i}",
                    value=src.get("context_text", ""),
                    height=150,
                    key=f"{key_prefix}_src_{i}_{hash(src.get('chunk_id', i))}",
                    label_visibility="collapsed",
                )


def render_telemetry(result: Dict[str, Any]) -> None:
    lat = result.get("latency_ms") or {}
    tok = result.get("token_usage") or {}
    rw_q = result.get("rewritten_query", "")
    routing = result.get("routing") or {}

    v_scopes = routing.get("vehicle_scopes") or []
    t_groups = routing.get("topic_groups") or []
    is_multi = bool(routing.get("is_multi_intent", False))
    is_broad_v = bool(routing.get("is_broad_vehicle", False))
    is_broad_t = bool(routing.get("is_broad_tier", False))

    if v_scopes or t_groups or is_multi or is_broad_v or is_broad_t:
        v_text = (
            f"tổng hợp ({len(routing.get('broad_vehicle_scopes', []))} nhóm)"
            if is_broad_v
            else (", ".join(v_scopes) if v_scopes else "chung")
        )
        t_text = ", ".join(t_groups) if t_groups else "tự động"
        extras = []
        if is_multi:
            extras.append(f"Đa tình tiết: **Có** ({len(routing.get('sub_queries', [])) - 1} nhánh con)")
        if is_broad_t:
            extras.append(f"Mở rộng đủ phân mức: **{routing.get('broad_tier_type')}**")
        extra_str = (" · " + " · ".join(extras)) if extras else ""
        st.caption(f"🧭 Định tuyến ngữ cảnh: Phương tiện `{v_text}` · Chuyên đề `{t_text}`{extra_str}")

    st.caption(
        f"⏱️ Độ trễ tổng: **{lat.get('total', 0)} ms** "
        f"(Rewrite: {lat.get('rewrite', 0)} ms · Retrieval: {lat.get('retrieval', 0)} ms · "
        f"LLM: {lat.get('generation', 0)} ms · Verifier: {lat.get('verification', 0)} ms) | "
        f"🪙 Token: **{tok.get('total_tokens', 0)}** "
        f"(Prompt: {tok.get('prompt_tokens', 0)}, Output: {tok.get('candidates_tokens', 0)})"
    )
    if rw_q and rw_q != result.get("resolved_question", result.get("question")):
        st.caption(f"🔎 Truy vấn pháp lý chuẩn hóa: *{rw_q}*")


def load_recent_traces(limit: int = 50) -> List[Dict[str, Any]]:
    log_path = Path(RAG_TRACE_LOG_FILE)
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    records: List[Dict[str, Any]] = []
    for line in reversed(lines[-limit:]):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def main() -> None:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())

    st.title("⚖️ Hệ thống Hỏi - Đáp Pháp luật Giao thông Đường bộ Việt Nam")
    st.caption(
        f"Kiến trúc Hybrid RAG (Qdrant + BM25s + CrossEncoder) · Hội thoại Đa lượt & Tổng hợp Đa phương tiện · Model: `{GEMINI_MODEL}`"
    )

    try:
        assistant = load_assistant()
        pipeline = assistant.pipeline
    except Exception as exc:
        st.error(f"Không thể khởi tạo pipeline: {exc}")
        st.stop()

    with st.sidebar:
        st.header("⚙️ Cấu hình Pipeline")
        top_k = st.slider("Số nguồn truy xuất chính (top_k)", min_value=3, max_value=10, value=6)
        oos_threshold = st.number_input(
            "Ngưỡng từ chối ngoài phạm vi (OOS Threshold)",
            min_value=0.0,
            max_value=1.0,
            value=float(OOS_RERANK_THRESHOLD),
            step=0.0005,
            format="%.4f",
        )
        use_multiturn = st.toggle("Hội thoại đa lượt (Nhớ ngữ cảnh trước)", value=True)
        use_rewrite = st.toggle("Chuẩn hóa thuật ngữ pháp lý (Query Rewrite)", value=True)
        use_dual = st.toggle("Truy xuất kép & Đa tình tiết", value=bool(ENABLE_DUAL_QUERY))
        use_verifier = st.toggle("Hậu kiểm trích dẫn & số liệu (Verifier)", value=bool(ENABLE_VERIFIER))
        use_cache = st.toggle("Bộ nhớ đệm phản hồi (SQLite Cache)", value=bool(ENABLE_RESPONSE_CACHE))

        st.divider()
        st.markdown("**Kho văn bản hiện có (27 tài liệu · 6 chuyên đề):**")
        st.markdown(
            "- **Quy tắc & Xử phạt:** Luật 36/2024, Luật 118/2025, NĐ 168/2024, NĐ 238/2026\n"
            "- **Hạ tầng & Vận tải:** Luật Đường bộ 35/2024, TT 38/2024/TT-BGTVT\n"
            "- **Báo hiệu đường bộ:** QCVN 41:2024/BGTVT (TT 51/2024)\n"
            "- **Đào tạo & GPLX:** NĐ 94/2026, TT 105/2026/TT-BCA, TT 65/2024\n"
            "- **Đăng kiểm & Bảo hiểm:** NĐ 89/2026, NĐ 220/2026, TT 22/2026/TT-BXD\n"
            "- **Tuần tra & Đăng ký xe:** TT 73/2024, TT 79/2024, TT 13/2025, TT 51/2025, TT 108/2026/TT-BCA & Phụ lục"
        )
        if st.button("🗑️ Xóa lịch sử hội thoại phiên này", use_container_width=True):
            assistant.clear_session(st.session_state["session_id"])
            st.session_state["session_id"] = str(uuid.uuid4())
            st.session_state["chat_history"] = []
            st.rerun()
        st.caption(f"Mã phiên hội thoại: `{st.session_state['session_id'][:8]}`")

    tab_qa, tab_compare, tab_monitor = st.tabs([
        "💬 Tra cứu Pháp lý",
        "⏳ Đối chiếu Trước vs. Sau Sửa đổi",
        "📊 Nhật ký & Giám sát Vận hành",
    ])

    # =========================================================================
    # TAB 1: TRA CỨU PHÁP LÝ & HỘI THOẠI ĐA LƯỢT
    # =========================================================================
    with tab_qa:
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []
        if "draft_query" not in st.session_state:
            st.session_state["draft_query"] = ""

        sample_questions = [
            "Vượt đèn đỏ bị phạt bao nhiêu?",
            "Tôi bị phạt nồng độ cồn thì mức phạt thế nào?",
            "Đi xe máy vừa vượt đèn đỏ vừa không đội mũ bảo hiểm bị phạt bao nhiêu tiền và trừ mấy điểm?",
            "Chu kỳ kiểm định lần đầu đối với xe ô tô chở người đến 8 chỗ không kinh doanh vận tải theo NĐ 89/2026 là bao lâu?",
            "Thủ tục sang tên sổ đỏ đất thổ cư mất bao nhiêu tiền thuế?",
        ]

        st.markdown("**Câu hỏi gợi ý nhanh:**")
        sample_cols = st.columns(len(sample_questions))
        for idx, q_sample in enumerate(sample_questions):
            short_label = q_sample[:38] + "..." if len(q_sample) > 38 else q_sample
            if sample_cols[idx].button(short_label, key=f"sample_btn_{idx}", help=q_sample, use_container_width=True):
                st.session_state["draft_query"] = q_sample

        col_date_mode, col_date_pick = st.columns([2, 1])
        with col_date_mode:
            date_mode = st.radio(
                "Chế độ mốc thời gian hiệu lực (`as_of_date`):",
                options=["Tự động (theo ngày trong câu hỏi hoặc hiện hành)", "Chọn ngày xảy ra vi phạm / tra cứu cụ thể"],
                horizontal=True,
            )
        with col_date_pick:
            selected_date: Optional[str] = None
            if date_mode.startswith("Chọn ngày"):
                picked = st.date_input("Ngày tra cứu", value=date(2026, 9, 1))
                selected_date = picked.strftime("%Y-%m-%d")

        with st.form("legal_qa_form", clear_on_submit=False):
            user_input = st.text_area(
                "Nhập tình huống hoặc câu hỏi pháp luật giao thông (có thể hỏi nối tiếp lượt trước):",
                value=st.session_state["draft_query"],
                height=90,
                placeholder="Ví dụ: Vượt đèn đỏ bị phạt bao nhiêu? hoặc Tôi bị phạt nồng độ cồn thì mức phạt thế nào?",
            )
            submitted = st.form_submit_button("🔍 Tra cứu & Kiểm chứng", type="primary")

        if submitted and user_input.strip():
            st.session_state["draft_query"] = user_input.strip()
            with st.spinner("Đang truy xuất căn cứ pháp lý và hậu kiểm số liệu..."):
                res = assistant.chat(
                    user_query=user_input.strip(),
                    session_id=st.session_state["session_id"],
                    use_history=use_multiturn,
                    top_k=top_k,
                    use_query_rewrite=use_rewrite,
                    use_dual_query=use_dual,
                    use_verifier=use_verifier,
                    oos_threshold=oos_threshold,
                    as_of_date=selected_date,
                    auto_extract_date=(selected_date is None),
                    use_cache=use_cache,
                    log_trace=True,
                )
            st.session_state["chat_history"].insert(0, res)

        for hist_idx, item in enumerate(st.session_state["chat_history"]):
            with st.container(border=True):
                st.markdown(f"### 🗣️ {item.get('question', '')}")
                resolved_q = item.get("resolved_question")
                if item.get("is_followup") and resolved_q and resolved_q != item.get("question"):
                    st.caption(f"🔄 Đã bổ sung ngữ cảnh từ lượt trước: **{resolved_q}**")
                render_verification_badge(item)
                render_penalty_metrics(item.get("structured_answer"))
                render_breakdown_table(item.get("structured_answer"))
                st.markdown(item.get("answer", ""))
                render_citations_and_sources(item, key_prefix=f"hist_{hist_idx}")
                render_telemetry(item)

    # =========================================================================
    # TAB 2: ĐỐI CHIẾU TRƯỚC VS. SAU SỬA ĐỔI
    # =========================================================================
    with tab_compare:
        st.markdown("So sánh quy định pháp luật áp dụng cho **cùng một hành vi/tình huống** tại hai mốc thời gian khác nhau.")

        presets = {
            "Nghị định 168/2024 vs. Nghị định 238/2026 (Chở hàng vượt chiều dài xe tải)": (
                "Người điều khiển xe ô tô tải chở hàng vượt phía trước hoặc phía sau thùng xe vượt quá bao nhiêu phần trăm chiều dài toàn bộ của xe thì bị xử phạt?",
                date(2026, 5, 1),
                date(2026, 9, 1),
            ),
            "Luật 36/2024 vs. Luật 118/2025 (Thẩm quyền quy định xe năng lượng xanh)": (
                "Cơ quan nào có thẩm quyền quy định dấu hiệu nhận biết xe cơ giới sử dụng năng lượng sạch, năng lượng xanh, thân thiện môi trường theo khoản 6 Điều 34 Luật Trật tự, an toàn giao thông đường bộ?",
                date(2026, 6, 15),
                date(2026, 8, 1),
            ),
            "Thông tư 79/2024 vs. Thông tư 51/2025 (Thẩm quyền đăng ký xe của Công an cấp xã)": (
                "Công an cấp xã có thẩm quyền đăng ký những loại xe nào theo quy định?",
                date(2025, 6, 1),
                date(2025, 8, 1),
            ),
        }

        chosen_preset = st.selectbox("Chọn kịch bản mẫu (hoặc tự nhập bên dưới):", list(presets.keys()))
        preset_q, preset_before, preset_after = presets[chosen_preset]

        with st.form("temporal_diff_form"):
            cmp_query = st.text_area("Câu hỏi đối chiếu:", value=preset_q, height=80)
            c_before, c_after = st.columns(2)
            with c_before:
                date_before = st.date_input("Mốc A (Trước sửa đổi)", value=preset_before, key="cmp_date_a")
            with c_after:
                date_after = st.date_input("Mốc B (Sau sửa đổi)", value=preset_after, key="cmp_date_b")
            run_cmp = st.form_submit_button("⚖️ Chạy đối chiếu song song 2 mốc", type="primary")

        if run_cmp and cmp_query.strip():
            d_a = date_before.strftime("%Y-%m-%d")
            d_b = date_after.strftime("%Y-%m-%d")
            with st.spinner(f"Đang tra cứu song song mốc {d_a} và mốc {d_b}..."):
                res_a = pipeline.ask(
                    user_query=cmp_query.strip(),
                    top_k=top_k,
                    use_query_rewrite=use_rewrite,
                    use_dual_query=use_dual,
                    use_verifier=use_verifier,
                    oos_threshold=oos_threshold,
                    as_of_date=d_a,
                    auto_extract_date=False,
                    use_cache=use_cache,
                    log_trace=True,
                )
                res_b = pipeline.ask(
                    user_query=cmp_query.strip(),
                    top_k=top_k,
                    use_query_rewrite=use_rewrite,
                    use_dual_query=use_dual,
                    use_verifier=use_verifier,
                    oos_threshold=oos_threshold,
                    as_of_date=d_b,
                    auto_extract_date=False,
                    use_cache=use_cache,
                    log_trace=True,
                )

            col_left, col_right = st.columns(2)
            with col_left:
                with st.container(border=True):
                    st.subheader(f"📌 Mốc A: `{d_a}`")
                    render_verification_badge(res_a)
                    render_penalty_metrics(res_a.get("structured_answer"))
                    render_breakdown_table(res_a.get("structured_answer"))
                    st.markdown(res_a.get("answer", ""))
                    render_citations_and_sources(res_a, key_prefix="cmp_a")
                    render_telemetry(res_a)

            with col_right:
                with st.container(border=True):
                    st.subheader(f"🆕 Mốc B: `{d_b}`")
                    render_verification_badge(res_b)
                    render_penalty_metrics(res_b.get("structured_answer"))
                    render_breakdown_table(res_b.get("structured_answer"))
                    st.markdown(res_b.get("answer", ""))
                    render_citations_and_sources(res_b, key_prefix="cmp_b")
                    render_telemetry(res_b)

    # =========================================================================
    # TAB 3: GIÁM SÁT CACHE & TRACE LOG
    # =========================================================================
    with tab_monitor:
        st.subheader("⚡ Hiệu năng SQLite Response Cache")
        c_stats = pipeline.cache.get_stats()
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Bản ghi đã lưu", c_stats["total_entries"])
        cm2.metric("Tổng lượt Cache Hit", c_stats["total_hits"])
        cm3.metric("Token API tiết kiệm", f"{c_stats['total_saved_tokens']:,}")
        cm4.metric("Dung lượng DB", f"{c_stats['db_size_kb']} KB")

        btn_c1, btn_c2 = st.columns(2)
        if btn_c1.button("🧹 Xóa bản ghi hết hạn (TTL)", use_container_width=True):
            removed = pipeline.cache.clear_expired()
            st.toast(f"Đã dọn {removed} bản ghi hết hạn.")
            st.rerun()
        if btn_c2.button("🗑️ Xóa toàn bộ Response Cache", use_container_width=True):
            removed = pipeline.cache.clear_all()
            st.toast(f"Đã xóa {removed} bản ghi cache.")
            st.rerun()

        st.divider()
        st.subheader("📋 Nhật ký truy vấn (Trace Log)")
        st.markdown(f"Nguồn dữ liệu log: `{RAG_TRACE_LOG_FILE}`")
        if st.button("🔄 Làm mới dữ liệu log"):
            st.rerun()

        traces = load_recent_traces(limit=50)
        if not traces:
            st.info("Chưa có dữ liệu trong file trace log.")
        else:
            total_n = len(traces)
            refused_n = sum(1 for t in traces if t.get("refused"))
            ver_pass_n = sum(1 for t in traces if (t.get("verification") or {}).get("passed"))
            latencies = sorted(
                int((t.get("latency_ms") or {}).get("total", 0))
                for t in traces
                if (t.get("latency_ms") or {}).get("total") is not None
            )
            p50_lat = latencies[len(latencies) // 2] if latencies else 0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Số lượt truy vấn gần nhất", total_n)
            m2.metric("Verifier Pass Rate", f"{(ver_pass_n / total_n) * 100:.1f}%")
            m3.metric("Tỷ lệ từ chối (OOS / An toàn)", f"{(refused_n / total_n) * 100:.1f}%")
            m4.metric("Độ trễ trung vị (P50)", f"{p50_lat} ms")

            table_rows = []
            for t in traces[:25]:
                top_src = (t.get("top_sources") or [{}])[0]
                routing_t = t.get("routing") or {}
                v_tag = (
                    "tổng hợp"
                    if routing_t.get("is_broad_vehicle")
                    else (", ".join(routing_t.get("vehicle_scopes") or []) or "chung")
                )
                table_rows.append({
                    "Thời điểm (UTC)": str(t.get("timestamp", ""))[:19],
                    "Câu hỏi": t.get("masked_question", "")[:65],
                    "Phương tiện": v_tag,
                    "Mốc ngày": t.get("as_of_date") or "Hiện hành",
                    "Cache": "⚡ Hit" if t.get("cache_hit") else "Miss",
                    "Nguồn Top-1": top_src.get("citation", "—"),
                    "Score": top_src.get("rerank_score", 0.0),
                    "Từ chối": "Có" if t.get("refused") else "Không",
                    "Verifier": "Đạt" if (t.get("verification") or {}).get("passed") else "Trượt",
                    "Độ trễ (ms)": (t.get("latency_ms") or {}).get("total", 0),
                })
            st.dataframe(table_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()