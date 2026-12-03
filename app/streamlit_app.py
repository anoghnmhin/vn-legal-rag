import sys
from pathlib import Path

import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import EMBEDDING_MODEL, GEMINI_MODEL, RERANKER_MODEL
from src.generation.rag_pipeline import VNLegalRAGPipeline

st.set_page_config(
    page_title="Trợ lý Pháp lý Giao thông Đường bộ VN",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Đang nạp mô hình Embedding & Reranker lên GPU...")
def load_rag_pipeline() -> VNLegalRAGPipeline:
    return VNLegalRAGPipeline()


SAMPLE_QUESTIONS = [
    "Đi xe máy vượt đèn đỏ bị phạt bao nhiêu tiền và trừ mấy điểm bằng lái?",
    "Lái xe ô tô mà trong hơi thở có nồng độ cồn 0,3 miligam/1 lít khí thở thì bị phạt sao?",
    "Giấy phép lái xe hạng B được điều khiển những loại xe nào?",
    "Quy định mới về phương tiện giao thông thông minh theo Luật 118/2025 là gì?",
    "Tốc độ tối đa cho phép của xe ô tô con trên đường đôi ngoài khu vực đông dân cư là bao nhiêu?",
    "Thủ tục cấp đổi chứng nhận đăng ký xe, biển số xe được quy định như thế nào?",
    "Thủ tục sang tên sổ đỏ đất thổ cư năm 2026 mất bao nhiêu tiền thuế?",
]


def render_sources_and_metrics(msg: dict):
    """Hiển thị thông số kỹ thuật và nguyên văn căn cứ pháp lý để đối chiếu."""
    latency = msg.get("latency_ms", {})
    rewritten = msg.get("rewritten_query", "")
    sources = msg.get("sources", [])

    if rewritten:
        st.caption(f"🔍 **Truy vấn pháp lý đã chuẩn hóa:** `{rewritten}`")

    if latency:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Chuẩn hóa câu hỏi", f"{latency.get('rewrite', 0)} ms")
        c2.metric("Truy xuất GPU", f"{latency.get('retrieval', 0)} ms")
        c3.metric("Tổng hợp LLM", f"{latency.get('generation', 0)} ms")
        c4.metric("Tổng thời gian", f"{latency.get('total', 0)} ms")

    if sources:
        with st.expander(f"📚 Xem {len(sources)} căn cứ pháp lý truy xuất được", expanded=False):
            for idx, src in enumerate(sources, 1):
                amend_badge = " 🆕 **[CÓ CẬP NHẬT SỬA ĐỔI]**" if src.get("has_amendment") else ""
                scope_label = "Toàn văn Điều" if src.get("context_scope") == "full_article" else "Khoản + Quy định bổ sung"
                st.markdown(
                    f"**[{idx}] {src['citation']}** — *{src.get('dieu_title', '')}*{amend_badge}  \n"
                    f"`Rerank Score: {src['rerank_score']}` | `Phạm vi: {scope_label}`"
                )
                st.text_area(
                    label=f"Nội dung nguồn {idx}",
                    value=src["context_text"],
                    height=180,
                    key=f"src_{msg.get('id', 0)}_{idx}",
                    label_visibility="collapsed",
                )


def main():
    # --- SIDEBAR ---
    with st.sidebar:
        st.title("⚖️ VN-Legal-RAG")
        st.caption("Hệ thống tra cứu Luật Giao thông đường bộ Việt Nam (Local-First Hybrid RAG)")

        st.subheader("⚙️ Cấu hình truy vấn")
        use_rewrite = st.toggle(
            "Chuẩn hóa thuật ngữ pháp lý (Query Rewriting)",
            value=True,
            help="Chuyển ngôn ngữ đời thường (xe máy, vượt đèn đỏ, bằng lái...) sang thuật ngữ luật chuẩn.",
        )
        top_k = st.slider("Số lượng căn cứ truy xuất (Top-K)", min_value=2, max_value=6, value=4)

        if st.button("🗑️ Xóa lịch sử hội thoại", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.subheader("💡 Câu hỏi mẫu kiểm thử")
        for idx, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q

        st.divider()
        st.subheader("📑 Cơ sở dữ liệu hiệu lực")
        st.markdown(
            "- **Luật 36/2024/QH15** (TTATGT đường bộ)\n"
            "- **Luật 118/2025/QH15** (Sửa đổi, bổ sung)\n"
            "- **Nghị định 168/2024/NĐ-CP** (Xử phạt VPHC)\n"
            "- **Nghị định 238/2026/NĐ-CP** (Sửa đổi NĐ 168)\n"
            "- **Thông tư 38/2024/TT-BGTVT** (Tốc độ & khoảng cách)\n"
            "- **Thông tư 73/2024/TT-BCA** (Tuần tra, kiểm soát CSGT)\n"
            "- **Thông tư 79/2024/TT-BCA** (Đăng ký, biển số xe)\n"
            "- **Thông tư 13/2025/TT-BCA** (Sửa đổi TT về TTATGT)\n"
            "- **Thông tư 51/2025/TT-BCA** (Sửa đổi TT 79/2024)\n"
            "- **Thông tư 108/2026/TT-BCA** (Quy định TTATGT đường bộ)"
        )

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        st.caption(
            f"**Phần cứng:** {gpu_name} (FP16)  \n"
            f"**Embedding:** `{EMBEDDING_MODEL.split('/')[-1]}`  \n"
            f"**Reranker:** `{RERANKER_MODEL.split('/')[-1]}`  \n"
            f"**LLM:** `{GEMINI_MODEL}`"
        )

    # --- MAIN CHAT AREA ---
    st.header("Trợ lý Tra cứu Pháp luật Giao thông Đường bộ")
    st.markdown(
        "Đặt câu hỏi về mức phạt vi phạm hành chính, trừ điểm giấy phép lái xe hoặc quy định giao thông đường bộ. "
        "Mọi câu trả lời đều được đối chiếu trực tiếp từ văn bản quy phạm pháp luật hiện hành."
    )

    try:
        rag = load_rag_pipeline()
    except Exception as e:
        st.error(f"Lỗi khởi tạo hệ thống: {e}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Hiển thị lịch sử tin nhắn
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources_and_metrics(msg)

    # Nhận câu hỏi từ ô nhập hoặc nút gợi ý bên sidebar
    user_input = st.chat_input("Nhập câu hỏi pháp luật giao thông của bạn...")
    if "pending_prompt" in st.session_state:
        user_input = st.session_state.pending_prompt
        del st.session_state.pending_prompt

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Đang tra cứu văn bản pháp luật và đối chiếu điều khoản..."):
                res = rag.ask(
                    user_query=user_input,
                    top_k=top_k,
                    use_query_rewrite=use_rewrite,
                )

            st.markdown(res["answer"])
            assistant_msg = {
                "id": len(st.session_state.messages),
                "role": "assistant",
                "content": res["answer"],
                "rewritten_query": res["rewritten_query"],
                "sources": res["sources"],
                "latency_ms": res["latency_ms"],
            }
            render_sources_and_metrics(assistant_msg)
            st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()