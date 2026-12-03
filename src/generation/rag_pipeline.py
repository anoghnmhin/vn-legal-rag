import json
import time
from typing import Any, Dict, Optional

from google import genai
from google.genai import errors, types

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.retrieval.hybrid_retriever import LegalHybridRetriever

REWRITE_SYSTEM_PROMPT = """Bạn là chuyên gia phân tích câu hỏi pháp luật giao thông đường bộ Việt Nam (Luật 36/2024/QH15, Luật 118/2025/QH15, Nghị định 168/2024/NĐ-CP, Nghị định 238/2026/NĐ-CP và các Thông tư 38/2024/TT-BGTVT, 73/2024/TT-BCA, 79/2024/TT-BCA, 13/2025/TT-BCA, 51/2025/TT-BCA, 108/2026/TT-BCA).
Nhiệm vụ: Chuyển đổi câu hỏi đời thường của người dân thành truy vấn tìm kiếm chuẩn thuật ngữ pháp lý để hệ thống RAG truy xuất chính xác điều luật.

Quy tắc ánh xạ thuật ngữ bắt buộc:
- "xe máy" -> "xe mô tô, xe gắn máy" (KHÔNG dùng "xe máy chuyên dùng" trừ khi người dùng hỏi rõ máy xúc/máy ủi/xe lu).
- "xe dưới 50 cm3", "xe 50cc" -> "xe gắn máy" (quy định độ tuổi điều khiển xe gắn máy nằm ở Điều 59 Luật 36/2024/QH15).
- "ô tô", "xe hơi" -> "xe ô tô và các loại xe tương tự xe ô tô".
- "vượt đèn đỏ / đèn vàng" -> "không chấp hành hiệu lệnh của đèn tín hiệu giao thông".
- "bằng lái" -> "giấy phép lái xe".
- Nếu câu hỏi có tình tiết "gây tai nạn giao thông", BẮT BUỘC phải giữ nguyên cụm từ "gây tai nạn giao thông" trong cả legal_query và keywords.
- Khi người dùng nêu một con số cụ thể về nồng độ cồn, ánh xạ sang đúng khoảng luật định:
  + Khí thở <= 0,25 mg/l -> "chưa vượt quá 0,25 miligam/1 lít khí thở".
  + Khí thở > 0,25 đến 0,4 mg/l -> "vượt quá 0,25 miligam đến 0,4 miligam/1 lít khí thở".
  + Khí thở > 0,4 mg/l -> "vượt quá 0,4 miligam/1 lít khí thở".

Trả về DUY NHẤT một đối tượng JSON hợp lệ theo định dạng:
{
  "legal_query": "Câu truy vấn đã chuẩn hóa thuật ngữ pháp lý, đầy đủ loại phương tiện và hành vi",
  "keywords": ["từ khóa pháp lý 1", "từ khóa pháp lý 2", "số điều/văn bản nếu có"]
}"""

ANSWER_SYSTEM_PROMPT = """Bạn là Trợ lý Pháp lý AI chuyên sâu về Luật Giao thông đường bộ Việt Nam.
Bạn CHỈ ĐƯỢC PHÉP trả lời dựa trên phần [CĂN CỨ PHÁP LÝ TRUY XUẤT ĐƯỢC] cung cấp dưới đây.

NGUYÊN TẮC BẮT BUỘC:
1. TRÍCH DẪN ĐẦY ĐỦ CẤP BẬC: Mọi kết luận về mức phạt tiền, số điểm GPLX bị trừ hoặc quy định áp dụng BẮT BUỘC phải ghi đầy đủ cả 4 cấp (nếu có): [Điểm ..., Khoản ..., Điều ..., Văn bản số ...]. Tuyệt đối không bỏ sót chữ "Điều ...".
2. ĐỐI CHIẾU TÌNH TIẾT TĂNG NẶNG & KHOẢNG SỐ HỌC: Kiểm tra kỹ xem câu hỏi có tình tiết "gây tai nạn giao thông" hay không (mức phạt gây tai nạn nằm ở khoản riêng, cao hơn nhiều so với vi phạm thông thường) và đối chiếu đúng khoảng số học (tốc độ, nồng độ cồn).
3. KIỂM TRA KỸ KHỐI TRỪ ĐIỂM GPLX: Luôn đọc kỹ phần [QUY ĐỊNH XỬ PHẠT BỔ SUNG & TRỪ ĐIỂM GPLX CÙNG ĐIỀU] ở cuối nguồn truy xuất, dò từng mục cách nhau bằng dấu chấm phẩy (;) để nêu chính xác số điểm bị trừ.
4. PHÂN BIỆT ĐÚNG LOẠI PHƯƠNG TIỆN: Kiểm tra kỹ tiêu đề Điều (xe ô tô ở Điều 6 khác xe mô tô/xe gắn máy ở Điều 7 và khác xe máy chuyên dùng ở Điều 8).
5. CHỐNG BỊA ĐẶT: Chỉ trả lời "Cơ sở dữ liệu pháp luật hiện tại chưa có quy định cụ thể để kết luận về vấn đề này." khi câu hỏi nằm ngoài phạm vi giao thông đường bộ hoặc không có căn cứ nào liên quan trong ngữ cảnh.
6. TRÌNH BÀY RÕ RÀNG: Tách bạch thành các ý ngắn gọn:
   - Mức phạt tiền chính (hoặc nội dung quy định chính)
   - Hình thức xử phạt bổ sung & Trừ điểm GPLX (nếu có)
   - Căn cứ pháp lý áp dụng"""


class VNLegalRAGPipeline:
    def __init__(self, retriever: Optional[LegalHybridRetriever] = None):
        if not GEMINI_API_KEY:
            raise ValueError("Chưa cấu hình GEMINI_API_KEY trong file .env!")
        self.retriever = retriever or LegalHybridRetriever(load_reranker=True)
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = GEMINI_MODEL

    def _generate_with_retry(self, contents: str, config: types.GenerateContentConfig, max_retries: int = 2):
        """Tự động chờ và gọi lại nếu chạm giới hạn 15 RPM của Gemini Free Tier (lỗi 429)."""
        for attempt in range(max_retries + 1):
            try:
                return self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except errors.ClientError as e:
                if "429" in str(e) and attempt < max_retries:
                    print("    [Rate Limit 429] Đang tạm nghỉ 35s để hồi quota Free Tier...")
                    time.sleep(35)
                    continue
                raise

    def rewrite_query(self, user_query: str) -> Dict[str, Any]:
        """Chuyển câu hỏi đời thường sang thuật ngữ pháp lý."""
        try:
            resp = self._generate_with_retry(
                contents=f"Câu hỏi người dùng: {user_query}",
                config=types.GenerateContentConfig(
                    system_instruction=REWRITE_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(resp.text)
            legal_query = data.get("legal_query", "").strip() or user_query
            keywords = data.get("keywords", [])
            return {"legal_query": legal_query, "keywords": keywords}
        except Exception:
            return {"legal_query": user_query, "keywords": []}

    def ask(
        self,
        user_query: str,
        top_k: int = 4,
        use_query_rewrite: bool = True,
    ) -> Dict[str, Any]:
        t_start = time.time()

        t_rw = time.time()
        if use_query_rewrite:
            rw_info = self.rewrite_query(user_query)
            search_query = f"{rw_info['legal_query']} {' '.join(rw_info['keywords'])}".strip()
        else:
            rw_info = {"legal_query": user_query, "keywords": []}
            search_query = user_query
        rewrite_ms = (time.time() - t_rw) * 1000

        t_ret = time.time()
        sources = self.retriever.search(
            query=search_query,
            top_k=top_k,
            domain="giao_thong",
            only_valid=True,
            candidate_pool=40,
            expand_parent=True,
        )
        retrieval_ms = (time.time() - t_ret) * 1000

        if not sources or sources[0]["rerank_score"] < 0.002:
            return {
                "question": user_query,
                "rewritten_query": rw_info["legal_query"],
                "answer": "Cơ sở dữ liệu pháp luật hiện tại chưa có quy định cụ thể để kết luận về vấn đề này.",
                "sources": sources,
                "latency_ms": {
                    "rewrite": round(rewrite_ms),
                    "retrieval": round(retrieval_ms),
                    "generation": 0,
                    "total": round((time.time() - t_start) * 1000),
                },
            }

        context_blocks = []
        for idx, src in enumerate(sources, 1):
            context_blocks.append(
                f"--- NGUỒN [{idx}] ({src['citation']} | Score: {src['rerank_score']}) ---\n"
                f"{src['context_text']}"
            )
        context_str = "\n\n".join(context_blocks)

        user_prompt = (
            f"[CĂN CỨ PHÁP LÝ TRUY XUẤT ĐƯỢC]:\n{context_str}\n\n"
            f"[CÂU HỎI CỦA NGƯỜI DÙNG]:\n{user_query}\n"
            f"(Truy vấn pháp lý đã chuẩn hóa: {rw_info['legal_query']})"
        )

        t_gen = time.time()
        gen_resp = self._generate_with_retry(
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=ANSWER_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
        generation_ms = (time.time() - t_gen) * 1000

        return {
            "question": user_query,
            "rewritten_query": rw_info["legal_query"],
            "answer": gen_resp.text,
            "sources": sources,
            "latency_ms": {
                "rewrite": round(rewrite_ms),
                "retrieval": round(retrieval_ms),
                "generation": round(generation_ms),
                "total": round((time.time() - t_start) * 1000),
            },
        }