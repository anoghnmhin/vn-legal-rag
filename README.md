# ⚖️ VN-Legal-RAG: Hệ thống Tra cứu Pháp luật Giao thông Đường bộ Việt Nam

**VN-Legal-RAG** là hệ thống Hỏi – Đáp và Tra cứu Pháp luật Giao thông đường bộ Việt Nam được xây dựng theo kiến trúc **Local-First Hybrid RAG**. Toàn bộ quá trình phân tách văn bản, lập chỉ mục vector/từ khóa và xếp hạng lại (reranking) đều chạy trực tiếp trên GPU cục bộ (FP16), kết hợp với **Gemini 3.5 Flash Lite** để chuẩn hóa truy vấn và tổng hợp câu trả lời có trích dẫn chính xác đến từng Điểm, Khoản, Điều, Văn bản.

---

## 📑 1. Phạm vi Cơ sở dữ liệu Pháp lý (10 Văn bản)

Hệ thống quản lý đồng bộ **10 văn bản quy phạm pháp luật** (Luật, Nghị định, Thông tư) kèm cơ chế tự động liên kết quan hệ sửa đổi, bổ sung:

| STT | Số hiệu văn bản | Loại | Nội dung chính | Quan hệ sửa đổi (`amends_doc_id`) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **36/2024/QH15** | Luật | Luật Trật tự, an toàn giao thông đường bộ | Văn bản gốc |
| 2 | **118/2025/QH15** | Luật | Sửa đổi, bổ sung một số điều của 10 luật liên quan ANTT | Sửa đổi `LUAT_36_2024` |
| 3 | **168/2024/NĐ-CP** | Nghị định | Xử phạt VPHC về TTATGT đường bộ; trừ điểm, phục hồi điểm GPLX | Văn bản gốc |
| 4 | **238/2026/NĐ-CP** | Nghị định | Sửa đổi, bổ sung một số điều của Nghị định 168/2024/NĐ-CP | Sửa đổi `ND_168_2024` |
| 5 | **38/2024/TT-BGTVT** | Thông tư | Quy định về tốc độ và khoảng cách an toàn của xe cơ giới | Văn bản gốc |
| 6 | **73/2024/TT-BCA** | Thông tư | Công tác tuần tra, kiểm soát, xử lý vi phạm của CSGT | Văn bản gốc |
| 7 | **79/2024/TT-BCA** | Thông tư | Cấp, thu hồi chứng nhận đăng ký xe, biển số xe | Văn bản gốc |
| 8 | **13/2025/TT-BCA** | Thông tư | Sửa đổi, bổ sung các Thông tư về TTATGT đường bộ, sắt, thủy | Sửa đổi liên thông |
| 9 | **51/2025/TT-BCA** | Thông tư | Sửa đổi, bổ sung một số điều của Thông tư 79/2024/TT-BCA | Sửa đổi `TT_79_2024_BCA` |
| 10 | **108/2026/TT-BCA** | Thông tư | Quy định về trật tự, an toàn giao thông đường bộ | Văn bản gốc |

---

## 🧠 2. Kiến trúc & Kỹ thuật Cốt lõi (Advanced Legal RAG)

Để giải quyết các đặc thù khó của văn bản luật Việt Nam (điều luật dài, tách rời mức phạt tiền và mức trừ điểm GPLX, liên tục có văn bản sửa đổi), hệ thống áp dụng chuỗi kỹ thuật chuyên biệt:

1. **Legal-Aware Parsing & Hierarchical Chunking:**
   * Phân tách văn bản `.docx` theo cấu trúc phân cấp **Điều (Parent)** $\rightarrow$ **Khoản (Child Chunk)**, luôn bảo toàn tiêu đề Điều (`dieu_title`) chứa nhóm phương tiện/chủ thể áp dụng.
2. **Query Rewriting (Chuẩn hóa thuật ngữ pháp lý):**
   * Chuyển đổi ngôn ngữ đời thường sang thuật ngữ luật chuẩn (ví dụ: *"xe máy"* $\rightarrow$ *"xe mô tô, xe gắn máy"*; *"vượt đèn đỏ"* $\rightarrow$ *"không chấp hành hiệu lệnh của đèn tín hiệu giao thông"*; ánh xạ chính xác các khoảng nồng độ cồn `0,25 – 0,4 mg/l`).
3. **Hybrid Retrieval + RRF (Reciprocal Rank Fusion):**
   * Kết hợp tìm kiếm ngữ nghĩa (**Dense Vector** trên Qdrant Local) và tìm kiếm từ khóa chính xác (**Sparse BM25S** với bộ tách từ giữ nguyên cặp cấu trúc như `điều_7`, `khoản_13`), hợp nhất thứ hạng bằng công thức RRF.
4. **Direct Citation Lookup:**
   * Nhận diện truy vấn hỏi đích danh số `Điều` và số hiệu văn bản bằng Regex để ưu tiên trực tiếp các khoản thuộc Điều đó.
5. **Cross-Encoder Reranking (GPU FP16):**
   * Chấm điểm lại top ứng viên bằng mô hình Cross-Encoder chuyên biệt cho tiếng Việt để chọn ra các căn cứ liên quan nhất.
6. **Context Enrichment (Làm giàu ngữ cảnh tự động):**
   * **Parent-Child Expansion:** Mở rộng lấy toàn văn Điều nếu độ dài phù hợp.
   * **Tail-Clause Linking:** Tự động kéo các khoản quy định *hình thức xử phạt bổ sung (tước GPLX)* và *trừ điểm GPLX* ở cuối Điều đính kèm vào khoản phạt tiền.
   * **Automatic Amendment Tracking:** Tự động đối chiếu `amends_doc_id` và đính kèm khối `[CẬP NHẬT SỬA ĐỔI, BỔ SUNG MỚI NHẤT]` từ Luật 118/2025, NĐ 238/2026 hoặc TT 51/2025.
7. **Out-of-Scope Guardrail (Chống bịa đặt):**
   * Ngắt sớm trước bước gọi LLM nếu `rerank_score < 0.002`, từ chối an toàn các câu hỏi ngoài phạm vi giao thông đường bộ.

---

## 🛠️ 3. Mô hình & Công nghệ sử dụng (Tech Stack)

| Thành phần | Công nghệ / Mô hình | Vai trò |
| :--- | :--- | :--- |
| **Ngôn ngữ & Runtime** | Python 3.11, PyTorch (CUDA 12.4, FP16) | Chạy suy luận cục bộ tối ưu cho GPU (tương thích tốt 4GB VRAM) |
| **Embedding Model** | `AITeamVN/Vietnamese_Embedding` | Chuyển đổi văn bản luật tiếng Việt thành vector ngữ nghĩa |
| **Reranker Model** | `AITeamVN/Vietnamese_Reranker` | Cross-Encoder chấm điểm độ liên quan ngữ cảnh |
| **Vector Database** | Qdrant (Local Embedded Mode) | Lưu trữ và tìm kiếm Cosine Similarity không cần Docker/Server |
| **Sparse Search** | BM25S | Tìm kiếm từ khóa tốc độ cao với bộ tách từ pháp lý tiếng Việt |
| **LLM (Rewriting & Gen)** | Google Gemini (`gemini-3.5-flash-lite`) | Chuẩn hóa truy vấn (JSON mode) và sinh câu trả lời có trích dẫn |
| **Document Parsing** | `python-docx` | Đọc và trích xuất cấu trúc văn bản Word (`.docx`) |
| **Web Interface** | Streamlit | Giao diện tra cứu hội thoại, hiển thị độ trễ và nguyên văn điều luật |

---

## 📂 4. Cấu trúc thư mục dự án

```text
vn-legal-rag/
├── app/
│   └── streamlit_app.py          # Giao diện Web Demo (Phase 6)
├── data/
│   ├── raw/                      # Văn bản .docx gốc & metadata.json
│   │   ├── metadata.json         # Khai báo thông tin & quan hệ sửa đổi 10 văn bản
│   │   ├── TT 792024TT-BCA/      # Thư mục con chứa Thông tư 79/2024/TT-BCA
│   │   └── Thông tư 1082026TT-BCA/ # Thư mục con chứa Thông tư 108/2026/TT-BCA
│   ├── processed/                # Dữ liệu sau khi phân tách (parents.jsonl, chunks.jsonl)
│   ├── index/                    # Chỉ mục Qdrant Local & BM25S
│   └── eval/                     # Golden Test Set & báo cáo đánh giá (eval_report.json)
├── scripts/
│   ├── 00_check_gpu.py           # Phase 1: Kiểm tra môi trường CUDA & GPU
│   ├── 01_ingest_docs.py         # Phase 2: Parse & Chunk văn bản từ metadata.json
│   ├── 02_build_index.py         # Phase 3: Xây dựng chỉ mục BM25S & Qdrant Vector
│   ├── 03_test_retrieval.py      # Phase 3: Kiểm thử độc lập bộ truy xuất Hybrid
│   ├── 04_test_rag_e2e.py        # Phase 4: Kiểm thử toàn luồng End-to-End RAG
│   └── 05_evaluate_rag.py        # Phase 5: Đánh giá định lượng bằng Golden Test Set
├── src/
│   ├── config.py                 # Quản lý đường dẫn, biến môi trường & tên mô hình
│   ├── ingestion/
│   │   ├── legal_parser.py       # Bộ phân tích cấu trúc Điều/Khoản/Điểm
│   │   └── chunker.py            # Logic chia chunk & gắn cờ xử phạt bổ sung
│   ├── retrieval/
│   │   └── hybrid_retriever.py   # Hybrid Search, RRF, Rerank, Tail-Clause & Amendment Linking
│   └── generation/
│       └── rag_pipeline.py       # Query Rewriting, Guardrail, Retry 429 & Gemini Generation
├── .env                          # Cấu hình API Key & tên mô hình (không commit lên Git)
├── requirements.txt              # Danh sách thư viện Python
└── README.md                     # Tài liệu mô tả dự án
```

---

## 🚀 5. Quy trình Cài đặt & Triển khai (6 Phases)

### Bước 1: Thiết lập môi trường & Biến cấu hình
```powershell
# Tạo và kích hoạt môi trường ảo (Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện
python -m pip install -r requirements.txt
python -m pip install streamlit
```

Tạo file `.env` tại thư mục gốc dự án với nội dung:
```env
GEMINI_API_KEY=your_google_ai_studio_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=AITeamVN/Vietnamese_Embedding
RERANKER_MODEL=AITeamVN/Vietnamese_Reranker
```

### Bước 2: Chạy tuần tự các Phase xây dựng hệ thống
```powershell
# Phase 1: Kiểm tra GPU & CUDA
python scripts/00_check_gpu.py

# Phase 2: Phân tách toàn bộ văn bản trong data/raw/ theo metadata.json
python scripts/01_ingest_docs.py

# Phase 3: Xây dựng chỉ mục BM25S và Vector Qdrant (FP16 trên GPU)
python scripts/02_build_index.py

# Phase 4: Kiểm thử End-to-End 4 kịch bản cốt lõi
python scripts/04_test_rag_e2e.py

# Phase 5: Chạy đánh giá định lượng trên Golden Test Set (15 câu hỏi)
python scripts/05_evaluate_rag.py

# Phase 6: Khởi chạy giao diện Web Demo (Streamlit)
python -m streamlit run app/streamlit_app.py
```

---

## 📊 6. Kết quả Đánh giá Định lượng (Phase 5)

Hệ thống được kiểm thử trên bộ **Golden Test Set gồm 15 tình huống** (bao phủ xử phạt tiền, trừ điểm GPLX, phân hạng/độ tuổi lái xe, văn bản sửa đổi, tra cứu trực tiếp số Điều và câu hỏi ngoài phạm vi):

| Chỉ số đánh giá | Kết quả đạt được | Ghi chú |
| :--- | :---: | :--- |
| **Hit Rate@4** (Truy xuất đúng Điều luật) | **100.0% (13/13)** | Mọi câu hỏi trong phạm vi đều tìm trúng Điều luật mục tiêu |
| **MRR@4** (Độ chính xác xếp hạng đầu) | **0.9231** | 11/13 câu xếp hạng `#1`, 2/13 câu xếp hạng `#2` |
| **Out-of-Scope Refusal Accuracy** | **100.0% (2/2)** | Ngắt sớm (`generation: 0 ms`), không bịa đặt thông tin |
| **Độ trễ trung bình toàn luồng (E2E)** | **~4.89 giây / câu** | Bao gồm Query Rewrite + GPU Retrieval + LLM Generation |

---

## 🔄 7. Hướng dẫn Mở rộng Văn bản Mới

Khi cần bổ sung thêm Luật, Nghị định hoặc Thông tư mới:
1. Lưu file văn bản ở định dạng **`.docx`** vào `data/raw/` (hỗ trợ cả đường dẫn lồng nhau trong thư mục con).
2. Thêm khai báo tương ứng vào `data/raw/metadata.json` (điền `amends_doc_id` nếu là văn bản sửa đổi).
3. Chạy lại 2 lệnh `python scripts/01_ingest_docs.py` và `python scripts/02_build_index.py`, sau đó khởi động lại Streamlit.