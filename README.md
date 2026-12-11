# ⚖️ VN-Legal-RAG: Hệ thống Tra cứu, Hội thoại & Đối chiếu Pháp luật Giao thông Đường bộ Việt Nam

**VN-Legal-RAG** là hệ thống Hỏi – Đáp, Hội thoại Đa lượt và Đối chiếu Hiệu lực Pháp luật Giao thông đường bộ Việt Nam, được thiết kế theo kiến trúc **Client–Server Hybrid RAG** kết hợp **Dockerized Qdrant Server** và suy luận **GPU cục bộ (FP16)**.

Hệ thống giải quyết các bài toán thực tế đặc thù của miền pháp lý Việt Nam: truy xuất chính xác đến cấp **Điều / Khoản / Điểm**, kiểm soát hiệu lực văn bản theo mốc thời gian (`as_of_date`), tự động áp dụng các quy định sửa đổi/thay thế cụm từ, định tuyến theo loại phương tiện, phân tách tình huống đa hành vi, tổng hợp đầy đủ các khung phạt cho câu hỏi mơ hồ và hậu kiểm số liệu/trích dẫn nguyên văn tự sửa lỗi (`LegalAnswerVerifier`).

---

## 🏗️ 1. Kiến trúc Hệ thống (System Architecture)

Hệ thống tách biệt rõ ràng giữa lớp **Giao diện (Frontend)**, lớp **Dịch vụ Lõi AI (Backend API)** và lớp **Lưu trữ Vector (Qdrant Docker)** nhằm đảm bảo khả năng truy cập đồng thời, không xung đột khóa tệp và sẵn sàng tích hợp đa nền tảng:

```text
                        ┌──────────────────────────────────────────────┐
                        │           Người dùng / Ứng dụng ngoài        │
                        └───────────────┬──────────────────┬───────────┘
                                        │                  │ HTTP/JSON
                        ┌───────────────▼───────┐          │
                        │  Streamlit Frontend   │          │
                        │     (app/app.py)      │          │
                        │  - Tra cứu & Đa lượt  │          │
                        │  - Đối chiếu 2 mốc    │          │
                        │  - Giám sát & Cache   │          │
                        └───────────┬───────────┘          │
                                    │ httpx (REST)         │
                        ┌───────────▼──────────────────────▼───────────┐
                        │        FastAPI Backend (app/api.py)          │
                        │  ConversationalLegalAssistant (session_id)   │
                        │  - Trượt cửa sổ lịch sử & Giải tham chiếu    │
                        └───────────────────────┬──────────────────────┘
                                                │
           ┌────────────────────────────────────▼────────────────────────────────────┐
           │                    VNLegalRAGPipeline (Core Engine)                     │
           │                                                                         │
           │  1. Bảo mật & Bộ nhớ đệm:                                               │
           │     PII Masking + Prompt Injection Guard ──► SQLite Response Cache      │
           │                                                                         │
           │  2. Hiểu & Định tuyến Truy vấn (Query Router + Query Rewriter):         │
           │     • Nhận diện loại phương tiện (5 nhóm) & chuyên đề (6 nhóm)          │
           │     • Tách đa hành vi ("vừa ... vừa ...")                               │
           │     • Bung rộng câu hỏi mơ hồ (đủ loại xe & đủ khung định lượng)        │
           │     • Trích xuất mốc hiệu lực (as_of_date)                              │
           │                                                                         │
           │  3. Truy xuất Lai & Làm giàu Ngữ cảnh (LegalHybridRetriever):           │
           │     ┌──────────────────┐  ┌───────────────┐  ┌───────────────────────┐  │
           │     │  Qdrant Server   │  │  BM25S Index  │  │ Direct Citation Regex │  │
           │     │ (Docker :6333)   │  │ (Legal ViTok) │  │ (Điều/Khoản/Mã biển)  │  │
           │     └────────┬─────────┘  └───────┬───────┘  └───────────┬───────────┘  │
           │              └────────────────────┼──────────────────────┘              │
           │                                   ▼                                     │
           │        RRF Fusion + Routing Alignment ──► CrossEncoder Reranker (FP16)  │
           │                                   │                                     │
           │        Out-of-Scope Guardrail ◄───┘                                     │
           │        Context Enrichment: Parent-Child, Tail-Clause GPLX,              │
           │        Neighbor Clauses, Amendment Injection & Cross-Ref Multi-Hop      │
           │                                   │                                     │
           │  4. Sinh Câu trả lời Có cấu trúc & Hậu kiểm Tự sửa lỗi:                 │
           │     Gemini Structured JSON ──► Phrase Replacement & Dual Citation       │
           │     ──► LegalAnswerVerifier (Exact Quote, Numbers, Temporal) ──► Retry  │
           │                                   │                                     │
           │  5. Quan sát & Lưu vết:           ▼                                     │
           │     SQLite Cache Save + Trace Logger (data/logs/rag_traces.jsonl)       │
           └─────────────────────────────────────────────────────────────────────────┘
```

---

## 📑 2. Phạm vi Kho Văn bản Pháp lý (26 Tài liệu · 6 Chuyên đề)

Kho dữ liệu được tổ chức theo cấu trúc phân cấp văn bản pháp quy, gắn siêu dữ liệu `effective_date` (ngày hiệu lực), `amends_doc_id` (quan hệ sửa đổi), `topic_group` (chuyên đề) và `vehicle_scopes` (nhóm phương tiện áp dụng):

| Nhóm chuyên đề (`topic_group`) | Văn bản tiêu biểu trong kho dữ liệu | Phạm vi điều chỉnh |
| :--- | :--- | :--- |
| **`01_quy_tac_va_xu_phat`** | Luật `36/2024/QH15`, Luật `118/2025/QH15` (sửa đổi Luật 36), NĐ `168/2024/NĐ-CP`, NĐ `238/2026/NĐ-CP` (sửa đổi NĐ 168) | Quy tắc giao thông, mức phạt tiền, tước quyền sử dụng và trừ điểm GPLX |
| **`02_ha_tang_va_van_tai`** | Luật Đường bộ `35/2024/QH15`, TT `38/2024/TT-BGTVT` | Kết cấu hạ tầng đường bộ, tốc độ tối đa, khoảng cách an toàn, kinh doanh vận tải |
| **`03_bao_hieu_duong_bo`** | `QCVN 41:2024/BGTVT` (ban hành kèm TT `51/2024/TT-BGTVT`) | Biển báo cấm/nguy hiểm/hiệu lệnh/chỉ dẫn, vạch kẻ đường, mã hiệu báo hiệu |
| **`04_dao_tao_sat_hach_gplx`** | NĐ `94/2026/NĐ-CP`, TT `105/2026/TT-BCA`, TT `65/2024/TT-BCA` | Phân hạng, đào tạo, sát hạch, cấp đổi GPLX và kiểm tra kiến thức phục hồi điểm |
| **`05_dang_kiem_va_bao_hiem`** | NĐ `89/2026/NĐ-CP`, NĐ `220/2026/NĐ-CP` | Chu kỳ kiểm định an toàn kỹ thuật/bảo vệ môi trường, cải tạo xe, bảo hiểm bắt buộc TNDS |
| **`06_tuan_tra_tai_nan_dang_ky`** | TT `73/2024/TT-BCA`, TT `79/2024/TT-BCA`, TT `13/2025/TT-BCA`, TT `51/2025/TT-BCA`, TT `108/2026/TT-BCA` & các Phụ lục | Tuần tra kiểm soát CSGT, giải quyết TNGT, thẩm quyền đăng ký xe & biển số định danh |

---

## 🧠 3. Các Kỹ thuật Cốt lõi (11 Phases)

### 3.1. Phân tách Văn bản & Lập chỉ mục Tăng dần (Phases 1–3, 9)
* **Legal-Aware Hierarchical Chunking:** Tách tệp `.docx` theo cấu trúc chuẩn **Điều (Parent) → Khoản (Child Chunk)**, giữ nguyên tiêu đề Điều (`dieu_title`), mốc hiệu lực và gắn cờ nhận diện các khoản xử phạt bổ sung / trừ điểm GPLX.
* **Incremental Indexing (`index_manifest.json`):** Tính mã băm **SHA-256** theo từng văn bản dựa trên toàn bộ nội dung chunk và metadata hiệu lực. Khi cập nhật kho luật, hệ thống tái sử dụng vector đã có trên Qdrant cho các văn bản không đổi và chỉ chạy GPU Embedding cho văn bản mới hoặc vừa sửa đổi.
* **Qdrant Payload Index:** Tự động lập chỉ mục keyword trên trường `status` và `domain` để lọc siêu dữ liệu tốc độ cao trực tiếp trên lõi Rust của Qdrant Server.

### 3.2. Định tuyến Ngữ cảnh & Xử lý Câu hỏi Phức tạp / Mơ hồ (Phases 10–11)
* **Vehicle & Topic Routing (`src/retrieval/query_router.py`):**
  * Tự động phát hiện 5 nhóm phương tiện theo thứ tự ưu tiên cụm từ dài trước (`xe_may_chuyen_dung`, `xe_tho_so`, `nguoi_di_bo`, `oto`, `xe_may`) để tránh nhầm lẫn (ví dụ: *"xe máy chuyên dùng"* không bị khớp nhầm thành *"xe máy"*).
  * Áp dụng cộng/trừ điểm mềm (Soft Routing Alignment) ở cả hai tầng RRF và Cross-Encoder Rerank để ưu tiên đúng điều luật của phương tiện đang hỏi mà không loại bỏ quy định chung (`tat_ca`).
* **Phân tách Đa tình tiết (Multi-Intent Decomposition):** Các câu hỏi gộp nhiều vi phạm (ví dụ: *"Đi xe máy vừa vượt đèn đỏ vừa không đội mũ bảo hiểm..."*) được tự động tách thành các nhánh truy vấn con giữ nguyên chủ ngữ phương tiện, bảo toàn căn cứ Top-1 của từng nhánh vào ngữ cảnh.
* **Tổng hợp Đa phương tiện & Đa phân mức (Broad-Scope Expansion):**
  * Khi người dùng hỏi mơ hồ không nêu loại xe (*"Vượt đèn đỏ bị phạt bao nhiêu?"*), hệ thống tự động nhận diện `is_broad_vehicle`, bung truy xuất song song cho các nhóm phương tiện liên quan, nới ngân sách ngữ cảnh (`10–14` nguồn) và trình bày câu trả lời chia từng đề mục kèm bảng tổng hợp `breakdown_items`.
  * Khi người dùng hỏi nhóm lỗi có nhiều khung định lượng mà không nêu con số cụ thể (*"Tôi bị phạt nồng độ cồn thì mức phạt thế nào?"*, *"quá tốc độ"*, *"quá tải"*), cờ `is_broad_tier` tự động mở rộng truy vấn bao phủ toàn bộ các mức ngưỡng luật định.

### 3.3. Truy xuất Lai & Làm giàu Ngữ cảnh (Phases 3–6, 10)
* **3 kênh truy xuất kết hợp:**
  1. **Dense Semantic Search:** Vector Cosine trên Qdrant (`AITeamVN/Vietnamese_Embedding`, FP16).
  2. **Sparse Lexical Search:** `BM25S` kết hợp bộ tách từ pháp lý tiếng Việt (`tokenize_legal_vi`) giữ nguyên cặp cấu trúc như `điều_7`, `khoản_13`, số hiệu văn bản và mã hiệu.
  3. **Direct Citation Lookup:** Trích xuất trực tiếp chỉ mục `Điều`, `Khoản`, mã biển báo (`P.102`, `W.201`...) và mã biểu mẫu (`ĐKX01`...) bằng Regex.
* **Cross-Encoder Reranking:** Chấm điểm lại tập ứng viên bằng `AITeamVN/Vietnamese_Reranker` (GPU FP16) và hợp nhất đa nhánh bằng **RRF (Reciprocal Rank Fusion)**.
* **Context Enrichment 4 lớp:**
  1. **Parent-Child Expansion:** Mở rộng toàn văn Điều khi độ dài `<= 8.500` ký tự.
  2. **Tail-Clause & Neighbor Linking:** Tự động gắn kèm khoản *trừ điểm GPLX / tước GPLX* ở cuối Điều và các khoản liền kề (`k-1`, `k+1`) khi điều luật quá dài phải cắt theo khoản.
  3. **Temporal Control & Dynamic Amendment Injection:** Lọc cứng văn bản theo `as_of_date` (*Zero-Future-Leak*), tự động tiêm điều khoản sửa đổi tương ứng và áp dụng trực tiếp các lệnh `"thay thế cụm từ X bằng Y"` vào ngữ cảnh gốc trước khi đưa cho LLM.
  4. **Multi-Hop Cross-Reference Linking:** Tự động phát hiện cụm dẫn chiếu (ví dụ: *"vi phạm quy định tại khoản 3 Điều 9..."*) trong các nguồn hàng đầu và nạp thêm điều khoản đích vào ngữ cảnh.

### 3.4. Hội thoại Đa lượt, Bảo mật & Hậu kiểm Tự sửa lỗi (Phases 4, 7–8, 11)
* **Hội thoại Đa lượt (`ConversationalLegalAssistant`):** Duy trì bộ nhớ hội thoại trượt (`max_history_turns = 5`) tách biệt theo `session_id`; tự động phát hiện câu hỏi nối tiếp (*"Còn ô tô thì sao?"*, *"Lỗi đó bị trừ mấy điểm?"*) và viết lại thành câu hỏi độc lập đầy đủ chủ ngữ trước khi truy xuất.
* **Bảo mật Đầu vào (`src/security/pii_masker.py`):** Tự động che thông tin cá nhân (CCCD, số điện thoại, biển số xe), bọc truy vấn trong thẻ `<user_query>` và chặn sớm các mẫu tấn công Prompt Injection.
* **Out-of-Scope Guardrail & Self-Correcting Verifier (`LegalAnswerVerifier`):**
  * Ngắt sớm trước bước sinh câu trả lời khi `max(rerank_score) < OOS_RERANK_THRESHOLD`.
  * Kiểm chứng câu trả lời JSON có cấu trúc: đối chiếu trích dẫn nguyên văn (`exact_quote`), mức phạt tiền, số điểm GPLX bị trừ và tính hợp lệ thời gian; tự động gửi phản hồi sửa lỗi cho LLM (`VERIFIER_MAX_RETRIES`) nếu phát hiện sai lệch.
* **SQLite Response Cache (WAL Mode):** Lưu phản hồi đã kiểm chứng theo khóa băm tổng hợp `(câu_hỏi, as_of_date, cấu_hình, model, dấu_vân_tay_chunks.jsonl)`. Khi dữ liệu luật thay đổi, cache tự động vô hiệu hóa các bản ghi cũ.

---

## 🛠️ 4. Công nghệ & Mô hình sử dụng (Tech Stack)

| Thành phần | Công nghệ / Mô hình | Vai trò |
| :--- | :--- | :--- |
| **Ngôn ngữ & Runtime** | Python 3.11, PyTorch (CUDA 12.4, FP16) | Suy luận cục bộ tối ưu cho GPU phổ thông (4GB VRAM trở lên) |
| **Embedding Model** | `AITeamVN/Vietnamese_Embedding` | Biểu diễn vector ngữ nghĩa văn bản pháp luật tiếng Việt |
| **Reranker Model** | `AITeamVN/Vietnamese_Reranker` | Cross-Encoder tái xếp hạng chính xác ngữ cảnh pháp lý |
| **Vector Database** | **Qdrant Server (Docker)** *(hỗ trợ fallback Local)* | Lưu trữ vector, Payload Index, Dashboard trực quan & truy cập song song |
| **Sparse Search** | `BM25S` | Tìm kiếm từ khóa cấu trúc tốc độ cao trên RAM |
| **LLM (Coref, Rewrite & Gen)** | Google Gemini (`gemini-3.5-flash-lite`) | Giải tham chiếu hội thoại, chuẩn hóa truy vấn và sinh JSON có cấu trúc |
| **Backend API** | FastAPI + Uvicorn + Pydantic | Dịch vụ REST API tập trung quản lý mô hình, phiên hội thoại và cache |
| **Frontend UI** | Streamlit + `httpx` | Giao diện web nhẹ gồm 3 tab: Tra cứu, Đối chiếu thời gian & Giám sát |
| **Cache & Observability** | SQLite (WAL Mode) + JSONL Trace Log | Bộ nhớ đệm phản hồi theo TTL & nhật ký phân tích độ trễ, token, verifier |
| **Containerization** | Docker & Docker Compose | Triển khai Qdrant độc lập, đồng nhất môi trường phát triển & vận hành |

---

## 📂 5. Cấu trúc Thư mục Dự án

```text
vn-legal-rag/
├── app/
│   ├── api.py                         # FastAPI Backend Service (REST API, quản lý phiên & cache)
│   └── app.py                         # Streamlit Frontend Client (giao tiếp API qua httpx)
├── data/
│   ├── raw/                           # Văn bản .docx gốc (26 tài liệu) & metadata.json
│   ├── processed/                     # parents.jsonl, chunks.jsonl, index_manifest.json, bm25_index/
│   ├── qdrant_docker_storage/         # Dữ liệu lưu trữ bền vững của Qdrant Docker (không commit Git)
│   ├── qdrant_db/                     # Chỉ mục Qdrant cục bộ dự phòng khi tắt QDRANT_URL
│   ├── cache/                         # response_cache.sqlite (SQLite Response Cache)
│   ├── logs/                          # rag_traces.jsonl (Nhật ký truy vấn & hiệu năng)
│   └── eval/                          # Bộ kiểm thử định lượng (dev_60.json, test_100.json, báo cáo)
├── scripts/
│   ├── 00_check_gpu.py                # Kiểm tra môi trường CUDA & VRAM
│   ├── 01_ingest_docs.py              # Parse & Chunk văn bản từ metadata.json
│   ├── 02_build_index.py              # Build / Incremental Update chỉ mục Qdrant & BM25S
│   ├── 03_test_retrieval.py           # Kiểm thử độc lập bộ truy xuất Hybrid
│   ├── 04_test_rag_e2e.py             # Kiểm thử toàn luồng End-to-End RAG
│   ├── 05_evaluate_rag.py             # Đánh giá định lượng bộ câu hỏi chuẩn
│   ├── 07_run_ablation.py             # Thực nghiệm Ablation Study (A1 -> A6)
│   ├── 08_calibrate_threshold.py      # Hiệu chỉnh ngưỡng từ chối Out-of-Scope
│   ├── 09_eval_temporal.py            # Kiểm thử đối chứng hiệu lực theo mốc ngày
│   └── 10_test_cache_ops.py           # Kiểm thử SQLite Cache & Guardrail bảo mật
├── src/
│   ├── config.py                      # Cấu hình tập trung (Qdrant Docker/Local, Model, Guardrail, Cache)
│   ├── cache/
│   │   └── response_cache.py          # SQLiteResponseCache (WAL mode, Corpus Fingerprint, TTL)
│   ├── ingestion/
│   │   ├── legal_parser.py            # Bộ phân tích cấu trúc Điều / Khoản / Điểm
│   │   └── chunker.py                 # Chia chunk phân cấp & gắn siêu dữ liệu chuyên đề/phương tiện
│   ├── retrieval/
│   │   ├── query_router.py            # Định tuyến phương tiện, chuyên đề, đa hành vi & mở rộng câu hỏi mơ hồ
│   │   ├── hybrid_retriever.py        # Hybrid Search (Qdrant+BM25S+Regex), Rerank, Cross-Ref & Amendment Link
│   │   └── temporal.py                # Trích xuất & lọc hiệu lực văn bản theo as_of_date
│   ├── security/
│   │   └── pii_masker.py              # Che thông tin cá nhân (PII) & chặn Prompt Injection
│   └── generation/
│       ├── conversation.py            # ConversationalLegalAssistant (bộ nhớ đa lượt & giải tham chiếu)
│       ├── rag_pipeline.py            # Luồng RAG hoàn chỉnh, tổng hợp đa phương tiện & vòng lặp hậu kiểm
│       └── verifier.py                # Hậu kiểm trích dẫn nguyên văn, mức phạt, điểm GPLX & mốc thời gian
├── docker-compose.yml                 # Cấu hình chạy Qdrant Server qua Docker
├── .env                               # Biến môi trường & API Key (không commit Git)
├── requirements.txt                   # Thư viện Python phụ thuộc
└── README.md                          # Tài liệu mô tả dự án
```

---

## 🚀 6. Hướng dẫn Cài đặt & Triển khai

### Bước 1: Thiết lập môi trường Python
Yêu cầu: **Python 3.11+**, GPU NVIDIA hỗ trợ CUDA (khuyến nghị từ 4GB VRAM) và **Docker Desktop** (để chạy Qdrant Server).

```powershell
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện cần thiết
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn httpx streamlit
```

### Bước 2: Cấu hình biến môi trường (`.env`)
Tạo tệp `.env` tại thư mục gốc `vn-legal-rag/`:

```env
# Gemini API
GEMINI_API_KEY=your_google_ai_studio_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

# Qdrant Docker Server (để trống QDRANT_URL nếu muốn chạy Qdrant cục bộ tại data/qdrant_db)
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_TIMEOUT=60

# Mô hình Local (FP16)
EMBEDDING_MODEL=AITeamVN/Vietnamese_Embedding
RERANKER_MODEL=AITeamVN/Vietnamese_Reranker
DEVICE=cuda
EMBEDDING_BATCH_SIZE=16

# Guardrail, Verifier & Cache
OOS_RERANK_THRESHOLD=0.0004
ENABLE_DUAL_QUERY=true
ENABLE_PII_MASKING=true
ENABLE_VERIFIER=true
VERIFIER_MAX_RETRIES=1
ENABLE_RESPONSE_CACHE=true
RESPONSE_CACHE_TTL_DAYS=30
```

### Bước 3: Khởi chạy Qdrant Server bằng Docker
Đảm bảo **Docker Desktop** đang chạy (*Engine running*), sau đó khởi động container Qdrant:

```powershell
docker compose up -d
```

* Quản trị trực quan Vector & Payload trên trình duyệt: `http://localhost:6333/dashboard`
* Cổng REST API: `6333` | Cổng gRPC: `6334`

### Bước 4: Xử lý dữ liệu & Lập chỉ mục
```powershell
# 1. Kiểm tra GPU & CUDA
python scripts/00_check_gpu.py

# 2. Phân tách toàn bộ văn bản từ data/raw/ theo metadata.json
python scripts/01_ingest_docs.py

# 3. Xây dựng chỉ mục BM25S và nạp Vector lên Qdrant Docker (lần đầu dùng --rebuild)
python scripts/02_build_index.py --rebuild
```

*(Các lần cập nhật văn bản sau chỉ cần chạy `python scripts/02_build_index.py` không có `--rebuild` để tận dụng Incremental Indexing).*

### Bước 5: Khởi chạy song song Backend API & Web Frontend

Mở **2 cửa sổ Terminal** (đều đã kích hoạt `.venv` tại thư mục gốc dự án):

* **Terminal 1 — FastAPI Backend:**
  ```powershell
  python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
  ```
  * Swagger UI (tài liệu & thử nghiệm API): `http://127.0.0.1:8000/docs`
  * Health check: `http://127.0.0.1:8000/health`

* **Terminal 2 — Streamlit Web UI:**
  ```powershell
  python -m streamlit run app/app.py
  ```
  * Giao diện người dùng: `http://localhost:8501`

---

## 🔌 7. Danh mục REST API (`app/api.py`)

| Phương thức | Endpoint | Chức năng |
| :---: | :--- | :--- |
| `GET` | `/health` | Kiểm tra trạng thái server, mô hình LLM, số chunk đã nạp và số phiên hoạt động |
| `POST` | `/api/v1/ask` | Gửi câu hỏi pháp lý (hỗ trợ `session_id`, `use_history`, `as_of_date`, `top_k`, `use_cache`...) |
| `DELETE` | `/api/v1/sessions/{session_id}` | Xóa bộ nhớ ngữ cảnh hội thoại của một phiên cụ thể |
| `GET` | `/api/v1/cache/stats` | Xem số bản ghi, lượt Cache Hit, lượng token API tiết kiệm và dung lượng SQLite |
| `POST` | `/api/v1/cache/clear` | Dọn bản ghi hết hạn (`{"mode": "expired"}`) hoặc xóa toàn bộ cache (`{"mode": "all"}`) |
| `GET` | `/api/v1/metrics` | Thống kê tỷ lệ đạt Verifier, Cache Hit Rate, Refusal Rate và độ trễ trung bình từ Trace Log |

Ví dụ gọi nhanh bằng `curl`:
```bash
curl -X POST "[http://127.0.0.1:8000/api/v1/ask](http://127.0.0.1:8000/api/v1/ask)" \
  -H "Content-Type: application/json" \
  -d '{"query": "Vượt đèn đỏ bị phạt bao nhiêu?", "session_id": "demo-01", "use_history": true}'
```

---

## 📊 8. Kết quả Đánh giá Định lượng (Benchmark)

### 8.1. Ablation Study trên tập kiểm thử độc lập `test_100.json` (100 câu hỏi)

| Cấu hình | Art R@1 | Art R@4 | Art R@8 | Clause R@4 | MRR@4 | nDCG@4 | NumHit@4 | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1_dense_only` | 0.732 | 0.902 | 0.976 | 0.854 | 0.805 | 0.822 | 0.958 | 55 / 113 |
| `A2_bm25_only` | 0.744 | 0.939 | 1.000 | 0.866 | 0.824 | 0.839 | 0.936 | 1 / 2 |
| `A3_hybrid_rrf` | 0.768 | 0.988 | 0.988 | 0.951 | 0.859 | 0.879 | 1.000 | 58 / 72 |
| `A4_hybrid_direct` | 0.695 | 0.963 | 0.963 | 0.927 | 0.806 | 0.837 | 1.000 | 59 / 86 |
| `A5_hybrid_rerank` | 0.866 | 1.000 | 1.000 | 0.988 | 0.927 | 0.937 | 1.000 | 1288 / 1520 |
| **`A6_full_pipeline`** | **0.866** | **1.000** | **1.000** | **0.988** | **0.927** | **0.935** | **1.000** | **1225 / 1431** |

### 8.2. Chỉ số An toàn, Hiệu lực Thời gian & Hiệu năng Cache

| Hạng mục kiểm thử | Kết quả đạt được | Ghi chú |
| :--- | :---: | :--- |
| **Out-of-Scope Refusal F1 (`test_100.json`)** | **0.9730** | Precision = `0.9474`, Recall = `1.0000` (hiệu chỉnh mốc 10 văn bản tại `0.0020`; cấu hình mở rộng 26 văn bản dùng `0.0004`) |
| **Temporal Accuracy (`09_eval_temporal.py`)** | **100.0% (12/12)** | Trả lời đúng văn bản có hiệu lực tại mốc `as_of_date` trước & sau sửa đổi |
| **Zero-Future-Leak Rate** | **100.0% (12/12)** | Tuyệt đối không rò rỉ quy định chưa có hiệu lực vào câu trả lời |
| **Verifier Temporal Pass Rate** | **100.0% (12/12)** | 100% câu trả lời vượt qua hậu kiểm trích dẫn nguyên văn & số liệu |
| **SQLite Response Cache (Warm Hit)** | **~8 ms / câu** | Tiết kiệm `100%` token API cho các câu hỏi lặp lại |

### 8.3. Lệnh chạy bộ kiểm thử hồi quy
```powershell
# Ablation Study
python scripts/07_run_ablation.py --eval-file data/eval/test_100.json --no-cache

# Hiệu chỉnh ngưỡng Out-of-Scope
python scripts/08_calibrate_threshold.py --eval-file data/eval/test_100.json

# Kiểm thử đối chứng hiệu lực theo thời gian (12 kịch bản trước/sau sửa đổi)
python scripts/09_eval_temporal.py --sleep 3

# Kiểm thử SQLite Response Cache, cô lập mốc ngày & chặn Prompt Injection
python scripts/10_test_cache_ops.py
```

---

## 🔄 9. Quy trình Cập nhật Văn bản Pháp luật Mới

Khi có Luật, Nghị định hoặc Thông tư mới ban hành:
1. Đặt tệp văn bản `.docx` vào thư mục `data/raw/` (hỗ trợ phân thư mục con theo chuyên đề).
2. Khai báo metadata trong `data/raw/metadata.json` (`doc_id`, `doc_number`, `effective_date`, `topic_group`, `vehicle_scopes` và `amends_doc_id` nếu là văn bản sửa đổi).
3. Chạy lại quy trình nạp tăng dần:
   ```powershell
   python scripts/01_ingest_docs.py
   python scripts/02_build_index.py
   ```
   Hệ thống sẽ chỉ tính embedding cho văn bản mới/thay đổi và cập nhật `index_manifest.json`.
4. Khởi động lại `app/api.py`: dấu vân tay mới của `chunks.jsonl` tự động vô hiệu hóa các bản ghi cache cũ và áp dụng ngay dữ liệu pháp lý mới.