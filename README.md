# ⚖️ VN-Legal-RAG: Hệ thống Tra cứu & Đối chiếu Pháp luật Giao thông Đường bộ Việt Nam

**VN-Legal-RAG** là hệ thống Hỏi – Đáp và Đối chiếu Pháp luật Giao thông đường bộ Việt Nam được xây dựng theo kiến trúc **Local-First Hybrid RAG**. Toàn bộ quá trình phân tách văn bản, lập chỉ mục vector/từ khóa và tái xếp hạng (reranking) đều chạy trực tiếp trên GPU cục bộ (FP16), kết hợp với **Gemini 3.5 Flash Lite** để chuẩn hóa truy vấn, kiểm soát hiệu lực theo mốc thời gian (`as_of_date`), hậu kiểm trích dẫn tự sửa lỗi (`LegalAnswerVerifier`) và tối ưu tốc độ phản hồi bằng **SQLite Response Cache**.

---

## 📑 1. Phạm vi Cơ sở dữ liệu Pháp lý (10 Văn bản)

Hệ thống quản lý đồng bộ **10 văn bản quy phạm pháp luật** (Luật, Nghị định, Thông tư) kèm mốc ngày có hiệu lực (`effective_date`) và cơ chế tự động liên kết quan hệ sửa đổi, bổ sung (`amends_doc_id`):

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

## 🧠 2. Kiến trúc & Kỹ thuật Cốt lõi (8 Phases)

1. **Legal-Aware Parsing & Hierarchical Chunking:**
   * Phân tách văn bản `.docx` theo cấu trúc phân cấp **Điều (Parent)** $\rightarrow$ **Khoản (Child Chunk)**, bảo toàn tiêu đề Điều (`dieu_title`), mốc hiệu lực và gắn cờ các khoản xử phạt bổ sung / trừ điểm GPLX.
2. **Bảo mật Đầu vào (PII Masking & Prompt Injection Guard):**
   * Tự động ẩn danh thông tin cá nhân nhạy cảm (CCCD, biển số xe, số điện thoại) và chặn sớm các truy vấn chứa mẫu tấn công Prompt Injection trước khi đi vào pipeline.
3. **Dual-Query Rewriting & RRF:**
   * Chuẩn hóa ngôn ngữ đời thường sang thuật ngữ pháp lý chuẩn (ví dụ: *"xe máy"* $\rightarrow$ *"xe mô tô, xe gắn máy"*; ánh xạ chính xác các khoảng nồng độ cồn/tốc độ), đồng thời chạy truy xuất kép trên cả câu hỏi chuẩn hóa và câu hỏi gốc rồi hợp nhất thứ hạng.
4. **Hybrid Retrieval + Direct Citation Lookup + Cross-Encoder Reranking (GPU FP16):**
   * Kết hợp tìm kiếm ngữ nghĩa (**Dense Vector** trên Qdrant Local), tìm kiếm từ khóa cấu trúc (**Sparse BM25S** giữ nguyên cặp `điều_7`, `khoản_13`), tra cứu trực tiếp chỉ mục Điều/Khoản bằng Regex và tái xếp hạng bằng Cross-Encoder tiếng Việt.
5. **Kiểm soát Hiệu lực Thời gian (`as_of_date`) & Cập nhật Cụm từ Sửa đổi Động:**
   * Tự động trích xuất mốc ngày trong câu hỏi hoặc cho phép người dùng chọn ngày xảy ra vi phạm; loại bỏ tuyệt đối văn bản chưa có hiệu lực tại mốc tra cứu (*Zero-Future-Leak*), tự động tiêm điều khoản sửa đổi tương ứng và cập nhật trực tiếp các quy tắc `"thay thế cụm từ X bằng Y"` vào ngữ cảnh.
6. **Context Enrichment (Làm giàu ngữ cảnh tự động):**
   * **Parent-Child Expansion:** Mở rộng lấy toàn văn Điều (ngưỡng tối đa `8.500` ký tự) khi phù hợp.
   * **Tail-Clause Linking:** Tự động đính kèm các khoản quy định *tước quyền sử dụng GPLX* và *trừ điểm GPLX* ở cuối Điều vào khoản phạt tiền.
7. **Out-of-Scope Guardrail & Self-Correcting Verifier (`LegalAnswerVerifier`):**
   * Ngắt sớm trước bước gọi LLM khi `rerank_score < 0.0020` để từ chối an toàn các câu hỏi ngoài phạm vi.
   * Với câu hỏi hợp lệ, bộ `Verifier` tự động đối chiếu trích dẫn nguyên văn (`exact_quote`), mức phạt tiền, số điểm bị trừ và tính hợp lệ theo `as_of_date`; kích hoạt vòng lặp tự sửa lỗi nếu phát hiện sai lệch.
8. **SQLite Response Cache & Giám sát Vận hành:**
   * Lưu trữ phản hồi đã kiểm chứng bằng SQLite (WAL mode) với khóa băm cô lập theo `(câu_hỏi_chuẩn_hóa, as_of_date, cấu_hình, model, dấu_vân_tay_corpus)`, giúp giảm độ trễ lặp lại xuống dưới `15 ms` và tiết kiệm `100%` token API.

---

## 🛠️ 3. Mô hình & Công nghệ sử dụng (Tech Stack)

| Thành phần | Công nghệ / Mô hình | Vai trò |
| :--- | :--- | :--- |
| **Ngôn ngữ & Runtime** | Python 3.11, PyTorch (CUDA 12.4, FP16) | Chạy suy luận cục bộ tối ưu cho GPU (tương thích tốt 4GB VRAM) |
| **Embedding Model** | `AITeamVN/Vietnamese_Embedding` | Chuyển đổi văn bản luật tiếng Việt thành vector ngữ nghĩa |
| **Reranker Model** | `AITeamVN/Vietnamese_Reranker` | Cross-Encoder chấm điểm độ liên quan ngữ cảnh |
| **Vector Database** | Qdrant (Local Embedded Mode) | Lưu trữ và tìm kiếm Cosine Similarity không cần Docker/Server |
| **Sparse Search** | BM25S | Tìm kiếm từ khóa tốc độ cao với bộ tách từ pháp lý tiếng Việt |
| **LLM (Rewriting & Gen)** | Google Gemini (`gemini-3.5-flash-lite`) | Chuẩn hóa truy vấn và sinh câu trả lời có cấu trúc JSON |
| **Response Cache** | SQLite (WAL Mode) | Bộ nhớ đệm phản hồi cô lập theo mốc ngày & tự động làm mới theo corpus |
| **Web Interface** | Streamlit | Giao diện tra cứu, đối chiếu Trước vs. Sau sửa đổi & giám sát vận hành |

---

## 📂 4. Cấu trúc thư mục dự án

```text
vn-legal-rag/
├── app/
│   └── app.py                        # Giao diện Web App Streamlit (Phase 7 & 8)
├── data/
│   ├── raw/                          # Văn bản .docx gốc & metadata.json
│   ├── processed/                    # Dữ liệu sau phân tách (parents.jsonl, chunks.jsonl)
│   ├── index/                        # Chỉ mục Qdrant Local & BM25S
│   ├── cache/                        # Cơ sở dữ liệu SQLite Response Cache
│   └── eval/                         # Bộ kiểm thử & báo cáo định lượng
│       ├── dev_60.json               # Tập phát triển 60 câu hỏi
│       ├── test_100.json             # Tập kiểm thử độc lập 100 câu hỏi
│       ├── ablation_results/         # Báo cáo Ablation Study (report_test_100.md)
│       ├── week2_results/            # Báo cáo hiệu chỉnh ngưỡng OOS
│       └── week3_results/            # Báo cáo kiểm thử hiệu lực thời gian (12 kịch bản)
├── scripts/
│   ├── 00_check_gpu.py               # Phase 1: Kiểm tra môi trường CUDA & GPU
│   ├── 01_ingest_docs.py             # Phase 2: Parse & Chunk văn bản từ metadata.json
│   ├── 02_build_index.py             # Phase 3: Xây dựng chỉ mục BM25S & Qdrant Vector
│   ├── 03_test_retrieval.py          # Phase 3: Kiểm thử độc lập bộ truy xuất Hybrid
│   ├── 04_test_rag_e2e.py            # Phase 4: Kiểm thử toàn luồng End-to-End RAG
│   ├── 05_evaluate_rag.py            # Phase 5: Đánh giá định lượng Golden Test Set
│   ├── 07_run_ablation.py            # Phase 6: Thực nghiệm Ablation Study (A1 -> A6)
│   ├── 08_calibrate_threshold.py     # Phase 6: Hiệu chỉnh ngưỡng từ chối Out-of-Scope
│   ├── 09_eval_temporal.py           # Phase 6: Kiểm thử đối chứng hiệu lực theo ngày
│   └── 10_test_cache_ops.py          # Phase 8: Kiểm thử SQLite Response Cache & bảo mật
├── src/
│   ├── config.py                     # Quản lý đường dẫn, biến môi trường, ngưỡng & Cache TTL
│   ├── cache/
│   │   └── response_cache.py         # SQLiteResponseCache (WAL mode, Corpus Fingerprint)
│   ├── ingestion/
│   │   ├── legal_parser.py           # Bộ phân tích cấu trúc Điều/Khoản/Điểm
│   │   └── chunker.py                # Logic chia chunk & gắn cờ xử phạt bổ sung
│   ├── retrieval/
│   │   ├── hybrid_retriever.py       # Hybrid Search, RRF, Rerank, Tail-Clause & Amendment Linking
│   │   └── temporal.py               # Trích xuất & lọc hiệu lực văn bản theo as_of_date
│   ├── security/
│   │   └── pii_masker.py             # Che dữ liệu cá nhân (PII) & chặn Prompt Injection
│   └── generation/
│       ├── rag_pipeline.py           # Dual-Query Rewrite, Cache Lookup, Generation & Retry
│       └── verifier.py               # Hậu kiểm trích dẫn nguyên văn, số liệu & mốc thời gian
├── .env                              # Cấu hình API Key & tham số hệ thống (không commit Git)
├── requirements.txt                  # Danh sách thư viện Python
└── README.md                         # Tài liệu mô tả dự án
```

---

## 🚀 5. Quy trình Cài đặt & Triển khai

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
OOS_RERANK_THRESHOLD=0.0020
ENABLE_RESPONSE_CACHE=true
RESPONSE_CACHE_TTL_DAYS=30
```

### Bước 2: Xây dựng chỉ mục & Khởi chạy Web App
```powershell
# Phase 1: Kiểm tra GPU & CUDA
python scripts/00_check_gpu.py

# Phase 2: Phân tách toàn bộ văn bản trong data/raw/ theo metadata.json
python scripts/01_ingest_docs.py

# Phase 3: Xây dựng chỉ mục BM25S và Vector Qdrant (FP16 trên GPU)
python scripts/02_build_index.py

# Phase 7 & 8: Khởi chạy giao diện Web App (Tra cứu, Đối chiếu thời gian & Giám sát Cache)
python -m streamlit run app/app.py
```

### Bước 3: Chạy bộ kiểm thử hồi quy & đánh giá định lượng
```powershell
# Ablation Study trên tập độc lập 100 câu hỏi
python scripts/07_run_ablation.py --eval-file data/eval/test_100.json --no-cache

# Hiệu chỉnh và kiểm tra ngưỡng Out-of-Scope
python scripts/08_calibrate_threshold.py --eval-file data/eval/test_100.json

# Kiểm thử đối chứng hiệu lực theo thời gian (12 kịch bản trước/sau sửa đổi)
python scripts/09_eval_temporal.py --sleep 3

# Kiểm thử SQLite Response Cache, cô lập mốc ngày & chặn Prompt Injection
python scripts/10_test_cache_ops.py
```

---

## 📊 6. Kết quả Đánh giá Định lượng (Benchmark)

### 1. Ablation Study trên tập kiểm thử độc lập `test_100.json` (100 câu hỏi)

| Cấu hình | Art R@1 | Art R@4 | Art R@8 | Clause R@4 | MRR@4 | nDCG@4 | NumHit@4 | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1_dense_only` | 0.732 | 0.902 | 0.976 | 0.854 | 0.805 | 0.822 | 0.958 | 55 / 113 |
| `A2_bm25_only` | 0.744 | 0.939 | 1.000 | 0.866 | 0.824 | 0.839 | 0.936 | 1 / 2 |
| `A3_hybrid_rrf` | 0.768 | 0.988 | 0.988 | 0.951 | 0.859 | 0.879 | 1.000 | 58 / 72 |
| `A4_hybrid_direct` | 0.695 | 0.963 | 0.963 | 0.927 | 0.806 | 0.837 | 1.000 | 59 / 86 |
| `A5_hybrid_rerank` | 0.866 | 1.000 | 1.000 | 0.988 | 0.927 | 0.937 | 1.000 | 1288 / 1520 |
| **`A6_full_pipeline`** | **0.866** | **1.000** | **1.000** | **0.988** | **0.927** | **0.935** | **1.000** | **1225 / 1431** |

### 2. Chỉ số An toàn, Hiệu lực Thời gian & Hiệu năng Cache

| Hạng mục kiểm thử | Kết quả đạt được | Ghi chú |
| :--- | :---: | :--- |
| **Out-of-Scope Refusal F1 (`test_100.json`)** | **0.9730** | Precision = `0.9474`, Recall = `1.0000` (`OOS_RERANK_THRESHOLD = 0.0020`) |
| **Temporal Accuracy (`09_eval_temporal.py`)** | **100.0% (12/12)** | Trả lời đúng văn bản có hiệu lực tại mốc `as_of_date` trước & sau sửa đổi |
| **Zero-Future-Leak Rate** | **100.0% (12/12)** | Không rò rỉ quy định chưa có hiệu lực vào câu trả lời |
| **Verifier Temporal Pass Rate** | **100.0% (12/12)** | 100% câu trả lời vượt qua hậu kiểm trích dẫn & số liệu |
| **SQLite Response Cache (Warm Hit)** | **~8 ms / câu** | Tiết kiệm `100%` token API cho các câu hỏi lặp lại |

---

## 🔄 7. Hướng dẫn Mở rộng Văn bản Mới

Khi cần bổ sung thêm Luật, Nghị định hoặc Thông tư mới:
1. Lưu file văn bản ở định dạng **`.docx`** vào `data/raw/` (hỗ trợ cả đường dẫn lồng nhau trong thư mục con).
2. Thêm khai báo tương ứng vào `data/raw/metadata.json` (khai báo rõ `effective_date` và `amends_doc_id` nếu là văn bản sửa đổi).
3. Chạy lại 2 lệnh `python scripts/01_ingest_docs.py` và `python scripts/02_build_index.py`.
4. Khởi động lại ứng dụng (`python -m streamlit run app/app.py`): hệ thống tự động nhận diện dấu vân tay mới của `chunks.jsonl` để vô hiệu hóa các bản ghi cache cũ và áp dụng ngay văn bản mới.
