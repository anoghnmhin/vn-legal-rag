# Báo cáo End-to-End Tuần 2 (dev_60.json)

- **Model:** `gemini-3.5-flash-lite`
- **OOS Rerank Threshold:** `0.0003`
- **Số mẫu đánh giá:** `60`

| Chỉ số | Giá trị | Ghi chú |
|---|---:|---|
| **Citation Accuracy** | **0.9792** | 47/48 câu trong phạm vi khớp đúng Điều chuẩn |
| **Numeric Exact Match** | **0.9500** | 19/20 câu có số liệu khớp 100% mức phạt/điểm trừ |
| **Refusal F1** | **0.9600** | Precision=0.9231, Recall=1.0000 (TP=12, FP=1, FN=0) |
| **Verifier Pass (1st / Retry / Fail)** | **47 / 0 / 0** | Số lần kiểm chứng vượt qua ngay, sửa lại thành công, hoặc fallback an toàn |
| **Latency p50 / p95** | **8204 ms / 19692 ms** | Tổng thời gian End-to-End |
