# Báo cáo Kiểm thử Hiệu lực Thời gian Tuần 3 (`as_of_date`)

- **Model:** `gemini-3.5-flash-lite`
- **Tổng số kịch bản đối chứng:** `12` (6 cặp trước/sau hiệu lực sửa đổi)

| Chỉ số | Giá trị | Ghi chú |
|---|---:|---|
| **Temporal Accuracy** | **1.0000** | 12/12 kịch bản trích dẫn & trả lời đúng hiệu lực tại mốc `as_of_date` |
| **Zero-Future-Leak Rate** | **1.0000** | 12/12 kịch bản không rò rỉ văn bản chưa có hiệu lực |
| **Verifier Temporal Pass** | **1.0000** | 12/12 câu trả lời vượt qua kiểm chứng trích dẫn & mốc ngày |

## Chi tiết 6 cặp đối chứng

| Cặp kiểm thử | Mốc `as_of_date` | Văn bản kỳ vọng | Kết quả | Nguồn truy xuất thực tế |
|---|---|---|---|---|
| TEMP_PAIR_01 (before) | `2026-08-01` | `ND_168_2024` | Đạt | `ND_168_2024` |
| TEMP_PAIR_01 (after) | `2026-09-01` | `ND_238_2026` | Đạt | `ND_168_2024, ND_238_2026` |
| TEMP_PAIR_02 (before) | `2026-05-01` | `ND_168_2024` | Đạt | `LUAT_36_2024, ND_168_2024` |
| TEMP_PAIR_02 (after) | `2026-09-01` | `ND_238_2026` | Đạt | `LUAT_36_2024, ND_168_2024, ND_238_2026` |
| TEMP_PAIR_03 (before) | `2026-06-01` | `LUAT_36_2024` | Đạt | `LUAT_36_2024, ND_168_2024, TT_38_2024_BGTVT` |
| TEMP_PAIR_03 (after) | `2026-07-15` | `LUAT_118_2025` | Đạt | `LUAT_118_2025, LUAT_36_2024, ND_168_2024, TT_38_2024_BGTVT` |
| TEMP_PAIR_04 (before) | `2026-06-15` | `LUAT_36_2024` | Đạt | `LUAT_36_2024, ND_168_2024, TT_13_2025_BCA, TT_79_2024_BCA` |
| TEMP_PAIR_04 (after) | `2026-08-01` | `LUAT_118_2025` | Đạt | `LUAT_118_2025, LUAT_36_2024, ND_168_2024, TT_79_2024_BCA` |
| TEMP_PAIR_05 (before) | `2025-06-01` | `TT_79_2024_BCA` | Đạt | `TT_13_2025_BCA, TT_79_2024_BCA` |
| TEMP_PAIR_05 (after) | `2025-08-01` | `TT_51_2025_BCA` | Đạt | `TT_13_2025_BCA, TT_51_2025_BCA, TT_79_2024_BCA` |
| TEMP_PAIR_06 (before) | `2025-02-15` | `TT_79_2024_BCA` | Đạt | `TT_79_2024_BCA` |
| TEMP_PAIR_06 (after) | `2025-04-01` | `TT_13_2025_BCA` | Đạt | `TT_13_2025_BCA, TT_79_2024_BCA` |
