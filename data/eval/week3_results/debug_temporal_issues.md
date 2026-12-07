# Báo cáo Chẩn đoán Chi tiết Các Ca Lỗi & Nghi vấn

- **Tổng số ca cần xem xét:** `2`

## [TEMP_PAIR_02 | after] Mốc `2026-09-01` — Nguyên nhân: `LLM_KEYWORD_OMISSION`
- **Câu hỏi:** Người điều khiển xe ô tô tải chở hàng vượt phía trước hoặc phía sau thùng xe vượt quá bao nhiêu phần trăm chiều dài toàn bộ của xe thì bị xử phạt?
- **Văn bản kỳ vọng:** `ND_238_2026` | **Nguồn truy xuất thực tế:** `['LUAT_36_2024', 'ND_168_2024', 'ND_238_2026']`
- **Eval đạt:** `False` | **Verifier đạt:** `True`

**Đối chiếu từ khóa kỳ vọng (Context vs Câu trả lời):**
| Từ khóa | Có trong Context truy xuất? | Có trong Câu trả lời? | Kết luận |
|---|---|---|---|
| `238/2026` | `True` | `True` | OK |
| `10%` | `True` | `False` | LLM bỏ sót khi tóm tắt |

**Hướng sửa đề xuất:**
- Từ khóa ['10%'] ĐÃ CÓ trong nguồn truy xuất nhưng LLM diễn đạt khác hoặc tóm tắt bỏ sót. Cần bổ sung yêu cầu giữ nguyên con số %, mức phạt và mã hiệu biểu mẫu (vd ĐKX01/79) trong System Prompt.

**Các chunk truy xuất (rút gọn 300 ký tự đầu):**
- `[1] ND_238_2026` (hiệu lực: `2026-08-15`) — Khoản 11 Điều 19 Nghị định 238/2026/NĐ-CP: _[Nghị định 238/2026/NĐ-CP | Chương I - SỬA ĐỔI, BỔ SUNG MỘT SỐ ĐIỀU CỦA NGHỊ ĐỊNH SỐ 168/2024/NĐ-CP NGÀY 26 THÁNG 12 NĂM 2024 CỦA CHÍNH PHỦ QUY ĐỊNH XỬ PHẠT VI PHẠM HÀNH CHÍNH VỀ TRẬT TỰ, AN TOÀN GIAO THÔNG TRONG LĨNH VỰC GIAO THÔNG ĐƯỜNG BỘ; TRỪ ĐIỂM, PHỤC HỒI ĐIỂM GIẤY PHÉP LÁI XE | Điều 19. Bổ su..._
- `[2] ND_238_2026` (hiệu lực: `2026-08-15`) — Khoản 1 Điều 8 Nghị định 238/2026/NĐ-CP: _Nghị định 238/2026/NĐ-CP | Chương I - SỬA ĐỔI, BỔ SUNG MỘT SỐ ĐIỀU CỦA NGHỊ ĐỊNH SỐ 168/2024/NĐ-CP NGÀY 26 THÁNG 12 NĂM 2024 CỦA CHÍNH PHỦ QUY ĐỊNH XỬ PHẠT VI PHẠM HÀNH CHÍNH VỀ TRẬT TỰ, AN TOÀN GIAO THÔNG TRONG LĨNH VỰC GIAO THÔNG ĐƯỜNG BỘ; TRỪ ĐIỂM, PHỤC HỒI ĐIỂM GIẤY PHÉP LÁI XE | Điều 8. Sửa đổi..._
- `[3] ND_168_2024` (hiệu lực: `2025-01-01`) — Khoản 2 Điều 21 Nghị định 168/2024/NĐ-CP: _[Nghị định 168/2024/NĐ-CP | Chương II - HÀNH VI VI PHẠM, HÌNH THỨC, MỨC XỬ PHẠT, MỨC TRỪ ĐIỂM GIẤY PHÉP LÁI XE VÀ BIỆN PHÁP KHẮC PHỤC HẬU QUẢ | Mục 4 - VI PHẠM QUY ĐỊNH VỀ BẢO ĐẢM TRẬT TỰ, AN TOÀN | Điều 21. Xử phạt, trừ điểm giấy phép lái xe của người điều khiển xe ô tô tải, máy kéo (bao gồm cả rơ ..._
- `[4] ND_168_2024` (hiệu lực: `2025-01-01`) — Khoản 5 Điều 32 Nghị định 168/2024/NĐ-CP: _[Nghị định 168/2024/NĐ-CP | Chương II - HÀNH VI VI PHẠM, HÌNH THỨC, MỨC XỬ PHẠT, MỨC TRỪ ĐIỂM GIẤY PHÉP LÁI XE VÀ BIỆN PHÁP KHẮC PHỤC HẬU QUẢ | Mục 5 - CÁC VI PHẠM KHÁC LIÊN QUAN ĐẾN TRẬT TỰ, AN TOÀN | Điều 32. Xử phạt, trừ điểm giấy phép lái xe đối với chủ phương tiện vi phạm quy định liên quan đến..._
- `[5] LUAT_36_2024` (hiệu lực: `2025-01-01`) — Khoản 5 Điều 31 Luật 36/2024/QH15: _Luật 36/2024/QH15 | Chương II - QUY TẮC GIAO THÔNG ĐƯỜNG BỘ | Điều 31. Người điều khiển, người được chở, hàng hóa xếp trên xe thô sơ 1. Người điều khiển xe đạp, xe đạp máy chỉ được chở một người, trừ trường hợp chở thêm một trẻ em dưới 07 tuổi thì được chở tối đa hai người. 2. Người điều khiển xe đạ..._
- `[6] LUAT_36_2024` (hiệu lực: `2025-01-01`) — Khoản 1 Điều 52 Luật 36/2024/QH15: _Luật 36/2024/QH15 | Chương III - PHƯƠNG TIỆN THAM GIA GIAO THÔNG ĐƯỜNG BỘ | Điều 52. Bảo đảm trật tự, an toàn giao thông đường bộ đối với xe quá khổ giới hạn, xe quá tải trọng, xe bánh xích lưu hành trên đường bộ 1. Xe quá khổ giới hạn bao gồm: a) Xe cơ giới, xe máy chuyên dùng có kích thước bao ngo..._

**Câu trả lời `summary_answer` hiện tại:**
> Theo Khoản 2 Điều 21 Nghị định 168/2024/NĐ-CP (được sửa đổi, bổ sung tại Khoản 1 Điều 8 và Khoản 11 Điều 19 Nghị định 238/2026/NĐ-CP):
> - Mức phạt tiền chính: Phạt tiền từ 800.000 đồng đến 1.000.000 đồng đối với người điều khiển xe ô tô tải chở hàng vượt phía trước, phía sau thùng xe trên 1,1 lần chiều dài toàn bộ của xe theo thiết kế được ghi trong chứng nhận kiểm định an toàn kỹ thuật và bảo vệ môi trường của xe.
> - Hình thức xử phạt bổ sung & Trừ điểm GPLX: Ngoài bị phạt tiền, người điều khiển phương tiện còn bị trừ 02 điểm Giấy phép lái xe theo Điểm a Khoản 13 Điều 21 Nghị định 168/2024/NĐ-CP.

---

## [TEMP_PAIR_06 | after] Mốc `2025-04-01` — Nguyên nhân: `RETRIEVAL_CHUNK_MISS`
- **Câu hỏi:** Các mẫu chứng nhận đăng ký xe từ ĐKX01 đến ĐKX10 ban hành kèm theo Thông tư 79/2024/TT-BCA được quy định sử dụng như thế nào?
- **Văn bản kỳ vọng:** `TT_13_2025_BCA` | **Nguồn truy xuất thực tế:** `['TT_13_2025_BCA', 'TT_79_2024_BCA']`
- **Eval đạt:** `False` | **Verifier đạt:** `True`

**Đối chiếu từ khóa kỳ vọng (Context vs Câu trả lời):**
| Từ khóa | Có trong Context truy xuất? | Có trong Câu trả lời? | Kết luận |
|---|---|---|---|
| `13/2025` | `True` | `True` | OK |
| `ĐKX01/79` | `False` | `False` | Thiếu từ tầng Retrieval/Chunk |

**Hướng sửa đề xuất:**
- Từ khóa ['ĐKX01/79'] KHÔNG xuất hiện trong các chunk đã truy xuất (dù có thể đã trúng tên văn bản). Cần kiểm tra chiến lược chunking (đặc biệt Phụ lục/biểu mẫu) hoặc nâng cấp Hybrid Search/Reranker.

**Các chunk truy xuất (rút gọn 300 ký tự đầu):**
- `[1] TT_79_2024_BCA` (hiệu lực: `2025-01-01`) — Khoản 2 Điều 34 Thông tư 79/2024/TT-BCA: _Thông tư 79/2024/TT-BCA | Chương III - PHỤ LỤC, BIỂU MẪU, THỜI HẠN SỬ DỤNG CHỨNG NHẬN ĐĂNG KÝ XE, | Điều 34. Phụ lục và biểu mẫu sử dụng trong đăng ký xe 1. Ban hành kèm theo Thông tư này các phụ lục: a) Phụ lục số 01: Các cơ quan, đơn vị đăng ký xe ô tô, xe máy chuyên dùng tại Cục Cảnh sát giao thô..._
- `[2] TT_13_2025_BCA` (hiệu lực: `2025-03-01`) — Khoản 9 Điều 12 Thông tư 13/2025/TT-BCA: _[Thông tư 13/2025/TT-BCA | Điều 12. Sửa đổi, bổ sung một số điều của Thông tư số 79/2024/TT-BCA ngày 15 tháng 11 năm 2024 của Bộ trưởng Bộ Công an quy định về cấp, thu hồi chứng nhận đăng ký xe, biển số xe cơ giới, xe máy chuyên dùng | Khoản 9] 9. Sửa đổi, bổ sung khoản 3 Điều 34 như sau: “3. Biểu m..._
- `[3] TT_79_2024_BCA` (hiệu lực: `2025-01-01`) — Khoản 1 Điều 17 Thông tư 79/2024/TT-BCA: _Thông tư 79/2024/TT-BCA | Chương II - HỒ SƠ, THỦ TỤC ĐĂNG KÝ XE | Mục 2 - CẤP CHỨNG NHẬN ĐĂNG KÝ XE, BIỂN SỐ XE | Điều 17. Thủ tục đăng ký sang tên xe 1. Thủ tục thu hồi a) Chủ xe kê khai giấy khai thu hồi chứng nhận đăng ký xe, biển số xe trên cổng dịch vụ công, cung cấp mã hồ sơ đăng ký xe trực tu..._
- `[4] TT_79_2024_BCA` (hiệu lực: `2025-01-01`) — Khoản 1 Điều 37 Thông tư 79/2024/TT-BCA: _[Thông tư 79/2024/TT-BCA | Chương III - PHỤ LỤC, BIỂU MẪU, THỜI HẠN SỬ DỤNG CHỨNG NHẬN ĐĂNG KÝ XE, | Điều 37. Quy định về biển số xe | Khoản 1] 1. Biển số xe thực hiện theo Quy chuẩn kỹ thuật quốc gia do Bộ Công an ban hành. Đối với biển số xe đăng ký tạm thời quy định tại Phụ lục số 02 ban hành kèm..._
- `[5] TT_79_2024_BCA` (hiệu lực: `2025-01-01`) — Khoản 6 Điều 39 Thông tư 79/2024/TT-BCA: _Thông tư 79/2024/TT-BCA | Chương IV - ĐIỀU KHOẢN THI HÀNH | Điều 39. Điều khoản chuyển tiếp 1. Đối với xe đã đăng ký biển 5 số trước ngày Thông tư này có hiệu lực thi hành mà chưa làm thủ tục thu hồi thì số biển số đó được xác định là biển số định danh của chủ xe, trừ biển số xe có ký hiệu “MK”, “TĐ..._
- `[6] TT_79_2024_BCA` (hiệu lực: `2025-01-01`) — Khoản 3 Điều 35 Thông tư 79/2024/TT-BCA: _Thông tư 79/2024/TT-BCA | Chương III - PHỤ LỤC, BIỂU MẪU, THỜI HẠN SỬ DỤNG CHỨNG NHẬN ĐĂNG KÝ XE, | Điều 35. Thời hạn sử dụng chứng nhận đăng ký xe 1. Chứng nhận đăng ký xe ô tô tải, ô tô khách, xe cải tạo được ghi theo niên hạn sử dụng theo quy định của pháp luật. 2. Chứng nhận đăng ký xe ô tô, mô ..._

**Câu trả lời `summary_answer` hiện tại:**
> - Theo khoản 2 và khoản 3 Điều 34 Thông tư 79/2024/TT-BCA (được sửa đổi, bổ sung bởi Khoản 9 Điều 12 Thông tư 13/2025/TT-BCA), các biểu mẫu chứng nhận đăng ký xe từ ĐKX01 đến ĐKX10 bao gồm: Chứng nhận đăng ký xe mô tô, xe gắn máy (Mẫu ĐKX01); Chứng nhận đăng ký xe ô tô (Mẫu ĐKX02); Chứng nhận đăng ký rơmoóc, sơ mi rơmoóc (Mẫu ĐKX03); Chứng nhận đăng ký xe tạm thời (bản điện tử) (Mẫu ĐKX04); Chứng nhận đăng ký xe tạm thời (Mẫu ĐKX05); Chứng nhận đăng ký xe máy chuyên dùng (Mẫu ĐKX06); Chứng nhận thu hồi chứng nhận đăng ký xe, biển số xe (Mẫu ĐKX07); Quyết định thu hồi chứng nhận đăng ký xe, biển số xe (Mẫu ĐKX08); Quyết định đóng số máy, số khung xe (Mẫu ĐKX09); Giấy khai đăng ký xe (Mẫu ĐKX10).
> - Các biểu mẫu quy định tại các điểm a, b, c, đ, e khoản 2 Điều 34 (gồm các mẫu ĐKX01, ĐKX02, ĐKX03, ĐKX05, ĐKX06) được in bảo an tại Cục Công nghiệp an ninh. Cục Cảnh sát giao thông có trách nhiệm đặt in theo đề nghị của Công an các đơn vị, địa phương. Căn cứ nhu cầu thực tế của Công an cấp xã và của đơn vị, Phòng Cảnh sát giao thông có văn bản gửi Cục Cảnh sát giao thông, đồng gửi đơn vị sản xuất biểu mẫu để đặt in biểu mẫu và thanh quyết toán theo quy định.
> - Biểu mẫu quy định tại điểm d khoản 2 Điều 34 (Mẫu ĐKX04) được in từ hệ thống đăng ký, quản lý xe.
> - Các biểu mẫu quy định tại các điểm g, h khoản 2 Điều 34 (Mẫu ĐKX07, ĐKX08) được in từ hệ thống đăng ký, quản lý xe.
> - Các biểu mẫu quy định tại các điểm i, k khoản 2 Điều 34 (Mẫu ĐKX09, ĐKX10) được in từ cổng dịch vụ công hoặc hệ thống đăng ký, quản lý xe hoặc tự in.
> - Khi in không được thay đổi nội dung của biểu mẫu.
> - Công an các đơn vị, địa phương sử dụng biểu mẫu in bảo an phải có sổ theo dõi, quản lý theo quy định.

---
