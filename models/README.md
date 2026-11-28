# Thư mục Trọng số Mô hình (`models/`)

Thư mục này chứa toàn bộ trọng số và cấu hình tiền xử lý cho pipeline End-to-End (**Video → YOLO11 → MS-TCN → FSM**).

## 1. YOLO11 (`models/yolo11/`) — Phần của Huy
- `best.pt` (~5.2 MB, SHA-256 prefix: `dded5607de0d`): Trọng số YOLO11n đã huấn luyện trên 8 lớp vật thể:
  `bare_hand`, `cotton_ball`, `gauze`, `gloved_hand`, `medical_forceps`, `medical_tape`, `sanitizer_bottle`, `waste_bin`.
- `feature_schema.json`: Lưu giữ thông số lấy mẫu và suy luận cố định lúc bàn giao (`sample_hz = 5.0`, `confidence_threshold = 0.35`, `nms_iou_threshold = 0.45`, thứ tự 25 cột đặc trưng).

## 2. MS-TCN (`models/mstcn/`) — Phần của Mạnh
- `mstcn_best.pt` (~334 KB): Trọng số mạng MS-TCN 3 giai đoạn (6 tầng dilated conv, 32 kênh, epoch tốt nhất = 12) dự đoán đúng 8 nhãn hành động:
  `background`, `rubbing_hands`, `donning_gloves`, `wiping_wound`, `placing_gauze`, `taping`, `doffing_gloves`, `disposing_materials`.
- `scaler.joblib`: Bộ chuẩn hóa `StandardScaler` đã fit trên tập huấn luyện (`P01`) cho đúng 25 cột đặc trưng.
- `config.json`: Ghi nhận danh sách cột đặc trưng, thứ tự lớp, ngưỡng bất định (`0.80` chốt trên tập validation `P02`) và chỉ số đánh giá.

## 3. Lưu ý dung lượng khi đẩy lên GitHub
- Cả hai tệp trọng số hiện tại đều rất nhẹ (< 6 MB) nên có thể lưu trực tiếp trong repo Git.
- Nếu sau này huấn luyện lại với mô hình lớn hơn (`> 100 MB`, ví dụ YOLO11l/x), **không commit trực tiếp tệp trọng số vào Git**; hãy tải lên Google Drive / GitHub Releases và đặt đúng đường dẫn trong `app_config.json` (`models.yolo_weights`, `models.mstcn_dir`).
