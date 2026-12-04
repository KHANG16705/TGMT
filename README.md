# Hệ thống Giám sát Quy trình Thay băng Y tế End-to-End (TGMT)

Hệ thống tự động phân tích video quy trình thay băng y tế theo chuẩn 6 bước SOP (**S1 → S6**), kết hợp trọn bộ 3 mô-đun của nhóm trong một giao diện web **Streamlit** duy nhất và vẫn giữ nguyên công cụ dòng lệnh **CLI** cũng như chế độ **đánh giá đối chiếu CSV**.

---

## 1. Sơ đồ luồng End-to-End

```text
  Video upload (.mp4/.mov/...)
               │
               ▼
  ┌────────────────────────────────────────────────────────┐
  │ Chặng 1 · detection/yolo_extractor.py  (YOLO11 - Huy)  │
  │ - Lấy mẫu đều 5.0 Hz (0.2s/mốc), conf>=0.35, IoU=0.45  │
  │ - Phát hiện 8 lớp vật thể -> ma trận đặc trưng (T, 25) │
  │ - Ghi nhận missing_mask tại các mốc không thấy vật thể │
  └────────────────────────────────────────────────────────┘
               │  FeatureBundle (T, 25) + timestamps + missing_mask
               ▼
  ┌────────────────────────────────────────────────────────┐
  │ Chặng 2 · segmentation/mstcn_predictor.py (MS-TCN-Mạnh)│
  │ - Chuẩn hóa 25 đặc trưng bằng StandardScaler (train)   │
  │ - Mạng MS-TCN 3 giai đoạn (6 tầng dilated conv, 32 ch) │
  │ - Gộp mốc liên tiếp thành bảng 6 cột predictions.csv   │
  │ - Gắn quality: ok / uncertain (<0.80) / partial (>=80% │
  │   khung trống) để tránh suy diễn bỏ bước khi bị khuất  │
  └────────────────────────────────────────────────────────┘
               │  DataFrame 6 cột (video_id, start_s, end_s, action, confidence, quality)
               ▼
  ┌────────────────────────────────────────────────────────┐
  │ Chặng 3 · fsm.py + fsm_config.json        (FSM - Đạt)  │
  │ - Kiểm tra thứ tự 6 bước SOP: S1 -> S2 -> S3 -> S4     │
  │   -> S5 -> S6 (kết thúc ở doffing_gloves)              │
  │ - Phân biệt E03 (bỏ hẳn S3) và E04 (đặt gạc rồi lau)   │
  │ - Cho phép lặp hợp lệ ở S4 (chỉnh gạc) & S5 (dán băng) │
  │ - Kiểm tra quá thời gian E08 (>20s, tạm dừng khi mờ)   │
  └────────────────────────────────────────────────────────┘
               │
               ▼
  ┌────────────────────────────────────────────────────────┐
  │ Giao diện Streamlit (app.py)                           │
  │ - Tab 1: Upload video -> Checklist 6 bước + Timeline   │
  │          + Bảng cảnh báo + Tải predictions & alerts    │
  │ - Tab 2: Đối chiếu CSV với errors.csv + Chỉ số Mốc 4   │
  └────────────────────────────────────────────────────────┘
```

---

## 2. Cấu trúc thư mục (mỗi tệp làm gì?)

| Thư mục / Tệp | Vai trò chính |
| :--- | :--- |
| `app.py` | Giao diện web Streamlit gồm 2 tab (End-to-End video & Đánh giá CSV). |
| `fsm.py` | Máy trạng thái hữu hạn (FSM) thuần Python kiểm tra trình tự S1–S6, không phụ thuộc UI. |
| `fsm_config.json` | Khai báo 6 bước SOP, 8 nhãn hành động, luật E01–E08, ngưỡng confidence (`0.80`) và timeout (`20.0s`). |
| `run_fsm.py` | Công cụ dòng lệnh (CLI) chạy FSM trực tiếp trên tệp CSV (tương thích ngược 100%). |
| `app_config.json` | Đường dẫn tập trọng số, bộ CSV mẫu, ánh xạ cột `predictions.csv` và thư mục video mẫu. |
| `detection/yolo_extractor.py` | Đóng gói hàm `extract_features()` từ code YOLO11 của Huy, trả về `FeatureBundle (T, 25)`. |
| `segmentation/mstcn_model.py` | Kiến trúc mạng `MSTCN` 3 giai đoạn khớp 100% `state_dict` trong `mstcn_best.pt`. |
| `segmentation/mstcn_predictor.py` | Đóng gói `predict_segments()` từ code MS-TCN của Mạnh, trả về DataFrame đúng 6 cột. |
| `pipeline/runner.py` | Cầu nối End-to-End: cache mô hình (`@st.cache_resource`), dọn tệp tạm, đo thời gian từng chặng. |
| `pipeline/evaluation.py` | Tính checklist 6 bước SOP theo thời gian (Tab 1) và chỉ số toàn tập Mốc 4: Precision/Recall/F1/FAR/Latency (Tab 2). |
| `pipeline/ui_helpers.py` | Các hàm phụ trợ đọc CSV/JSON và vẽ biểu đồ Timeline Plotly cho `app.py`. |
| `models/yolo11/` | Trọng số YOLO11 (`best.pt`, ~5.2 MB) và `feature_schema.json` của Huy. |
| `models/mstcn/` | Trọng số MS-TCN (`mstcn_best.pt`, ~334 KB), `scaler.joblib` và `config.json` của Mạnh. |
| `tests/` | Bộ kiểm thử tự động (`pytest`) cho mọi luật FSM, Mốc 4 và smoke test End-to-End. |
| `src/` | Ứng dụng desktop Tkinter huấn luyện/đánh giá YOLO gốc của Huy (giữ nguyên tham khảo). |
| `mstcn/` | Mã nguồn huấn luyện/đánh giá MS-TCN (`b1`–`b6`), nhãn P01+P02 và dự đoán gốc của Mạnh. |

---

## 3. Danh sách lớp & Quy ước nghiệp vụ

### 8 lớp vật thể YOLO11 (Huy)
`bare_hand`, `cotton_ball`, `gauze`, `gloved_hand`, `medical_forceps`, `medical_tape`, `sanitizer_bottle`, `waste_bin` → tạo thành **25 đặc trưng** (`total_detections` + 3 đặc trưng `count / max_conf / present` cho mỗi lớp ở tần suất **5.0 Hz**).

### 8 nhãn hành động MS-TCN (Mạnh)
`background`, `rubbing_hands`, `donning_gloves`, `wiping_wound`, `placing_gauze`, `taping`, `doffing_gloves`, `disposing_materials`.

### 6 bước quy trình SOP & Các mã lỗi trong FSM (Đạt)
1. **S1 (`rubbing_hands`)** — Vệ sinh tay → Bỏ qua là **E01** (`Bỏ bước`).
2. **S2 (`donning_gloves`)** — Đeo găng → Bỏ qua là **E02** (`Bỏ bước`).
3. **S3 (`wiping_wound`)** — Lau vết thương → Bỏ hẳn không quay lại là **E03** (`Bỏ bước`); đặt gạc trước rồi nhấc ra lau lại là **E04** (`Sai thứ tự`).
4. **S4 (`placing_gauze`)** — Đặt gạc → Cho phép lặp nhiều đoạn liên tiếp khi chỉnh gạc.
5. **S5 (`taping`)** — Cố định băng → Cho phép lặp nhiều đoạn liên tiếp khi dán 3–4 miếng băng.
6. **S6 (`doffing_gloves`)** — Tháo găng & thu dọn → Quy trình kết thúc tại `doffing_gloves`; hành động `rubbing_hands` cuối lượt được dung thứ khi đang chờ `doffing_gloves` để không báo nhầm ở trường hợp E02 (không có găng để tháo) hoặc khi chai sát khuẩn bị khuất nhẹ ở rìa khung hình. Bỏ bước S6 tương ứng **E07**.
- **E08 (`Quá thời gian`)**: Dừng chờ vượt ngưỡng **20.0 giây** giữa hai bước liên tiếp (tạm dừng đồng hồ khi gặp đoạn `partial`/`uncertain` hoặc thao tác phụ `disposing_materials`).
- **E05**: Tay trần chạm/đặt gạc trực tiếp — giữ làm đáp án đối chiếu trong `errors.csv` (cần thêm tín hiệu tương tác tay–gạc ngoài 6 trường phân đoạn hành động).
- **Ngưỡng confidence MS-TCN**: Mạnh chốt **`0.80`** trên tập validation (`P02`, `accuracy_ok = 80.7%`, `coverage = 52.1%` theo `models/mstcn/config.json`). Người dùng có thể xem/điều chỉnh tạm thời hoặc lưu trực tiếp trong sidebar Streamlit.

> **Nguyên tắc tách biệt dữ liệu đánh giá:** `errors.csv` chỉ là đáp án chuẩn dùng ở Tab 2 để tính Precision, Recall, F1, FAR và Độ trễ cảnh báo — **tuyệt đối không bao giờ đưa `errors.csv` vào FSM**.

---

## 4. Hướng dẫn cài đặt môi trường

Yêu cầu Python 3.10+ (khuyên dùng Python 3.11–3.13):

```bash
# 1. Tạo môi trường ảo
python3 -m venv .venv

# 2. Kích hoạt môi trường ảo
# Trên macOS / Linux:
source .venv/bin/activate
# Trên Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt toàn bộ thư viện
pip install -r requirements.txt
```

*(Nếu máy có GPU NVIDIA hỗ trợ CUDA, cài bản PyTorch CUDA tại pytorch.org; hệ thống tự động nhận CUDA GPU nếu có, ngược lại tự chạy trên CPU.)*

---

## 5. Vị trí đặt tệp trọng số

Các tệp trọng số hiện tại đều nhẹ (< 6 MB) và đã được đặt sẵn trong repo:
- **YOLO11**: `models/yolo11/best.pt` và `models/yolo11/feature_schema.json`
- **MS-TCN**: `models/mstcn/mstcn_best.pt`, `models/mstcn/scaler.joblib`, `models/mstcn/config.json`

Nếu muốn dùng video mẫu chọn nhanh ở Tab 1, tạo thư mục `sample_videos/` ở gốc dự án và chép tệp `.mp4`/`.mov` vào đó (thư mục này được bỏ qua bởi `.gitignore`).

---

## 6. Lệnh chạy từng bước

### Chạy giao diện Web Streamlit (End-to-End + Đánh giá CSV)
```bash
streamlit run app.py
```

Sau khi phân tích ở Tab 1, bấm phát video: checklist S1–S6 và cảnh báo tự cập nhật theo thời điểm đang xem (5 Hz). Tạm dừng giữ nguyên trạng thái; tua lùi/tiến cập nhật lại checklist. Bước chỉ được xác nhận hoàn thành khi đã qua cuối đoạn. Mục timeline riêng bên dưới dùng để kiểm tra chi tiết.

Đây là phát lại kết quả sau khi phân tích toàn bộ video bằng YOLO11/MS-TCN, chưa phải suy luận trực tiếp từ camera.

### Chạy FSM qua dòng lệnh (CLI)
```bash
# Chạy trên actions.csv mặc định
python3 run_fsm.py --input actions.csv

# Chạy trên bộ dữ liệu 36 clip P01+P02
python3 run_fsm.py --input mstcn/labels/actions.csv

# Chạy trên bộ mẫu có đoạn partial
python3 run_fsm.py --input XULI/actions.csv
```

### Chạy bộ kiểm thử tự động (Unit Test + End-to-End Smoke Test)
```bash
pytest -v tests/
```
