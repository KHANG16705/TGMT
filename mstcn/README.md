# MS-TCN Action Segmentation (Phần của Mạnh)

Bộ file phục vụ ghép pipeline End-to-End (`upload video -> YOLO11 -> MS-TCN -> FSM`) lên Streamlit.

## 1. Danh sách file trong `mstcn/`
- `infer_mstcn.py`: Script suy luận **độc lập** (không cần `labels/`). Nhận `features.csv` từ YOLO11 của Huy -> xuất `predictions.csv` đủ 7 cột (`video_id, start_s, end_s, action, confidence, quality, visibility`).
- `b1_du_lieu.py` -> `b6_danh_gia.py`: Toàn bộ mã nguồn đọc dữ liệu, baseline, kiến trúc MS-TCN, huấn luyện và đánh giá.
- `outputs/mstcn_best.pt`, `outputs/scaler.joblib`, `outputs/config.json`: Trọng số MS-TCN (epoch 12), bộ chuẩn hóa `StandardScaler` và cấu hình ngưỡng.
- `outputs/predictions.csv`: Kết quả 36 clip (`P01` train + `P02` val).
- `outputs/predictions_54.csv`: Kết quả mở rộng suy luận thêm cho cả 18 clip `P03` (tổng 54 clip).
- `outputs/du_doan_theo_moc.csv` & `outputs/bao_cao.md`: Dự đoán từng mốc `0.2s` và báo cáo chỉ số.
- `labels/`: Bộ nhãn `actions.csv`, `errors.csv`, `metadata.csv`, `split.csv` (36 clip `P01`, `P02`).

## 2. Cách gọi suy luận trực tiếp trong Streamlit (`app.py`)
```python
from mstcn.infer_mstcn import du_doan_tu_features_csv

df_pred = du_doan_tu_features_csv(
    features_csv_path="path/to/features.csv",
    model_dir="mstcn/outputs",
    duration_s=None,  # truyền thời lượng video thực tế (giây) nếu có
)
```
Hoặc chạy từ dòng lệnh:
```bash
python mstcn/infer_mstcn.py path/to/features.csv -m mstcn/outputs -o predictions.csv
```

## 3. Siêu tham số kiến trúc `MSTCN`
- `num_stages = 3` (`1` giai đoạn đầu + `2` giai đoạn tinh chỉnh)
- `num_layers = 6` (`dilation = 1, 2, 4, 8, 16, 32`, receptive field = 127 mốc ~25.4s ở 5 Hz)
- `num_f_maps = 32`
- `dim = 25` (`total_detections` + `_count`, `_max_conf`, `_present` cho 8 lớp vật thể)
- `num_classes = 8`, `dropout = 0.2`

## 4. Ánh xạ `id -> 8 nhãn action` & Ngưỡng `quality`
- Thứ tự nhãn (khớp `mstcn_best.pt`):
  `0: background`, `1: rubbing_hands`, `2: donning_gloves`, `3: wiping_wound`, `4: placing_gauze`, `5: taping`, `6: doffing_gloves`, `7: disposing_materials`
- Ngưỡng confidence chung: **`0.80`** (đọc từ `outputs/config.json`).
  - `quality = "uncertain"` nếu `confidence < 0.80` hoặc `>= 80%` số khung trong đoạn có `total_detections == 0`.
  - Ngược lại `quality = "ok"`.
- Lưu ý tập validation: Checkpoint này train theo `P01` (18 clip) = `train`, **`P02` (18 clip) = `val`** (`Frame Acc = 62.95%`, `Macro-F1 = 60.05%`, `Edit Score = 84.97%`, `acc_ok = 80.74%`). `P03` chỉ suy luận thêm vào `outputs/predictions_54.csv` (không dùng làm `val` do YOLO bắt thiếu vật thể trên `P03`).
