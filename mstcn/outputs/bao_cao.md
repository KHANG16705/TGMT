# Báo cáo bàn giao mô hình MS-TCN (Mạnh → Đạt)

- **Số video đã xử lý:** 36 (`train`: 18, `val`: 18, `test`: 0)
- **Checkpoint tốt nhất:** Epoch 12 (`mstcn_best.pt`)
- **Ngưỡng bất định (chọn trên `val`):** `0.8` (độ phủ trên `val`: 52.1%, accuracy nhóm `ok`: 80.7%)
- **Tỷ lệ đoạn `quality=ok` trong `predictions.csv`:** 46.3% (479 đoạn)

## Kết quả đánh giá trên tập `val` (5765 mốc)
- **Frame Accuracy:** 62.95%
- **Macro-F1:** 60.05%
- **Edit Score:** 84.97%
- **Segmental F1@10 / @25 / @50:** 83.66% / 77.12% / 54.25%

## Báo cáo chi tiết từng lớp
```text
                     precision    recall  f1-score   support

         background      0.473     0.508     0.490      1192
      rubbing_hands      0.711     0.834     0.768      1238
     donning_gloves      0.866     0.481     0.619      1141
       wiping_wound      0.523     0.549     0.536       306
      placing_gauze      0.444     0.656     0.529       418
             taping      0.803     0.726     0.762       937
     doffing_gloves      0.664     0.637     0.650       314
disposing_materials      0.383     0.543     0.449       219

           accuracy                          0.629      5765
          macro avg      0.608     0.617     0.600      5765
       weighted avg      0.663     0.629     0.632      5765
```

## Danh sách file bàn giao trong `outputs/`
- `predictions.csv`: các đoạn dự đoán (`video_id, start_s, end_s, action, confidence, quality`) cho FSM của Đạt.
- `du_doan_theo_moc.csv`: dự đoán theo từng mốc 0.2s.
- `mstcn_best.pt` & `scaler.joblib`: trọng số MS-TCN và bộ chuẩn hóa đầu vào.
- `config.json`: cấu hình đặc trưng, danh sách lớp, ngưỡng bất định và chỉ số đánh giá.