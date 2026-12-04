# Báo cáo bàn giao mô hình MS-TCN (Không gian–Thời gian + Làm mượt chuỗi)

- **Số video đã xử lý:** 72 (`train`: 54, `val`: 18, `test`: 0)
- **Số đặc trưng đầu vào:** 46 (25 YOLO cơ bản + 21 tương tác không gian–thời gian)
- **Checkpoint tốt nhất:** Epoch 12 (`mstcn_best.pt`)
- **Ngưỡng bất định (chọn trên `val`):** `0.85` (độ phủ trên `val`: 58.6%, accuracy nhóm `ok`: 83.2%)
- **Tỷ lệ đoạn `quality=ok` trong `predictions.csv`:** 33.4% (914 đoạn)

## Kết quả đánh giá trên tập `val` (5765 mốc)
- **Frame Accuracy:** 69.02%
- **Macro-F1:** 63.18%
- **Edit Score:** 89.31%
- **Segmental F1@10 / @25 / @50:** 84.79% / 78.96% / 62.14%

## Báo cáo chi tiết từng lớp
```text
                     precision    recall  f1-score   support

         background      0.584     0.466     0.519      1192
      rubbing_hands      0.886     0.775     0.826      1238
     donning_gloves      0.814     0.833     0.824      1141
       wiping_wound      0.582     0.454     0.510       306
      placing_gauze      0.403     0.519     0.454       418
             taping      0.711     0.871     0.783       937
     doffing_gloves      0.781     0.771     0.776       314
disposing_materials      0.304     0.452     0.363       219

           accuracy                          0.690      5765
          macro avg      0.633     0.643     0.632      5765
       weighted avg      0.702     0.690     0.691      5765
```