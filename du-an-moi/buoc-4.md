# Bước 4 · Phân tích video mới (YOLO11 + MS-TCN)

Trang `phan_tich.py` là ứng dụng Streamlit độc lập chạy cục bộ tại `http://127.0.0.1:8766`, dùng trực tiếp bộ mô hình đi kèm trong dự án (`models/yolo11/best.pt`, `models/yolo11/feature_schema.json`, `models/mstcn/mstcn_best.pt`, `models/mstcn/scaler.joblib`, `models/mstcn/config.json`) để trích xuất đặc trưng và phân đoạn hành động cho video mới tải lên. Ứng dụng không đọc kết quả dự đoán lưu sẵn.

## Nguồn mô hình đồng bộ từ GitHub

Các tệp trọng số, cấu hình và bộ chuẩn hóa trong `models/` được sao chép nguyên vẹn theo từng byte từ hai nhánh gốc:

- **YOLO11 (`phancuahuy`)** · commit `231281fb2dee97d601576191735402c07d4898a7`
  - `models/yolo11/best.pt` (SHA-256: `43ef2cec431e56c359342b2e3aff8a22751bf54cb5267bfa2cf9603aeebd29df`)
  - `models/yolo11/feature_schema.json` (SHA-256: `fdb0f4301a0b8a7e03d01c278bb8606172b0323baa5f0b37d0b5066807838914`)
  - Tham số suy luận khớp `src/predictor.py`: lấy mẫu `5.0 Hz` (`0.2 s/mốc`), `conf >= 0.35`, `iou = 0.45`, 8 lớp vật thể (`bare_hand`, `cotton_ball`, `gauze`, `gloved_hand`, `medical_forceps`, `medical_tape`, `sanitizer_bottle`, `waste_bin`).
- **MS-TCN (`phancuamanh`)** · commit `635394ab2e203f226e008ea548b35b59ea827f78`
  - `models/mstcn/mstcn_best.pt` (SHA-256: `848c14a7780493f9b184cdd98858489f18d58a11c65a9dd7e511b16cd6e089c6`, epoch 12)
  - `models/mstcn/scaler.joblib` (SHA-256: `b62aa0ff640b9897d156cdc9753d4202d6954870077cf00ad448b7c7e11236c9`)
  - `models/mstcn/config.json` (SHA-256: `e3f8eb1a1dc7f2c0901470fe4e8c665dccb0abb5561c207ffc07f87694b347af`)
  - Kiến trúc và hậu xử lý khớp `mstcn/b1_du_lieu.py`, `b4_mo_hinh.py`, `b6_danh_gia.py`, `infer_mstcn.py`: 3 giai đoạn, `64` kênh ẩn, `7` tầng tích chập giãn nở (`dilation = 1..64`, vùng nhìn 255 mốc ~ 51 s), `GroupNorm(8, 64)`, `dropout = 0.3`, `46` đặc trưng đầu vào (25 đặc trưng cơ bản YOLO + 21 đặc trưng tương tác không gian–thời gian tính từ hộp phát hiện), làm mượt xác suất bằng cửa sổ tam giác `smoothing_window = 5`, lọc đoạn nhiễu ngắn theo từng lớp (`background: 0.6s`, `disposing_materials: 0.6s`, mặc định `0.8s`), ngưỡng bất định chung `0.85` (hoặc tỷ lệ mốc không thấy vật thể `>= 80%` → `quality = uncertain`).

## Khởi chạy nhanh (1 cổng duy nhất — nạp video & xem kết quả trên cùng 1 trang)

Mở Terminal tại thư mục dự án và chạy:

```sh
/Users/endgame/Documents/GitHub/TGMT/.venv/bin/python app.py
```

Sau đó mở trình duyệt tại `http://127.0.0.1:8765` (có thể đổi cổng bằng `--port 8765`). Trang `index.html` tích hợp sẵn khu vực **Nạp video mới** (tối đa 2 GB) và hiển thị trực tiếp kết quả phân tích 6 bước, trình phát tua từng mốc và nút tải `predictions.csv` trên cùng một cổng.

*(Tuỳ chọn cũ: nếu vẫn muốn mở riêng trang Streamlit `phan_tich.py`, chạy `streamlit run phan_tich.py --server.address 127.0.0.1 --server.port 8766 --server.headless true`.)*

## Cài đặt môi trường mới (khi không dùng `.venv` sẵn có)

```sh
python3 -m venv .venv-b4
source .venv-b4/bin/activate
pip install -r requirements-b4.txt
streamlit run phan_tich.py --server.address 127.0.0.1 --server.port 8766 --server.headless true
```

## Cách sử dụng

1. Tải lên một tệp video mới (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`).
2. Nếu video ghi trọn bài thực hành từ đầu đến hết (không bị cắt đầu/đuôi), có thể bật ô xác nhận **video ghi trọn bài** (mặc định tắt; có thể bật/tắt lại ngay sau khi phân tích mà không cần chạy lại mô hình).
3. Bấm nút **Phân tích video** để bắt đầu suy luận YOLO11 + MS-TCN và chấm trực tiếp 6 bước (S1–S6) qua `cham_video.score()`.
4. Xem 6 thẻ nhận xét tiếng Việt (trạng thái `Đạt` / `Có lỗi` / `Cần người chấm xem lại` / `Chưa đủ bằng chứng`, lý do, mã lỗi nếu có) và bấm nút **Phát lại** trên từng bước để tua và tự động phát đúng đoạn đó trên trình phát video vừa tải lên.
5. Mở mục thu gọn **Dữ liệu kỹ thuật, bảng đoạn hành động và CSV** để xem chi tiết thông số, bảng đoạn hoặc bấm **Tải predictions.csv** (đúng 6 cột `video_id,start_s,end_s,action,confidence,quality`) khi cần đối chiếu thêm bằng CLI:

```sh
python3 cham_video.py predictions.csv
```

## Lưu ý và giới hạn

- Ứng dụng chỉ cache tài nguyên mô hình (`@st.cache_resource`), không cache kết quả dự đoán giữa các lần tải tệp. Khi đổi tệp hoặc xóa tệp tải lên, toàn bộ kết quả, lỗi, đoạn đang phát lại và ô xác nhận trọn bài đều được xóa sạch.
- **Không suy diễn bằng chứng từ độ tin cậy mô hình:** `phan_tich.py` chỉ truyền danh sách `Span` thực tế (với `reliable = (quality == "ok" and confidence >= 0.8)`) và `evidence = []` vào `cham_video.score()`. Ứng dụng không bao giờ tự tạo bằng chứng `clear`, `bare_hand_tool` hay `pause` từ `confidence`; trạng thái bất định luôn được giữ nguyên kèm mốc gợi ý phát lại.
- **Xem trước tương thích trình duyệt:** Video `.mp4` (H.264) và `.webm` (VP8/VP9/AV1) được phát trực tiếp từ đúng byte tải lên. Với các định dạng/codec trình duyệt khó phát (`.mov`, `.avi`, `.mkv`, `mp4v`, `hevc`...), nếu có `imageio-ffmpeg` (hoặc `ffmpeg` hệ thống), ứng dụng tự tạo bản xem trước MP4 (H.264) giữ nguyên mốc thời gian trong khi mô hình vẫn suy luận trực tiếp trên video gốc.
- Video tải lên được ghi ra tệp tạm thời để OpenCV kiểm tra khả năng đọc (giữ nguyên tự xoay khung hình `CAP_PROP_ORIENTATION_AUTO`) và tự xóa ngay sau khi suy luận xong.
- **Lấy mẫu khung hình khi video rớt khung / FPS < 5 Hz (`phancuahuy/src/predictor.py`):** Khi một khung hình nhảy qua nhiều mốc `0.2s`, `features` được sao chép cho mọi mốc trung gian nhưng `detections` chỉ ghi ở mốc cuối (`tick == target_end_tick`). `detection/yolo_extractor.py` giữ đúng hành vi này để khớp dữ liệu huấn luyện của Mạnh; vì vậy các mốc trung gian khi rớt khung sẽ dùng giá trị mặc định (`DEFAULT_DIST = 1.5`, tốc độ `0.0`) cho 17 đặc trưng khoảng cách/tốc độ.
- **Sai lệch tài liệu ở nhánh gốc `phancuamanh`:** Tệp `mstcn/README.md` của nhánh gốc vẫn mô tả cấu hình cũ (25 đặc trưng, 32 kênh, 6 tầng, ngưỡng `0.80`), trong khi mã nguồn thực tế và checkpoint trong `mstcn/outputs/` là bản nâng cấp 46 đặc trưng, 64 kênh, 7 tầng, `GroupNorm`, ngưỡng `0.85`. Dự án bám theo checkpoint và mã thực thi thực tế.
- **Chất lượng nhận diện từng lớp:** Trên tập `val` (18 video, 5.765 mốc), checkpoint `mstcn_best.pt` đạt Frame Accuracy `69.02%`, Macro-F1 `63.18%`, Edit Score `89.31%` (`F1@10/25/50 = 84.79% / 78.96% / 62.14%`). Các hành động ngắn hoặc dễ khuất vật thể (`disposing_materials` F1 `0.363`, `placing_gauze` F1 `0.454`, `wiping_wound` F1 `0.510`) có xu hướng bị gắn `quality = uncertain` nhiều hơn ở ngưỡng `0.85`.
- **Phiên bản `scikit-learn`:** `models/mstcn/scaler.joblib` được lưu bằng `scikit-learn 1.9.1` (khớp `.venv` của TGMT). Chạy trên phiên bản `scikit-learn` khác có thể phát sinh cảnh báo tương thích khi giải tuần tự `joblib`.
- Khi chạy bằng CPU, tốc độ suy luận phụ thuộc vào thời lượng và độ phân giải video.

### Phạm vi kiểm thử độc lập

Nhánh Mạnh tại commit nêu trên xếp cả 18 video P04 vào train trong mstcn/labels/split.csv. Hàm chia_tap đọc tệp này. Trường test trong metadata.csv không phải tập dùng bởi mã huấn luyện. Khi báo cáo khả năng tổng quát hóa của checkpoint này, cần dùng người thực hiện chưa xuất hiện trong train hoặc val.
