# Ứng dụng YOLO Nhận Diện Vật Thể (`thigiacmaytinhfinal`)

Ứng dụng desktop (Python + Tkinter + Ultralytics YOLO Detection) hỗ trợ kiểm tra dataset từ Khang, huấn luyện mô hình YOLO, đánh giá chi tiết từng lớp và chạy nhận diện hàng loạt trên 54 video quy trình để bàn giao dữ liệu thời gian cho Mạnh.

---

## 1. Cài đặt lần đầu & mở ứng dụng

1. Mở PowerShell trong thư mục `thigiacmaytinhfinal` (nếu chưa có `.venv`):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Nếu máy có GPU NVIDIA hỗ trợ CUDA, cài thêm PyTorch bản CUDA theo hướng dẫn chính thức của PyTorch trước hoặc sau bước trên.)*
2. Mở ứng dụng: **nhấp đúp `Chay_App.bat`** (hoặc chạy trong Terminal VS Code: `.\.venv\Scripts\python.exe .\src\main.py`).
   - App mở được bình thường ngay cả khi chưa có dataset từ Khang (khi đó app báo `"Đang chờ dataset từ Khang"`). Nếu bạn đã có sẵn `best.pt`, vẫn mở tab **`3. Nhận diện ảnh/video`** để chạy độc lập ngay.

---

## 2. Bỏ ZIP của Khang vào đâu & cách Train

1. Chép tệp `.zip` (hoặc thư mục giải nén) Khang gửi vào thư mục:
   `data/01_dataset_tu_khang/`
2. Mở tab **`1. Huấn luyện`**:
   - Bấm **`Chọn dataset`** (mở mặc định tại `01_dataset_tu_khang`) để chọn ZIP hoặc thư mục.
   - Bấm **`Kiểm tra dữ liệu`** để app đọc `data.yaml`, kiểm tra ảnh/nhãn, ảnh âm, ảnh trùng và kiểm tra xem các khung từ cùng 1 video có bị trộn chéo giữa `train`/`val`/`test` hay không.
   - Nếu hợp lệ (hoặc sau khi xác nhận phương án chia lại theo video gốc), bấm **`Chuẩn bị bản làm việc`** (tự lưu vào `data/02_dataset_da_chuan_bi/`, giữ nguyên ZIP gốc và không nhân bản khi chọn lại cùng một ZIP).
   - Chỉnh `Epochs`, `Kích thước ảnh`, `Batch` (mặc định dùng `yolo11n.pt`; lần train đầu sẽ tải trọng số nền nếu chưa có trong máy) rồi bấm **`Train`**.
3. Mỗi lượt train lưu tại `runs/train/<ma_luot_train>/`:
   - `weights/best.pt`: mô hình tốt nhất theo tập `validation`.
   - `weights/last.pt`: checkpoint ở epoch cuối.
   - `danh_gia/`: toàn bộ biểu đồ và bảng điểm.

---

## 3. Xem lớp nào yếu / hay bỏ sót ở đâu

1. Chuyển sang tab **`2. Đánh giá mô hình`** (hoặc bấm nút **`Xem đánh giá`** ngay sau khi train xong).
2. Chọn lượt train và chọn tập **`validation`** hoặc **`test`** (nếu bộ dữ liệu không có tập `test`, app sẽ báo chỉ có kết quả `validation`).
3. Bấm **`Sắp xếp Recall tăng dần`** để đưa các lớp bị bỏ sót nhiều nhất lên đầu bảng.
4. Chọn một lớp ở khung **Soi ví dụ sai / đúng** bên dưới để xem trực tiếp **ảnh gốc gắn nhãn đúng của Khang (bên trái)** đối chiếu với **ảnh YOLO dự đoán (bên phải)** kèm ngưỡng confidence & IoU đã dùng để đếm bắt đúng / bỏ sót / báo thừa.

---

## 4. Chạy 54 video quy trình & lấy thư mục gửi Mạnh

1. Bỏ 54 video vào thư mục:
   `data/03_video_quy_trinh/`
   *(App không tự đưa các video này vào tập train.)*
2. Mở tab **`3. Nhận diện ảnh/video`**:
   - Chọn tệp `weights/best.pt` (hoặc bấm **`Dùng best.pt mới nhất`**).
   - Bấm **`Chọn thư mục video`** và trỏ tới `data/03_video_quy_trinh/` → kiểm tra danh sách và tổng số video hiển thị.
   - Giữ hoặc chỉnh `Confidence`, `Tần suất lấy mẫu` (mặc định `5` lần/giây) và tùy chọn xuất video vẽ khung, rồi bấm **`Chạy tất cả`**.
3. Khi chạy xong, kết quả lưu trong `runs/nhan_dien/<ma_luot_chay>/`:
   - **`ban_giao_cho_Manh/`** (kèm **`tong_hop.csv`**): bấm nút **`Mở thư mục bàn giao cho Mạnh`** để lấy dữ liệu nhẹ (`detections.csv`, `features.csv`, `feature_schema.json` cho từng `video_id`) gửi cho Mạnh mà không cần gửi kèm video nặng.
   - **`video_xem_lai/`**: chứa các video đã vẽ khung để bạn tự kiểm tra lại bằng trình phát Windows.
