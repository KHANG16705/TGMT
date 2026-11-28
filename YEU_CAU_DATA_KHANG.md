# Yêu Cầu Chuẩn Bị Dataset YOLO Cho Khang

Để ứng dụng của Huy kiểm tra tự động và huấn luyện được ngay không cần gán lại, Khang vui lòng xuất dataset theo đúng các quy ước sau:

## 1. Định dạng & Cấu trúc ZIP

- Xuất theo chuẩn **YOLO Detection (Ultralytics)**, đóng gói `.zip` chứa:
  - `data.yaml` (hoặc nằm gọn trong một thư mục gốc bên trong ZIP) khai báo đầy đủ `names` (đúng thứ tự mã lớp `0, 1, 2...`), `train`, `val` (hoặc `valid`), và `test` (nếu có).
  - Hỗ trợ cả cấu trúc `train/images` + `train/labels` lẫn `images/train` + `labels/train`.
- Tọa độ nhãn trong `.txt`: mỗi dòng đúng 5 giá trị `class_id x_center y_center width height` chuẩn hóa trong đoạn `[0, 1]`.

## 2. Quy ước ảnh âm (khung hình không có vật thể)

- **Bắt buộc tạo kèm file `.txt` rỗng (0 byte)** cùng tên với ảnh cho mọi ảnh âm đã xác nhận là không có vật thể nào (ví dụ `V03_frame_000120.jpg` đi kèm `V03_frame_000120.txt` rỗng).
- **Không bỏ trống/thiếu file `.txt`**: app phân biệt ảnh âm có file `.txt` rỗng là hợp lệ, còn ảnh thiếu hẳn file `.txt` sẽ bị cảnh báo là chưa gán nhãn xong.

## 3. Định danh video gốc cho từng ảnh (rất quan trọng)

Các khung hình cắt từ cùng một video **không được tách nửa vào `train`, nửa vào `val`/`test`**. Để app tự kiểm tra và chống rò rỉ dữ liệu theo video, vui lòng làm theo **1 trong 2 cách**:

- **Cách 1 (khuyên dùng):** Đặt tên file ảnh bắt đầu bằng mã video gốc, ví dụ:
  - `V01_frame_000015.jpg` đi với `V01_frame_000015.txt`
  - `V03_frame_001250.jpg` đi với `V03_frame_001250.txt`
- **Cách 2:** Nếu tên ảnh không có mã video (hoặc xuất qua tool tự đổi tên ngẫu nhiên), vui lòng đính kèm file **`video_mapping.csv`** đặt cạnh `data.yaml` với ít nhất 2 cột:
  ```csv
  image_name,video_id
  img_0001.jpg,V01
  img_0002.jpg,V03
  ```

## 4. Lưu ý trước khi nén ZIP gửi Huy

- Kiểm tra lại một lượt để tránh ảnh mờ nặng bị sót vật thể nhỏ, hoặc nhầm giữa các lớp tương tự nhau.
- Không cần đưa tập video thực hành đánh giá riêng vào tập `train`. Nếu muốn tách sẵn `val`/`test`, hãy tách nguyên từng video vào từng tập.
