# Bước 3 · Bộ chấm video

Thực hiện tuần tự qua Antigravity. Người điều phối duyệt diff và chạy kiểm thử sau từng task.

- [x] DONE B3-01 · Rà và sửa các ca biên trong cham_video.py, bổ sung kiểm thử vào test_cham_video.py. Đảm bảo clip bị cắt đầu không bị kết luận E04 khi không thể loại trừ lần lau trước đó, E01 không báo khi có xoa tay trước đeo găng và bước chưa chắc chắn dẫn được tới đoạn cần xem nếu có. Xác minh bằng unittest và clip nhãn tay E04.
- [x] DONE B3-02 · Sau khi B3-01 đạt, đối chiếu dự đoán bàn giao 36 video và nhãn tay, cập nhật chay-bo-cham.md với kết quả, giới hạn và lệnh tái hiện. Kiểm tra cấu trúc sáu bước, lý do, mốc xem lại và phân biệt nhãn tay với dự đoán. Giữ P04 riêng.

B3-01 · Đã duyệt git diff, 13/13 unittest đạt; E04 xác nhận ở 30,5 giây. Claude hết quota; Gemini Neon High phân tích, Neon Low hoàn tất và bổ sung kiểm thử.

B3-02 · gemini-4-neon-low, kiểm tra thống kê và hướng dẫn. Đã duyệt diff, xác minh 36 video, 216 bước, 342 khoảng phát lại và so sánh E04.

## Bước 2 · Giao diện xem bài
- [x] DONE B2-01 · Antigravity gemini-4-neon-low, giao diện cục bộ cho P02_E04_T01. Phát clip, hiện sáu bước theo nguồn nhãn tay hoặc dự đoán, bấm từng khoảng để tua và phát lại. Duyệt diff và thử trong trình duyệt.

B2-01 · Đã duyệt diff, thử trên Chrome với video gốc chuyển MP4. Phát từ 24,0 đến 28,5 giây rồi tự dừng, đổi nguồn, đủ 6 bước và vừa màn hình 390 px. Để mở lại, chạy `uvx --from rangehttpserver python -m RangeHTTPServer 8765 --bind 127.0.0.1` trong thư mục dự án, rồi mở http://127.0.0.1:8765.

## Bước 4 · Phân tích video mới
- [x] DONE B4-01 · Antigravity gemini-4-neon-medium. Dùng bộ YOLO11 + scaler + MS-TCN đồng bộ trong TGMT, thêm giao diện tải video cục bộ, xuất đoạn hành động và CSV tương thích bộ chấm. Kiểm tra upload qua trình duyệt, video hỏng và tên tệp mới.

B4-01 · Đã rà git diff và kiểm tra trên Chrome: tải clip dưới tên thu-nghiem-moi.mp4, nhận 18 đoạn từ mô hình, tải CSV và đọc lại bằng cham_video.py đủ S1–S6. Thay bằng MP4 hỏng: xóa kết quả cũ và báo lỗi. Bộ chấm vượt 13 kiểm thử. Mốc được lấy mẫu mỗi 0,2 giây. Bộ trọng số đồng bộ lấy từ bản TGMT cục bộ.

- [x] DONE B4-01-FIX1 · Thay nguồn cục bộ của B4-01 bằng hai nhánh GitHub phancuahuy, phancuamanh. Đối chiếu trọng số, kiến trúc, đặc trưng, ngưỡng, bộ chuẩn hóa và chạy lại upload. Antigravity gemini-4-neon-medium.

Đã pull hai nhánh GitHub riêng, kiểm tra 5 tệp bằng đối chiếu byte. Trên Chrome, CSV của video P02_E04_T01 tải với tên mới có 13 đoạn khớp với kết quả chạy trực tiếp mã hai nhánh trên cùng video. Video hỏng được báo lỗi, bộ chấm đọc CSV và 13/13 unittest đạt.

## Bước 5 · Luồng tải video và nhận xét
- [x] DONE B5-01 · Antigravity gemini-4-neon-medium. Nối phan_tich.py với cham_video.score, hiển thị 6 bước, trạng thái, lý do, mã lỗi và nút phát lại đoạn của video tải lên. Giữ tính không chắc chắn, không suy diễn clear/bare_hand/pause từ confidence. Cho người dùng xác nhận video trọn bài. Kết quả và phát lại phải được xóa khi đổi hoặc xóa tệp. Duyệt diff và thử Chrome với video thật, đổi nguồn và tệp hỏng.

B5-01 · Đã duyệt diff, bổ sung thanh tiến độ đa giai đoạn và loại bỏ cảnh báo deprecation Streamlit; 29/29 unittest đạt (`test_cham_video.py` + `test_buoc5.py`, gồm cả kiểm thử luồng `AppTest` và giữ nguyên bất định/không suy diễn `clear`, `bare_hand_tool`, `pause`). Kiểm thử Chrome trực tiếp đạt trên cả hai trang: `127.0.0.1:8765` đổi nguồn Nhãn tay/Dự đoán và dẫn đúng sang `127.0.0.1:8766`; `127.0.0.1:8766` tải video thật đổi tên (`video-that-b5.mp4`, 13 đoạn), hiển thị đủ S1–S6 (`2/6 Đạt`, `4/6 Chưa đủ bằng chứng`, `0/6 Có lỗi`), phát lại S4 (`34.6s–38.0s`, tự dừng `38.15s`) và S1 (`2.2s–8.0s`, tự dừng `8.01s`), bật/tắt xác nhận trọn bài không chạy lại mô hình, đổi trực tiếp sang tệp hỏng (`video-hong-b5.mp4`) xóa sạch kết quả/phát lại/checkbox và báo lỗi tiếng Việt, xóa tệp trở về trạng thái ban đầu sạch sẽ (0 lỗi console). Giữ P04 riêng cho Bước 6.
