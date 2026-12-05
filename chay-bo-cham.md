# Chấm video từ kết quả nhận diện

Mở Terminal tại thư mục dự án. Tệp du-lieu/predictions.csv là bản dự đoán của nhóm lấy từ thư mục bàn giao, gồm 479 đoạn của 36 video. Dữ liệu này dùng để thử luồng của ứng dụng.

Chấm một video trong bản bàn giao:

```sh
python3 cham_video.py du-lieu/predictions.csv --video-id P02_E04_T01 --output ket-qua.json
```

Bỏ tùy chọn --video-id để chấm toàn bộ video trong tệp. JSON trả về danh sách videos; mỗi video có steps cho sáu bước S1–S6 và errors cho các lỗi đủ bằng chứng. Giao diện dùng các khoảng start_s/end_s trong replay để tua đến đoạn liên quan. Thời điểm confirmed_at_s có thể muộn hơn đoạn cần xem lại.

## Bằng chứng bổ sung

Chỉ dùng --full-clip cho đầu vào đã được xác nhận quay trọn bài. Để cung cấp quan sát có mốc thời gian, dùng --evidence duong-dan.csv. Tệp bằng chứng có các cột video_id,start_s,end_s,kind. Các giá trị kind gồm clear (đã xác nhận nhìn rõ), occluded (bị che), bare_hand_tool (thấy tay trần dùng dụng cụ) và pause (đã xác nhận người tập dừng). Mỗi khoảng phải thuộc đúng video, tính bằng giây từ đầu clip. Nhãn background của mô hình không tự xác nhận một khoảng dừng. Chỉ số confidence mô tả độ tin cậy nhận diện hành động, không xác nhận tình trạng tay trần hay độ rõ của camera.

Khi dùng cho app, giữ các mục “chưa đủ bằng chứng” trong kết quả hiển thị. Bảng quy tắc của nhóm vẫn đang chờ người hướng dẫn duyệt, đặc biệt là phạm vi và ngưỡng E08. Để kiểm tra lại bộ chấm, chạy:

```sh
python3 -m unittest -v test_cham_video
```

## Thử một lỗi có đáp án đã biết

```sh
python3 cham_video.py du-lieu/vi-du-nhan-tay-E04.csv --full-clip
```

Đây là các đoạn trong actions.csv do nhóm gán tay cho P02_E04_T01, chuyển sang định dạng đầu vào để kiểm tra riêng quy tắc. Confidence bằng 1 và quality bằng ok biểu thị đoạn nhãn tay rõ trong ví dụ, không phải điểm của mô hình. Kết quả mong đợi là E04 tại S4: phát lại lần đặt gạc 24,0–28,5 giây và lần lau 30,5–33,5 giây. Bộ chấm xác nhận đảo thứ tự tại giây 30,5. Cùng video trong du-lieu/predictions.csv có các động tác này bị mô hình đánh dấu uncertain, nên kết quả khi dùng dự đoán thật khác với ví dụ nhãn tay.

## Kết quả đối chiếu bản bàn giao và nhãn tay

Lệnh tái hiện:

```sh
python3 cham_video.py du-lieu/predictions.csv
python3 cham_video.py du-lieu/predictions.csv --video-id P02_E04_T01
python3 cham_video.py du-lieu/vi-du-nhan-tay-E04.csv --full-clip
```

- **Dự đoán thô (`du-lieu/predictions.csv`, chế độ mặc định):** 36 video, 216 bước (đủ cấu trúc S1–S6 mỗi video, có `step_id`, `name`, `status`, `reason`, `replay` hợp lệ; 200/216 bước có tổng cộng 342 khoảng `replay`, tất cả nằm trong biên thời gian của từng video). Phân bố trạng thái: **88 Đạt** (S1: 33, S2: 26, S3: 0, S4: 11, S5: 18, S6: 0), **128 Chưa đủ bằng chứng** (S1: 3, S2: 10, S3: 36, S4: 25, S5: 18, S6: 36) và **0 Có lỗi** (0 lỗi trong `errors` trên cả 36 video).
- **So sánh `P02_E04_T01` giữa nhãn tay và dự đoán thô:**
  - *Nhãn tay (`du-lieu/vi-du-nhan-tay-E04.csv --full-clip`):* 4 bước `Đạt` (S1, S2, S5, S6), 1 bước `Chưa đủ bằng chứng` (S3), 1 bước `Có lỗi` (S4) với 1 lỗi `E04` xác nhận ở `30,5` giây (`replay` 24,0–28,5 giây và 30,5–33,5 giây).
  - *Dự đoán thô (`du-lieu/predictions.csv`, mặc định):* 1 bước `Đạt` (S1), 5 bước `Chưa đủ bằng chứng` (S2–S6) và 0 lỗi, vì các thao tác chính bị dự đoán `uncertain` và không có `--full-clip` hay `--evidence`.
- **Phạm vi và giới hạn:** `vi-du-nhan-tay-E04.csv` là nhãn tay sạch dùng để kiểm tra logic quy tắc, tách biệt hoàn toàn với dự đoán thô trong `predictions.csv`. Kết quả trên chỉ xác nhận luồng chấm, cấu trúc đầu ra và cơ chế từ chối kết luận khi thiếu bằng chứng; không phải đánh giá độ chính xác lâm sàng của mô hình hay hệ thống.
