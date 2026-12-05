# Phiếu chấm video thực hành chăm sóc vết thương · Bản 0.1

**Trạng thái:** Bản dự thảo để hai thành viên chấm thử và người hướng dẫn duyệt. Phạm vi là bài quay của nhóm. “Đạt” nghĩa là hình ảnh khớp thao tác và thứ tự trong bài mẫu. Chất lượng sát khuẩn, độ sạch và hiệu quả điều trị nằm ngoài các tiêu chí quan sát này.

## 1. Chấm từng bước

| Bước | Dấu hiệu trong bài mẫu | Câu hiển thị khi đủ bằng chứng |
|---|---|---|
| S1 · Vệ sinh tay đầu bài | Thấy động tác xoa tay trước khi mang găng. Phân biệt với xoa tay cuối bài bằng vị trí trong chuỗi. | Đã thấy thao tác vệ sinh tay trước khi mang găng. |
| S2 · Mang găng | Thấy thao tác đeo găng trước khi bắt đầu xử lý vết thương. | Đã thấy bước mang găng. |
| S3 · Lau vết thương và bỏ bông | Thấy động tác lau bằng bông, sau đó bỏ vật liệu đã dùng. Ghi hai đoạn riêng nếu cần. | Đã thấy thao tác lau và bỏ bông trước khi đặt gạc. |
| S4 · Đặt gạc | Thấy đặt gạc lên vùng thực hành sau thao tác lau. Đánh dấu cả lần đặt đầu nếu người tập nhấc ra làm lại. | Đã thấy đặt gạc sau bước lau. |
| S5 · Cố định gạc | Thấy dán băng để giữ gạc sau khi đặt. Thời gian đang dán vẫn thuộc S5. | Đã thấy thao tác dán băng cố định gạc. |
| S6 · Thu dọn và vệ sinh tay | Theo dõi chuỗi tháo găng, bỏ vật liệu và xoa tay cuối bài. Nếu đã xác nhận E02, ghi phần S6 thực sự nhìn thấy và ghi chú vì sao thiếu thao tác tháo găng. | Đã thấy tháo găng, bỏ vật liệu và vệ sinh tay cuối bài. |

Chấm **Đạt** khi thấy đủ các thành phần và đúng thứ tự; **Có lỗi** khi khớp một quy tắc bên dưới. Nếu thấy sai khác chưa có mã, ghi **Cần người chấm xem lại** và mô tả dấu hiệu. Nếu hình bị che, video bị cắt hoặc dự đoán quá yếu để kết luận, ghi **Chưa đủ bằng chứng** cho phần bị ảnh hưởng. Chỉ xác nhận bỏ bước khi xem được trọn bài và khoảng đáng lẽ xuất hiện bước đó đủ rõ. Không dùng tên tệp làm đáp án.

## 2. Gán mã lỗi và mốc phát lại

Lưu riêng đoạn phát lại và thời điểm đủ bằng chứng để kết luận. Với clip đã gán nhãn, đối chiếu đoạn phát lại với event_start/event_end và thời điểm phát hiện với earliest_detectable_time trong errors.csv. Khi cần xem diễn biến về sau để phân loại, ghi riêng mốc dấu hiệu đầu và mốc xác nhận cuối cùng.

| Mã | Điều kiện kết luận | Mốc bằng chứng và đoạn xem lại | Phản hồi cho người tập |
|---|---|---|---|
| E01 · Bỏ S1 | Thấy rõ từ đầu bài đến khi người tập mang găng mà chưa có động tác xoa tay đầu bài. | Khi xác định được thao tác mang găng; cho xem lại từ đầu bài đến đoạn mang găng. | Bạn bắt đầu mang găng khi chưa thực hiện bước vệ sinh tay đầu bài. |
| E02 · Bỏ S2 | Chưa thấy đeo găng và nhìn rõ tay trần sử dụng dụng cụ ở bước xử lý vết thương. | Khi thấy rõ tay trần thao tác với dụng cụ; phát lại đoạn cầm dụng cụ. Tay khuất thì chuyển sang chưa đủ bằng chứng. | Ở đoạn này bạn dùng tay trần cầm dụng cụ sau khi bỏ qua bước mang găng. |
| E03 · Bỏ S3 | Đặt gạc khi chưa lau, và hết bài vẫn không có thao tác lau trong phần video quan sát được đầy đủ. | Dấu hiệu đầu ở lần đặt gạc đầu tiên; xác nhận bỏ hẳn sau khi rà hết bài. Phát lại đoạn chuyển sang đặt gạc. | Bạn đã đặt gạc và bỏ qua bước lau vết thương trong bài thực hành. |
| E04 · Đảo S3/S4 | Thấy đặt gạc trước, sau đó mới lau. Dù đã đặt lại gạc, lần đảo thứ tự vẫn được ghi nhận. | Đánh dấu lần đặt gạc đầu; xác nhận E04 khi thấy lau sau đó. Cho xem cả hai đoạn. Cùng một lần đặt gạc chỉ chọn một trong E03 hoặc E04. | Bạn đặt gạc trước bước lau. Xem lại lần đặt gạc đầu tiên và đoạn lau sau đó. |
| E08 · Dừng giữa bước | Đề xuất theo nhãn hiện có: khoảng dừng liên tục giữa hai bước vượt 20 giây. Dữ liệu có S3→S4 và S5→S6. Phạm vi các cặp bước khác chờ duyệt. | Tính từ cuối bước trước đến lúc bắt đầu bước sau, khi quan sát được khoảng dừng. Mốc cảnh báo là mốc quan sát đầu tiên vượt 20 giây; đúng 20 giây chưa đạt điều kiện. Phát lại cả khoảng dừng. | Bạn dừng {số giây} giây giữa {bước trước} và {bước sau}, vượt ngưỡng của bài tập. |

Ngưỡng E08 lấy từ kịch bản của nhóm. Một đoạn dài đang dán băng, đoạn mất hình hoặc nhãn mô hình “background” đơn lẻ chưa đủ để xác nhận người tập đứng chờ. Năm mã trên là các mã có ví dụ trong dữ liệu đã đối chiếu.

## 3. Chấm thử trước khi duyệt

Hai người chấm độc lập trên bản video ẩn tên kịch bản, chưa mở đáp án. Mỗi người ghi **mã clip, bước, trạng thái, mã lỗi, dấu hiệu quan sát, đoạn phát lại và mốc đủ bằng chứng**. Sau đó mới đối chiếu với nhau và nhãn gốc. Giữ P04 riêng cho kiểm thử cuối.

| Clip dùng đối chiếu | Kết quả mong đợi theo nhãn hoặc ghi chú |
|---|---|
| P03_NORMAL_T01 | Đủ S1–S6, không lỗi; S5 kéo dài khi đang dán không phải E08. |
| P02_E03_T01 | Đặt gạc từ khoảng 26,5 giây; bỏ hẳn bước lau. |
| P02_E04_T01 | Đặt gạc lần đầu 24,0–28,5 giây rồi mới lau từ khoảng 30,5 giây. Chấm E04. |
| P02_E08_T01 | Khoảng dừng S5→S6 từ 47,5 đến 68,5 giây; nhãn gốc ghi mốc phát hiện 67,5 giây. Đây chính là biên 20 giây; cần duyệt cách làm tròn mốc so với điều kiện vượt 20 giây. |
| P03_E08_T01 | Ghi chú cho biết khoảng dừng 16,5 giây, actual_errors=NONE và usable=no. Dùng để thảo luận biên E08; loại khỏi tính điểm mô hình. |
| P03_NORMAL_T03 | Ghi chú cho biết đoạn bỏ bông bị khuất một phần. Hai người ghi riêng phần nhìn được; nếu thiếu bằng chứng thì không kết luận người tập bỏ bông. |

**Phiếu duyệt:** Hai người chấm ghi lại các bất đồng về bước, mã lỗi và mốc thời gian. Người hướng dẫn xác nhận thứ tự S1–S6, điều kiện từng lỗi, cách xử lý cảnh bị che, cặp bước áp dụng E08 và cách tính tại biên 20 giây. Ghi người duyệt, ngày và các thay đổi trước khi dùng làm đáp án chính thức.

Nguồn đối chiếu: [các gói metadata.csv, actions.csv và errors.csv của P01–P03](https://drive.google.com/drive/folders/1s2Ddrc68jf7NPKueaGFheEWunU8dCHeX) và bảng doi-chieu-72-video.csv trong thư mục dự án.
