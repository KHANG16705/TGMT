import torch
from torch import nn

from b3_chuoi_video import HANH_DONG, tao_chuoi


# Bước 4: định nghĩa kiến trúc mạng MS-TCN (Multi-Stage Temporal Convolutional Network).


class KhoiThoiGian(nn.Module):
    """Khối tích chập 1D giãn nở (Dilated Residual Block): nhìn xa theo thời gian mà không mất độ phân giải."""

    def __init__(self, so_kenh, do_gian):
        super().__init__()
        # Conv1d(kernel=3, dilation=d, padding=d) giữ nguyên chiều dài chuỗi T và mở rộng vùng nhìn 2*d + 1.
        # Conv1d(kernel=1) trộn thông tin giữa các kênh; Dropout(0.2) giảm overfit; cộng dư (x + xu_ly(x)) giữ gradient ổn định.
        self.xu_ly = nn.Sequential(
            nn.Conv1d(so_kenh, so_kenh, kernel_size=3,
                      padding=do_gian, dilation=do_gian),
            nn.ReLU(),
            nn.Conv1d(so_kenh, so_kenh, kernel_size=1),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        return x + self.xu_ly(x)


class MotGiaiDoan(nn.Module):
    """Một stage TCN gồm Conv1x1 chiếu vào 32 kênh -> 6 khối giãn nở (2^0..2^5) -> Conv1x1 ra 8 lớp."""

    def __init__(self, so_dau_vao, so_lop, so_kenh=32):
        super().__init__()
        # 6 tầng với dilation = 1, 2, 4, 8, 16, 32 cho vùng nhìn (receptive field) = 127 mốc (~25.4 giây ở 5 Hz).
        self.mang = nn.Sequential(
            nn.Conv1d(so_dau_vao, so_kenh, kernel_size=1),
            *(KhoiThoiGian(so_kenh, 2 ** i) for i in range(6)),
            nn.Conv1d(so_kenh, so_lop, kernel_size=1),
        )

    def forward(self, x):
        return self.mang(x)


class MSTCN(nn.Module):
    """Mạng 3 giai đoạn: Stage 1 dự đoán từ 25 đặc trưng; Stage 2 & 3 tinh chỉnh dựa trên xác suất Stage trước."""

    def __init__(self, so_dau_vao, so_lop):
        super().__init__()
        self.giai_doan_dau = MotGiaiDoan(so_dau_vao, so_lop)
        self.tinh_chinh = nn.ModuleList([
            MotGiaiDoan(so_lop, so_lop),
            MotGiaiDoan(so_lop, so_lop),
        ])

    def forward(self, x):
        ket_qua = self.giai_doan_dau(x)
        cac_giai_doan = [ket_qua]

        # Các giai đoạn sau nhận softmax(logits) của giai đoạn trước để sửa nhiễu giật cục giữa các mốc.
        for mang in self.tinh_chinh:
            xac_suat = torch.softmax(ket_qua, dim=1)
            ket_qua = mang(xac_suat)
            cac_giai_doan.append(ket_qua)

        # Trả về shape (3_giai_đoạn, batch, 8_lớp, T) để tính loss trên cả 3 giai đoạn (deep supervision).
        return torch.stack(cac_giai_doan)


if __name__ == "__main__":
    cac_tap, _ = tao_chuoi()
    video = cac_tap["train"][0]
    x = video["x"].unsqueeze(0)  # Thêm chiều batch cho một video.

    mo_hinh = MSTCN(so_dau_vao=x.shape[1], so_lop=len(HANH_DONG))
    mo_hinh.eval()
    with torch.no_grad():
        dau_ra = mo_hinh(x)

    print("Video:", video["video_id"])
    print("Đầu vào:", tuple(x.shape))
    print("Đầu ra:", tuple(dau_ra.shape))
    assert dau_ra.shape == (3, 1, len(HANH_DONG), len(video["y"]))
    assert torch.isfinite(dau_ra).all()
    print("Kiểm tra mô hình: OK")