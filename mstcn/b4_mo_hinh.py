import torch
from torch import nn

from b3_chuoi_video import HANH_DONG, tao_chuoi


# Bước 4: định nghĩa kiến trúc mạng MS-TCN nâng cấp (GroupNorm + 64 kênh + 7 tầng giãn nở).


class KhoiThoiGian(nn.Module):
    """Khối tích chập 1D giãn nở (Dilated Residual Block) có GroupNorm ổn định cho batch=1."""

    def __init__(self, so_kenh, do_gian, dropout=0.3):
        super().__init__()
        self.xu_ly = nn.Sequential(
            nn.Conv1d(
                so_kenh, so_kenh, kernel_size=3,
                padding=do_gian, dilation=do_gian,
            ),
            nn.GroupNorm(8, so_kenh),
            nn.ReLU(),
            nn.Conv1d(so_kenh, so_kenh, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.xu_ly(x)


class MotGiaiDoan(nn.Module):
    """Một stage TCN gồm Conv1x1 chiếu vào so_kenh -> so_tang khối giãn nở (2^0..2^(so_tang-1)) -> Conv1x1 ra 8 lớp."""

    def __init__(self, so_dau_vao, so_lop, so_kenh=64, so_tang=7, dropout=0.3):
        super().__init__()
        # 7 tầng dilation = 1..64 cho vùng nhìn (receptive field) = 255 mốc (~51 giây ở 5 Hz).
        self.mang = nn.Sequential(
            nn.Conv1d(so_dau_vao, so_kenh, kernel_size=1),
            *(KhoiThoiGian(so_kenh, 2 ** i, dropout=dropout) for i in range(so_tang)),
            nn.Conv1d(so_kenh, so_lop, kernel_size=1),
        )

    def forward(self, x):
        return self.mang(x)


class MSTCN(nn.Module):
    """Mạng 3 giai đoạn: Stage 1 dự đoán từ đặc trưng không gian–thời gian; Stage 2 & 3 tinh chỉnh chuỗi xác suất."""

    def __init__(self, so_dau_vao, so_lop, so_kenh=64, so_tang=7, dropout=0.3):
        super().__init__()
        self.so_kenh = so_kenh
        self.so_tang = so_tang
        self.giai_doan_dau = MotGiaiDoan(so_dau_vao, so_lop, so_kenh=so_kenh, so_tang=so_tang, dropout=dropout)
        self.tinh_chinh = nn.ModuleList([
            MotGiaiDoan(so_lop, so_lop, so_kenh=so_kenh, so_tang=so_tang, dropout=dropout),
            MotGiaiDoan(so_lop, so_lop, so_kenh=so_kenh, so_tang=so_tang, dropout=dropout),
        ])

    def forward(self, x):
        ket_qua = self.giai_doan_dau(x)
        cac_giai_doan = [ket_qua]

        for mang in self.tinh_chinh:
            xac_suat = torch.softmax(ket_qua, dim=1)
            ket_qua = mang(xac_suat)
            cac_giai_doan.append(ket_qua)

        return torch.stack(cac_giai_doan)


if __name__ == "__main__":
    cac_tap, _ = tao_chuoi()
    video = cac_tap["train"][0]
    x = video["x"].unsqueeze(0)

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
