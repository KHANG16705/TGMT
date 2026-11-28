"""Kiến trúc mạng MS-TCN 3 giai đoạn (khớp 100% checkpoint mstcn_best.pt của Mạnh).

Siêu tham số đã huấn luyện:
- num_stages = 3 (1 giai đoạn đầu + 2 giai đoạn tinh chỉnh)
- num_layers = 6 (dilation = 1, 2, 4, 8, 16, 32 -> vùng nhìn 127 mốc ~25.4s ở 5 Hz)
- num_f_maps = 32 kênh ẩn
- dim = 25 đặc trưng đầu vào từ YOLO11
- num_classes = 8 nhãn hành động, dropout = 0.2

Lưu ý quan trọng: Tên các thuộc tính (`giai_doan_dau`, `tinh_chinh`, `mang`, `xu_ly`)
được giữ nguyên như `mstcn/b4_mo_hinh.py` để nạp trực tiếp `state_dict` trong
`models/mstcn/mstcn_best.pt` với `strict=True` mà không cần ánh xạ lại khóa.
"""

from __future__ import annotations

import torch
from torch import nn


class KhoiThoiGian(nn.Module):
    """Khối tích chập 1D giãn nở có kết nối dư (Dilated Residual Block)."""

    def __init__(self, so_kenh: int, do_gian: int) -> None:
        super().__init__()
        # Conv1d(kernel=3, padding=d, dilation=d) giữ nguyên độ dài chuỗi T.
        self.xu_ly = nn.Sequential(
            nn.Conv1d(so_kenh, so_kenh, kernel_size=3, padding=do_gian, dilation=do_gian),
            nn.ReLU(),
            nn.Conv1d(so_kenh, so_kenh, kernel_size=1),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.xu_ly(x)


class MotGiaiDoan(nn.Module):
    """Một giai đoạn TCN: chiếu vào 32 kênh -> 6 tầng giãn nở -> chiếu ra 8 lớp."""

    def __init__(self, so_dau_vao: int, so_lop: int, so_kenh: int = 32) -> None:
        super().__init__()
        self.mang = nn.Sequential(
            nn.Conv1d(so_dau_vao, so_kenh, kernel_size=1),
            *(KhoiThoiGian(so_kenh, 2**layer) for layer in range(6)),
            nn.Conv1d(so_kenh, so_lop, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mang(x)


class MSTCN(nn.Module):
    """Mạng MS-TCN 3 giai đoạn dùng để phân đoạn hành động theo thời gian."""

    def __init__(self, so_dau_vao: int, so_lop: int, so_kenh: int = 32) -> None:
        super().__init__()
        self.giai_doan_dau = MotGiaiDoan(so_dau_vao, so_lop, so_kenh=so_kenh)
        self.tinh_chinh = nn.ModuleList(
            [
                MotGiaiDoan(so_lop, so_lop, so_kenh=so_kenh),
                MotGiaiDoan(so_lop, so_lop, so_kenh=so_kenh),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Giai đoạn 1 dự đoán từ chuỗi đặc trưng (B, 25, T).
        ket_qua = self.giai_doan_dau(x)
        cac_giai_doan = [ket_qua]

        # Các giai đoạn tinh chỉnh nhận xác suất softmax của giai đoạn trước để làm mượt nhiễu.
        for mang in self.tinh_chinh:
            xac_suat = torch.softmax(ket_qua, dim=1)
            ket_qua = mang(xac_suat)
            cac_giai_doan.append(ket_qua)

        # Trả về shape (3_giai_doan, B, 8_lop, T); khi suy luận lấy giai đoạn cuối [-1].
        return torch.stack(cac_giai_doan)
