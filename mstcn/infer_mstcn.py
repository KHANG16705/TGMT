"""Script suy luận độc lập MS-TCN cho pipeline End-to-End (YOLO11 -> MS-TCN -> FSM).

Không cần thư mục labels/ (actions.csv, split.csv). Chỉ cần:
- File features.csv do YOLO11 của Huy sinh ra cho 1 video mới
- Bộ trọng số trong outputs/: mstcn_best.pt, scaler.joblib, config.json

Cách dùng từ CLI:
    python infer_mstcn.py path/to/features.csv -o predictions.csv

Cách import trực tiếp trong Streamlit:
    from infer_mstcn import du_doan_tu_features_csv
    df_segments = du_doan_tu_features_csv("path/to/features.csv", model_dir="outputs")
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


# =============================================================================
# 1. Kiến trúc MS-TCN (khớp chính xác với b4_mo_hinh.py lúc huấn luyện)
#    Siêu tham số: num_stages=3 (1 đầu + 2 tinh chỉnh), num_layers=6,
#                  num_f_maps=32, dim=25, num_classes=8, dropout=0.2
# =============================================================================
class KhoiThoiGian(nn.Module):
    def __init__(self, so_kenh, do_gian):
        super().__init__()
        self.xu_ly = nn.Sequential(
            nn.Conv1d(so_kenh, so_kenh, kernel_size=3, padding=do_gian, dilation=do_gian),
            nn.ReLU(),
            nn.Conv1d(so_kenh, so_kenh, kernel_size=1),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        return x + self.xu_ly(x)


class MotGiaiDoan(nn.Module):
    def __init__(self, so_dau_vao, so_lop, so_kenh=32):
        super().__init__()
        self.mang = nn.Sequential(
            nn.Conv1d(so_dau_vao, so_kenh, kernel_size=1),
            *(KhoiThoiGian(so_kenh, 2 ** i) for i in range(6)),
            nn.Conv1d(so_kenh, so_lop, kernel_size=1),
        )

    def forward(self, x):
        return self.mang(x)


class MSTCN(nn.Module):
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
        for mang in self.tinh_chinh:
            xac_suat = torch.softmax(ket_qua, dim=1)
            ket_qua = mang(xac_suat)
            cac_giai_doan.append(ket_qua)
        return torch.stack(cac_giai_doan)


# =============================================================================
# 2. Đọc features.csv của Huy & nạp model/scaler/config
# =============================================================================
def tai_mo_hinh(model_dir):
    """Nạp mstcn_best.pt, scaler.joblib và config.json từ thư mục model_dir."""
    model_dir = Path(model_dir)
    checkpoint = torch.load(model_dir / "mstcn_best.pt", map_location="cpu", weights_only=True)
    scaler = joblib.load(model_dir / "scaler.joblib")
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    ten_lop = checkpoint["hanh_dong"]
    cot_dac_trung = checkpoint["cot_dac_trung"]
    nguong_tin_cay = float(cfg.get("uncertainty_threshold", {}).get("nguong", 0.80))

    model = MSTCN(len(cot_dac_trung), len(ten_lop))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, scaler, ten_lop, cot_dac_trung, nguong_tin_cay


def chuan_hoa_bang_features(df):
    """Chuẩn hóa tên cột time_sec -> time_s và bỏ đuôi .mp4 ở video_id."""
    bang = df.copy()
    if "time_sec" in bang.columns and "time_s" not in bang.columns:
        bang = bang.rename(columns={"time_sec": "time_s"})
    if "source_frame_idx" in bang.columns and "source_frame_index" not in bang.columns:
        bang = bang.rename(columns={"source_frame_idx": "source_frame_index"})
    if "video_id" not in bang.columns:
        bang["video_id"] = "uploaded_video"
    bang["video_id"] = bang["video_id"].astype(str).str.removesuffix(".mp4")
    return bang


# =============================================================================
# 3. Suy luận + hậu xử lý gộp đoạn ra predictions.csv
# =============================================================================
def du_doan_tu_dataframe(df_features, model_dir="outputs", nguong_tin_cay=None, duration_s=None):
    """Nhận DataFrame features.csv (1 hoặc nhiều video) -> trả về (df_segments, df_ticks)."""
    model, scaler, ten_lop, cot_dac_trung, nguong_mac_dinh = tai_mo_hinh(model_dir)
    nguong = nguong_mac_dinh if nguong_tin_cay is None else float(nguong_tin_cay)

    bang_all = chuan_hoa_bang_features(df_features)
    thieu_cot = [c for c in cot_dac_trung if c not in bang_all.columns]
    if thieu_cot:
        raise ValueError(f"features.csv thiếu các cột đặc trưng: {thieu_cot}")

    cac_moc_list = []
    cac_doan_list = []

    with torch.no_grad():
        for video_id, bang in bang_all.groupby("video_id", sort=True):
            bang = bang.sort_values("time_s").reset_index(drop=True)
            # Tạo tensor (1, D=25, T) sau khi chuẩn hóa bằng StandardScaler đã fit trên train.
            x = scaler.transform(bang[cot_dac_trung])
            x_tensor = torch.tensor(x.T, dtype=torch.float32).unsqueeze(0)

            # Lấy logits giai đoạn cuối cùng (8 lớp × T mốc) -> softmax lấy xác suất lớn nhất.
            diem = model(x_tensor)[-1][0]
            do_tin_cay, ma_lop = diem.softmax(dim=0).max(dim=0)

            bang_moc = pd.DataFrame({
                "video_id": video_id,
                "time_s": bang["time_s"].to_numpy(),
                "action": [ten_lop[i] for i in ma_lop.tolist()],
                "confidence": do_tin_cay.tolist(),
                "total_detections": bang["total_detections"].fillna(0).to_numpy(),
            })
            cac_moc_list.append(bang_moc)

            buoc_thoi_gian = float(bang_moc["time_s"].diff().median()) if len(bang_moc) > 1 else 0.2
            if not np.isfinite(buoc_thoi_gian) or buoc_thoi_gian <= 0:
                buoc_thoi_gian = 0.2

            bat_dau = 0
            for i in range(1, len(bang_moc) + 1):
                if i == len(bang_moc) or bang_moc.loc[i, "action"] != bang_moc.loc[bat_dau, "action"]:
                    doan = bang_moc.iloc[bat_dau:i]
                    conf = float(doan["confidence"].mean())
                    ty_le_rong = float((doan["total_detections"] == 0).mean())
                    quality = "uncertain" if (conf < nguong or ty_le_rong >= 0.8) else "ok"

                    start_s = round(float(doan["time_s"].iloc[0]), 3)
                    end_s = round(float(doan["time_s"].iloc[-1]) + buoc_thoi_gian, 3)
                    if duration_s is not None:
                        end_s = min(end_s, round(float(duration_s), 3))

                    if end_s > start_s:
                        cac_doan_list.append({
                            "video_id": video_id,
                            "start_s": start_s,
                            "end_s": end_s,
                            "action": doan["action"].iloc[0],
                            "confidence": round(conf, 4),
                            "quality": quality,
                            "visibility": "unknown",
                        })
                    bat_dau = i

    return pd.DataFrame(cac_doan_list), pd.concat(cac_moc_list, ignore_index=True)


def du_doan_tu_features_csv(features_csv_path, model_dir="outputs", nguong_tin_cay=None, duration_s=None):
    """Đọc 1 file features.csv và trả về DataFrame predictions (video_id, start_s, end_s, action, confidence, quality)."""
    df = pd.read_csv(features_csv_path)
    df_segments, _ = du_doan_tu_dataframe(
        df, model_dir=model_dir, nguong_tin_cay=nguong_tin_cay, duration_s=duration_s
    )
    return df_segments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Suy luận MS-TCN từ features.csv ra predictions.csv")
    parser.add_argument("features_csv", help="Đường dẫn file features.csv do YOLO11 xuất ra")
    parser.add_argument("-m", "--model-dir", default=str(Path(__file__).resolve().parent / "outputs"),
                        help="Thư mục chứa mstcn_best.pt, scaler.joblib, config.json")
    parser.add_argument("-o", "--output", default="predictions_single.csv",
                        help="Đường dẫn lưu predictions.csv đầu ra")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Ghi đè ngưỡng confidence (mặc định đọc từ config.json = 0.80)")
    parser.add_argument("--duration", type=float, default=None,
                        help="Thời lượng video thực tế (giây) để chặn end_s không vượt cuối video")
    args = parser.parse_args()

    df_pred = du_doan_tu_features_csv(
        args.features_csv,
        model_dir=args.model_dir,
        nguong_tin_cay=args.threshold,
        duration_s=args.duration,
    )
    df_pred.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Đã xuất {len(df_pred)} đoạn cho {df_pred['video_id'].nunique()} video -> {args.output}")
