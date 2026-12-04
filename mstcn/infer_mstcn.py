"""Script suy luận độc lập MS-TCN cho pipeline End-to-End (YOLO11 -> Tương tác không gian–thời gian -> MS-TCN -> Làm mượt -> FSM).

Cách dùng từ CLI:
    python infer_mstcn.py path/to/features.csv [-d path/to/detections.csv] -o predictions.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from b1_du_lieu import tinh_dac_trung_tuong_tac
from b4_mo_hinh import MSTCN
from b6_danh_gia import MIN_DURATION_BY_ACTION, SMOOTH_WINDOW, lam_muot_xac_suat, loc_doan_nhieu_ngan


def tai_mo_hinh(model_dir):
    """Nạp mstcn_best.pt, scaler.joblib và config.json từ thư mục model_dir."""
    model_dir = Path(model_dir)
    checkpoint = torch.load(model_dir / "mstcn_best.pt", map_location="cpu", weights_only=True)
    scaler = joblib.load(model_dir / "scaler.joblib")
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    ten_lop = checkpoint["hanh_dong"]
    cot_dac_trung = checkpoint["cot_dac_trung"]
    so_kenh = int(checkpoint.get("so_kenh", cfg.get("so_kenh", 64)))
    so_tang = int(checkpoint.get("so_tang", cfg.get("so_tang", 7)))
    dropout = float(checkpoint.get("dropout", 0.3))
    nguong_tin_cay = float(cfg.get("uncertainty_threshold", {}).get("nguong", 0.70))
    smooth_win = int(cfg.get("smoothing_window", SMOOTH_WINDOW))
    min_dur = cfg.get("min_duration_by_action", MIN_DURATION_BY_ACTION)

    model = MSTCN(len(cot_dac_trung), len(ten_lop), so_kenh=so_kenh, so_tang=so_tang, dropout=dropout)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, scaler, ten_lop, cot_dac_trung, nguong_tin_cay, smooth_win, min_dur


def chuan_hoa_bang_features(df):
    bang = df.copy()
    if "time_sec" in bang.columns and "time_s" not in bang.columns:
        bang = bang.rename(columns={"time_sec": "time_s"})
    if "source_frame_idx" in bang.columns and "source_frame_index" not in bang.columns:
        bang = bang.rename(columns={"source_frame_idx": "source_frame_index"})
    if "video_id" not in bang.columns:
        bang["video_id"] = "uploaded_video"
    bang["video_id"] = bang["video_id"].astype(str).str.removesuffix(".mp4")
    return bang


def du_doan_tu_dataframe(
    df_features,
    df_detections=None,
    model_dir="outputs",
    nguong_tin_cay=None,
    duration_s=None,
):
    """Nhận DataFrame features.csv (+ detections.csv nếu có) -> trả về (df_segments, df_ticks)."""
    model, scaler, ten_lop, cot_dac_trung, nguong_mac_dinh, smooth_win, min_dur = tai_mo_hinh(model_dir)
    nguong = nguong_mac_dinh if nguong_tin_cay is None else float(nguong_tin_cay)

    bang_all = chuan_hoa_bang_features(df_features)

    cac_moc_list = []
    cac_doan_list = []

    with torch.no_grad():
        for video_id, bang in bang_all.groupby("video_id", sort=True):
            bang = bang.sort_values("time_s").reset_index(drop=True)

            # Tính đặc trưng tương tác không gian–thời gian nếu chưa có sẵn trong bảng
            if any(c not in bang.columns for c in cot_dac_trung):
                det_vid = None
                if df_detections is not None and not df_detections.empty:
                    det_all = df_detections.copy()
                    if "video_id" in det_all.columns:
                        det_all["video_id"] = det_all["video_id"].astype(str).str.removesuffix(".mp4")
                        det_vid = det_all[det_all["video_id"] == video_id]
                    else:
                        det_vid = det_all
                bang = tinh_dac_trung_tuong_tac(bang, det_vid)

            thieu_cot = [c for c in cot_dac_trung if c not in bang.columns]
            if thieu_cot:
                raise ValueError(f"Thiếu các cột đặc trưng: {thieu_cot}")

            x = scaler.transform(bang[cot_dac_trung])
            x_tensor = torch.tensor(x.T, dtype=torch.float32).unsqueeze(0)

            diem = model(x_tensor)[-1][0]
            probs_smooth = lam_muot_xac_suat(diem.softmax(dim=0).numpy(), window=smooth_win)
            ma_lop = probs_smooth.argmax(axis=0)
            do_tin_cay = probs_smooth.max(axis=0).tolist()
            nhan_muot = [ten_lop[int(i)] for i in ma_lop.tolist()]

            buoc_thoi_gian = float(bang["time_s"].diff().median()) if len(bang) > 1 else 0.2
            if not np.isfinite(buoc_thoi_gian) or buoc_thoi_gian <= 0:
                buoc_thoi_gian = 0.2

            nhan_cuoi = loc_doan_nhieu_ngan(nhan_muot, do_tin_cay, tick_s=buoc_thoi_gian, min_dur_map=min_dur)

            bang_moc = pd.DataFrame({
                "video_id": video_id,
                "time_s": bang["time_s"].to_numpy(),
                "action": nhan_cuoi,
                "confidence": do_tin_cay,
                "total_detections": bang["total_detections"].fillna(0).to_numpy(),
            })
            cac_moc_list.append(bang_moc)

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


def du_doan_tu_features_csv(
    features_csv_path,
    detections_csv_path=None,
    model_dir="outputs",
    nguong_tin_cay=None,
    duration_s=None,
):
    """Đọc features.csv (tự tìm detections.csv cùng thư mục nếu không truyền) và trả về predictions."""
    feat_path = Path(features_csv_path)
    df_feat = pd.read_csv(feat_path)
    det_path = Path(detections_csv_path) if detections_csv_path else feat_path.with_name("detections.csv")
    df_det = pd.read_csv(det_path) if det_path.is_file() else None
    df_segments, _ = du_doan_tu_dataframe(
        df_feat,
        df_detections=df_det,
        model_dir=model_dir,
        nguong_tin_cay=nguong_tin_cay,
        duration_s=duration_s,
    )
    return df_segments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Suy luận MS-TCN từ features.csv + detections.csv ra predictions.csv")
    parser.add_argument("features_csv", help="Đường dẫn file features.csv do YOLO11 xuất ra")
    parser.add_argument("-d", "--detections-csv", default=None, help="Đường dẫn detections.csv (tự tìm cùng thư mục nếu bỏ trống)")
    parser.add_argument("-m", "--model-dir", default=str(Path(__file__).resolve().parent / "outputs"))
    parser.add_argument("-o", "--output", default="predictions_single.csv")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    df_pred = du_doan_tu_features_csv(
        args.features_csv,
        detections_csv_path=args.detections_csv,
        model_dir=args.model_dir,
        nguong_tin_cay=args.threshold,
        duration_s=args.duration,
    )
    df_pred.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Đã xuất {len(df_pred)} đoạn cho {df_pred['video_id'].nunique()} video -> {args.output}")
