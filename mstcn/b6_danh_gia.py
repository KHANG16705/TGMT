import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

from b1_du_lieu import THU_MUC_DU_AN, ZIP_FEATURES, chia_tap, doc_features, ghep_nhan
from b4_mo_hinh import MSTCN


# Bước 6: chạy suy luận bằng checkpoint tốt nhất, làm mượt chuỗi xác suất theo thời gian,
# lọc đoạn nhiễu quá ngắn, chọn ngưỡng bất định trên val, tính 4 chỉ số và xuất predictions.csv.

SMOOTH_WINDOW = 5  # 5 mốc = 1.0 giây ở 5 Hz
MIN_DURATION_BY_ACTION = {
    "background": 0.6,
    "disposing_materials": 0.6,
    "default": 0.8,
}


def lam_muot_xac_suat(probs: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Làm mượt ma trận xác suất (C, T) bằng cửa sổ tam giác có tâm để loại nhiễu khung hình lẻ."""
    if window <= 1 or probs.shape[1] < 3:
        return probs
    half = window // 2
    kernel = np.array([half + 1 - abs(i - half) for i in range(window)], dtype=np.float32)
    kernel /= kernel.sum()
    smoothed = np.empty_like(probs, dtype=np.float32)
    for c in range(probs.shape[0]):
        padded = np.pad(probs[c], (half, half), mode="edge")
        smoothed[c] = np.convolve(padded, kernel, mode="valid")
    return smoothed


def loc_doan_nhieu_ngan(
    labels: list[str],
    confs: list[float],
    tick_s: float = 0.2,
    min_dur_map: dict[str, float] | None = None,
) -> list[str]:
    """Gộp các đoạn nhiễu lẻ ngắn hơn ngưỡng thời lượng tối thiểu vào đoạn lân cận tin cậy hơn."""
    if not labels:
        return labels
    dur_map = min_dur_map or MIN_DURATION_BY_ACTION
    out = list(labels)

    for _ in range(3):
        # Tách thành danh sách đoạn [start, end, action, mean_conf]
        segs = []
        s = 0
        for i in range(1, len(out) + 1):
            if i == len(out) or out[i] != out[s]:
                segs.append([s, i, out[s], float(np.mean(confs[s:i]))])
                s = i
        if len(segs) <= 1:
            break

        changed = False
        for idx, (st, ed, act, _) in enumerate(segs):
            dur = (ed - st) * tick_s
            min_dur = dur_map.get(act, dur_map.get("default", 0.8))
            if dur + 1e-6 < min_dur:
                # Chọn đoạn lân cận có confidence cao hơn (ưu tiên lân cận cùng nhãn 2 bên)
                left = segs[idx - 1] if idx > 0 else None
                right = segs[idx + 1] if idx + 1 < len(segs) else None
                if left and right and left[2] == right[2]:
                    target_act = left[2]
                elif left and right:
                    target_act = left[2] if left[3] >= right[3] else right[2]
                elif left:
                    target_act = left[2]
                elif right:
                    target_act = right[2]
                else:
                    continue
                for k in range(st, ed):
                    out[k] = target_act
                changed = True
        if not changed:
            break

    return out


def tach_doan(chuoi_nhan, bo_nen=True):
    """Tách chuỗi nhãn theo từng mốc thành danh sách (nhãn, bắt_đầu, kết_thúc)."""
    cac_doan = []
    bat_dau = 0
    for i in range(1, len(chuoi_nhan) + 1):
        if i == len(chuoi_nhan) or chuoi_nhan[i] != chuoi_nhan[bat_dau]:
            nhan = chuoi_nhan[bat_dau]
            if not (bo_nen and nhan == "background"):
                cac_doan.append((nhan, bat_dau, i))
            bat_dau = i
    return cac_doan


def _khoang_cach_levenshtein(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        truoc = dp[0]
        dp[0] = i
        for j, y in enumerate(b, start=1):
            tam = dp[j]
            if x == y:
                dp[j] = truoc
            else:
                dp[j] = 1 + min(truoc, dp[j], dp[j - 1])
            truoc = tam
    return dp[-1]


def tinh_edit_score(cac_video):
    diem = []
    for nhan_that, du_doan in cac_video:
        p = [x[0] for x in tach_doan(du_doan, bo_nen=True)]
        y = [x[0] for x in tach_doan(nhan_that, bo_nen=True)]
        if not p and not y:
            diem.append(100.0)
        elif not p or not y:
            diem.append(0.0)
        else:
            dist = _khoang_cach_levenshtein(p, y)
            diem.append((1.0 - dist / max(len(p), len(y))) * 100.0)
    return float(np.mean(diem)) if diem else 0.0


def tinh_segmental_f1(cac_video, cac_nguong=(0.10, 0.25, 0.50)):
    ket_qua = {}
    for nguong in cac_nguong:
        tp = fp = fn = 0
        for nhan_that, du_doan in cac_video:
            doan_that = tach_doan(nhan_that, bo_nen=True)
            doan_doan = tach_doan(du_doan, bo_nen=True)
            da_khop = np.zeros(len(doan_that), dtype=bool)

            for p_lbl, p_s, p_e in doan_doan:
                best_iou = 0.0
                best_idx = -1
                for idx, (y_lbl, y_s, y_e) in enumerate(doan_that):
                    if y_lbl != p_lbl or da_khop[idx]:
                        continue
                    giao = max(0, min(p_e, y_e) - max(p_s, y_s))
                    hop = max(p_e, y_e) - min(p_s, y_s)
                    iou = giao / hop if hop > 0 else 0.0
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_idx >= 0 and best_iou >= nguong:
                    tp += 1
                    da_khop[best_idx] = True
                else:
                    fp += 1
            fn += int((~da_khop).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        ket_qua[f"F1@{int(nguong * 100)}"] = round(f1 * 100.0, 2)
    return ket_qua


def chon_nguong_tin_cay(bang_val):
    ung_vien = [round(0.40 + 0.05 * i, 2) for i in range(10)]
    tot_nhat = None
    for ng in ung_vien:
        du_tin_cay = bang_val["do_tin_cay"] >= ng
        do_phu = float(du_tin_cay.mean())
        if do_phu == 0:
            continue
        dung_ok = float(
            (bang_val.loc[du_tin_cay, "buoc_that"] == bang_val.loc[du_tin_cay, "buoc_du_doan"]).mean()
        )
        ung_vien_info = {"nguong": ng, "do_phu": round(do_phu, 4), "accuracy_ok": round(dung_ok, 4)}
        if do_phu >= 0.50:
            if tot_nhat is None or ung_vien_info["accuracy_ok"] > tot_nhat["accuracy_ok"]:
                tot_nhat = ung_vien_info
    if tot_nhat is None:
        return {"nguong": 0.50, "do_phu": float((bang_val["do_tin_cay"] >= 0.50).mean()), "accuracy_ok": 0.0}
    return tot_nhat


def gom_doan_du_doan(ket_qua_moc, bang_dac_trung, nguong_tin_cay):
    """Khoanh vùng các mốc 0.2s liên tiếp cùng nhãn thành đoạn [start_s, end_s) kèm quality."""
    gop_thong_tin = ket_qua_moc.merge(
        bang_dac_trung[["video_id", "time_s", "total_detections"]],
        on=["video_id", "time_s"],
        how="left",
        validate="one_to_one",
    )

    cac_dong = []
    for video_id, bang in gop_thong_tin.groupby("video_id", sort=True):
        bang = bang.sort_values("time_s").reset_index(drop=True)
        buoc_thoi_gian = float(bang["time_s"].diff().median()) if len(bang) > 1 else 0.2
        if not np.isfinite(buoc_thoi_gian) or buoc_thoi_gian <= 0:
            buoc_thoi_gian = 0.2

        bat_dau = 0
        for i in range(1, len(bang) + 1):
            if i == len(bang) or bang.loc[i, "buoc_du_doan"] != bang.loc[bat_dau, "buoc_du_doan"]:
                doan = bang.iloc[bat_dau:i]
                conf = float(doan["do_tin_cay"].mean())
                ty_le_rong = float((doan["total_detections"].fillna(0) == 0).mean())
                quality = "uncertain" if (conf < nguong_tin_cay or ty_le_rong >= 0.8) else "ok"
                cac_dong.append({
                    "video_id": video_id,
                    "start_s": round(float(doan["time_s"].iloc[0]), 3),
                    "end_s": round(float(doan["time_s"].iloc[-1]) + buoc_thoi_gian, 3),
                    "action": doan["buoc_du_doan"].iloc[0],
                    "confidence": round(conf, 4),
                    "quality": quality,
                })
                bat_dau = i

    return pd.DataFrame(cac_dong)


def them_visibility(bang_doan, nhan):
    ket_qua = bang_doan.copy()
    theo_video = dict(tuple(nhan.groupby("video_id")))
    values = []
    for row in ket_qua.itertuples(index=False):
        segments = theo_video.get(row.video_id)
        cursor = row.start_s
        partial = False
        if segments is not None:
            overlap = segments[(segments.start_s < row.end_s) & (segments.end_s > row.start_s)]
            for seg in overlap.sort_values("start_s").itertuples(index=False):
                if seg.start_s > cursor + 1e-6 or seg.visibility not in ("clear", "partial"):
                    break
                partial = partial or seg.visibility == "partial"
                cursor = max(cursor, seg.end_s)
        values.append(("partial" if partial else "clear") if cursor >= row.end_s - 1e-6 else "unknown")
    ket_qua["visibility"] = values
    return ket_qua


if __name__ == "__main__":
    outputs = THU_MUC_DU_AN / "outputs"
    checkpoint = torch.load(
        outputs / "mstcn_best.pt", map_location="cpu", weights_only=True
    )
    scaler = joblib.load(outputs / "scaler.joblib")
    ten_lop = checkpoint["hanh_dong"]
    cot = checkpoint["cot_dac_trung"]
    so_kenh = int(checkpoint.get("so_kenh", 64))
    so_tang = int(checkpoint.get("so_tang", 7))
    dropout = float(checkpoint.get("dropout", 0.3))

    model = MSTCN(len(cot), len(ten_lop), so_kenh=so_kenh, so_tang=so_tang, dropout=dropout)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dac_trung = doc_features()
    du_lieu = chia_tap(ghep_nhan(dac_trung))
    tap_danh_gia = "test" if (du_lieu["split"] == "test").any() else "val"
    tap_con = du_lieu.loc[du_lieu["split"] == tap_danh_gia]
    cac_bang = []

    with torch.no_grad():
        for video_id, bang in du_lieu.groupby("video_id"):
            bang = bang.sort_values("time_s").reset_index(drop=True)
            x = scaler.transform(bang[cot])
            x = torch.tensor(x.T, dtype=torch.float32).unsqueeze(0)

            diem = model(x)[-1][0]
            probs_raw = diem.softmax(dim=0).numpy()
            probs_smooth = lam_muot_xac_suat(probs_raw, window=SMOOTH_WINDOW)

            ma_lop = probs_smooth.argmax(axis=0)
            do_tin_cay = probs_smooth.max(axis=0).tolist()
            nhan_muot = [ten_lop[int(i)] for i in ma_lop.tolist()]

            tick_s = float(bang["time_s"].diff().median()) if len(bang) > 1 else 0.2
            if not np.isfinite(tick_s) or tick_s <= 0:
                tick_s = 0.2
            nhan_cuoi = loc_doan_nhieu_ngan(nhan_muot, do_tin_cay, tick_s=tick_s)

            ket_qua = bang[["video_id", "time_s", "split", "action"]].copy()
            ket_qua = ket_qua.rename(columns={"action": "buoc_that"})
            ket_qua["buoc_du_doan"] = nhan_cuoi
            ket_qua["do_tin_cay"] = do_tin_cay
            cac_bang.append(ket_qua)

    toan_bo = pd.concat(cac_bang, ignore_index=True)

    bang_val = toan_bo.loc[toan_bo["split"] == "val"]
    thong_tin_nguong = chon_nguong_tin_cay(bang_val)
    nguong_tin_cay = thong_tin_nguong["nguong"]

    duong_dan_moc = outputs / "du_doan_theo_moc.csv"
    toan_bo.drop(columns=["split"]).to_csv(duong_dan_moc, index=False)

    bang_doan = gom_doan_du_doan(toan_bo.drop(columns=["split"]), dac_trung, nguong_tin_cay)
    bang_doan = them_visibility(bang_doan, pd.read_csv(THU_MUC_DU_AN / "labels" / "actions.csv"))
    duong_dan_doan = outputs / "predictions.csv"
    bang_doan.to_csv(duong_dan_doan, index=False)

    ket_qua = toan_bo.loc[toan_bo["video_id"].isin(tap_con["video_id"])]
    cac_chuoi_eval = [
        (g["buoc_that"].tolist(), g["buoc_du_doan"].tolist())
        for _, g in ket_qua.groupby("video_id", sort=False)
    ]
    frame_acc = float(accuracy_score(ket_qua["buoc_that"], ket_qua["buoc_du_doan"])) * 100.0
    macro_f1 = float(
        f1_score(ket_qua["buoc_that"], ket_qua["buoc_du_doan"], labels=ten_lop, average="macro", zero_division=0)
    ) * 100.0
    edit_score = tinh_edit_score(cac_chuoi_eval)
    seg_f1 = tinh_segmental_f1(cac_chuoi_eval)

    bao_cao_chi_tiet = classification_report(
        ket_qua["buoc_that"],
        ket_qua["buoc_du_doan"],
        labels=ten_lop,
        digits=3,
        zero_division=0,
    )

    cau_hinh = {
        "model": f"MSTCN (3 stages, {so_tang} dilated conv layers, {so_kenh} channels, GroupNorm)",
        "features_zip": f"yolo/{ZIP_FEATURES.name}",
        "num_features": len(cot),
        "feature_columns": cot,
        "action_classes": ten_lop,
        "so_kenh": so_kenh,
        "so_tang": so_tang,
        "smoothing_window": SMOOTH_WINDOW,
        "min_duration_by_action": MIN_DURATION_BY_ACTION,
        "best_epoch": int(checkpoint.get("epoch", 0)),
        "val_macro_f1": round(float(checkpoint.get("val_macro_f1", 0.0)), 4),
        "uncertainty_threshold": thong_tin_nguong,
        "eval_split": tap_danh_gia,
        "eval_metrics": {
            "frame_accuracy_pct": round(frame_acc, 2),
            "macro_f1_pct": round(macro_f1, 2),
            "edit_score_pct": round(edit_score, 2),
            **seg_f1,
        },
        "total_videos_exported": int(bang_doan["video_id"].nunique()),
        "total_segments_exported": int(len(bang_doan)),
    }
    duong_dan_cfg = outputs / "config.json"
    duong_dan_cfg.write_text(json.dumps(cau_hinh, indent=2, ensure_ascii=False), encoding="utf-8")

    ty_le_ok = float((bang_doan["quality"] == "ok").mean()) * 100.0
    noi_dung_bao_cao = "\n".join([
        "# Báo cáo bàn giao mô hình MS-TCN (Không gian–Thời gian + Làm mượt chuỗi)",
        "",
        f"- **Số video đã xử lý:** {bang_doan['video_id'].nunique()} (`train`: {du_lieu.loc[du_lieu['split']=='train', 'video_id'].nunique()}, `val`: {du_lieu.loc[du_lieu['split']=='val', 'video_id'].nunique()}, `test`: {du_lieu.loc[du_lieu['split']=='test', 'video_id'].nunique()})",
        f"- **Số đặc trưng đầu vào:** {len(cot)} (25 YOLO cơ bản + {len(cot) - 25} tương tác không gian–thời gian)",
        f"- **Checkpoint tốt nhất:** Epoch {cau_hinh['best_epoch']} (`mstcn_best.pt`)",
        f"- **Ngưỡng bất định (chọn trên `val`):** `{nguong_tin_cay}` (độ phủ trên `val`: {thong_tin_nguong['do_phu']*100:.1f}%, accuracy nhóm `ok`: {thong_tin_nguong['accuracy_ok']*100:.1f}%)",
        f"- **Tỷ lệ đoạn `quality=ok` trong `predictions.csv`:** {ty_le_ok:.1f}% ({len(bang_doan)} đoạn)",
        "",
        f"## Kết quả đánh giá trên tập `{tap_danh_gia}` ({len(ket_qua)} mốc)",
        f"- **Frame Accuracy:** {frame_acc:.2f}%",
        f"- **Macro-F1:** {macro_f1:.2f}%",
        f"- **Edit Score:** {edit_score:.2f}%",
        f"- **Segmental F1@10 / @25 / @50:** {seg_f1['F1@10']:.2f}% / {seg_f1['F1@25']:.2f}% / {seg_f1['F1@50']:.2f}%",
        "",
        "## Báo cáo chi tiết từng lớp",
        "```text",
        bao_cao_chi_tiet.rstrip(),
        "```",
    ])
    duong_dan_bc = outputs / "bao_cao.md"
    duong_dan_bc.write_text(noi_dung_bao_cao, encoding="utf-8")

    print("Số video đã lưu dự đoán:", bang_doan["video_id"].nunique(), "| Số đoạn:", len(bang_doan))
    print(f"Frame Accuracy: {frame_acc:.2f}% | Macro-F1: {macro_f1:.2f}% | Edit Score: {edit_score:.2f}%")
    print("Segmental F1:", seg_f1)
    print(f"Ngưỡng bất định (val): {nguong_tin_cay} (coverage={thong_tin_nguong['do_phu']*100:.1f}%, acc_ok={thong_tin_nguong['accuracy_ok']*100:.1f}%)")
    print(bao_cao_chi_tiet)
