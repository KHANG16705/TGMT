from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


# Bước 1 trong pipeline của Mạnh: đọc đặc trưng YOLO + tọa độ detections.csv (của Huy),
# tính thêm các đặc trưng tương tác không gian–thời gian cho 6 bước quy trình,
# ghép nhãn thời gian (actions.csv) và tách tập train / val / test.

THU_MUC_DU_AN = Path(__file__).resolve().parent
ZIP_FEATURES = (
    THU_MUC_DU_AN / "yolo" / "Huy_ban_giao_Manh_72videos.zip"
)

# 8 lớp vật thể YOLO phát hiện ở mỗi mốc 0.2 giây (5 Hz).
VAT_THE = [
    "bare_hand",
    "cotton_ball",
    "gauze",
    "gloved_hand",
    "medical_forceps",
    "medical_tape",
    "sanitizer_bottle",
    "waste_bin",
]

# 25 đặc trưng cơ bản từ features.csv
COT_CO_BAN = ["total_detections"]
for ten in VAT_THE:
    COT_CO_BAN.extend([f"{ten}_count", f"{ten}_max_conf", f"{ten}_present"])

# 20 đặc trưng tương tác không gian–thời gian từ detections.csv
COT_TUONG_TAC = [
    # S1: Sát khuẩn tay (2 tay trần áp vào nhau + gần chai sát khuẩn)
    "bare_hand_pair_dist",
    "bare_hand_overlap_iou",
    "hand_to_sanitizer_dist",
    # S2 & S6: Chuyển trạng thái tay trần <-> tay đeo găng
    "bare_to_gloved_dist",
    "bare_gloved_ratio",
    "delta_gloved_ratio_1s",
    "delta_gloved_ratio_2s",
    # S3: Lau bông (nhíp gắp bông + tay gần bông + chuyển động bông)
    "forceps_to_cotton_dist",
    "hand_to_cotton_dist",
    "cotton_speed",
    # S4: Đặt gạc (nhíp gắp gạc + tay gần gạc + chuyển động & kích thước gạc)
    "forceps_to_gauze_dist",
    "hand_to_gauze_dist",
    "gauze_speed",
    "gauze_area",
    # S5: Cố định băng keo (tay cầm băng + băng gần gạc + chuyển động băng)
    "hand_to_tape_dist",
    "tape_to_gauze_dist",
    "tape_speed",
    # S6: Tháo găng + vứt vào thùng rác
    "hand_to_bin_dist",
    "item_to_bin_dist",
    # Ngữ cảnh chuyển động & vị trí tương đối trong video
    "hand_speed",
    "rel_time",
]

COT_DAC_TRUNG = COT_CO_BAN + COT_TUONG_TAC

DEFAULT_DIST = 1.5


def _min_pair_dist(boxes_a: list[tuple[float, float, float, float]], boxes_b: list[tuple[float, float, float, float]]) -> float:
    if not boxes_a or not boxes_b:
        return DEFAULT_DIST
    best = DEFAULT_DIST
    for xa, ya, _, _ in boxes_a:
        for xb, yb, _, _ in boxes_b:
            d = float(np.hypot(xa - xb, ya - yb))
            if d < best:
                best = d
    return best


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] * a[3])
    area_b = max(0.0, b[2] * b[3])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _primary_center(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float] | None:
    if not boxes:
        return None
    # Lấy trung bình tâm của các box cùng lớp ở mốc hiện tại
    xs = [b[0] for b in boxes]
    ys = [b[1] for b in boxes]
    return (float(np.mean(xs)), float(np.mean(ys)))


def tinh_dac_trung_tuong_tac(bang_feat: pd.DataFrame, bang_det: pd.DataFrame | None) -> pd.DataFrame:
    """Tính 21 đặc trưng tương tác không gian–thời gian cho 1 video và ghép vào bang_feat."""
    df = bang_feat.sort_values("time_s").reset_index(drop=True).copy()
    n = len(df)

    # Tỷ lệ găng tay / tay trần luôn tính được ngay cả khi không có detections.csv
    bare_c = df["bare_hand_count"].fillna(0).to_numpy(dtype=np.float32)
    gloved_c = df["gloved_hand_count"].fillna(0).to_numpy(dtype=np.float32)
    ratio = (gloved_c - bare_c) / (gloved_c + bare_c + 1.0)

    # Biến thiên tỷ lệ đeo/tháo găng trong cửa sổ 1s (5 mốc) và 2s (10 mốc)
    ratio_s = pd.Series(ratio)
    delta_1s = (ratio_s.shift(-5).bfill() - ratio_s.shift(5).ffill()).fillna(0.0).to_numpy(dtype=np.float32)
    delta_2s = (ratio_s.shift(-10).bfill() - ratio_s.shift(10).ffill()).fillna(0.0).to_numpy(dtype=np.float32)
    rel_time = np.linspace(0.0, 1.0, n, dtype=np.float32) if n > 1 else np.zeros(n, dtype=np.float32)

    # Khởi tạo giá trị mặc định an toàn
    cols_data: dict[str, np.ndarray] = {
        "bare_hand_pair_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "bare_hand_overlap_iou": np.zeros(n, dtype=np.float32),
        "hand_to_sanitizer_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "bare_to_gloved_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "bare_gloved_ratio": ratio,
        "delta_gloved_ratio_1s": delta_1s,
        "delta_gloved_ratio_2s": delta_2s,
        "forceps_to_cotton_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "hand_to_cotton_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "cotton_speed": np.zeros(n, dtype=np.float32),
        "forceps_to_gauze_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "hand_to_gauze_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "gauze_speed": np.zeros(n, dtype=np.float32),
        "gauze_area": np.zeros(n, dtype=np.float32),
        "hand_to_tape_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "tape_to_gauze_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "tape_speed": np.zeros(n, dtype=np.float32),
        "hand_to_bin_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "item_to_bin_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "hand_speed": np.zeros(n, dtype=np.float32),
        "rel_time": rel_time,
    }

    if bang_det is not None and not bang_det.empty:
        det = bang_det.copy()
        time_col = "time_sec" if "time_sec" in det.columns else "time_s"
        det["_t_key"] = np.round(det[time_col].astype(float), 2)
        grouped = {}
        for t_key, g in det.groupby("_t_key"):
            by_cls: dict[str, list[tuple[float, float, float, float]]] = {}
            for row in g.itertuples(index=False):
                by_cls.setdefault(row.class_name, []).append(
                    (
                        float(row.x_center_norm),
                        float(row.y_center_norm),
                        float(row.width_norm),
                        float(row.height_norm),
                    )
                )
            grouped[t_key] = by_cls

        prev_centers: dict[str, tuple[float, float] | None] = {
            "hand": None,
            "cotton": None,
            "gauze": None,
            "tape": None,
        }

        time_keys = np.round(df["time_s"].astype(float).to_numpy(), 2)
        for idx, t_key in enumerate(time_keys):
            by_cls = grouped.get(t_key, {})
            bare = by_cls.get("bare_hand", [])
            gloved = by_cls.get("gloved_hand", [])
            hands = bare + gloved
            sanitizer = by_cls.get("sanitizer_bottle", [])
            forceps = by_cls.get("medical_forceps", [])
            cotton = by_cls.get("cotton_ball", [])
            gauze = by_cls.get("gauze", [])
            tape = by_cls.get("medical_tape", [])
            waste_bin = by_cls.get("waste_bin", [])

            # S1: 2 bàn tay trần áp & xoa nhau
            if len(bare) >= 2:
                best_d = DEFAULT_DIST
                best_iou = 0.0
                for i in range(len(bare)):
                    for j in range(i + 1, len(bare)):
                        d = float(np.hypot(bare[i][0] - bare[j][0], bare[i][1] - bare[j][1]))
                        if d < best_d:
                            best_d = d
                        iou = _box_iou(bare[i], bare[j])
                        if iou > best_iou:
                            best_iou = iou
                cols_data["bare_hand_pair_dist"][idx] = best_d
                cols_data["bare_hand_overlap_iou"][idx] = best_iou

            cols_data["hand_to_sanitizer_dist"][idx] = _min_pair_dist(hands, sanitizer)
            cols_data["bare_to_gloved_dist"][idx] = _min_pair_dist(bare, gloved)
            cols_data["forceps_to_cotton_dist"][idx] = _min_pair_dist(forceps, cotton)
            cols_data["hand_to_cotton_dist"][idx] = _min_pair_dist(hands, cotton)
            cols_data["forceps_to_gauze_dist"][idx] = _min_pair_dist(forceps, gauze)
            cols_data["hand_to_gauze_dist"][idx] = _min_pair_dist(hands, gauze)
            if gauze:
                cols_data["gauze_area"][idx] = max(b[2] * b[3] for b in gauze)
            cols_data["hand_to_tape_dist"][idx] = _min_pair_dist(hands, tape)
            cols_data["tape_to_gauze_dist"][idx] = _min_pair_dist(tape, gauze)
            cols_data["hand_to_bin_dist"][idx] = _min_pair_dist(hands, waste_bin)
            cols_data["item_to_bin_dist"][idx] = _min_pair_dist(cotton + gauze + gloved, waste_bin)

            # Tốc độ dịch chuyển tâm vật thể giữa 2 mốc liên tiếp (0.2s)
            cur_centers = {
                "hand": _primary_center(hands),
                "cotton": _primary_center(cotton),
                "gauze": _primary_center(gauze),
                "tape": _primary_center(tape),
            }
            for key, col_name in [
                ("hand", "hand_speed"),
                ("cotton", "cotton_speed"),
                ("gauze", "gauze_speed"),
                ("tape", "tape_speed"),
            ]:
                c_now = cur_centers[key]
                c_prev = prev_centers[key]
                if c_now is not None and c_prev is not None:
                    cols_data[col_name][idx] = float(np.hypot(c_now[0] - c_prev[0], c_now[1] - c_prev[1]))
                prev_centers[key] = c_now

    for col_name, values in cols_data.items():
        df[col_name] = values

    return df


def doc_features():
    """Đọc toàn bộ features.csv + detections.csv trong ZIP của Huy và tính đặc trưng tương tác."""
    bang_cac_video = []
    da_doc = set()

    with ZipFile(ZIP_FEATURES) as tep_zip:
        danh_sach_tep = sorted(
            [n for n in tep_zip.namelist() if n.endswith("/features.csv")],
            key=lambda ten: (ten.count("/"), ten),
        )
        tap_ten = set(tep_zip.namelist())
        for ten_tep in danh_sach_tep:
            with tep_zip.open(ten_tep) as tep_csv:
                bang = pd.read_csv(tep_csv)
            bang["video_id"] = bang["video_id"].astype(str).str.removesuffix(".mp4")
            video_id = bang["video_id"].iloc[0]
            if video_id in da_doc:
                continue
            da_doc.add(video_id)
            bang = bang.rename(
                columns={
                    "time_sec": "time_s",
                    "source_frame_idx": "source_frame_index",
                }
            )
            det_path = ten_tep[:-len("features.csv")] + "detections.csv"
            bang_det = None
            if det_path in tap_ten:
                with tep_zip.open(det_path) as tep_det:
                    bang_det = pd.read_csv(tep_det)

            bang = tinh_dac_trung_tuong_tac(bang, bang_det)
            bang_cac_video.append(bang)

    if not bang_cac_video:
        raise ValueError("Không tìm thấy features.csv trong ZIP của Huy.")

    return pd.concat(bang_cac_video, ignore_index=True)


def ghep_nhan(features):
    """Ánh xạ nhãn hành động từ khoảng [start_s, end_s) trong actions.csv vào từng mốc 0.2s."""
    actions = pd.read_csv(THU_MUC_DU_AN / "labels" / "actions.csv")
    bang_chia = pd.read_csv(THU_MUC_DU_AN / "labels" / "split.csv")
    tap_video = set(bang_chia["video_id"].astype(str))
    features = features.loc[features["video_id"].isin(tap_video)]
    thieu_features = sorted(tap_video - set(features["video_id"].astype(str)))
    if thieu_features:
        raise ValueError(f"Thiếu features cho video trong split.csv: {thieu_features}")

    cac_bang = []

    for video_id, bang in features.groupby("video_id"):
        bang = bang.sort_values("time_s").copy()
        nhan = actions.loc[actions["video_id"] == video_id].sort_values("start_s")

        if nhan.empty:
            raise ValueError(f"Không tìm thấy nhãn cho {video_id}")

        cac_doan = pd.IntervalIndex.from_arrays(
            nhan["start_s"], nhan["end_s"], closed="left"
        )
        if cac_doan.is_overlapping:
            raise ValueError(f"Có hai đoạn nhãn chồng nhau trong {video_id}")

        vi_tri = cac_doan.get_indexer(bang["time_s"])
        co_nhan = vi_tri >= 0

        bang["action"] = pd.Series(pd.NA, index=bang.index, dtype="string")
        bang.loc[co_nhan, "action"] = nhan["action"].to_numpy()[vi_tri[co_nhan]]
        cac_bang.append(bang)

    return pd.concat(cac_bang, ignore_index=True)


def chia_tap(du_lieu):
    """Lọc mốc có nhãn và ghép cột split (train / val / test) theo người thực hiện."""
    bang_chia = pd.read_csv(THU_MUC_DU_AN / "labels" / "split.csv")

    co_nhan = du_lieu.dropna(subset=["action"])
    ket_qua = co_nhan.merge(
        bang_chia[["video_id", "split"]],
        on="video_id",
        how="left",
        validate="many_to_one",
    )

    if not ket_qua["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Có video thiếu tập hoặc sai tên tập trong split.csv.")

    return ket_qua


if __name__ == "__main__":
    du_lieu = ghep_nhan(doc_features())

    print("Số video:", du_lieu["video_id"].nunique())
    print("Số đặc trưng:", len(COT_DAC_TRUNG))
    print("Số mốc có nhãn:", du_lieu["action"].notna().sum())
    print("Số mốc chưa có nhãn:", du_lieu["action"].isna().sum())

    du_lieu = chia_tap(du_lieu)
    print(du_lieu.groupby("split")["video_id"].nunique().rename("so_video"))
    x_train = du_lieu.loc[du_lieu["split"] == "train", COT_DAC_TRUNG]
    print("Kích thước đầu vào train:", x_train.shape)
