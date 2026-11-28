from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# Bước 1 trong pipeline của Mạnh: đọc đặc trưng YOLO (của Huy),
# ghép nhãn thời gian (của Khang) và tách tập train / val / test.

THU_MUC_DU_AN = Path(__file__).resolve().parent
ZIP_FEATURES = (
    THU_MUC_DU_AN / "yolo" / "bangiaochomanh-20261128T042756Z-1-001.zip"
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

# 25 đặc trưng đầu vào: tổng số vật thể + (số lượng, max confidence, có mặt 0/1) của từng lớp.
COT_DAC_TRUNG = ["total_detections"]
for ten in VAT_THE:
    COT_DAC_TRUNG.extend([f"{ten}_count", f"{ten}_max_conf", f"{ten}_present"])


def doc_features():
    """Đọc toàn bộ features.csv trong ZIP của Huy và chuẩn hóa tên cột."""
    bang_cac_video = []
    da_doc = set()

    with ZipFile(ZIP_FEATURES) as tep_zip:
        # Ưu tiên thư mục cấp trên cùng để bỏ qua các bản sao bị lồng nhầm trong ZIP.
        danh_sach_tep = sorted(
            [n for n in tep_zip.namelist() if n.endswith("/features.csv")],
            key=lambda ten: (ten.count("/"), ten),
        )
        for ten_tep in danh_sach_tep:
            with tep_zip.open(ten_tep) as tep_csv:
                bang = pd.read_csv(tep_csv)
            # Bỏ đuôi .mp4 trong video_id để khớp với CSV nhãn của Khang.
            bang["video_id"] = bang["video_id"].astype(str).str.removesuffix(".mp4")
            video_id = bang["video_id"].iloc[0]
            if video_id in da_doc:
                continue
            da_doc.add(video_id)
            # Đổi tên cột thời gian & chỉ số khung hình về chuẩn chung của pipeline.
            bang = bang.rename(
                columns={
                    "time_sec": "time_s",
                    "source_frame_idx": "source_frame_index",
                }
            )
            bang_cac_video.append(bang)

    if not bang_cac_video:
        raise ValueError("Không tìm thấy features.csv trong ZIP của Huy.")

    return pd.concat(bang_cac_video, ignore_index=True)



def ghep_nhan(features):
    """Ánh xạ nhãn hành động từ khoảng [start_s, end_s) trong actions.csv vào từng mốc 0.2s."""
    actions = pd.read_csv(THU_MUC_DU_AN / "labels" / "actions.csv")
    bang_chia = pd.read_csv(THU_MUC_DU_AN / "labels" / "split.csv")
    # Chỉ giữ các video có khai báo trong split.csv để tránh dùng nhầm clip ngoài danh sách.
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

        # Khoảng nửa mở [start_s, end_s) giúp mỗi mốc thời gian thuộc đúng 1 đoạn duy nhất.
        cac_doan = pd.IntervalIndex.from_arrays(
            nhan["start_s"], nhan["end_s"], closed="left"
        )
        if cac_doan.is_overlapping:
            raise ValueError(f"Có hai đoạn nhãn chồng nhau trong {video_id}")

        # Tìm đoạn chứa từng mốc time_s; trả về -1 nếu mốc nằm ngoài khoảng nhãn (vd giây cuối).
        vi_tri = cac_doan.get_indexer(bang["time_s"])
        co_nhan = vi_tri >= 0

        bang["action"] = pd.Series(pd.NA, index=bang.index, dtype="string")
        bang.loc[co_nhan, "action"] = nhan["action"].to_numpy()[vi_tri[co_nhan]]
        cac_bang.append(bang)

    return pd.concat(cac_bang, ignore_index=True)

def chia_tap(du_lieu):
    """Lọc mốc có nhãn và ghép cột split (train / val / test) theo người thực hiện."""
    bang_chia = pd.read_csv(THU_MUC_DU_AN / "labels" / "split.csv")

    # Chỉ các mốc có đáp án mới dùng để học và đánh giá.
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
    print("Số mốc có nhãn:", du_lieu["action"].notna().sum())
    print("Số mốc chưa có nhãn:", du_lieu["action"].isna().sum())

    du_lieu = chia_tap(du_lieu)
    print(du_lieu.groupby("split")["video_id"].nunique().rename("so_video"))
    x_train = du_lieu.loc[du_lieu["split"] == "train", COT_DAC_TRUNG]
    print("Kích thước đầu vào train:", x_train.shape)