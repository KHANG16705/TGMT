import torch
from sklearn.preprocessing import StandardScaler

from b1_du_lieu import COT_DAC_TRUNG, chia_tap, doc_features, ghep_nhan


# Bước 3: biến đổi bảng đặc trưng rời rạc thành từng chuỗi tensor theo video cho MS-TCN.

# Vị trí trong danh sách là mã số của hành động: background = 0, ..., disposing_materials = 7.
HANH_DONG = [
    "background", "rubbing_hands", "donning_gloves", "wiping_wound",
    "placing_gauze", "taping", "doffing_gloves", "disposing_materials",
]


def tao_chuoi():
    """Chuẩn hóa đặc trưng trên train và đóng gói mỗi video thành tensor (25, T)."""
    du_lieu = chia_tap(ghep_nhan(doc_features()))

    # Fit StandardScaler: z = (x - mean) / std CHỈ trên train để tránh lộ thông tin val/test.
    train = du_lieu.loc[du_lieu["split"] == "train"]
    scaler = StandardScaler().fit(train[COT_DAC_TRUNG])
    ma_nhan = {ten: i for i, ten in enumerate(HANH_DONG)}

    cac_tap = {"train": [], "val": [], "test": []}

    for video_id, bang in du_lieu.groupby("video_id"):
        bang = bang.sort_values("time_s")
        ten_tap = bang["split"].iloc[0]

        x = scaler.transform(bang[COT_DAC_TRUNG])
        y = bang["action"].map(ma_nhan)
        if y.isna().any():
            raise ValueError(f"{video_id} có nhãn hành động chưa được khai báo")

        # Conv1d của PyTorch nhận shape (số_đặc_trưng=25, chiều_dài_chuỗi=T) nên cần chuyển vị x.T.
        cac_tap[ten_tap].append({
            "video_id": video_id,
            "x": torch.tensor(x.T, dtype=torch.float32),
            "y": torch.tensor(y.to_numpy(), dtype=torch.long),
            "time_s": bang["time_s"].to_numpy(),
        })

    return cac_tap, scaler


if __name__ == "__main__":
    cac_tap, _ = tao_chuoi()
    for ten_tap, cac_video in cac_tap.items():
        for video in cac_video:
            print(ten_tap, video["video_id"],
                  "X =", tuple(video["x"].shape),
                  "y =", tuple(video["y"].shape))