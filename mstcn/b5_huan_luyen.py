from pathlib import Path

import joblib
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from b3_chuoi_video import HANH_DONG, tao_chuoi
from b1_du_lieu import COT_DAC_TRUNG
from b4_mo_hinh import MSTCN


# Bước 5: huấn luyện mô hình MS-TCN và lưu checkpoint có Macro-F1 trên validation cao nhất.


def tinh_loss(cac_dau_ra, nhan, trong_so):
    """Loss MS-TCN = trung bình 3 giai đoạn của (CrossEntropy có trọng số + 0.15 * Smoothing Loss)."""
    loss = 0
    for diem in cac_dau_ra:
        # 1) Loss phân loại từng mốc: dùng trọng số nghịch đảo căn tần suất để lớp ngắn vẫn được học.
        phan_loai = F.cross_entropy(diem, nhan, weight=trong_so)

        # 2) Smoothing loss (chuẩn MS-TCN): phạt bình phương hiệu log-xác suất giữa 2 mốc t và t-1
        # (chặn tối đa ở 16 để không phạt quá gắt ở ranh giới chuyển bước thật).
        log_p = F.log_softmax(diem, dim=1)
        chenh_lech = log_p[:, :, 1:] - log_p[:, :, :-1].detach()
        lam_muot = chenh_lech.square().clamp(max=16).mean()

        loss = loss + phan_loai + 0.15 * lam_muot

    return loss / len(cac_dau_ra)


@torch.no_grad()
def cham_validation(model, cac_video, thiet_bi):
    """Đánh giá Macro-F1 trên tập val (dùng đầu ra giai đoạn cuối cùng [-1])."""
    model.eval()
    nhan_that = []
    du_doan = []

    for video in cac_video:
        x = video["x"].unsqueeze(0).to(thiet_bi)
        diem_cuoi = model(x)[-1]  # Lấy kết quả giai đoạn cuối (giai đoạn tinh chỉnh thứ 2).
        du_doan.extend(diem_cuoi.argmax(dim=1)[0].cpu().tolist())
        nhan_that.extend(video["y"].tolist())

    return f1_score(
        nhan_that, du_doan,
        labels=list(range(len(HANH_DONG))),
        average="macro", zero_division=0,
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    thiet_bi = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cac_tap, scaler = tao_chuoi()

    thu_muc = Path(__file__).resolve().parent / "outputs"
    thu_muc.mkdir(exist_ok=True)
    # Lưu bộ chuẩn hóa fit trên train để file b6_danh_gia.py dùng lại đồng bộ.
    joblib.dump(scaler, thu_muc / "scaler.joblib")

    model = MSTCN(len(COT_DAC_TRUNG), len(HANH_DONG)).to(thiet_bi)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Trọng số lớp w_c = 1 / sqrt(so_moc_c) tính CHỈ trên tập train để cân bằng lớp dài/ngắn.
    y_train = torch.cat([video["y"] for video in cac_tap["train"]])
    so_moc = torch.bincount(y_train, minlength=len(HANH_DONG))
    trong_so = so_moc.float().clamp(min=1).rsqrt().to(thiet_bi)

    f1_tot_nhat = -1
    epoch_tot_nhat = 0
    print("Đang train trên:", thiet_bi)

    for epoch in range(1, 101):
        model.train()
        # Xáo trộn thứ tự các video ở mỗi epoch; cập nhật gradient theo từng video (batch=1).
        for i in torch.randperm(len(cac_tap["train"])).tolist():
            video = cac_tap["train"][i]
            x = video["x"].unsqueeze(0).to(thiet_bi)
            y = video["y"].unsqueeze(0).to(thiet_bi)

            optimizer.zero_grad()
            loss = tinh_loss(model(x), y, trong_so)
            loss.backward()
            # Cắt ngưỡng gradient tại 5.0 để tránh bùng nổ gradient trên chuỗi dài.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        f1 = cham_validation(model, cac_tap["val"], thiet_bi)
        if f1 > f1_tot_nhat:
            f1_tot_nhat = f1
            epoch_tot_nhat = epoch
            torch.save({
                "model": model.state_dict(),
                "hanh_dong": HANH_DONG,
                "cot_dac_trung": COT_DAC_TRUNG,
                "epoch": epoch,
                "val_macro_f1": float(f1),
            }, thu_muc / "mstcn_best.pt")

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | val macro-F1 = {f1:.4f}")

        # Early stopping: dừng sớm nếu 25 epoch liên tiếp val macro-F1 không cải thiện.
        if epoch - epoch_tot_nhat >= 25:
            break

    print(f"Epoch tốt nhất: {epoch_tot_nhat}")
    print(f"Validation macro-F1 tốt nhất: {f1_tot_nhat:.4f}")
    print("Đã lưu:", thu_muc / "mstcn_best.pt")