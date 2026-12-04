from pathlib import Path

import joblib
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from b1_du_lieu import COT_DAC_TRUNG
from b3_chuoi_video import HANH_DONG, tao_chuoi
from b4_mo_hinh import MSTCN


# Bước 5: huấn luyện mô hình MS-TCN với đặc trưng không gian–thời gian,
# tích lũy gradient, nhiễu nhẹ tăng cường dữ liệu và CosineAnnealingLR.

SO_KENH = 64
SO_TANG = 7
DROPOUT = 0.3
MAX_EPOCHS = 120
EARLY_STOP_PATIENCE = 30
ACCUM_STEPS = 4
NOISE_STD = 0.05


def tinh_loss(cac_dau_ra, nhan, trong_so):
    """Loss MS-TCN = trung bình 3 giai đoạn của (CrossEntropy có trọng số + 0.15 * Smoothing Loss)."""
    loss = 0.0
    for diem in cac_dau_ra:
        phan_loai = F.cross_entropy(diem, nhan, weight=trong_so, label_smoothing=0.05)

        log_p = F.log_softmax(diem, dim=1)
        chenh_lech = log_p[:, :, 1:] - log_p[:, :, :-1].detach()
        lam_muot = chenh_lech.square().clamp(max=16).mean()

        loss = loss + phan_loai + 0.15 * lam_muot

    return loss / len(cac_dau_ra)


@torch.no_grad()
def cham_validation(model, cac_video, thiet_bi):
    """Đánh giá Macro-F1 và Frame Accuracy trên tập val."""
    model.eval()
    nhan_that = []
    du_doan = []

    for video in cac_video:
        x = video["x"].unsqueeze(0).to(thiet_bi)
        diem_cuoi = model(x)[-1]
        du_doan.extend(diem_cuoi.argmax(dim=1)[0].cpu().tolist())
        nhan_that.extend(video["y"].tolist())

    f1 = f1_score(
        nhan_that, du_doan,
        labels=list(range(len(HANH_DONG))),
        average="macro", zero_division=0,
    )
    acc = accuracy_score(nhan_that, du_doan)
    return float(f1), float(acc)


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    thiet_bi = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cac_tap, scaler = tao_chuoi()

    thu_muc = Path(__file__).resolve().parent / "outputs"
    thu_muc.mkdir(exist_ok=True)
    joblib.dump(scaler, thu_muc / "scaler.joblib")

    model = MSTCN(
        len(COT_DAC_TRUNG), len(HANH_DONG),
        so_kenh=SO_KENH, so_tang=SO_TANG, dropout=DROPOUT,
    ).to(thiet_bi)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    # Trọng số lớp w_c = 1 / sqrt(so_moc_c) tính CHỈ trên tập train để cân bằng lớp ngắn/dài.
    y_train = torch.cat([video["y"] for video in cac_tap["train"]])
    so_moc = torch.bincount(y_train, minlength=len(HANH_DONG))
    trong_so = so_moc.float().clamp(min=1).rsqrt().to(thiet_bi)

    f1_tot_nhat = -1.0
    acc_tot_nhat = 0.0
    epoch_tot_nhat = 0
    print(f"Đang train trên: {thiet_bi} | số đặc trưng: {len(COT_DAC_TRUNG)} | train={len(cac_tap['train'])}, val={len(cac_tap['val'])}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        thu_tu = torch.randperm(len(cac_tap["train"])).tolist()
        for step_idx, i in enumerate(thu_tu, start=1):
            video = cac_tap["train"][i]
            x = video["x"].unsqueeze(0).to(thiet_bi)
            y = video["y"].unsqueeze(0).to(thiet_bi)

            if NOISE_STD > 0:
                x = x + NOISE_STD * torch.randn_like(x)

            loss = tinh_loss(model(x), y, trong_so) / ACCUM_STEPS
            loss.backward()

            if step_idx % ACCUM_STEPS == 0 or step_idx == len(thu_tu):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        f1, acc = cham_validation(model, cac_tap["val"], thiet_bi)
        if f1 > f1_tot_nhat:
            f1_tot_nhat = f1
            acc_tot_nhat = acc
            epoch_tot_nhat = epoch
            torch.save({
                "model": model.state_dict(),
                "hanh_dong": HANH_DONG,
                "cot_dac_trung": COT_DAC_TRUNG,
                "so_kenh": SO_KENH,
                "so_tang": SO_TANG,
                "dropout": DROPOUT,
                "epoch": epoch,
                "val_macro_f1": float(f1),
                "val_frame_acc": float(acc),
            }, thu_muc / "mstcn_best.pt")

        if epoch == 1 or epoch % 10 == 0 or epoch == epoch_tot_nhat:
            print(f"Epoch {epoch:3d} | val macro-F1 = {f1:.4f} | val acc = {acc:.4f}")

        if epoch - epoch_tot_nhat >= EARLY_STOP_PATIENCE:
            break

    print(f"Epoch tốt nhất: {epoch_tot_nhat}")
    print(f"Validation macro-F1 tốt nhất: {f1_tot_nhat:.4f} | Frame Acc: {acc_tot_nhat:.4f}")
    print("Đã lưu:", thu_muc / "mstcn_best.pt")
