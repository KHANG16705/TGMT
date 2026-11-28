from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from b1_du_lieu import COT_DAC_TRUNG, chia_tap, doc_features, ghep_nhan


if __name__ == "__main__":
    # Bước 2 (Baseline): phân loại từng mốc 0.2s độc lập (không xét ngữ cảnh thời gian)
    # để làm chuẩn đối chiếu chứng minh hiệu quả của MS-TCN.
    du_lieu = chia_tap(ghep_nhan(doc_features()))
    train = du_lieu.loc[du_lieu["split"] == "train"]
    val = du_lieu.loc[du_lieu["split"] == "val"]

    # Pipeline: chuẩn hóa z = (x - mean) / std rồi chạy LogisticRegression cân bằng trọng số lớp.
    mo_hinh = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )

    # Cả bộ chuẩn hóa và mô hình đều chỉ fit trên tập train (không rò rỉ dữ liệu val).
    mo_hinh.fit(train[COT_DAC_TRUNG], train["action"])
    du_doan = mo_hinh.predict(val[COT_DAC_TRUNG])

    print("Kết quả baseline trên", len(val), "mốc validation:")
    print(classification_report(val["action"], du_doan, digits=3, zero_division=0))