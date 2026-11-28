"""Worker tiến trình riêng chạy huấn luyện YOLO Detection và đánh giá sau train."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import yaml

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import WEIGHTS_CACHE_DIR, detect_runtime_device, get_weight_status
from evaluator import evaluate_training_run


def _emit(kind: str, payload: dict) -> None:
    print(f"APP_EVENT:{json.dumps({'kind': kind, **payload}, ensure_ascii=False)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_dir = Path(cfg["run_dir"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = Path(cfg["data_yaml"]).resolve()
    yaml_obj = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig")) or {}
    raw_names = yaml_obj.get("names", [])
    if isinstance(raw_names, dict):
        names = [str(raw_names[k]) for k in sorted(raw_names.keys(), key=int)]
    else:
        names = [str(x) for x in raw_names]

    weights_req = str(cfg["weights"])
    is_local, cached_path = get_weight_status(weights_req)
    if is_local:
        weights_load = str(cached_path)
        _emit("log", {"text": f"Đang nạp trọng số nền có sẵn: {weights_load}"})
    else:
        WEIGHTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        weights_load = str(WEIGHTS_CACHE_DIR / Path(weights_req).name)
        _emit(
            "log",
            {
                "text": f"Chưa có sẵn {weights_req} trên máy. Lần đầu sẽ tự tải về: {weights_load}"
            },
        )

    dev = detect_runtime_device()
    _emit("log", {"text": f"Thiết bị thực tế: {dev['display_text']}"})

    from ultralytics import YOLO

    model = YOLO(weights_load)
    total_epochs = int(cfg["epochs"])

    def on_fit_epoch_end(trainer) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        metrics = getattr(trainer, "metrics", {}) or {}
        map50 = metrics.get("metrics/mAP50(B)")
        map5095 = metrics.get("metrics/mAP50-95(B)")
        _emit(
            "progress",
            {
                "epoch": epoch_num,
                "epochs": total_epochs,
                "map50": round(float(map50), 4) if map50 is not None else None,
                "map50_95": round(float(map5095), 4) if map5095 is not None else None,
            },
        )

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    started_at = datetime.now().isoformat(timespec="seconds")
    run_info = {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "started_at": started_at,
        "weights_init": weights_req,
        "weights_resolved": weights_load,
        "data_yaml": str(data_yaml),
        "source_dataset": cfg.get("source_dataset", ""),
        "source_fingerprint": cfg.get("source_fingerprint", ""),
        "dataset_mode": cfg.get("dataset_mode", ""),
        "names": names,
        "nc": len(names),
        "epochs": total_epochs,
        "imgsz": int(cfg["imgsz"]),
        "batch": int(cfg["batch"]),
        "patience": int(cfg.get("patience", 15)),
        "seed": int(cfg.get("seed", 42)),
        "workers": int(cfg.get("workers", 0)),
        "device": dev["device_arg"],
        "device_display": dev["display_text"],
    }
    (run_dir / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _emit("log", {"text": f"Bắt đầu huấn luyện {total_epochs} epoch -> {run_dir}"})
    model.train(
        data=str(data_yaml),
        epochs=total_epochs,
        imgsz=int(cfg["imgsz"]),
        batch=int(cfg["batch"]),
        patience=int(cfg.get("patience", 15)),
        seed=int(cfg.get("seed", 42)),
        workers=int(cfg.get("workers", 0)),
        device=dev["device_arg"],
        project=str(run_dir.parent),
        name=run_dir.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Huấn luyện xong nhưng không thấy weights/best.pt trong {run_dir}")

    _emit("log", {"text": "Đang đánh giá best.pt trên tập validation và test (nếu có)..."})
    eval_summary = evaluate_training_run(
        run_dir=run_dir,
        data_yaml_path=data_yaml,
        best_pt_path=best_pt,
    )
    run_info["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run_info["has_test"] = eval_summary.get("has_test", False)
    run_info["status_note"] = eval_summary.get("status_note", "")
    (run_dir / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _emit("done", {"run_dir": str(run_dir), "best_pt": str(best_pt), "eval_summary": eval_summary})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
