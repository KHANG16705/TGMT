"""Cấu hình đường dẫn, thiết bị và tiện ích dùng chung cho toàn ứng dụng."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

APP_TITLE = "YOLO Detection — Quản lý Huấn luyện, Đánh giá & Bàn giao Video"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
KHANG_ZIP_DIR = DATA_DIR / "01_dataset_tu_khang"
PREPARED_DATA_DIR = DATA_DIR / "02_dataset_da_chuan_bi"
PROCESS_VIDEO_DIR = DATA_DIR / "03_video_quy_trinh"
RUNS_DIR = PROJECT_ROOT / "runs"
TRAIN_RUNS_DIR = RUNS_DIR / "train"
INFER_RUNS_DIR = RUNS_DIR / "nhan_dien"
WEIGHTS_CACHE_DIR = PROJECT_ROOT / "weights_cache"

IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS: set[str] = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

DEFAULT_PRETRAINED_WEIGHTS: tuple[str, ...] = (
    "yolo11n.pt",
    "yolo11s.pt",
    "yolov8n.pt",
)

DEFAULT_TRAIN_CFG: dict = {
    "weights": "yolo11n.pt",
    "epochs": 50,
    "imgsz": 640,
    "batch": 8,
    "patience": 15,
    "seed": 42,
    "workers": 0 if sys.platform.startswith("win") else 2,
}

DEFAULT_CONFIDENCE = 0.35
DEFAULT_EVAL_IOU = 0.50
DEFAULT_NMS_IOU = 0.45
DEFAULT_SAMPLE_HZ = 5.0

# Bảng màu BGR cố định có độ tương phản cao cho số lượng lớp tùy ý
FIXED_PALETTE_BGR: list[tuple[int, int, int]] = [
    (255, 115, 29),   # xanh dương cam-ngược (blue)
    (0, 200, 83),     # xanh lá
    (40, 40, 235),    # đỏ
    (0, 215, 255),    # vàng
    (210, 60, 210),   # tím hồng
    (255, 200, 0),    # xanh ngọc
    (0, 140, 255),    # cam
    (180, 105, 255),  # hồng đậm
    (140, 230, 0),    # xanh chuối
    (200, 160, 60),   # xanh thép
    (90, 90, 200),    # đỏ gạch
    (220, 220, 220),  # trắng xám
]


def ensure_project_dirs() -> None:
    """Đảm bảo cấu trúc thư mục chuẩn của project luôn tồn tại."""
    for folder in (
        KHANG_ZIP_DIR,
        PREPARED_DATA_DIR,
        PROCESS_VIDEO_DIR,
        TRAIN_RUNS_DIR,
        INFER_RUNS_DIR,
        WEIGHTS_CACHE_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def get_fixed_color_bgr(class_id: int) -> tuple[int, int, int]:
    """Trả về màu BGR cố định cho mỗi mã lớp."""
    return FIXED_PALETTE_BGR[int(class_id) % len(FIXED_PALETTE_BGR)]


def detect_runtime_device() -> dict:
    """Kiểm tra phần cứng thực tế (CUDA NVIDIA GPU nếu chạy được, ngược lại dùng CPU)."""
    cpu_name = platform.processor() or platform.machine() or "CPU"
    info = {
        "device_arg": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "display_text": f"CPU ({cpu_name})",
        "torch_version": "chưa kiểm tra",
    }
    try:
        import torch

        info["torch_version"] = str(torch.__version__)
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            gpu_name = torch.cuda.get_device_name(0)
            info["device_arg"] = "0"
            info["cuda_available"] = True
            info["gpu_name"] = gpu_name
            info["display_text"] = f"GPU NVIDIA ({gpu_name}, CUDA {torch.version.cuda})"
        else:
            info["display_text"] = f"CPU ({cpu_name} | PyTorch {torch.__version__})"
    except Exception as exc:
        info["display_text"] = f"CPU ({cpu_name}) — chưa nạp torch ({exc})"
    return info


def get_weight_status(weight_name_or_path: str) -> tuple[bool, Path]:
    """Kiểm tra trọng số nền đã có sẵn trên máy hay cần tải ở lần chạy đầu."""
    p = Path(weight_name_or_path)
    if p.is_file():
        return True, p.resolve()
    cached = WEIGHTS_CACHE_DIR / p.name
    if cached.is_file():
        return True, cached.resolve()
    root_local = PROJECT_ROOT / p.name
    if root_local.is_file():
        return True, root_local.resolve()
    return False, cached.resolve()


def open_path_in_windows(path: str | Path) -> None:
    """Mở tệp hoặc thư mục bằng Windows Explorer / trình mặc định của Windows."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn: {target}")
    if sys.platform.startswith("win"):
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
