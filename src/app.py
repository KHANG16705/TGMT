"""Cửa sổ chính 3 tab Tiếng Việt cho ứng dụng YOLO Detection."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk

from config import (
    APP_TITLE,
    KHANG_ZIP_DIR,
    PREPARED_DATA_DIR,
    ensure_project_dirs,
)
from tab_eval import EvalTab
from tab_infer import InferTab
from tab_train import TrainTab


class YoloFinalApp(tk.Tk):
    """Ứng dụng desktop Tkinter gồm 3 tab: Huấn luyện, Đánh giá mô hình, Nhận diện."""

    def __init__(self) -> None:
        super().__init__()
        ensure_project_dirs()
        self.title(APP_TITLE)
        self.geometry("1280x820")
        self.minsize(1060, 680)

        self.header_status_var = tk.StringVar(value="")
        self._build_ui()
        self.refresh_header_status()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        outer = ttk.Frame(self, padding=8)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 6))
        ttk.Label(header, text=APP_TITLE, font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Label(header, textvariable=self.header_status_var).pack(side="right")

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)

        callbacks = {
            "open_eval_run": self.open_eval_run,
            "open_infer_with_pt": self.open_infer_with_pt,
            "refresh_eval_list": lambda: self.tab_eval.refresh_runs(),
            "refresh_header": self.refresh_header_status,
        }

        self.tab_train = TrainTab(self.notebook, callbacks)
        self.tab_eval = EvalTab(self.notebook, callbacks)
        self.tab_infer = InferTab(self.notebook)

        self.notebook.add(self.tab_train, text="  1. Huấn luyện  ")
        self.notebook.add(self.tab_eval, text="  2. Đánh giá mô hình  ")
        self.notebook.add(self.tab_infer, text="  3. Nhận diện ảnh/video  ")

    def refresh_header_status(self) -> None:
        has_raw = any(KHANG_ZIP_DIR.iterdir()) if KHANG_ZIP_DIR.exists() else False
        has_prep = any(PREPARED_DATA_DIR.iterdir()) if PREPARED_DATA_DIR.exists() else False
        if not has_raw and not has_prep:
            self.header_status_var.set("Trạng thái dữ liệu: Đang chờ dataset từ Khang")
        elif has_prep:
            self.header_status_var.set("Trạng thái dữ liệu: Đã có bản làm việc trong 02_dataset_da_chuan_bi")
        else:
            self.header_status_var.set("Trạng thái dữ liệu: Đã có tệp trong 01_dataset_tu_khang (sẵn sàng kiểm tra)")

    def open_eval_run(self, run_dir: Path) -> None:
        self.tab_eval.load_run_path(run_dir)
        self.notebook.select(self.tab_eval)

    def open_infer_with_pt(self, pt_path: Path) -> None:
        self.tab_infer.load_pt_path(pt_path)
        self.notebook.select(self.tab_infer)

    def _on_close(self) -> None:
        self.tab_train.shutdown()
        self.destroy()
