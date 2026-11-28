"""Tiện ích hiển thị ảnh và bố cục dùng chung cho giao diện Tkinter."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk


def fit_photo_image(image_path: str | Path, max_w: int, max_h: int) -> ImageTk.PhotoImage | None:
    """Nạp ảnh và thu phóng giữ tỷ lệ để hiển thị vừa khung Tkinter."""
    p = Path(image_path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max(120, max_w), max(90, max_h)), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(rgb)
    except Exception:
        return None


def open_image_popup(parent: tk.Misc, title: str, image_path: str | Path) -> None:
    """Mở cửa sổ phụ xem ảnh kích thước lớn (hoặc thông báo nếu thiếu ảnh)."""
    p = Path(image_path)
    if not p.is_file():
        return
    win = tk.Toplevel(parent)
    win.title(title)
    win.geometry("1180x740")
    lbl = ttk.Label(win, anchor="center")
    lbl.pack(fill="both", expand=True, padx=8, pady=8)

    photo = fit_photo_image(p, 1140, 700)
    if photo is not None:
        lbl.configure(image=photo)
        lbl._photo_ref = photo  # type: ignore[attr-defined]
    else:
        lbl.configure(text=f"Không mở được ảnh: {p}")
