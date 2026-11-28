"""Điểm khởi chạy chính của ứng dụng desktop YOLO Detection."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app import YoloFinalApp


def main() -> None:
    app = YoloFinalApp()
    app.mainloop()


if __name__ == "__main__":
    main()
