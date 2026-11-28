"""Điều phối tiến trình huấn luyện nền cho Tab 1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

from config import SRC_DIR, TRAIN_RUNS_DIR, ensure_project_dirs


def create_train_run_dir(tag: str = "") -> Path:
    """Tạo thư mục lượt train riêng trong runs/train/<ma_luot_train>/."""
    ensure_project_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag.strip())
    name = f"train_{stamp}_{clean_tag}" if clean_tag else f"train_{stamp}"
    run_dir = TRAIN_RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_training_subprocess(
    train_cfg: dict,
    on_event: Callable[[dict], None],
    on_log_line: Callable[[str], None],
    register_process: Callable[[subprocess.Popen], None] | None = None,
) -> tuple[int, Path]:
    """Khởi chạy train_worker.py trong tiến trình con để có thể theo dõi và dừng an toàn."""
    run_dir = Path(train_cfg["run_dir"]).resolve()
    cfg_file = run_dir / "_launch_config.json"
    cfg_file.write_text(json.dumps(train_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    worker_script = SRC_DIR / "train_worker.py"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
    proc = subprocess.Popen(
        [sys.executable, str(worker_script), "--config", str(cfg_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        creationflags=creationflags,
    )
    if register_process:
        register_process(proc)

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if line.startswith("APP_EVENT:"):
            try:
                evt = json.loads(line[len("APP_EVENT:") :])
                on_event(evt)
                continue
            except Exception:
                pass
        on_log_line(line)

    ret = proc.wait()
    return ret, run_dir
