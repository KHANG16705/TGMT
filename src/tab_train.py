"""Tab 1 — Huấn luyện YOLO Detection."""

from __future__ import annotations

import queue
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from config import (
    DEFAULT_PRETRAINED_WEIGHTS,
    DEFAULT_TRAIN_CFG,
    KHANG_ZIP_DIR,
    PREPARED_DATA_DIR,
    detect_runtime_device,
    get_weight_status,
    open_path_in_windows,
)
from dataset_manager import (
    DatasetInspectionResult,
    cleanup_temp_inspection,
    draw_yolo_boxes,
    inspect_dataset_source,
    load_gt_boxes_px,
    prepare_working_dataset,
    read_image_bgr,
    write_image_bgr,
)
from trainer import create_train_run_dir, run_training_subprocess
from ui_utils import fit_photo_image


class TrainTab(ttk.Frame):
    """Giao diện Tab 1: Kiểm tra dữ liệu, chuẩn bị bản làm việc và Train."""

    def __init__(self, master: ttk.Notebook, app_callbacks: dict) -> None:
        super().__init__(master, padding=10)
        self.app_callbacks = app_callbacks
        self.event_queue: queue.Queue = queue.Queue()
        self.inspection: DatasetInspectionResult | None = None
        self.prepared_yaml_path: Path | None = None
        self.prepared_mode_used: str = ""
        self.current_run_dir: Path | None = None
        self.last_best_pt: Path | None = None
        self.train_proc: subprocess.Popen | None = None
        self.train_running = False
        self.device_info = detect_runtime_device()

        self.dataset_source_var = tk.StringVar(value="")
        self.dataset_state_var = tk.StringVar(value="Đang chờ dataset từ Khang (chọn tệp ZIP hoặc thư mục chứa data.yaml).")
        self.class_order_var = tk.StringVar(value="Chưa nạp danh sách lớp (sẽ đọc tự động từ data.yaml).")
        self.prepared_var = tk.StringVar(value="Chưa chuẩn bị bản làm việc trong 02_dataset_da_chuan_bi.")

        self.weights_var = tk.StringVar(value=DEFAULT_TRAIN_CFG["weights"])
        self.epochs_var = tk.StringVar(value=str(DEFAULT_TRAIN_CFG["epochs"]))
        self.imgsz_var = tk.StringVar(value=str(DEFAULT_TRAIN_CFG["imgsz"]))
        self.batch_var = tk.StringVar(value=str(DEFAULT_TRAIN_CFG["batch"]))
        self.weight_note_var = tk.StringVar(value="")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_text_var = tk.StringVar(value="Trạng thái: Chờ kiểm tra dataset.")
        self.run_dir_var = tk.StringVar(value="Chưa chạy lượt train nào.")

        self._build_ui()
        self._update_weight_note()
        self._refresh_initial_waiting_hint()
        self.after(200, self._poll_queue)

    def _build_ui(self) -> None:
        # 1. Chọn và kiểm tra dataset
        ds_box = ttk.LabelFrame(self, text="1. Nguồn dữ liệu từ Khang (01_dataset_tu_khang)", padding=8)
        ds_box.pack(fill="x", pady=(0, 6))
        ds_box.columnconfigure(1, weight=1)

        ttk.Label(ds_box, text="ZIP / Thư mục:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Entry(ds_box, textvariable=self.dataset_source_var).grid(row=0, column=1, sticky="ew")
        ttk.Button(ds_box, text="Chọn dataset", command=self._choose_zip).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(ds_box, text="Chọn thư mục...", command=self._choose_folder).grid(row=0, column=3, padx=(6, 0))
        ttk.Button(ds_box, text="Kiểm tra dữ liệu", command=self._on_inspect).grid(row=0, column=4, padx=(6, 0))

        ttk.Label(ds_box, textvariable=self.dataset_state_var, wraplength=1120).grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(5, 0)
        )
        ttk.Label(ds_box, textvariable=self.class_order_var, wraplength=1120).grid(
            row=2, column=0, columnspan=5, sticky="w", pady=(3, 0)
        )

        # 2. Tóm tắt tập, lỗi & phương án chia theo video
        mid_pane = ttk.PanedWindow(self, orient="horizontal")
        mid_pane.pack(fill="both", expand=True, pady=(0, 6))

        left_frame = ttk.LabelFrame(mid_pane, text="Tóm tắt tập & số lượng từng lớp", padding=6)
        right_frame = ttk.LabelFrame(mid_pane, text="Kiểm tra lỗi, ảnh âm, trùng lặp & chia theo video", padding=6)
        mid_pane.add(left_frame, weight=1)
        mid_pane.add(right_frame, weight=1)

        cols = ("split", "info", "imgs", "neg", "boxes")
        self.summary_tree = ttk.Treeview(left_frame, columns=cols, show="headings", height=9)
        for cid, heading, width in (
            ("split", "Tập / Lớp", 170),
            ("info", "Video / Chi tiết", 210),
            ("imgs", "Số ảnh", 75),
            ("neg", "Ảnh âm", 70),
            ("boxes", "Số khung", 80),
        ):
            self.summary_tree.heading(cid, text=heading)
            self.summary_tree.column(cid, width=width, anchor="w" if cid in ("split", "info") else "center")
        ys1 = ttk.Scrollbar(left_frame, orient="vertical", command=self.summary_tree.yview)
        self.summary_tree.configure(yscrollcommand=ys1.set)
        self.summary_tree.pack(side="left", fill="both", expand=True)
        ys1.pack(side="right", fill="y")

        self.issue_text = tk.Text(right_frame, height=9, wrap="word", state="disabled")
        ys2 = ttk.Scrollbar(right_frame, orient="vertical", command=self.issue_text.yview)
        self.issue_text.configure(yscrollcommand=ys2.set)
        self.issue_text.pack(side="left", fill="both", expand=True)
        ys2.pack(side="right", fill="y")

        # 3. Chuẩn bị bản làm việc & xem mẫu nhãn
        prep_bar = ttk.Frame(self)
        prep_bar.pack(fill="x", pady=(0, 6))
        self.btn_prepare_keep = ttk.Button(
            prep_bar,
            text="Chuẩn bị giữ nguyên tập",
            command=lambda: self._on_prepare(use_resplit=False),
            state="disabled",
        )
        self.btn_prepare_keep.pack(side="left")
        self.btn_prepare_resplit = ttk.Button(
            prep_bar,
            text="Áp dụng chia lại theo video & Chuẩn bị",
            command=lambda: self._on_prepare(use_resplit=True),
            state="disabled",
        )
        self.btn_prepare_resplit.pack(side="left", padx=(8, 0))
        self.btn_preview_samples = ttk.Button(
            prep_bar,
            text="Xem vài ảnh vẽ nhãn",
            command=self._open_sample_preview,
            state="disabled",
        )
        self.btn_preview_samples.pack(side="left", padx=(8, 0))
        ttk.Label(prep_bar, textvariable=self.prepared_var).pack(side="left", padx=(12, 0))

        # 4. Cấu hình & điều khiển Train
        train_box = ttk.LabelFrame(self, text="2. Huấn luyện YOLO Detection", padding=8)
        train_box.pack(fill="x", pady=(0, 6))

        row1 = ttk.Frame(train_box)
        row1.pack(fill="x")
        ttk.Label(row1, text="Trọng số nền:").pack(side="left")
        w_combo = ttk.Combobox(row1, textvariable=self.weights_var, values=list(DEFAULT_PRETRAINED_WEIGHTS), width=14)
        w_combo.pack(side="left", padx=(6, 14))
        w_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_weight_note())
        w_combo.bind("<FocusOut>", lambda _e: self._update_weight_note())

        ttk.Label(row1, text="Epochs:").pack(side="left")
        ttk.Entry(row1, textvariable=self.epochs_var, width=7).pack(side="left", padx=(6, 14))
        ttk.Label(row1, text="Kích thước ảnh:").pack(side="left")
        ttk.Entry(row1, textvariable=self.imgsz_var, width=7).pack(side="left", padx=(6, 14))
        ttk.Label(row1, text="Batch:").pack(side="left")
        ttk.Entry(row1, textvariable=self.batch_var, width=6).pack(side="left", padx=(6, 14))
        ttk.Label(row1, text=f"Thiết bị thực tế: {self.device_info['display_text']}").pack(side="left")

        ttk.Label(train_box, textvariable=self.weight_note_var).pack(anchor="w", pady=(4, 4))

        ctrl = ttk.Frame(train_box)
        ctrl.pack(fill="x")
        self.btn_train = ttk.Button(ctrl, text="Train", command=self._on_start_train, state="disabled")
        self.btn_train.pack(side="left")
        self.btn_stop = ttk.Button(ctrl, text="Dừng", command=self._on_stop_train, state="disabled")
        self.btn_stop.pack(side="left", padx=(8, 0))
        self.btn_open_run = ttk.Button(ctrl, text="Mở thư mục train", command=self._open_current_run, state="disabled")
        self.btn_open_run.pack(side="left", padx=(8, 0))
        self.btn_goto_eval = ttk.Button(ctrl, text="Xem đánh giá", command=self._goto_eval, state="disabled")
        self.btn_goto_eval.pack(side="left", padx=(8, 0))
        self.btn_goto_infer = ttk.Button(
            ctrl,
            text="Dùng best.pt này để nhận diện",
            command=self._goto_infer,
            state="disabled",
        )
        self.btn_goto_infer.pack(side="left", padx=(8, 0))

        prog_row = ttk.Frame(train_box)
        prog_row.pack(fill="x", pady=(6, 0))
        ttk.Progressbar(prog_row, variable=self.progress_var, maximum=100.0, length=260).pack(side="left")
        ttk.Label(prog_row, textvariable=self.progress_text_var).pack(side="left", padx=(10, 0))
        ttk.Label(train_box, textvariable=self.run_dir_var).pack(anchor="w", pady=(3, 0))

        log_box = ttk.LabelFrame(self, text="Nhật ký kiểm tra & huấn luyện", padding=6)
        log_box.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_box, height=7, wrap="word", state="disabled")
        ys3 = ttk.Scrollbar(log_box, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=ys3.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        ys3.pack(side="right", fill="y")

    def _refresh_initial_waiting_hint(self) -> None:
        has_raw = any(KHANG_ZIP_DIR.iterdir()) if KHANG_ZIP_DIR.exists() else False
        has_prep = any(PREPARED_DATA_DIR.iterdir()) if PREPARED_DATA_DIR.exists() else False
        if not has_raw and not has_prep:
            self.dataset_state_var.set("Đang chờ dataset từ Khang (thư mục 01_dataset_tu_khang và 02_dataset_da_chuan_bi đang trống).")
        elif has_raw:
            zips = sorted([p for p in KHANG_ZIP_DIR.iterdir() if p.suffix.lower() == ".zip"])
            if zips:
                self.dataset_source_var.set(str(zips[0]))
                self.dataset_state_var.set("Đã tìm thấy gói ZIP trong 01_dataset_tu_khang. Bấm 'Kiểm tra dữ liệu' để xác thực.")

    def _update_weight_note(self) -> None:
        w = self.weights_var.get().strip() or DEFAULT_TRAIN_CFG["weights"]
        exists, path = get_weight_status(w)
        if exists:
            self.weight_note_var.set(f"Trọng số khởi tạo đã có sẵn trên máy: {path}")
        else:
            self.weight_note_var.set(f"Chưa có sẵn {w} trên máy: lần train đầu tiên sẽ tự tải trọng số nền chính thức qua mạng.")

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_issue_text(self, text: str) -> None:
        self.issue_text.configure(state="normal")
        self.issue_text.delete("1.0", "end")
        self.issue_text.insert("1.0", text)
        self.issue_text.configure(state="disabled")

    def _choose_zip(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Chọn gói ZIP dataset từ Khang",
            initialdir=str(KHANG_ZIP_DIR),
            filetypes=[("Tệp ZIP YOLO", "*.zip"), ("Tất cả tệp", "*.*")],
        )
        if chosen:
            self.dataset_source_var.set(chosen)

    def _choose_folder(self) -> None:
        chosen = filedialog.askdirectory(
            title="Chọn thư mục dataset YOLO (chứa data.yaml)",
            initialdir=str(KHANG_ZIP_DIR),
        )
        if chosen:
            self.dataset_source_var.set(chosen)

    def _on_inspect(self) -> None:
        src = self.dataset_source_var.get().strip()
        if not src:
            messagebox.showinfo("Chưa có dataset", "Đang chờ dataset từ Khang. Hãy bỏ ZIP vào 01_dataset_tu_khang hoặc chọn tệp.")
            return
        cleanup_temp_inspection(self.inspection)
        self.inspection = None
        self.prepared_yaml_path = None
        self.dataset_state_var.set("Đang giải nén tạm và kiểm tra toàn diện ảnh, nhãn, ảnh âm, ảnh trùng, video nguồn...")
        self.btn_prepare_keep.configure(state="disabled")
        self.btn_prepare_resplit.configure(state="disabled")
        self.btn_preview_samples.configure(state="disabled")
        self.btn_train.configure(state="disabled")

        def worker() -> None:
            try:
                res = inspect_dataset_source(src)
                self.event_queue.put(("inspect_done", res))
            except Exception as exc:
                self.event_queue.put(("inspect_err", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _render_inspection(self, res: DatasetInspectionResult) -> None:
        self.inspection = res
        self.summary_tree.delete(*self.summary_tree.get_children())

        cls_text = ", ".join(f"{i}:{name}" for i, name in enumerate(res.names))
        self.class_order_var.set(f"Danh sách {len(res.names)} lớp đọc từ data.yaml: {cls_text}")

        for sp in res.splits_present:
            st = res.split_stats[sp]
            vid_desc = ", ".join(f"{v}({c})" for v, c in sorted(st.videos.items())) or "Không đọc được mã video"
            self.summary_tree.insert(
                "",
                "end",
                values=(f"[{sp.upper()}]", vid_desc, st.image_count, st.confirmed_negative_count, st.total_boxes),
            )
            for cid, cname in enumerate(res.names):
                self.summary_tree.insert(
                    "",
                    "end",
                    values=(
                        f"   {cid}. {cname}",
                        "Ảnh có lớp / khung",
                        st.class_image_counts.get(cid, 0),
                        "—",
                        st.class_box_counts.get(cid, 0),
                    ),
                )

        lines: list[str] = []
        if res.mapping_file_used:
            lines.append(f"• Đã dùng bảng ánh xạ video: {Path(res.mapping_file_used).name}")
        if res.video_leakage:
            lines.append(f"[CẢNH BÁO] Phát hiện {len(res.video_leakage)} video bị trộn qua nhiều tập:")
            for v, sps in res.video_leakage.items():
                lines.append(f"  - {v}: xuất hiện ở {', '.join(sps)}")
        if res.resplit_summary:
            lines.append("\n[ĐỀ XUẤT CHIA LẠI THEO VIDEO GỐC] (không chia ngẫu nhiên từng ảnh):")
            for sp, info in res.resplit_summary.items():
                lines.append(f"  - {sp}: {info['images']} ảnh từ {len(info['videos'])} video ({', '.join(info['videos'])})")

        if not res.issues:
            lines.append("\n✓ Hợp lệ hoàn toàn! Không phát hiện lỗi nhãn, thiếu file nhãn, ảnh hỏng hay trộn video.")
        else:
            errors = [it for it in res.issues if it.severity == "ERROR"]
            warns = [it for it in res.issues if it.severity != "ERROR"]
            lines.append(f"\nTổng kết kiểm tra: {len(errors)} lỗi chặn train | {len(warns)} cảnh báo.")
            for it in res.issues[:80]:
                lines.append(f"\n[{it.severity}] ({it.split}) {it.file_path}")
                lines.append(f"  Chi tiết: {it.detail}")
                lines.append(f"  Cách sửa: {it.fix_hint}")
            if len(res.issues) > 80:
                lines.append(f"\n... còn {len(res.issues) - 80} mục khác.")

        self._set_issue_text("\n".join(lines))

        self.btn_preview_samples.configure(state="normal" if res.sample_items else "disabled")
        self.btn_prepare_keep.configure(state="normal" if res.can_prepare_as_is else "disabled")
        self.btn_prepare_resplit.configure(state="normal" if res.can_prepare_with_resplit else "disabled")

        if res.recommended_mode == "as_is":
            self.dataset_state_var.set("✓ Dataset hợp lệ và đã tách sạch theo video. Bấm 'Chuẩn bị giữ nguyên tập' rồi Train.")
        elif res.recommended_mode == "resplit":
            self.dataset_state_var.set("⚠ Ảnh cùng video đang trộn giữa các tập. Hãy xem phương án bên phải và bấm 'Áp dụng chia lại theo video & Chuẩn bị'.")
        else:
            self.dataset_state_var.set("✕ Dataset còn lỗi cần Khang hoặc bạn xử lý trước khi chuẩn bị train (xem chi tiết bên phải).")

    def _on_prepare(self, use_resplit: bool) -> None:
        if not self.inspection:
            return
        try:
            yaml_p = prepare_working_dataset(self.inspection, use_resplit=use_resplit)
            self.prepared_yaml_path = yaml_p
            self.prepared_mode_used = "resplit_video" if use_resplit else "giu_nguyen_tap"
            self.prepared_var.set(f"✓ Bản làm việc sẵn sàng: {yaml_p.parent}")
            self.btn_train.configure(state="normal")
            self._append_log(f"Đã chuẩn bị bản làm việc ({self.prepared_mode_used}): {yaml_p}")
            self.app_callbacks.get("refresh_header", lambda: None)()
        except Exception as exc:
            messagebox.showerror("Không chuẩn bị được dataset", str(exc))

    def _open_sample_preview(self) -> None:
        if not self.inspection or not self.inspection.sample_items:
            return
        items = self.inspection.sample_items
        win = tk.Toplevel(self)
        win.title("Xem nhanh ảnh mẫu kèm nhãn gốc của Khang")
        win.geometry("980x680")

        idx_var = tk.IntVar(value=0)
        info_var = tk.StringVar(value="")

        top = ttk.Frame(win, padding=8)
        top.pack(fill="x")
        lbl = ttk.Label(win, anchor="center")
        lbl.pack(fill="both", expand=True, padx=8, pady=8)

        def show_idx(delta: int = 0) -> None:
            new_i = (idx_var.get() + delta) % len(items)
            idx_var.set(new_i)
            item = items[new_i]
            bgr = read_image_bgr(item["image_path"])
            if bgr is None:
                lbl.configure(image="", text="Không đọc được ảnh mẫu.")
                return
            h, w = bgr.shape[:2]
            boxes = load_gt_boxes_px(Path(item["label_path"]), w, h)
            drawn = draw_yolo_boxes(
                bgr,
                boxes,
                self.inspection.names if self.inspection else [],
                header_title=f"[{item['split']}] {item['image_name']} | video={item['video_id']} | {len(boxes)} khung",
            )
            tmp_out = PREPARED_DATA_DIR / "_tmp_sample_preview.jpg"
            write_image_bgr(tmp_out, drawn)
            photo = fit_photo_image(tmp_out, 940, 580)
            if photo:
                lbl.configure(image=photo)
                lbl._photo_ref = photo  # type: ignore[attr-defined]
            info_var.set(f"Ảnh {new_i + 1}/{len(items)} — {item['image_name']} ({item['split']}, video={item['video_id']}, {len(boxes)} khung)")

        ttk.Button(top, text="◀ Ảnh trước", command=lambda: show_idx(-1)).pack(side="left")
        ttk.Button(top, text="Ảnh sau ▶", command=lambda: show_idx(1)).pack(side="left", padx=(8, 12))
        ttk.Label(top, textvariable=info_var).pack(side="left")
        show_idx(0)

    def _on_start_train(self) -> None:
        if self.train_running:
            return
        if not self.prepared_yaml_path or not self.prepared_yaml_path.is_file():
            messagebox.showwarning("Chưa chuẩn bị dữ liệu", "Hãy kiểm tra và chuẩn bị bản làm việc trước khi Train.")
            return
        try:
            epochs = max(1, int(self.epochs_var.get().strip()))
            imgsz = max(128, int(self.imgsz_var.get().strip()))
            batch = max(1, int(self.batch_var.get().strip()))
        except ValueError:
            messagebox.showerror("Tham số sai", "Epochs, kích thước ảnh và batch phải là số nguyên dương.")
            return

        run_dir = create_train_run_dir()
        self.current_run_dir = run_dir
        self.run_dir_var.set(f"Thư mục lượt train: {run_dir}")
        self.progress_var.set(0.0)
        self.progress_text_var.set(f"Đang khởi tạo huấn luyện 0/{epochs}...")

        cfg = {
            "run_dir": str(run_dir),
            "data_yaml": str(self.prepared_yaml_path),
            "source_dataset": self.inspection.source_path if self.inspection else "",
            "source_fingerprint": self.inspection.source_fingerprint if self.inspection else "",
            "dataset_mode": self.prepared_mode_used,
            "weights": self.weights_var.get().strip() or DEFAULT_TRAIN_CFG["weights"],
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "patience": DEFAULT_TRAIN_CFG["patience"],
            "seed": DEFAULT_TRAIN_CFG["seed"],
            "workers": DEFAULT_TRAIN_CFG["workers"],
        }

        self.train_running = True
        self.btn_train.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_open_run.configure(state="normal")

        def worker() -> None:
            try:
                ret, rdir = run_training_subprocess(
                    train_cfg=cfg,
                    on_event=lambda evt: self.event_queue.put(("train_evt", evt)),
                    on_log_line=lambda line: self.event_queue.put(("train_log", line)),
                    register_process=lambda p: setattr(self, "train_proc", p),
                )
                self.event_queue.put(("train_exit", (ret, str(rdir))))
            except Exception as exc:
                self.event_queue.put(("train_err", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_stop_train(self) -> None:
        if self.train_proc and self.train_proc.poll() is None:
            self.train_proc.terminate()
            self._append_log("Đã gửi tín hiệu dừng huấn luyện...")
            self.progress_text_var.set("Đang dừng tiến trình huấn luyện...")

    def _open_current_run(self) -> None:
        if self.current_run_dir and self.current_run_dir.exists():
            open_path_in_windows(self.current_run_dir)

    def _goto_eval(self) -> None:
        if self.current_run_dir:
            self.app_callbacks["open_eval_run"](self.current_run_dir)

    def _goto_infer(self) -> None:
        if self.last_best_pt and self.last_best_pt.is_file():
            self.app_callbacks["open_infer_with_pt"](self.last_best_pt)

    def _poll_queue(self) -> None:
        while True:
            try:
                kind, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "inspect_done":
                self._render_inspection(payload)
            elif kind == "inspect_err":
                self.dataset_state_var.set(f"Lỗi kiểm tra dataset: {payload}")
                messagebox.showerror("Lỗi đọc dataset", str(payload))
            elif kind == "train_log":
                self._append_log(str(payload))
            elif kind == "train_evt":
                evt = payload
                ekind = evt.get("kind")
                if ekind == "log":
                    self._append_log(evt.get("text", ""))
                elif ekind == "progress":
                    ep = int(evt.get("epoch", 0))
                    tot = max(1, int(evt.get("epochs", 1)))
                    self.progress_var.set(min(100.0, ep * 100.0 / tot))
                    m50 = evt.get("map50")
                    m_txt = f" | val mAP50={m50 * 100:.1f}%" if m50 is not None else ""
                    self.progress_text_var.set(f"Epoch {ep}/{tot}{m_txt}")
                elif ekind == "done":
                    self.last_best_pt = Path(evt["best_pt"])
                    self.progress_var.set(100.0)
                    self.progress_text_var.set("Hoàn tất huấn luyện và đánh giá!")
                    self.btn_goto_eval.configure(state="normal")
                    self.btn_goto_infer.configure(state="normal")
                    self.app_callbacks.get("refresh_eval_list", lambda: None)()
            elif kind == "train_exit":
                ret, _rdir = payload
                self.train_running = False
                self.train_proc = None
                self.btn_train.configure(state="normal")
                self.btn_stop.configure(state="disabled")
                if ret != 0 and not (self.last_best_pt and self.last_best_pt.is_file()):
                    self.progress_text_var.set(f"Tiến trình train kết thúc với mã {ret}.")
            elif kind == "train_err":
                self.train_running = False
                self.train_proc = None
                self.btn_train.configure(state="normal")
                self.btn_stop.configure(state="disabled")
                self.progress_text_var.set(f"Lỗi huấn luyện: {payload}")
                messagebox.showerror("Lỗi huấn luyện", str(payload))

        self.after(200, self._poll_queue)

    def shutdown(self) -> None:
        self._on_stop_train()
        cleanup_temp_inspection(self.inspection)
