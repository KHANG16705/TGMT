"""Tab 3 — Nhận diện ảnh/video hàng loạt và xuất dữ liệu bàn giao cho Mạnh."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_SAMPLE_HZ,
    INFER_RUNS_DIR,
    PROCESS_VIDEO_DIR,
    TRAIN_RUNS_DIR,
    open_path_in_windows,
)
from evaluator import discover_train_runs
from predictor import inspect_best_pt, list_videos_in_folder, run_inference_batch
from ui_utils import fit_photo_image


class InferTab(ttk.Frame):
    """Giao diện Tab 3: Nạp best.pt và chạy 1 ảnh, nhiều video hoặc cả thư mục 54 video."""

    def __init__(self, master: ttk.Notebook) -> None:
        super().__init__(master, padding=10)
        self.event_queue: queue.Queue = queue.Queue()
        self.queued_images: list[Path] = []
        self.queued_videos: list[Path] = []
        self.stop_event: threading.Event | None = None
        self.running = False
        self.last_run_result: dict | None = None
        self.last_preview_video: Path | None = None

        self.pt_path_var = tk.StringVar(value="")
        self.model_info_var = tk.StringVar(value="Chưa nạp best.pt. Có thể nạp trực tiếp bất kỳ tệp best.pt nào dù thư mục data/ đang trống.")
        self.queue_summary_var = tk.StringVar(value="Chưa chọn ảnh hoặc video đầu vào.")
        self.conf_var = tk.StringVar(value=str(DEFAULT_CONFIDENCE))
        self.hz_var = tk.StringVar(value=str(int(DEFAULT_SAMPLE_HZ)))
        self.render_video_var = tk.BooleanVar(value=True)
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_text_var = tk.StringVar(value="Chờ chọn tệp đầu vào.")
        self.out_dir_var = tk.StringVar(value="Thư mục kết quả sẽ tạo riêng trong runs/nhan_dien/.")

        self._build_ui()
        self.after(200, self._poll_queue)

    def _build_ui(self) -> None:
        # 1. Chọn mô hình best.pt
        m_box = ttk.LabelFrame(self, text="1. Mô hình YOLO (best.pt)", padding=8)
        m_box.pack(fill="x", pady=(0, 6))
        m_box.columnconfigure(1, weight=1)

        ttk.Label(m_box, text="Tệp best.pt:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Entry(m_box, textvariable=self.pt_path_var).grid(row=0, column=1, sticky="ew")
        ttk.Button(m_box, text="Chọn best.pt...", command=self._choose_pt).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(m_box, text="Dùng best.pt mới nhất", command=self._use_latest_pt).grid(row=0, column=3, padx=(6, 0))
        ttk.Button(m_box, text="Kiểm tra mô hình", command=self._inspect_pt_ui).grid(row=0, column=4, padx=(6, 0))

        ttk.Label(m_box, textvariable=self.model_info_var, wraplength=1120).grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(5, 0)
        )

        # 2. Chọn ảnh / video / thư mục video
        in_box = ttk.LabelFrame(self, text="2. Dữ liệu cần nhận diện (hỗ trợ cả thư mục 54 video trong 03_video_quy_trinh)", padding=8)
        in_box.pack(fill="x", pady=(0, 6))

        btn_row = ttk.Frame(in_box)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="Chọn ảnh", command=self._choose_images).pack(side="left")
        ttk.Button(btn_row, text="Chọn video", command=self._choose_videos).pack(side="left", padx=(6, 0))
        ttk.Button(btn_row, text="Chọn thư mục video", command=self._choose_video_folder).pack(side="left", padx=(6, 0))
        ttk.Button(btn_row, text="Xóa danh sách", command=self._clear_queue).pack(side="left", padx=(6, 0))
        ttk.Label(btn_row, textvariable=self.queue_summary_var).pack(side="left", padx=(12, 0))

        # Cấu hình chạy
        cfg_row = ttk.Frame(in_box)
        cfg_row.pack(fill="x", pady=(6, 0))
        ttk.Label(cfg_row, text="Ngưỡng confidence:").pack(side="left")
        ttk.Entry(cfg_row, textvariable=self.conf_var, width=7).pack(side="left", padx=(6, 14))
        ttk.Label(cfg_row, text="Tần suất xuất dữ liệu (lần/giây):").pack(side="left")
        ttk.Entry(cfg_row, textvariable=self.hz_var, width=6).pack(side="left", padx=(6, 14))
        ttk.Checkbutton(
            cfg_row,
            text="Xuất video vẽ khung (giữ nguyên tốc độ gốc; giữ khung dự đoán giữa 2 mốc lấy mẫu)",
            variable=self.render_video_var,
        ).pack(side="left")

        run_row = ttk.Frame(in_box)
        run_row.pack(fill="x", pady=(6, 0))
        self.btn_run_all = ttk.Button(run_row, text="Chạy tất cả", command=self._on_run_all)
        self.btn_run_all.pack(side="left")
        self.btn_stop = ttk.Button(run_row, text="Dừng", command=self._on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=(6, 0))
        self.btn_open_out = ttk.Button(run_row, text="Mở thư mục kết quả", command=self._open_out_dir, state="disabled")
        self.btn_open_out.pack(side="left", padx=(6, 0))
        self.btn_open_manh = ttk.Button(
            run_row,
            text="Mở thư mục bàn giao cho Mạnh",
            command=self._open_manh_dir,
            state="disabled",
        )
        self.btn_open_manh.pack(side="left", padx=(6, 0))
        self.btn_play_win = ttk.Button(
            run_row,
            text="Mở video bằng Windows",
            command=self._open_selected_video,
            state="disabled",
        )
        self.btn_play_win.pack(side="left", padx=(6, 0))

        prog_row = ttk.Frame(in_box)
        prog_row.pack(fill="x", pady=(6, 0))
        ttk.Progressbar(prog_row, variable=self.progress_var, maximum=100.0, length=260).pack(side="left")
        ttk.Label(prog_row, textvariable=self.progress_text_var).pack(side="left", padx=(10, 0))
        ttk.Label(in_box, textvariable=self.out_dir_var).pack(anchor="w", pady=(3, 0))

        # 3. Danh sách video đầu vào / tổng hợp chạy & Xem trước
        pane = ttk.PanedWindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True)

        list_frame = ttk.LabelFrame(pane, text="Danh sách tệp / Trạng thái từng video (tong_hop.csv)", padding=6)
        prev_frame = ttk.LabelFrame(pane, text="Xem trước khung hình dự đoán", padding=6)
        pane.add(list_frame, weight=1)
        pane.add(prev_frame, weight=1)

        cols = ("name", "vid", "status", "ticks", "dets", "note")
        self.res_tree = ttk.Treeview(list_frame, columns=cols, show="headings", height=12)
        for cid, heading, w in (
            ("name", "Tên tệp", 170),
            ("vid", "video_id", 130),
            ("status", "Trạng thái", 85),
            ("ticks", "Mốc TG", 65),
            ("dets", "Vật thể", 65),
            ("note", "Ghi chú / Lý do lỗi", 200),
        ):
            self.res_tree.heading(cid, text=heading)
            self.res_tree.column(cid, width=w, anchor="w" if cid in ("name", "vid", "note") else "center")
        ys = ttk.Scrollbar(list_frame, orient="vertical", command=self.res_tree.yview)
        self.res_tree.configure(yscrollcommand=ys.set)
        self.res_tree.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        self.res_tree.bind("<<TreeviewSelect>>", lambda _e: self._on_tree_select())

        self.preview_label = ttk.Label(
            prev_frame,
            text="Chọn ảnh hoặc video và bấm 'Chạy tất cả' để xem trước kết quả.\n"
            "(Với video chỉ có nhãn quy trình đúng/sai, app chỉ hiển thị dự đoán vật thể và confidence.)",
            anchor="center",
        )
        self.preview_label.pack(fill="both", expand=True)

    def load_pt_path(self, pt_path: str | Path) -> None:
        self.pt_path_var.set(str(Path(pt_path).resolve()))
        self._inspect_pt_ui()

    def _choose_pt(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Chọn tệp best.pt",
            initialdir=str(TRAIN_RUNS_DIR),
            filetypes=[("PyTorch weights", "*.pt"), ("Tất cả tệp", "*.*")],
        )
        if chosen:
            self.load_pt_path(chosen)

    def _use_latest_pt(self) -> None:
        runs = discover_train_runs(TRAIN_RUNS_DIR)
        for r in runs:
            cand = r / "weights" / "best.pt"
            if cand.is_file():
                self.load_pt_path(cand)
                return
        messagebox.showinfo("Chưa có mô hình train", "Chưa tìm thấy best.pt nào trong runs/train/. Bạn vẫn có thể chọn best.pt từ nơi khác.")

    def _inspect_pt_ui(self) -> None:
        p = self.pt_path_var.get().strip()
        if not p:
            return
        try:
            info = inspect_best_pt(p)
            cls_txt = ", ".join(f"{i}:{n}" for i, n in enumerate(info["names"]))
            self.model_info_var.set(
                f"✓ Đã nạp: {info['pt_name']} ({info['run_tag']}, SHA={info['sha256_short']}) | {info['nc']} lớp: {cls_txt}"
            )
        except Exception as exc:
            self.model_info_var.set(f"✕ Lỗi nạp mô hình: {exc}")
            messagebox.showerror("Không nạp được best.pt", str(exc))

    def _choose_images(self) -> None:
        files = filedialog.askopenfilenames(
            title="Chọn một hoặc nhiều ảnh",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả tệp", "*.*")],
        )
        if files:
            self.queued_images = [Path(f) for f in files]
            self._refresh_queue_view()

    def _choose_videos(self) -> None:
        files = filedialog.askopenfilenames(
            title="Chọn một hoặc nhiều video",
            initialdir=str(PROCESS_VIDEO_DIR),
            filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.webm"), ("Tất cả tệp", "*.*")],
        )
        if files:
            self.queued_videos = [Path(f) for f in files]
            self._refresh_queue_view()

    def _choose_video_folder(self) -> None:
        folder = filedialog.askdirectory(
            title="Chọn thư mục chứa video (ví dụ 03_video_quy_trinh)",
            initialdir=str(PROCESS_VIDEO_DIR),
        )
        if folder:
            vids = list_videos_in_folder(folder)
            if not vids:
                messagebox.showinfo("Thư mục trống", f"Không tìm thấy tệp video nào trong:\n{folder}")
                return
            self.queued_videos = vids
            self._refresh_queue_view()

    def _clear_queue(self) -> None:
        self.queued_images = []
        self.queued_videos = []
        self._refresh_queue_view()

    def _refresh_queue_view(self) -> None:
        self.res_tree.delete(*self.res_tree.get_children())
        for p in self.queued_images:
            self.res_tree.insert("", "end", values=(p.name, "ảnh", "CHỜ CHẠY", "—", "—", str(p.parent)))
        for p in self.queued_videos:
            self.res_tree.insert("", "end", values=(p.name, p.stem, "CHỜ CHẠY", "—", "—", str(p.parent)))
        self.queue_summary_var.set(
            f"Đã xếp hàng: {len(self.queued_images)} ảnh, {len(self.queued_videos)} video. Kiểm tra danh sách rồi bấm 'Chạy tất cả'."
        )

    def _on_run_all(self) -> None:
        if self.running:
            return
        pt = self.pt_path_var.get().strip()
        if not pt:
            messagebox.showwarning("Thiếu mô hình", "Hãy chọn tệp best.pt trước khi chạy nhận diện.")
            return
        if not self.queued_images and not self.queued_videos:
            messagebox.showwarning("Chưa có đầu vào", "Hãy chọn ảnh, video hoặc thư mục video trước.")
            return
        try:
            conf = float(self.conf_var.get().strip())
            hz = float(self.hz_var.get().strip())
            if not (0.01 <= conf <= 0.99) or hz <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Thông số sai", "Confidence phải trong (0.01, 0.99) và tần suất > 0.")
            return

        self.running = True
        self.stop_event = threading.Event()
        self.last_run_result = None
        self.last_preview_video = None
        self.btn_run_all.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.res_tree.delete(*self.res_tree.get_children())
        self.progress_var.set(0.0)
        self.progress_text_var.set("Đang nạp mô hình và chuẩn bị chạy...")

        imgs = list(self.queued_images)
        vids = list(self.queued_videos)
        render_vid = bool(self.render_video_var.get())

        def worker() -> None:
            try:
                res = run_inference_batch(
                    pt_path=pt,
                    image_paths=imgs,
                    video_paths=vids,
                    conf_thres=conf,
                    sample_hz=hz,
                    render_video=render_vid,
                    progress_cb=lambda evt: self.event_queue.put(("prog", evt)),
                    stop_event=self.stop_event,
                )
                self.event_queue.put(("done", res))
            except Exception as exc:
                self.event_queue.put(("err", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_stop(self) -> None:
        if self.stop_event:
            self.stop_event.set()
            self.progress_text_var.set("Đang dừng sau khung hiện tại...")

    def _on_tree_select(self) -> None:
        sel = self.res_tree.selection()
        if not sel or not self.last_run_result:
            return
        vals = self.res_tree.item(sel[0], "values")
        if not vals:
            return
        vid_id = vals[1]
        for row in self.last_run_result.get("summary_rows", []):
            if row.get("video_id") == vid_id and row.get("preview_video"):
                self.last_preview_video = Path(row["preview_video"])
                self.btn_play_win.configure(state="normal" if self.last_preview_video.is_file() else "disabled")
                break

    def _open_out_dir(self) -> None:
        if self.last_run_result:
            open_path_in_windows(self.last_run_result["run_dir"])

    def _open_manh_dir(self) -> None:
        if self.last_run_result:
            open_path_in_windows(self.last_run_result["ban_giao_dir"])

    def _open_selected_video(self) -> None:
        if self.last_preview_video and self.last_preview_video.is_file():
            open_path_in_windows(self.last_preview_video)
        elif self.last_run_result:
            open_path_in_windows(self.last_run_result["video_xem_lai_dir"])

    def _show_preview(self, image_path: str | Path) -> None:
        photo = fit_photo_image(image_path, 520, 340)
        if photo:
            self.preview_label.configure(image=photo, text="")
            self.preview_label._photo_ref = photo  # type: ignore[attr-defined]

    def _poll_queue(self) -> None:
        while True:
            try:
                kind, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "prog":
                phase = payload.get("phase")
                cur = int(payload.get("current", 0))
                tot = max(1, int(payload.get("total", 1)))
                if phase in ("image", "video"):
                    self.progress_var.set((cur - 1) * 100.0 / tot)
                    self.progress_text_var.set(payload.get("label", ""))
                elif phase == "video_item_done":
                    row = payload["row"]
                    self.res_tree.insert(
                        "",
                        "end",
                        values=(
                            row["source_video"],
                            row["video_id"],
                            row["status"],
                            row["ticks"],
                            row["detections"],
                            row["error_reason"] or "OK",
                        ),
                    )
                    self.progress_var.set(cur * 100.0 / tot)
                    if row.get("preview_video"):
                        self.last_preview_video = Path(row["preview_video"])
                    if payload.get("thumb_path"):
                        self._show_preview(payload["thumb_path"])
            elif kind == "done":
                self.running = False
                self.last_run_result = payload
                self.btn_run_all.configure(state="normal")
                self.btn_stop.configure(state="disabled")
                self.btn_open_out.configure(state="normal")
                self.btn_open_manh.configure(state="normal")
                self.out_dir_var.set(f"Kết quả thực tế: {payload['run_dir']}")
                ok_cnt = sum(1 for r in payload.get("summary_rows", []) if r.get("status") == "HOAN_TAT")
                err_cnt = sum(1 for r in payload.get("summary_rows", []) if r.get("status") == "LOI")
                img_cnt = len(payload.get("image_results", []))
                self.progress_var.set(100.0)
                self.progress_text_var.set(f"Hoàn tất! Ảnh: {img_cnt} | Video xong: {ok_cnt} | Video lỗi: {err_cnt}")
                if self.last_preview_video and self.last_preview_video.is_file():
                    self.btn_play_win.configure(state="normal")
                elif payload.get("image_results"):
                    first_img = next((it.get("preview_path") for it in payload["image_results"] if it.get("preview_path")), None)
                    if first_img:
                        self._show_preview(first_img)
            elif kind == "err":
                self.running = False
                self.btn_run_all.configure(state="normal")
                self.btn_stop.configure(state="disabled")
                self.progress_text_var.set(f"Lỗi chạy nhận diện: {payload}")
                messagebox.showerror("Lỗi nhận diện", str(payload))

        self.after(200, self._poll_queue)
