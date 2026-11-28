"""Tab 2 — Đánh giá mô hình theo từng lớp, biểu đồ và soi ví dụ đúng/sai."""

from __future__ import annotations

import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from config import TRAIN_RUNS_DIR, open_path_in_windows
from evaluator import (
    discover_train_runs,
    load_saved_train_evaluation,
    render_gt_vs_pred_panel,
)
from ui_utils import fit_photo_image, open_image_popup


class EvalTab(ttk.Frame):
    """Giao diện Tab 2: Xem lại bất kỳ lượt train nào và soi lớp yếu."""

    def __init__(self, master: ttk.Notebook, app_callbacks: dict) -> None:
        super().__init__(master, padding=10)
        self.app_callbacks = app_callbacks
        self.loaded_eval: dict | None = None
        self.current_chart_path: Path | None = None
        self.current_compare_path: Path | None = None
        self.current_class_images: list[dict] = []

        self.run_select_var = tk.StringVar(value="")
        self.split_var = tk.StringVar(value="val")
        self.sort_recall_var = tk.BooleanVar(value=True)
        self.summary_var = tk.StringVar(value="Chưa có kết quả đánh giá. Hãy train hoặc chọn một lượt train đã lưu.")
        self.avg_var = tk.StringVar(value="Trung bình toàn mô hình: mAP50 = — | mAP50-95 = —")
        self.chart_choice_var = tk.StringVar(value="So sánh các lớp")
        self.class_choice_var = tk.StringVar(value="")
        self.class_stats_var = tk.StringVar(value="Chọn lớp để xem số bắt đúng, bỏ sót, báo thừa.")
        self.image_choice_var = tk.StringVar(value="")

        self._build_ui()
        self.refresh_runs()

    def _build_ui(self) -> None:
        # 1. Chọn lượt train & tập đánh giá
        top = ttk.LabelFrame(self, text="Chọn lượt huấn luyện đã lưu", padding=8)
        top.pack(fill="x", pady=(0, 6))
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Lượt train:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.run_combo = ttk.Combobox(top, textvariable=self.run_select_var, state="readonly")
        self.run_combo.grid(row=0, column=1, sticky="ew")
        self.run_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_run())

        ttk.Button(top, text="Làm mới", command=self.refresh_runs).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(top, text="Mở thư mục khác...", command=self._choose_run_dir).grid(row=0, column=3, padx=(6, 0))
        ttk.Button(top, text="Mở thư mục danh_gia", command=self._open_danh_gia_dir).grid(row=0, column=4, padx=(6, 0))
        ttk.Button(top, text="Xuất bảng điểm CSV", command=self._export_csv).grid(row=0, column=5, padx=(6, 0))

        bar2 = ttk.Frame(top)
        bar2.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(6, 0))
        ttk.Label(bar2, text="Tập đang xem:").pack(side="left")
        ttk.Radiobutton(bar2, text="Validation", value="val", variable=self.split_var, command=self._render_split_view).pack(side="left", padx=(6, 6))
        self.rb_test = ttk.Radiobutton(bar2, text="Test", value="test", variable=self.split_var, command=self._render_split_view)
        self.rb_test.pack(side="left", padx=(0, 14))
        ttk.Checkbutton(
            bar2,
            text="Sắp xếp Recall từ thấp đến cao (soi lớp bỏ sót nhiều)",
            variable=self.sort_recall_var,
            command=self._render_split_view,
        ).pack(side="left", padx=(0, 14))
        ttk.Label(bar2, textvariable=self.summary_var).pack(side="left")

        ttk.Label(self, textvariable=self.avg_var, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

        # 2. Bảng điểm từng lớp + khu vực biểu đồ & soi ví dụ
        main_pane = ttk.PanedWindow(self, orient="vertical")
        main_pane.pack(fill="both", expand=True)

        tbl_frame = ttk.LabelFrame(main_pane, text="Bảng điểm từng lớp (Precision / Recall / AP50 / AP50-95)", padding=6)
        main_pane.add(tbl_frame, weight=1)

        cols = ("cls", "imgs", "boxes", "p", "r", "ap50", "ap95", "note")
        self.metrics_tree = ttk.Treeview(tbl_frame, columns=cols, show="headings", height=7)
        for cid, heading, w in (
            ("cls", "Lớp", 170),
            ("imgs", "Số ảnh", 70),
            ("boxes", "Số khung", 80),
            ("p", "Precision", 95),
            ("r", "Recall", 95),
            ("ap50", "AP50", 95),
            ("ap95", "AP50-95", 95),
            ("note", "Giải thích / Ghi chú", 340),
        ):
            self.metrics_tree.heading(cid, text=heading)
            self.metrics_tree.column(cid, width=w, anchor="w" if cid in ("cls", "note") else "center")
        ys = ttk.Scrollbar(tbl_frame, orient="vertical", command=self.metrics_tree.yview)
        self.metrics_tree.configure(yscrollcommand=ys.set)
        self.metrics_tree.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")

        bottom_pane = ttk.PanedWindow(main_pane, orient="horizontal")
        main_pane.add(bottom_pane, weight=2)

        # Trái: Biểu đồ
        chart_frame = ttk.LabelFrame(bottom_pane, text="Biểu đồ đánh giá", padding=6)
        bottom_pane.add(chart_frame, weight=1)
        c_bar = ttk.Frame(chart_frame)
        c_bar.pack(fill="x", pady=(0, 4))
        c_combo = ttk.Combobox(
            c_bar,
            textvariable=self.chart_choice_var,
            state="readonly",
            width=28,
            values=["So sánh các lớp", "Quá trình học (results.png)", "Ma trận nhầm lẫn", "Ma trận nhầm lẫn chuẩn hóa"],
        )
        c_combo.pack(side="left")
        c_combo.bind("<<ComboboxSelected>>", lambda _e: self._render_chart())
        ttk.Button(c_bar, text="Mở ảnh biểu đồ lớn", command=self._open_big_chart).pack(side="left", padx=(8, 0))
        self.chart_label = ttk.Label(chart_frame, text="Chưa có biểu đồ.", anchor="center")
        self.chart_label.pack(fill="both", expand=True)

        # Phải: Soi ảnh GT vs YOLO cho từng lớp
        inspect_frame = ttk.LabelFrame(bottom_pane, text="Soi ví dụ theo lớp (Trái: Nhãn Khang | Phải: YOLO dự đoán)", padding=6)
        bottom_pane.add(inspect_frame, weight=1)
        i_bar1 = ttk.Frame(inspect_frame)
        i_bar1.pack(fill="x", pady=(0, 3))
        ttk.Label(i_bar1, text="Lớp:").pack(side="left")
        self.class_combo = ttk.Combobox(i_bar1, textvariable=self.class_choice_var, state="readonly", width=22)
        self.class_combo.pack(side="left", padx=(6, 10))
        self.class_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_select_class())
        ttk.Label(i_bar1, textvariable=self.class_stats_var).pack(side="left")

        i_bar2 = ttk.Frame(inspect_frame)
        i_bar2.pack(fill="x", pady=(0, 4))
        ttk.Label(i_bar2, text="Ảnh:").pack(side="left")
        self.img_combo = ttk.Combobox(i_bar2, textvariable=self.image_choice_var, state="readonly", width=44)
        self.img_combo.pack(side="left", padx=(6, 8), fill="x", expand=True)
        self.img_combo.bind("<<ComboboxSelected>>", lambda _e: self._render_compare_panel())
        ttk.Button(i_bar2, text="Mở ảnh lớn", command=self._open_big_compare).pack(side="left")

        self.compare_label = ttk.Label(inspect_frame, text="Chưa có kết quả đánh giá.", anchor="center")
        self.compare_label.pack(fill="both", expand=True)

    def refresh_runs(self) -> None:
        runs = discover_train_runs(TRAIN_RUNS_DIR)
        vals = [str(r) for r in runs]
        self.run_combo.configure(values=vals)
        if vals and (self.run_select_var.get() not in vals):
            self.run_select_var.set(vals[0])
            self._load_selected_run()
        elif not vals:
            self.run_select_var.set("")
            self.loaded_eval = None
            self.summary_var.set("Chưa có kết quả đánh giá.")
            self.avg_var.set("Trung bình toàn mô hình: mAP50 = — | mAP50-95 = —")
            self.metrics_tree.delete(*self.metrics_tree.get_children())
            self.chart_label.configure(image="", text="Chưa có kết quả đánh giá.")
            self.compare_label.configure(image="", text="Chưa có kết quả đánh giá.")

    def load_run_path(self, run_dir: str | Path) -> None:
        self.refresh_runs()
        self.run_select_var.set(str(Path(run_dir).resolve()))
        self._load_selected_run()

    def _choose_run_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Chọn thư mục lượt train", initialdir=str(TRAIN_RUNS_DIR))
        if chosen:
            self.run_select_var.set(chosen)
            self._load_selected_run()

    def _load_selected_run(self) -> None:
        rdir = self.run_select_var.get().strip()
        if not rdir:
            return
        try:
            data = load_saved_train_evaluation(rdir)
            self.loaded_eval = data
            if not data["has_test"] and self.split_var.get() == "test":
                self.split_var.set("val")
            self.rb_test.configure(state="normal" if data["has_test"] else "disabled")
            self._render_split_view()
        except Exception as exc:
            messagebox.showerror("Không đọc được kết quả đánh giá", str(exc))

    def _render_split_view(self) -> None:
        if not self.loaded_eval:
            return
        split = self.split_var.get()
        rows = self.loaded_eval["test_rows"] if split == "test" else self.loaded_eval["val_rows"]
        if not rows:
            self.metrics_tree.delete(*self.metrics_tree.get_children())
            self.summary_var.set(f"Chưa có kết quả cho tập {split}.")
            return

        avg_row = next((r for r in rows if r["class_id"] == "all"), None)
        cls_rows = [r for r in rows if r["class_id"] != "all"]

        if self.sort_recall_var.get():
            cls_rows.sort(
                key=lambda r: (
                    0 if str(r.get("has_samples")).lower() == "true" else 1,
                    float(r["recall"]) if r.get("recall") else 99.0,
                    r["class_name"],
                )
            )

        self.metrics_tree.delete(*self.metrics_tree.get_children())
        for r in cls_rows:
            has_s = str(r.get("has_samples")).lower() == "true"
            if has_s:
                p_txt = f"{float(r['precision']) * 100:.1f}%"
                r_txt = f"{float(r['recall']) * 100:.1f}%"
                ap50_txt = f"{float(r['ap50']) * 100:.1f}%"
                ap95_txt = f"{float(r['ap50_95']) * 100:.1f}%"
                note_txt = f"Đoán đúng {r_txt} số vật thật; khi báo là đúng {p_txt}"
            else:
                p_txt = r_txt = ap50_txt = ap95_txt = "—"
                note_txt = "Chưa có mẫu đánh giá"
            self.metrics_tree.insert(
                "",
                "end",
                values=(f"{r['class_id']}. {r['class_name']}", r["images"], r["boxes"], p_txt, r_txt, ap50_txt, ap95_txt, note_txt),
            )

        model_name = Path(self.loaded_eval["best_pt"]).name if self.loaded_eval.get("best_pt") else self.loaded_eval["run_name"]
        split_note = "" if self.loaded_eval["has_test"] else " (Chưa có tập test — chỉ có kết quả validation)"
        if avg_row:
            self.summary_var.set(
                f"Mô hình: {self.loaded_eval['run_name']} ({model_name}) | Tập: {split} | {avg_row['images']} ảnh, {avg_row['boxes']} vật có nhãn{split_note}"
            )
            m50 = float(avg_row["ap50"]) * 100.0 if avg_row.get("ap50") else 0.0
            m95 = float(avg_row["ap50_95"]) * 100.0 if avg_row.get("ap50_95") else 0.0
            self.avg_var.set(f"Trung bình toàn mô hình ({split}): mAP50 = {m50:.1f}% | mAP50-95 = {m95:.1f}%")

        names = self.loaded_eval.get("names", [])
        self.class_combo.configure(values=[f"{i}: {n}" for i, n in enumerate(names)])
        if names:
            self.class_choice_var.set(f"0: {names[0]}")
            self._on_select_class()
        self._render_chart()

    def _render_chart(self) -> None:
        if not self.loaded_eval:
            return
        split = self.split_var.get()
        charts = self.loaded_eval.get("charts", {})
        choice = self.chart_choice_var.get()
        key_map = {
            "So sánh các lớp": f"class_comparison_{split}",
            "Quá trình học (results.png)": "results_png",
            "Ma trận nhầm lẫn": f"confusion_matrix_{split}",
            "Ma trận nhầm lẫn chuẩn hóa": f"confusion_matrix_{split}_norm",
        }
        p_str = charts.get(key_map.get(choice, ""))
        self.current_chart_path = Path(p_str) if p_str else None
        if self.current_chart_path and self.current_chart_path.is_file():
            photo = fit_photo_image(self.current_chart_path, 520, 260)
            if photo:
                self.chart_label.configure(image=photo, text="")
                self.chart_label._photo_ref = photo  # type: ignore[attr-defined]
                return
        self.chart_label.configure(image="", text=f"Chưa có ảnh biểu đồ: {choice}")

    def _on_select_class(self) -> None:
        if not self.loaded_eval or not self.class_choice_var.get():
            return
        cid_str = self.class_choice_var.get().split(":", 1)[0].strip()
        split = self.split_var.get()
        pe = self.loaded_eval.get("per_image_eval", {})
        sp_data = (pe.get("splits") or {}).get(split)
        if not sp_data:
            self.class_stats_var.set("Chưa có dữ liệu soi ví dụ cho tập này.")
            self.img_combo.configure(values=[])
            self.compare_label.configure(image="", text="Chưa có dữ liệu.")
            return

        totals = (sp_data.get("per_class_totals") or {}).get(cid_str, {})
        conf_t = pe.get("conf_thres", 0.35)
        iou_t = pe.get("match_iou", 0.50)
        self.class_stats_var.set(
            f"Tại conf>={conf_t:.2f}, IoU>={iou_t:.2f}: Bắt đúng={totals.get('tp', 0)} | Bỏ sót={totals.get('fn', 0)} | Báo thừa={totals.get('fp', 0)}"
        )
        imgs = (sp_data.get("per_class_images") or {}).get(cid_str, [])
        self.current_class_images = imgs
        labels = [
            f"{it['image_name']} (đúng={it['tp']}, sót={it['fn']}, thừa={it['fp']})"
            for it in imgs
        ]
        self.img_combo.configure(values=labels)
        if labels:
            self.image_choice_var.set(labels[0])
            self._render_compare_panel()
        else:
            self.image_choice_var.set("")
            self.compare_label.configure(image="", text="Lớp này không có ảnh mẫu hoặc dự đoán nào trong tập đang xem.")

    def _render_compare_panel(self) -> None:
        if not self.loaded_eval or not self.current_class_images:
            return
        vals = list(self.img_combo.cget("values"))
        cur = self.image_choice_var.get()
        idx = vals.index(cur) if cur in vals else 0
        entry = self.current_class_images[idx]
        pe = self.loaded_eval.get("per_image_eval", {})
        out_p = Path(self.loaded_eval["danh_gia_dir"]) / "_preview_gt_vs_pred.jpg"
        try:
            render_gt_vs_pred_panel(
                image_entry=entry,
                names=self.loaded_eval.get("names", []),
                out_path=out_p,
                conf_thres=float(pe.get("conf_thres", 0.35)),
                match_iou=float(pe.get("match_iou", 0.50)),
                focus_class_name=self.class_choice_var.get(),
            )
            self.current_compare_path = out_p
            photo = fit_photo_image(out_p, 560, 260)
            if photo:
                self.compare_label.configure(image=photo, text="")
                self.compare_label._photo_ref = photo  # type: ignore[attr-defined]
        except Exception as exc:
            self.compare_label.configure(image="", text=f"Không vẽ được ảnh đối chiếu: {exc}")

    def _open_big_chart(self) -> None:
        if self.current_chart_path and self.current_chart_path.is_file():
            open_image_popup(self, self.chart_choice_var.get(), self.current_chart_path)

    def _open_big_compare(self) -> None:
        if self.current_compare_path and self.current_compare_path.is_file():
            open_image_popup(self, "So sánh Nhãn đúng của Khang vs YOLO dự đoán", self.current_compare_path)

    def _open_danh_gia_dir(self) -> None:
        if self.loaded_eval and Path(self.loaded_eval["danh_gia_dir"]).exists():
            open_path_in_windows(self.loaded_eval["danh_gia_dir"])

    def _export_csv(self) -> None:
        if not self.loaded_eval:
            return
        split = self.split_var.get()
        src_csv = Path(self.loaded_eval["danh_gia_dir"]) / f"{split}_metrics.csv"
        if not src_csv.is_file():
            messagebox.showinfo("Chưa có CSV", f"Không tìm thấy bảng điểm cho tập {split}.")
            return
        dst = filedialog.asksaveasfilename(
            title="Lưu bảng điểm CSV",
            defaultextension=".csv",
            initialfile=f"{self.loaded_eval['run_name']}_{split}_metrics.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if dst:
            shutil.copy2(src_csv, dst)
            messagebox.showinfo("Đã xuất CSV", f"Đã lưu bảng điểm tại:\n{dst}")
