"""FSM kiểm tra quy trình y tế 6 bước đồng bộ với đặc tả trực quan.

6 bước chuẩn:
  S1: rubbing_hands  (Sát khuẩn tay: bơm dung dịch + xoa 2 tay trần)
  S2: donning_gloves (Đeo găng tay: tay trần -> tay đeo găng)
  S3: wiping_wound   (Lau bông: nhíp gắp bông lau vết thương)
  S4: placing_gauze  (Đặt gạc: nhíp gắp gạc đặt lên vết thương)
  S5: taping         (Cố định băng keo quanh gạc)
  S6: doffing_gloves + disposing_materials (Kết thúc: tháo găng + vứt găng vào thùng rác)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

STEPS: list[tuple[str, str, str]] = [
    ("S1", "rubbing_hands", "Sát khuẩn tay"),
    ("S2", "donning_gloves", "Đeo găng tay"),
    ("S3", "wiping_wound", "Lau bông"),
    ("S4", "placing_gauze", "Đặt gạc"),
    ("S5", "taping", "Cố định băng keo"),
    ("S6", "doffing_gloves", "Kết thúc (Tháo găng + Vứt rác)"),
]

STEP_INDEX = {action: idx for idx, (_, action, _) in enumerate(STEPS)}
STEP_LABELS = {action: f"{sid} · {label}" for sid, action, label in STEPS}
STEP_LABELS["disposing_materials"] = "Vứt rác / bỏ vật tư"
STEP_LABELS["background"] = "Chờ / chuyển tiếp"


@dataclass
class FSMAlert:
    code: str          # SKIPPED_STEP | WRONG_ORDER | INCOMPLETE_END | UNRECOGNIZED
    kind: str          # Bỏ bước | Sai thứ tự | Thiếu vứt găng | Không nhận diện rõ
    time_s: float
    detail: str


@dataclass
class ProcedureReport:
    video_id: str
    passed: bool
    completed_steps: int
    total_steps: int
    step_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    alerts: list[FSMAlert] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)


def danh_gia_quy_trinh(
    df_video: pd.DataFrame,
    min_valid_duration_s: float = 1.0,
    min_valid_conf: float = 0.45,
) -> ProcedureReport:
    """Đánh giá 1 video từ bảng các đoạn dự đoán [start_s, end_s, action, confidence, quality]."""
    df = df_video.sort_values("start_s").reset_index(drop=True)
    video_id = str(df["video_id"].iloc[0]) if not df.empty else "unknown"

    # Lọc các đoạn hợp lệ (đủ thời lượng & tin cậy) để tránh nhiễu ngắn
    valid_rows: list[dict[str, Any]] = []
    all_segments: list[dict[str, Any]] = []

    for row in df.itertuples(index=False):
        start_s = float(row.start_s)
        end_s = float(row.end_s)
        dur = max(0.0, end_s - start_s)
        action = str(row.action).strip()
        conf = float(row.confidence) if pd.notna(row.confidence) else 1.0
        quality = str(getattr(row, "quality", "ok")).strip().lower()

        seg_info = {
            "start_s": round(start_s, 1),
            "end_s": round(end_s, 1),
            "duration_s": round(dur, 1),
            "action": action,
            "confidence": round(conf, 3),
            "quality": quality,
        }
        all_segments.append(seg_info)

        if action == "background":
            continue
        min_d = 0.6 if action == "disposing_materials" else min_valid_duration_s
        if (quality == "ok" and dur >= 0.6) or (dur >= min_d and conf >= min_valid_conf):
            valid_rows.append(seg_info)

    # Tách riêng S1 (rubbing_hands trước S5/S6) — bỏ qua rubbing_hands lặp lại ở cuối sau khi tháo găng
    late_starts = [r["start_s"] for r in valid_rows if r["action"] in ("taping", "doffing_gloves")]
    first_late_s = min(late_starts) if late_starts else None

    by_action: dict[str, list[dict[str, Any]]] = {action: [] for _, action, _ in STEPS}
    for r in valid_rows:
        act = r["action"]
        if act in by_action:
            if act == "rubbing_hands" and first_late_s is not None and r["start_s"] >= first_late_s:
                continue
            by_action[act].append(r)

    # Kiểm tra vứt găng vào thùng rác sau khi bắt đầu tháo găng (S6 = doffing_gloves + disposing_materials)
    doffing_segs = by_action["doffing_gloves"]
    first_doff_s = min(r["start_s"] for r in doffing_segs) if doffing_segs else None
    disposing_after_doff = [
        r for r in valid_rows
        if r["action"] == "disposing_materials" and first_doff_s is not None and r["start_s"] >= first_doff_s - 0.4
    ]

    alerts: list[FSMAlert] = []
    wrong_order_actions: set[str] = set()

    # 1. Bắt mọi cặp sai thứ tự (bước sau thực hiện trước bước trước)
    step_actions = [a for _, a, _ in STEPS]
    for i in range(len(step_actions)):
        for j in range(i + 1, len(step_actions)):
            a_early, a_late = step_actions[i], step_actions[j]
            if by_action[a_early] and by_action[a_late]:
                t_early = min(r["start_s"] for r in by_action[a_early])
                t_late = min(r["start_s"] for r in by_action[a_late])
                if t_late < t_early:
                    wrong_order_actions.add(a_late)
                    alerts.append(
                        FSMAlert(
                            code="WRONG_ORDER",
                            kind="Sai thứ tự",
                            time_s=t_late,
                            detail=f"Thực hiện {STEP_LABELS[a_late]} ({t_late:.1f}s) trước {STEP_LABELS[a_early]} ({t_early:.1f}s).",
                        )
                    )

    # 2. Đánh giá từng bước S1..S6 và bắt lỗi bỏ bước
    last_seen_idx = max((idx for idx, a in enumerate(step_actions) if by_action[a]), default=-1)
    step_status: dict[str, dict[str, Any]] = {}

    for idx, (sid, action, label) in enumerate(STEPS):
        segs = by_action[action]
        if segs:
            t_start = min(r["start_s"] for r in segs)
            t_end = max(r["end_s"] for r in segs)
            if action == "doffing_gloves":
                if disposing_after_doff:
                    t_end = max(t_end, max(r["end_s"] for r in disposing_after_doff))
                    status = "wrong_order" if action in wrong_order_actions else "ok"
                    note = f"Tháo găng + vứt rác ({t_start:.1f}s – {t_end:.1f}s)"
                else:
                    status = "incomplete"
                    note = f"Đã tháo găng ({t_start:.1f}s – {t_end:.1f}s) nhưng chưa thấy vứt rác"
                    alerts.append(
                        FSMAlert(
                            code="INCOMPLETE_END",
                            kind="Chưa hoàn tất bước cuối",
                            time_s=t_end,
                            detail="Đã tháo găng tay nhưng chưa ghi nhận thao tác vứt găng vào thùng rác.",
                        )
                    )
            else:
                status = "wrong_order" if action in wrong_order_actions else "ok"
                note = f"{t_start:.1f}s – {t_end:.1f}s"
        else:
            if idx < last_seen_idx:
                status = "skipped"
                note = "Bỏ bước"
                next_ts = [
                    min(r["start_s"] for r in by_action[step_actions[k]])
                    for k in range(idx + 1, len(step_actions))
                    if by_action[step_actions[k]]
                ]
                at_s = min(next_ts) if next_ts else 0.0
                alerts.append(
                    FSMAlert(
                        code="SKIPPED_STEP",
                        kind="Bỏ bước",
                        time_s=at_s,
                        detail=f"Bỏ qua bước {sid} · {label}.",
                    )
                )
            else:
                status = "missing"
                note = "Chưa thực hiện"
                alerts.append(
                    FSMAlert(
                        code="SKIPPED_STEP",
                        kind="Chưa thực hiện",
                        time_s=float(df["end_s"].max()) if not df.empty else 0.0,
                        detail=f"Chưa ghi nhận bước {sid} · {label}.",
                    )
                )

        step_status[sid] = {"action": action, "label": label, "status": status, "note": note}

    # 3. Cảnh báo khoảng trống background bất thường (kéo dài >= 4.5s, tin cậy thấp) giữa 2 bước
    for seg in all_segments:
        if (
            seg["action"] == "background"
            and seg["duration_s"] >= 4.5
            and seg["confidence"] < 0.65
            and seg["start_s"] > 2.0
            and (first_doff_s is None or seg["end_s"] < first_doff_s)
        ):
            alerts.append(
                FSMAlert(
                    code="UNRECOGNIZED",
                    kind="Không nhận diện rõ",
                    time_s=seg["start_s"],
                    detail=f"Khoảng {seg['start_s']:.1f}s – {seg['end_s']:.1f}s ({seg['duration_s']:.1f}s) có thao tác bất thường/chưa rõ.",
                )
            )

    alerts.sort(key=lambda a: a.time_s)
    completed = sum(1 for info in step_status.values() if info["status"] == "ok")
    passed = completed == len(STEPS) and not alerts

    return ProcedureReport(
        video_id=video_id,
        passed=passed,
        completed_steps=completed,
        total_steps=len(STEPS),
        step_status=step_status,
        alerts=alerts,
        segments=all_segments,
    )


if __name__ == "__main__":
    pred_path = Path(__file__).resolve().parent / "outputs" / "predictions.csv"
    df_all = pd.read_csv(pred_path)
    sample_ids = [
        "P02_NORMAL_T01",
        "P02_NORMAL_T03",
        "P02_E01_T01",
        "P02_E02_T01",
        "P02_E04_T01",
    ]
    for vid in sample_ids:
        sub = df_all[df_all["video_id"] == vid]
        if sub.empty:
            continue
        rep = danh_gia_quy_trinh(sub)
        verdict = "ĐẠT" if rep.passed else "KHÔNG ĐẠT / CẢNH BÁO"
        print(f"\n=== {vid} | {verdict} ({rep.completed_steps}/{rep.total_steps}) ===")
        for seg in rep.segments:
            if seg["action"] != "background" or seg["duration_s"] >= 3.0:
                print(
                    f"  [{seg['start_s']:5.1f}s - {seg['end_s']:5.1f}s] "
                    f"{seg['action']:20s} conf={seg['confidence']:.2f} ({seg['quality']})"
                )
        for sid, info in rep.step_status.items():
            print(f"  {sid} ({info['label']}): {info['status']} | {info['note']}")
        for al in rep.alerts:
            print(f"  -> [{al.kind} @ {al.time_s:.1f}s] {al.detail}")

