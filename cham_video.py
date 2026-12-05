"""Chấm từng bước trong bài thực hành S1–S6, theo quy-tac-cham.md."""
import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


RUB, GLOVE, WIPE, DISCARD = "rubbing_hands", "donning_gloves", "wiping_wound", "disposing_materials"
GAUZE, TAPE, DOFF = "placing_gauze", "taping", "doffing_gloves"
ACTIONS = {RUB, GLOVE, WIPE, DISCARD, GAUZE, TAPE, DOFF, "background"}
KINDS = {"clear", "occluded", "bare_hand_tool", "pause"}
STEPS = ["Vệ sinh tay đầu bài", "Mang găng", "Lau và bỏ bông",
         "Đặt gạc", "Cố định gạc", "Thu dọn và vệ sinh tay"]
PASS, ERROR, REVIEW, UNKNOWN = "Đạt", "Có lỗi", "Cần người chấm xem lại", "Chưa đủ bằng chứng"


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    label: str
    reliable: bool = True

    def replay(self):
        return {"start_s": self.start, "end_s": self.end}


def read_csv(path, evidence=False, threshold=0.8):
    fields = {"video_id", "start_s", "end_s"}
    fields.update({"kind"} if evidence else {"action", "confidence", "quality"})
    videos = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = fields.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: thiếu cột {', '.join(sorted(missing))}")
        for row in reader:
            try:
                video = row["video_id"].strip()
                start, end = float(row["start_s"]), float(row["end_s"])
                if not video or not 0 <= start < end or not math.isfinite(end):
                    raise ValueError("mã video hoặc khoảng thời gian không hợp lệ")
                if evidence:
                    label = row["kind"].strip()
                    if label not in KINDS:
                        raise ValueError(f"loại bằng chứng không hợp lệ: {label}")
                    reliable = True
                else:
                    label = row["action"].strip()
                    confidence = float(row["confidence"])
                    quality = row["quality"].strip()
                    if label not in ACTIONS or not 0 <= confidence <= 1 or quality not in {"ok", "uncertain"}:
                        raise ValueError("nhãn hành động, confidence hoặc quality không hợp lệ")
                    reliable = quality == "ok" and confidence >= threshold
                videos[video].append(Span(start, end, label, reliable))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}, dòng {reader.line_num}: {exc}") from exc
    for video, rows in videos.items():
        rows.sort(key=lambda r: (r.start, r.end))
        if not evidence and any(a.end > b.start for a, b in zip(rows, rows[1:])):
            raise ValueError(f"{video}: các đoạn dự đoán chồng nhau")
    return videos


def covers(spans, start, end):
    """Các đoạn đã sắp xếp có phủ kín khoảng cần quan sát hay không."""
    cursor = start
    for s in spans:
        if s.end <= cursor:
            continue
        if s.start > cursor:
            break
        cursor = max(cursor, s.end)
        if cursor >= end:
            return True
    return cursor >= end


def score(video, predictions, evidence, full_clip):
    end = predictions[-1].end
    if any(s.end > end for s in evidence):
        raise ValueError(f"{video}: bằng chứng ngoài khoảng thời gian của dự đoán")
    hidden = [s for s in evidence if s.label == "occluded"]
    clear = [s for s in evidence if s.label == "clear"]

    def visible(start, stop):
        return all(s.end <= start or s.start >= stop for s in hidden)

    good = [s for s in predictions if s.reliable and visible(s.start, s.end)]

    def observed(start, stop):
        return visible(start, stop) and covers(good, start, stop)

    def can_confirm_omission(stop):
        return full_clip and observed(0, stop) and covers(clear, 0, stop)

    def first(label, after=0, before=math.inf):
        return next((s for s in good if s.label == label and s.start >= after and s.end <= before), None)

    steps = {f"S{i}": {"step_id": f"S{i}", "name": name, "status": UNKNOWN,
             "reason": "Chưa đủ bằng chứng về thao tác và thứ tự của bước này.", "replay": []}
             for i, name in enumerate(STEPS, 1)}
    errors = []

    def mark(step, status, reason, *spans):
        steps[step].update(status=status, reason=reason, replay=[s.replay() for s in spans if s])

    def flag(code, step, reason, at, *spans):
        errors.append({"code": code, "step_id": step, "reason": reason, "confirmed_at_s": at,
                       "replay": [s.replay() for s in spans]})
        mark(step, ERROR, reason, *spans)

    glove, wipe, gauze, tape, doff = (first(label) for label in (GLOVE, WIPE, GAUZE, TAPE, DOFF))
    first_work = min((s.start for s in (glove, wipe, gauze, tape, doff) if s), default=end)
    rub = first(RUB, before=first_work)
    if rub and first_work < end:
        mark("S1", PASS, "Thấy xoa tay trước khi bắt đầu thao tác tiếp theo.", rub)
    elif glove and not first(RUB, before=glove.start) and can_confirm_omission(glove.end):
        flag("E01", "S1", "Bắt đầu mang găng khi chưa thực hiện bước vệ sinh tay đầu bài.",
             glove.start, Span(0, glove.end, "review"))
    if glove:
        prior = next((s for s in good if s.label in {WIPE, GAUZE, TAPE} and s.end <= glove.start), None)
        if prior:
            mark("S2", REVIEW, "Nhận thấy thao tác xử lý vết thương trước lần mang găng được ghi nhận.", prior, glove)
        else:
            mark("S2", PASS, "Thấy thao tác mang găng.", glove)
    else:
        bare = next((s for s in evidence if s.label == "bare_hand_tool" and can_confirm_omission(s.end)), None)
        if bare:
            flag("E02", "S2", "Thấy tay trần sử dụng dụng cụ sau khi bỏ qua bước mang găng.",
                 bare.start, bare)
    discard = first(DISCARD, wipe.end, gauze.start if gauze else end) if wipe else None
    if wipe and discard:
        mark("S3", PASS, "Thấy lau vết thương rồi bỏ vật liệu đã dùng.", wipe, discard)
    elif wipe:
        mark("S3", UNKNOWN, "Thấy thao tác lau; chưa xác nhận đã bỏ bông đúng thời điểm.", wipe)
    if gauze and wipe and wipe.end <= gauze.start:
        mark("S4", PASS, "Thấy đặt gạc sau khi lau.", wipe, gauze)
    elif gauze and wipe and gauze.end <= wipe.start:
        # A partly recorded second wipe could otherwise look like an inversion.
        if full_clip and observed(0, gauze.end):
            flag("E04", "S4", "Đặt gạc trước, sau đó mới lau vết thương.", wipe.start, gauze, wipe)
        else:
            mark("S4", UNKNOWN, "Thấy đặt gạc rồi lau, chưa loại trừ lần lau trước đó ở đoạn thiếu bằng chứng.", gauze, wipe)
    elif gauze and not wipe and can_confirm_omission(end):
        flag("E03", "S3", "Đã đặt gạc và không thực hiện thao tác lau trong toàn bài quan sát được.",
             end, gauze)
    if tape and gauze and gauze.end <= tape.start:
        mark("S5", PASS, "Thấy dán băng sau khi đặt gạc.", gauze, tape)
    elif tape and gauze:
        mark("S5", REVIEW, "Thấy dán băng trước lần đặt gạc được ghi nhận.", tape, gauze)
    cleanup = first(DISCARD, doff.end) if doff else None
    final_rub = first(RUB, cleanup.end) if cleanup else None
    if tape and doff and cleanup and final_rub and tape.end <= doff.start:
        mark("S6", PASS, "Thấy tháo găng, bỏ vật liệu và xoa tay sau bước cố định gạc.", doff, cleanup, final_rub)
    elif steps["S2"]["status"] == ERROR:
        last_rub = first(RUB, tape.end) if tape else None
        mark("S6", UNKNOWN, "Đã ghi nhận bỏ bước mang găng; kiểm tra các thao tác cuối bài còn quan sát được.",
             doff, cleanup, last_rub)
    elif tape and doff:
        final_discard = first(DISCARD, tape.end)
        hand_rub = first(RUB, tape.end)
        if final_discard and hand_rub and observed(tape.end, end):
            mark("S6", REVIEW, "Các thao tác cuối bài xuất hiện nhưng thứ tự khác chuỗi tháo găng, bỏ vật liệu, vệ sinh tay.",
                 doff, final_discard, hand_rub)
        else:
            mark("S6", UNKNOWN, "Chưa xác nhận đủ chuỗi thu dọn cuối bài theo thứ tự.", doff, final_discard, hand_rub)
    elif doff or cleanup:
        mark("S6", UNKNOWN, "Chưa xác nhận đủ chuỗi thu dọn cuối bài theo thứ tự.", doff, cleanup, final_rub)

    # Explicit evidence of a continuous pause is required in addition to the adjacent steps.
    for previous, following, step_id, pair in [
        (discard or wipe, gauze, "S4", "S3 và S4"), (tape, doff, "S6", "S5 và S6")]:
        if not previous or not following or following.start - previous.end <= 20:
            continue
        last, next_start = previous.end, following.start
        pauses = [s for s in evidence if s.label == "pause"]
        intervening = any(s.label != "background" and s.end > last and s.start < next_start for s in good)
        if covers(pauses, last, next_start) and visible(last, next_start) and not intervening:
            reason = f"Khoảng dừng giữa {pair} kéo dài {next_start-last:g} giây, vượt ngưỡng 20 giây."
            # The evidence records continuous intervals, without frame timestamps.
            # End of the pause is a known observation strictly past the threshold.
            flag("E08", step_id, reason, next_start, Span(last, next_start, "pause"))

    # Retain candidates for playback even if they cannot certify a verdict.
    possible = {
        "S1": {RUB}, "S2": {GLOVE}, "S3": {WIPE, DISCARD}, "S4": {GAUZE},
        "S5": {TAPE}, "S6": {DOFF, DISCARD, RUB},
    }
    for step_id, labels in possible.items():
        step = steps[step_id]
        if step["status"] != UNKNOWN:
            continue
        suggestions = []
        weak = False
        for segment in predictions:
            if segment.label not in labels:
                continue
            if step_id == "S1" and segment.start >= (glove.start if glove else first_work):
                continue
            if step_id == "S3" and segment.label == DISCARD and doff and segment.start >= doff.start:
                continue
            if step_id == "S6" and segment.label in {RUB, DISCARD}:
                anchor = tape or doff
                if not anchor or segment.start < anchor.start:
                    continue
            is_weak = not segment.reliable or not visible(segment.start, segment.end)
            if is_weak or not step["replay"]:
                suggestions.append(segment.replay())
                weak = weak or is_weak
        for candidate in suggestions:
            if candidate not in step["replay"]:
                step["replay"].append(candidate)
        step["replay"].sort(key=lambda span: span["start_s"])
        if weak:
            step["reason"] += " Đoạn gợi ý xem lại có dự đoán yếu hoặc bị che."

    return {"video_id": video, "steps": list(steps.values()), "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="CSV: video_id,start_s,end_s,action,confidence,quality (ok/uncertain)")
    parser.add_argument("--video-id", help="chỉ chấm video có mã này")
    parser.add_argument("--full-clip", action="store_true", help="xác nhận từng video được chọn có trọn bài từ 0 đến hết")
    parser.add_argument("--min-confidence", type=float, default=0.8, help="ngưỡng bổ sung cho quality=ok (mặc định 0.8)")
    parser.add_argument("--evidence", help="CSV: video_id,start_s,end_s,kind. clear = thấy rõ thao tác; occluded = bị che; bare_hand_tool = tay trần sử dụng dụng cụ; pause = đã xác nhận dừng liên tục.")
    parser.add_argument("--output", type=Path, help="ghi JSON vào tệp thay vì in ra màn hình")
    args = parser.parse_args()
    try:
        if not 0 <= args.min_confidence <= 1:
            raise ValueError("ngưỡng tin cậy phải nằm trong [0,1]")
        videos = read_csv(args.predictions, threshold=args.min_confidence)
        extras = read_csv(args.evidence, evidence=True) if args.evidence else {}
        if not videos or args.video_id and args.video_id not in videos:
            raise ValueError("không tìm thấy video cần chấm")
        if set(extras) - set(videos):
            raise ValueError("tệp bằng chứng chứa mã video không có trong dự đoán")
        results = [score(key, rows, extras.get(key, []), args.full_clip)
                   for key, rows in videos.items() if not args.video_id or key == args.video_id]
        payload = json.dumps({"videos": results}, ensure_ascii=False, indent=2)
        if args.output:
            args.output.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
