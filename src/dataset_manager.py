"""Kiểm tra, xác thực và chuẩn bị dataset YOLO Detection từ Khang."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

from config import (
    IMAGE_EXTS,
    PREPARED_DATA_DIR,
    ensure_project_dirs,
    get_fixed_color_bgr,
)

SUPPORTED_SPLITS = ("train", "val", "test")
RAW_SPLIT_ALIASES = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "test": "test",
}


@dataclass
class IssueItem:
    severity: str  # "ERROR" | "WARNING"
    category: str
    split: str
    file_path: str
    detail: str
    fix_hint: str


@dataclass
class SplitStats:
    split: str
    image_count: int = 0
    labeled_image_count: int = 0
    confirmed_negative_count: int = 0
    missing_label_count: int = 0
    total_boxes: int = 0
    videos: dict[str, int] = field(default_factory=dict)
    class_image_counts: dict[int, int] = field(default_factory=dict)
    class_box_counts: dict[int, int] = field(default_factory=dict)


@dataclass
class DatasetInspectionResult:
    source_path: str
    source_type: str  # "zip" | "dir"
    source_fingerprint: str
    dataset_root: str
    data_yaml_path: str
    names: list[str]
    splits_present: list[str]
    split_stats: dict[str, SplitStats]
    issues: list[IssueItem]
    duplicate_groups: list[dict]
    video_leakage: dict[str, list[str]]
    unmapped_images: list[str]
    mapping_file_used: str | None
    resplit_plan: dict[str, str] | None
    resplit_summary: dict[str, dict] | None
    can_prepare_as_is: bool
    can_prepare_with_resplit: bool
    recommended_mode: str  # "as_is" | "resplit" | "blocked"
    sample_items: list[dict]
    temp_extract_dir: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        return data


def read_image_bgr(image_path: str | Path) -> np.ndarray | None:
    """Đọc ảnh BGR hỗ trợ đường dẫn tiếng Việt / Unicode trên Windows."""
    p = Path(image_path)
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_image_bgr(out_path: str | Path, image_bgr: np.ndarray) -> bool:
    """Ghi ảnh BGR hỗ trợ đường dẫn Unicode trên Windows."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(ext, image_bgr)
    if not ok:
        return False
    encoded.tofile(str(p))
    return True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_folder(root: Path) -> str:
    h = hashlib.sha256()
    files = sorted([p for p in root.rglob("*") if p.is_file()])
    h.update(f"count={len(files)}".encode("utf-8"))
    for p in files:
        st = p.stat()
        rel = p.relative_to(root).as_posix()
        h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def _find_data_yaml(root: Path) -> Path | None:
    direct = root / "data.yaml"
    if direct.is_file():
        return direct
    matches = [
        p for p in root.rglob("data.yaml")
        if "__MACOSX" not in p.parts
    ]
    if not matches:
        matches = [
            p for p in root.rglob("*.yaml")
            if "__MACOSX" not in p.parts and p.name.lower() in {"data.yaml", "dataset.yaml"}
        ]
    matches.sort(key=lambda p: (len(p.parts), str(p)))
    return matches[0] if matches else None


def _parse_names_from_yaml(yaml_data: dict) -> tuple[list[str] | None, str | None]:
    raw_names = yaml_data.get("names")
    if isinstance(raw_names, list):
        names = [str(x).strip() for x in raw_names]
    elif isinstance(raw_names, dict):
        try:
            int_keys = sorted(int(k) for k in raw_names.keys())
        except (TypeError, ValueError):
            return None, "Trường 'names' dạng dict trong data.yaml phải có khóa là số nguyên 0, 1, 2..."
        expected = list(range(len(int_keys)))
        if int_keys != expected:
            return None, f"Mã lớp trong data.yaml không liên tục từ 0 ({int_keys})."
        names = [str(raw_names[k] if k in raw_names else raw_names[str(k)]).strip() for k in int_keys]
    else:
        return None, "data.yaml thiếu danh sách lớp 'names'."

    if not names:
        return None, "Danh sách lớp 'names' trong data.yaml đang rỗng."
    if any(not n for n in names):
        return None, "Có tên lớp bị rỗng trong data.yaml."
    nc = yaml_data.get("nc")
    if nc is not None:
        try:
            if int(nc) != len(names):
                return None, f"data.yaml ghi nc={nc} nhưng 'names' có {len(names)} lớp."
        except (TypeError, ValueError):
            return None, f"Giá trị nc trong data.yaml không hợp lệ: {nc}"
    return names, None


def _resolve_split_dirs(dataset_root: Path, yaml_data: dict) -> dict[str, tuple[Path, Path]]:
    """Tìm cặp thư mục (images_dir, labels_dir) cho train/val/test."""
    found: dict[str, tuple[Path, Path]] = {}

    def _infer_label_dir(img_dir: Path, canonical_split: str) -> Path:
        parts = list(img_dir.parts)
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].lower() == "images":
                cand = Path(*parts[:idx], "labels", *parts[idx + 1 :])
                if cand.is_dir():
                    return cand
        parent_lbl = img_dir.parent / "labels"
        if parent_lbl.is_dir():
            return parent_lbl
        if (dataset_root / "labels" / canonical_split).is_dir():
            return dataset_root / "labels" / canonical_split
        if (dataset_root / canonical_split / "labels").is_dir():
            return dataset_root / canonical_split / "labels"
        return img_dir.parent / "labels"

    yaml_path_val = yaml_data.get("path")
    base_candidates = [dataset_root]
    if isinstance(yaml_path_val, str) and yaml_path_val.strip():
        yp = Path(yaml_path_val.strip())
        if yp.is_dir():
            base_candidates.insert(0, yp)
        elif (dataset_root / yp).is_dir():
            base_candidates.insert(0, dataset_root / yp)

    for raw_key, canonical in RAW_SPLIT_ALIASES.items():
        if canonical in found:
            continue
        raw_val = yaml_data.get(raw_key)
        img_dir: Path | None = None
        if isinstance(raw_val, str) and raw_val.strip():
            cleaned = raw_val.strip().lstrip("./\\")
            for base in base_candidates:
                cand = (base / cleaned).resolve()
                if cand.is_dir():
                    img_dir = cand
                    break
            if img_dir is None:
                # Xử lý trường hợp data.yaml ghi ../train/images hoặc đường dẫn máy khác
                norm_parts = [p for p in Path(cleaned).parts if p not in ("..", ".")]
                for tail_len in (2, 1):
                    if len(norm_parts) >= tail_len:
                        cand = (dataset_root / Path(*norm_parts[-tail_len:])).resolve()
                        if cand.is_dir():
                            img_dir = cand
                            break
        if img_dir is None:
            for cand in (
                dataset_root / raw_key / "images",
                dataset_root / "images" / raw_key,
                dataset_root / canonical / "images",
                dataset_root / "images" / canonical,
            ):
                if cand.is_dir():
                    img_dir = cand.resolve()
                    break
        if img_dir is not None:
            lbl_dir = _infer_label_dir(img_dir, canonical)
            found[canonical] = (img_dir, lbl_dir)

    return found


def _load_video_mapping(dataset_root: Path) -> tuple[dict[str, str], str | None]:
    """Đọc bảng ánh xạ tên ảnh -> video_id nếu Khang cung cấp."""
    for name in (
        "video_mapping.csv",
        "mapping.csv",
        "frames_mapping.csv",
        "anh_video.csv",
    ):
        cand = dataset_root / name
        if not cand.is_file():
            continue
        mapping: dict[str, str] = {}
        try:
            with cand.open("r", newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames:
                    continue
                cols = {c.strip().lower(): c for c in reader.fieldnames if c}
                img_col = next(
                    (cols[k] for k in ("image_name", "image", "filename", "file", "ten_anh") if k in cols),
                    None,
                )
                vid_col = next(
                    (cols[k] for k in ("video_id", "video", "source_video", "ma_video") if k in cols),
                    None,
                )
                if not img_col or not vid_col:
                    continue
                for row in reader:
                    img_key = str(row.get(img_col, "")).strip()
                    vid_val = str(row.get(vid_col, "")).strip()
                    if img_key and vid_val:
                        mapping[img_key] = vid_val
                        mapping[Path(img_key).name] = vid_val
                        mapping[Path(img_key).stem] = vid_val
            if mapping:
                return mapping, str(cand)
        except Exception:
            continue
    return {}, None


def _load_confirmed_negatives_manifest(dataset_root: Path) -> set[str]:
    """Đọc danh sách ảnh âm đã xác nhận nếu tách file riêng."""
    confirmed: set[str] = set()
    for name in ("negative_images.txt", "negatives.txt"):
        p = dataset_root / name
        if p.is_file():
            for line in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                t = line.strip()
                if t:
                    confirmed.add(t)
                    confirmed.add(Path(t).name)
                    confirmed.add(Path(t).stem)
    return confirmed


def extract_video_id_from_filename(
    filename: str,
    explicit_mapping: dict[str, str] | None = None,
) -> str | None:
    """Tách mã video gốc từ bảng ánh xạ hoặc quy ước tên ảnh."""
    p = Path(filename)
    if explicit_mapping:
        for key in (filename, p.name, p.stem):
            if key in explicit_mapping:
                return explicit_mapping[key]

    stem = p.stem
    # Bỏ hậu tố .rf.<hash> nếu xuất từ Roboflow
    stem = re.sub(r"\.rf\.[0-9a-fA-F]{6,}$", "", stem)
    # Roboflow đổi '.' thành '_' trước '_jpg' / '_png'
    stem = re.sub(r"_(?:jpg|jpeg|png|webp)$", "", stem, flags=re.IGNORECASE)

    patterns = (
        r"^(?P<vid>.+?)_(?:mp4|mov|avi|mkv|webm)[-_]\d+$",
        r"^(?P<vid>.+?)[_-](?:frame|frm|f)[_-]?\d+$",
        r"^(?P<vid>(?:V|VID|VIDEO|P\d+)[A-Za-z0-9_-]*?)[_-]\d{3,}$",
        r"^(?P<vid>[A-Za-z0-9-]+_[A-Za-z0-9-]+?)[_-]\d{4,}$",
    )
    for pat in patterns:
        m = re.match(pat, stem, flags=re.IGNORECASE)
        if m:
            vid = m.group("vid").strip("_- ")
            if vid:
                return vid
    return None


def _verify_image_readable_and_hash(img_path: Path) -> tuple[bool, int, int, str, str | None]:
    """Kiểm tra ảnh có mở/giải mã được không và tính hash byte + hash pixel."""
    byte_sha = _sha256_file(img_path)
    try:
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            rgb = im.convert("RGB")
            thumb = rgb.resize((64, 64))
            px_md5 = hashlib.md5(thumb.tobytes()).hexdigest()
        if w <= 0 or h <= 0:
            return False, 0, 0, byte_sha, "Kích thước ảnh bằng 0."
        return True, w, h, f"{byte_sha[:16]}:{px_md5[:12]}", None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, 0, 0, byte_sha, f"Không đọc được ảnh ({exc})"


def _build_video_resplit_plan(
    video_to_count: dict[str, int],
    has_test_split: bool,
) -> tuple[dict[str, str] | None, dict[str, dict] | None, str | None]:
    """Tạo phương án chia lại theo video gốc để chống rò rỉ dữ liệu."""
    videos = sorted(video_to_count.keys(), key=lambda v: (-video_to_count[v], v))
    if len(videos) < 2:
        return (
            None,
            None,
            "Chỉ phát hiện ít hơn 2 video gốc có mã hợp lệ nên chưa thể chia tách theo video giữa train và validation.",
        )

    use_test = has_test_split or len(videos) >= 4
    if use_test and len(videos) >= 3:
        ratios = {"train": 0.70, "val": 0.20, "test": 0.10}
        target_splits = ("train", "val", "test")
    else:
        ratios = {"train": 0.75, "val": 0.25}
        target_splits = ("train", "val")

    total_imgs = sum(video_to_count.values())
    targets = {sp: total_imgs * ratios[sp] for sp in target_splits}
    current = {sp: 0 for sp in target_splits}
    assigned: dict[str, str] = {}

    # Bảo đảm mỗi tập mục tiêu có ít nhất 1 video
    for sp, vid in zip(target_splits, videos):
        assigned[vid] = sp
        current[sp] += video_to_count[vid]

    for vid in videos[len(target_splits) :]:
        # Chọn tập đang thiếu nhiều nhất so với tỷ lệ mục tiêu
        best_sp = max(
            target_splits,
            key=lambda sp: (targets[sp] - current[sp], 1 if sp == "train" else 0),
        )
        assigned[vid] = best_sp
        current[best_sp] += video_to_count[vid]

    summary: dict[str, dict] = {}
    for sp in target_splits:
        sp_vids = [v for v, s in assigned.items() if s == sp]
        summary[sp] = {
            "videos": sorted(sp_vids),
            "images": sum(video_to_count[v] for v in sp_vids),
        }
    return assigned, summary, None


def inspect_dataset_source(source_path: str | Path) -> DatasetInspectionResult:
    """Kiểm tra toàn diện ZIP hoặc thư mục YOLO trước khi chuẩn bị/train."""
    ensure_project_dirs()
    src = Path(source_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset nguồn: {src}")

    temp_extract_dir: Path | None = None
    if src.is_file():
        if src.suffix.lower() != ".zip":
            raise ValueError(f"Chỉ hỗ trợ tệp .zip hoặc thư mục đã giải nén (nhận được: {src.name}).")
        source_type = "zip"
        fingerprint = _sha256_file(src)[:16]
        temp_extract_dir = Path(tempfile.mkdtemp(prefix="yolo_inspect_"))
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(temp_extract_dir)
        work_root = temp_extract_dir
    else:
        source_type = "dir"
        fingerprint = _fingerprint_folder(src)
        work_root = src

    yaml_path = _find_data_yaml(work_root)
    if yaml_path is None:
        if temp_extract_dir and temp_extract_dir.exists():
            shutil.rmtree(temp_extract_dir, ignore_errors=True)
        raise FileNotFoundError(
            "Không tìm thấy tệp data.yaml trong gói dataset. Vui lòng xuất chuẩn YOLO Detection có data.yaml."
        )

    dataset_root = yaml_path.parent
    yaml_data = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(yaml_data, dict):
        raise ValueError("Nội dung data.yaml không đúng định dạng YAML mapping.")

    names, names_err = _parse_names_from_yaml(yaml_data)
    issues: list[IssueItem] = []
    if names_err or names is None:
        issues.append(
            IssueItem(
                severity="ERROR",
                category="data_yaml",
                split="-",
                file_path=str(yaml_path),
                detail=names_err or "Không đọc được danh sách lớp.",
                fix_hint="Sửa lại trường 'names' (và 'nc' nếu có) trong data.yaml theo thứ tự 0, 1, 2...",
            )
        )
        names = []

    split_dirs = _resolve_split_dirs(dataset_root, yaml_data)
    if "train" not in split_dirs or "val" not in split_dirs:
        issues.append(
            IssueItem(
                severity="ERROR",
                category="thieu_tap",
                split="-",
                file_path=str(yaml_path),
                detail=f"Thiếu thư mục 'train' hoặc 'val/valid'. Chỉ tìm thấy: {sorted(split_dirs.keys()) or 'không có'}.",
                fix_hint="Đảm bảo gói có đủ thư mục train và val (hoặc valid) theo chuẩn YOLO.",
            )
        )

    explicit_mapping, mapping_file_used = _load_video_mapping(dataset_root)
    confirmed_neg_set = _load_confirmed_negatives_manifest(dataset_root)

    split_stats: dict[str, SplitStats] = {}
    hash_occurrences: dict[str, list[tuple[str, str]]] = defaultdict(list)
    video_to_splits: dict[str, set[str]] = defaultdict(set)
    video_total_counts: Counter[str] = Counter()
    unmapped_images: list[str] = []
    sample_items: list[dict] = []

    for split in SUPPORTED_SPLITS:
        if split not in split_dirs:
            continue
        img_dir, lbl_dir = split_dirs[split]
        stats = SplitStats(split=split)
        for cid in range(len(names)):
            stats.class_image_counts[cid] = 0
            stats.class_box_counts[cid] = 0

        img_files = sorted(
            [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )
        lbl_files = (
            {
                p.relative_to(lbl_dir).with_suffix("").as_posix(): p
                for p in lbl_dir.rglob("*.txt")
                if p.is_file()
            }
            if lbl_dir.is_dir()
            else {}
        )
        matched_label_keys: set[str] = set()

        for img_p in img_files:
            stats.image_count += 1
            rel_no_ext = img_p.relative_to(img_dir).with_suffix("").as_posix()

            ok_img, w_px, h_px, dup_sig, img_err = _verify_image_readable_and_hash(img_p)
            if not ok_img:
                issues.append(
                    IssueItem(
                        severity="ERROR",
                        category="anh_hong",
                        split=split,
                        file_path=str(img_p),
                        detail=img_err or "Ảnh không đọc được.",
                        fix_hint="Xóa hoặc xuất lại tệp ảnh hợp lệ từ video gốc.",
                    )
                )
            else:
                hash_occurrences[dup_sig].append((split, img_p.name))

            vid = extract_video_id_from_filename(img_p.name, explicit_mapping)
            if vid:
                stats.videos[vid] = stats.videos.get(vid, 0) + 1
                video_to_splits[vid].add(split)
                video_total_counts[vid] += 1
            else:
                unmapped_images.append(f"{split}/{img_p.name}")

            # Tìm file nhãn tương ứng
            lbl_p = lbl_files.get(rel_no_ext)
            if lbl_p is None and lbl_dir.is_dir():
                alt = lbl_dir / f"{img_p.stem}.txt"
                if alt.is_file():
                    lbl_p = alt

            if lbl_p is None:
                if img_p.name in confirmed_neg_set or img_p.stem in confirmed_neg_set:
                    stats.confirmed_negative_count += 1
                else:
                    stats.missing_label_count += 1
                    issues.append(
                        IssueItem(
                            severity="ERROR",
                            category="thieu_file_nhan",
                            split=split,
                            file_path=img_p.name,
                            detail=f"Ảnh '{img_p.name}' thiếu file nhãn .txt trong {split}. Không phân biệt được là ảnh âm hay chưa gán xong.",
                            fix_hint=f"Tạo '{img_p.stem}.txt' rỗng (0 byte) nếu là ảnh âm đã xác nhận, hoặc gán nhãn bổ sung.",
                        )
                    )
                continue

            matched_label_keys.add(lbl_p.relative_to(lbl_dir).with_suffix("").as_posix())
            raw_lines = [
                ln.strip()
                for ln in lbl_p.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
                if ln.strip()
            ]
            if not raw_lines:
                stats.confirmed_negative_count += 1
                if len(sample_items) < 200 and ok_img:
                    sample_items.append(
                        {
                            "split": split,
                            "image_name": img_p.name,
                            "image_path": str(img_p),
                            "label_path": str(lbl_p),
                            "video_id": vid or "KHÔNG RÕ",
                            "box_count": 0,
                            "classes": [],
                        }
                    )
                continue

            stats.labeled_image_count += 1
            classes_in_img: set[int] = set()
            valid_boxes_in_img = 0
            for ln_no, line in enumerate(raw_lines, 1):
                parts = line.split()
                if len(parts) != 5:
                    issues.append(
                        IssueItem(
                            severity="ERROR",
                            category="sai_dinh_dang_nhan",
                            split=split,
                            file_path=lbl_p.name,
                            detail=f"Dòng {ln_no} có {len(parts)} cột (chuẩn YOLO Detection cần đúng 5 cột: class x y w h).",
                            fix_hint="Kiểm tra xem có nhầm sang nhãn polygon segmentation hoặc thừa/thiếu cột không.",
                        )
                    )
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                except ValueError:
                    issues.append(
                        IssueItem(
                            severity="ERROR",
                            category="sai_dinh_dang_nhan",
                            split=split,
                            file_path=lbl_p.name,
                            detail=f"Dòng {ln_no} chứa giá trị không phải số: '{line}'.",
                            fix_hint="Sửa lại tọa độ số chuẩn hóa và mã lớp nguyên.",
                        )
                    )
                    continue

                if cid < 0 or cid >= len(names):
                    issues.append(
                        IssueItem(
                            severity="ERROR",
                            category="ma_lop_khong_hop_le",
                            split=split,
                            file_path=lbl_p.name,
                            detail=f"Dòng {ln_no} có mã lớp {cid} nằm ngoài phạm vi 0..{max(0, len(names) - 1)}.",
                            fix_hint="Đối chiếu lại ID lớp với file data.yaml.",
                        )
                    )
                    continue

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    issues.append(
                        IssueItem(
                            severity="ERROR",
                            category="toa_do_ngoai_bien",
                            split=split,
                            file_path=lbl_p.name,
                            detail=f"Dòng {ln_no} có tọa độ ngoài [0, 1] hoặc w/h <= 0: ({xc:.3f}, {yc:.3f}, {bw:.3f}, {bh:.3f}).",
                            fix_hint="Chuẩn hóa lại khung bounding box về [0, 1] với chiều rộng/cao > 0.",
                        )
                    )
                    continue

                classes_in_img.add(cid)
                stats.class_box_counts[cid] = stats.class_box_counts.get(cid, 0) + 1
                stats.total_boxes += 1
                valid_boxes_in_img += 1

            for cid in classes_in_img:
                stats.class_image_counts[cid] = stats.class_image_counts.get(cid, 0) + 1

            if len(sample_items) < 200 and ok_img:
                sample_items.append(
                    {
                        "split": split,
                        "image_name": img_p.name,
                        "image_path": str(img_p),
                        "label_path": str(lbl_p),
                        "video_id": vid or "KHÔNG RÕ",
                        "box_count": valid_boxes_in_img,
                        "classes": sorted(classes_in_img),
                    }
                )

        # Kiểm tra file nhãn dư không có ảnh
        for key, orphan_p in lbl_files.items():
            if key not in matched_label_keys:
                issues.append(
                    IssueItem(
                        severity="WARNING",
                        category="nhan_mo_coi",
                        split=split,
                        file_path=orphan_p.name,
                        detail=f"File nhãn '{orphan_p.name}' không có tệp ảnh tương ứng.",
                        fix_hint="Xóa file nhãn dư hoặc bổ sung tệp ảnh cùng tên.",
                    )
                )

        if stats.image_count == 0:
            issues.append(
                IssueItem(
                    severity="ERROR",
                    category="tap_rong",
                    split=split,
                    file_path=str(img_dir),
                    detail=f"Tập '{split}' không chứa ảnh hợp lệ nào.",
                    fix_hint="Kiểm tra lại cấu trúc thư mục ảnh trong ZIP.",
                )
            )
        split_stats[split] = stats

    # Ảnh trùng
    duplicate_groups: list[dict] = []
    for sig, occs in hash_occurrences.items():
        if len(occs) > 1:
            splits_hit = sorted({s for s, _ in occs})
            cross_split = len(splits_hit) > 1
            duplicate_groups.append(
                {
                    "signature": sig,
                    "cross_split": cross_split,
                    "items": [f"{s}/{n}" for s, n in occs],
                }
            )
            issues.append(
                IssueItem(
                    severity="ERROR" if cross_split else "WARNING",
                    category="anh_trung",
                    split=", ".join(splits_hit),
                    file_path=occs[0][1],
                    detail=f"Phát hiện {len(occs)} ảnh trùng nhau ({'trùng xuyên tập' if cross_split else 'trùng trong cùng tập'}): {', '.join(f'{s}/{n}' for s, n in occs[:4])}",
                    fix_hint="Loại bỏ ảnh trùng lặp để tránh sai lệch kết quả đánh giá.",
                )
            )

    # Cảnh báo ảnh không đọc được mã video
    if unmapped_images:
        issues.append(
            IssueItem(
                severity="ERROR",
                category="thieu_ma_video",
                split="-",
                file_path=unmapped_images[0],
                detail=f"Có {len(unmapped_images)}/{sum(s.image_count for s in split_stats.values())} ảnh không xác định được mã video gốc (ví dụ: {', '.join(unmapped_images[:3])}).",
                fix_hint="Yêu cầu Khang đặt tên ảnh có mã video (VD: V03_frame_001250.jpg) hoặc gửi kèm file video_mapping.csv cạnh data.yaml.",
            )
        )

    # Rò rỉ video giữa các tập
    video_leakage = {
        vid: sorted(splits)
        for vid, splits in sorted(video_to_splits.items())
        if len(splits) > 1
    }
    resplit_plan: dict[str, str] | None = None
    resplit_summary: dict[str, dict] | None = None

    if video_leakage:
        leak_preview = "; ".join(f"{v} ({'/'.join(sp)})" for v, sp in list(video_leakage.items())[:5])
        issues.append(
            IssueItem(
                severity="WARNING",
                category="tron_video_giua_tap",
                split=", ".join(sorted(split_dirs.keys())),
                file_path="-",
                detail=f"Có {len(video_leakage)} video bị trộn ảnh qua nhiều tập (train/val/test): {leak_preview}.",
                fix_hint="Không nên train trực tiếp bản chia cũ; hãy xem và áp dụng phương án chia lại theo từng video gốc ở bên dưới.",
            )
        )
        if not unmapped_images:
            resplit_plan, resplit_summary, resplit_err = _build_video_resplit_plan(
                dict(video_total_counts),
                has_test_split="test" in split_dirs,
            )
            if resplit_err:
                issues.append(
                    IssueItem(
                        severity="ERROR",
                        category="khong_du_video",
                        split="-",
                        file_path="-",
                        detail=resplit_err,
                        fix_hint="Cần ít nhất 2–3 video riêng biệt để tách hoàn toàn train / val / test.",
                    )
                )

    blocking_errors = [it for it in issues if it.severity == "ERROR"]
    has_only_resplit_fixable = (not blocking_errors) and bool(video_leakage) and (resplit_plan is not None)
    can_prepare_as_is = (not blocking_errors) and (not video_leakage)
    can_prepare_with_resplit = (not blocking_errors) and (resplit_plan is not None)

    if blocking_errors:
        recommended_mode = "blocked"
    elif has_only_resplit_fixable:
        recommended_mode = "resplit"
    else:
        recommended_mode = "as_is"

    return DatasetInspectionResult(
        source_path=str(src),
        source_type=source_type,
        source_fingerprint=fingerprint,
        dataset_root=str(dataset_root),
        data_yaml_path=str(yaml_path),
        names=names,
        splits_present=list(split_stats.keys()),
        split_stats=split_stats,
        issues=issues,
        duplicate_groups=duplicate_groups,
        video_leakage=video_leakage,
        unmapped_images=unmapped_images,
        mapping_file_used=mapping_file_used,
        resplit_plan=resplit_plan,
        resplit_summary=resplit_summary,
        can_prepare_as_is=can_prepare_as_is,
        can_prepare_with_resplit=can_prepare_with_resplit,
        recommended_mode=recommended_mode,
        sample_items=sample_items,
        temp_extract_dir=str(temp_extract_dir) if temp_extract_dir else None,
    )


def prepare_working_dataset(
    inspection: DatasetInspectionResult,
    use_resplit: bool = False,
) -> Path:
    """Chuẩn bị bản làm việc trong 02_dataset_da_chuan_bi; dùng lại nếu cùng nguồn & cùng chế độ."""
    ensure_project_dirs()
    mode_tag = "resplit_video" if use_resplit else "giu_nguyen_tap"
    if use_resplit and not inspection.resplit_plan:
        raise ValueError("Chưa có phương án chia lại theo video hợp lệ.")
    if not use_resplit and not inspection.can_prepare_as_is:
        raise ValueError("Dataset hiện chưa đạt điều kiện chuẩn để giữ nguyên tập. Hãy sửa lỗi hoặc chọn chia lại theo video.")

    target_dir = PREPARED_DATA_DIR / f"ds_{inspection.source_fingerprint}_{mode_tag}"
    manifest_file = target_dir / "prepared_manifest.json"
    out_yaml = target_dir / "data.yaml"
    if manifest_file.is_file() and out_yaml.is_file():
        return out_yaml

    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = Path(inspection.dataset_root)
    yaml_data = yaml.safe_load(Path(inspection.data_yaml_path).read_text(encoding="utf-8-sig")) or {}
    split_dirs = _resolve_split_dirs(dataset_root, yaml_data)
    explicit_mapping, _ = _load_video_mapping(dataset_root)

    dest_splits = (
        sorted(set(inspection.resplit_plan.values()))
        if use_resplit and inspection.resplit_plan
        else inspection.splits_present
    )
    for sp in dest_splits:
        (target_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (target_dir / sp / "labels").mkdir(parents=True, exist_ok=True)

    copied_counts: Counter[str] = Counter()
    used_names: dict[str, set[str]] = defaultdict(set)

    for src_split, (img_dir, lbl_dir) in split_dirs.items():
        img_files = sorted(
            [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        )
        for img_p in img_files:
            target_split = src_split
            if use_resplit and inspection.resplit_plan:
                vid = extract_video_id_from_filename(img_p.name, explicit_mapping)
                if not vid or vid not in inspection.resplit_plan:
                    raise ValueError(f"Không xác định được tập mới cho ảnh {img_p.name}.")
                target_split = inspection.resplit_plan[vid]

            out_name = img_p.name
            if out_name in used_names[target_split]:
                out_name = f"{src_split}_{out_name}"
            used_names[target_split].add(out_name)

            dst_img = target_dir / target_split / "images" / out_name
            dst_lbl = target_dir / target_split / "labels" / f"{Path(out_name).stem}.txt"
            shutil.copy2(img_p, dst_img)

            rel_no_ext = img_p.relative_to(img_dir).with_suffix("").as_posix()
            cand_lbl = lbl_dir / f"{rel_no_ext}.txt"
            if not cand_lbl.is_file():
                cand_lbl = lbl_dir / f"{img_p.stem}.txt"
            if cand_lbl.is_file():
                shutil.copy2(cand_lbl, dst_lbl)
            else:
                # Ảnh âm đã xác nhận từ manifest
                dst_lbl.write_text("", encoding="utf-8")
            copied_counts[target_split] += 1

    new_yaml: dict = {
        "path": target_dir.as_posix(),
        "nc": len(inspection.names),
        "names": list(inspection.names),
        "train": "train/images",
        "val": "val/images",
    }
    if "test" in dest_splits and copied_counts["test"] > 0:
        new_yaml["test"] = "test/images"

    out_yaml.write_text(
        yaml.safe_dump(new_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    manifest_payload = {
        "source_path": inspection.source_path,
        "source_fingerprint": inspection.source_fingerprint,
        "mode": mode_tag,
        "names": inspection.names,
        "split_counts": dict(copied_counts),
        "resplit_summary": inspection.resplit_summary if use_resplit else None,
        "data_yaml": str(out_yaml),
    }
    manifest_file.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_yaml


def cleanup_temp_inspection(inspection: DatasetInspectionResult | None) -> None:
    """Dọn thư mục giải nén tạm sau khi kiểm tra xong."""
    if inspection and inspection.temp_extract_dir:
        shutil.rmtree(inspection.temp_extract_dir, ignore_errors=True)
        inspection.temp_extract_dir = None


def draw_yolo_boxes(
    image_bgr: np.ndarray,
    boxes: list[dict],
    names: list[str],
    header_title: str = "",
) -> np.ndarray:
    """Vẽ các khung nhãn chuẩn hoặc dự đoán lên ảnh, giữ tiêu đề tách ở trên."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    for box in boxes:
        cid = int(box["class_id"])
        col = get_fixed_color_bgr(cid)
        x1 = int(max(0, min(w - 1, round(box["x1"]))))
        y1 = int(max(0, min(h - 1, round(box["y1"]))))
        x2 = int(max(0, min(w - 1, round(box["x2"]))))
        y2 = int(max(0, min(h - 1, round(box["y2"]))))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cls_name = names[cid] if 0 <= cid < len(names) else f"cls_{cid}"
        conf = box.get("confidence")
        txt = cls_name if conf is None else f"{cls_name} {float(conf):.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1 - 4, th + 28)
        cv2.rectangle(vis, (x1, ty - th - 6), (min(w - 1, x1 + tw + 6), ty), col, -1)
        text_col = (0, 0, 0) if sum(col) > 450 else (255, 255, 255)
        cv2.putText(vis, txt, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_col, 1, cv2.LINE_AA)

    if header_title:
        bar_h = 28
        cv2.rectangle(vis, (0, 0), (w, bar_h), (25, 25, 25), -1)
        cv2.putText(vis, header_title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def load_gt_boxes_px(label_path: Path, width: int, height: int) -> list[dict]:
    """Đọc nhãn YOLO .txt thành danh sách tọa độ pixel."""
    boxes: list[dict] = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        boxes.append(
            {
                "class_id": cid,
                "x1": (xc - bw / 2.0) * width,
                "y1": (yc - bh / 2.0) * height,
                "x2": (xc + bw / 2.0) * width,
                "y2": (yc + bh / 2.0) * height,
                "confidence": None,
            }
        )
    return boxes
