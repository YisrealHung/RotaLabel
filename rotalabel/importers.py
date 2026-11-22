"""Import and adapt annotation files (.txt and .json) into a RotaLabel project.

Supported .txt formats (detected per line; whitespace- or comma-separated):
  - YOLO BBox (5 tokens: cls cx cy w h normalized, or pixel xywh / xyxy)
  - YOLO BBox + conf (6 tokens) / OBB (6 tokens: cls cx cy w h angle)
  - YOLO-OBB (9 tokens: cls x1 y1 ... x4 y4 normalized; or 10 tokens with conf)
  - YOLO-Seg polygons (odd >= 7 tokens: cls x1 y1 ... xn yn)
  - DOTA (8 corners + class name [+ difficult/conf], optional imagesource/gsd headers)
  - Text-class + 4/5/8 coords, 4/8 coords without class, KITTI (>= 15 tokens)

Supported .json formats (per-image and dataset-level):
  - RotaLabel native annotations JSON
  - LabelMe / X-AnyLabeling / AnyLabeling
  - COCO / COCO-OBB / Roboflow COCO / MMRotate COCO
  - CreateML / Apple Vision
  - Label Studio
  - VGG Image Annotator (VIA)
  - Supervisely
  - Generic / custom / Roboflow inference JSON
"""
from __future__ import annotations

import json
import math
import re
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry, imageio
from .model import BBOX, OBB, Annotation

RESERVED_TXT = {"classes.txt", "predefined_classes.txt", "obj.names", "readme.txt"}
RESERVED_JSON = {"project.json", "version.json"}

_GENERIC_LIST_KEYS = (
    "annotations", "objects", "boxes", "bboxes", "detections",
    "predictions", "labels", "regions", "shapes", "items",
)
_LABELME_OBB_TYPES = {"rotation", "obb", "rotated_box"}


def _strip_bom(s: str) -> str:
    return s.lstrip("\ufeff")


def _parse_num(s: str) -> float | None:
    try:
        v = float(s)
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) else None


def _is_num(s: str) -> bool:
    return _parse_num(s) is not None


def _json_num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        return _parse_num(v.strip())
    return None


def _int_id(s: str) -> int | None:
    v = _parse_num(s)
    if v is None or v < 0 or abs(v - round(v)) >= 1e-6:
        return None
    return int(round(v))


def _all_in_unit(vals) -> bool:
    return all(-0.5 <= v <= 1.5 for v in vals)


def _any_frac(vals) -> bool:
    return any(abs(v - round(v)) > 1e-6 for v in vals)


def _valid_ann(ann: Annotation) -> Annotation | None:
    vals = (ann.cx, ann.cy, ann.w, ann.h, ann.angle)
    if not all(math.isfinite(float(v)) for v in vals):
        return None
    if ann.w <= 1e-6 or ann.h <= 1e-6:
        return None
    ang = geometry.normalize_angle(float(ann.angle)) if ann.kind == OBB else 0.0
    return Annotation(
        int(ann.cls), float(ann.cx), float(ann.cy),
        float(ann.w), float(ann.h), ang, ann.kind,
    )


def _is_axis_aligned_rect(pts: np.ndarray) -> bool:
    if len(pts) != 4:
        return False
    xs = sorted(float(v) for v in pts[:, 0])
    ys = sorted(float(v) for v in pts[:, 1])
    return (
        abs(xs[0] - xs[1]) <= 1e-2
        and abs(xs[2] - xs[3]) <= 1e-2
        and abs(ys[0] - ys[1]) <= 1e-2
        and abs(ys[2] - ys[3]) <= 1e-2
        and (xs[2] - xs[0]) > 1e-6
        and (ys[2] - ys[0]) > 1e-6
    )


def _from_corners_checked(cls_id: int, pts: np.ndarray, kind: str = OBB) -> Annotation | None:
    if len(pts) < 3 and kind == OBB:
        return None
    ann = Annotation.from_corners(cls_id, pts, kind)
    return _valid_ann(ann)


def _read_names(label_dir: Path) -> list[str] | None:
    for cand in (label_dir / "classes.txt", label_dir.parent / "classes.txt"):
        if cand.is_file():
            raw = _strip_bom(cand.read_text(encoding="utf-8", errors="ignore"))
            return [l.strip() for l in raw.splitlines() if l.strip()]
    for cand in (label_dir / "data.yaml", label_dir.parent / "data.yaml", label_dir.parent.parent / "data.yaml"):
        if cand.is_file():
            import yaml
            raw = _strip_bom(cand.read_text(encoding="utf-8", errors="ignore"))
            d = yaml.safe_load(raw) or {}
            if isinstance(d, dict):
                names = d.get("names")
                if isinstance(names, dict):
                    def _k_sort(k):
                        s = str(k)
                        return (0, int(s), s) if s.isdigit() else (1, 0, s)
                    return [str(names[k]) for k in sorted(names, key=_k_sort)]
                if isinstance(names, list):
                    return [str(x) for x in names]
    for fname in ("predefined_classes.txt", "obj.names"):
        for cand in (label_dir / fname, label_dir.parent / fname):
            if cand.is_file():
                raw = _strip_bom(cand.read_text(encoding="utf-8", errors="ignore"))
                names = [l.strip() for l in raw.splitlines() if l.strip()]
                if names:
                    return names
    return None


# --------------------------------------------------------------------------- .txt parsing
def _tokenize_txt_line(line: str) -> list[str]:
    if line.count(",") >= 3:
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[-1] == "":
            parts.pop()
        return [p for p in parts if p != ""]
    return line.split()


def _parse_txt_line(t: list[str], width: int, height: int, resolve_class) -> tuple[Annotation, str] | None:
    if not t:
        return None
    fw, fh = float(width), float(height)
    nums = [_parse_num(v) for v in t]
    n = len(t)

    # 1. DOTA with textual class: >= 9 tokens, first 8 numeric, token[8] not numeric
    if n >= 9 and all(v is not None for v in nums[:8]) and nums[8] is None:
        vals8 = [float(v) for v in nums[:8]]
        pts = np.array(vals8, dtype=np.float64).reshape(4, 2)
        if all(-0.25 <= v <= 1.25 for v in vals8) and width > 10 and height > 10 and _any_frac(vals8):
            pts = pts * [fw, fh]
        if n == 9:
            cname = t[8]
        elif nums[-1] is not None:
            cname = "_".join(t[8:-1])
        else:
            cname = "_".join(t[8:])
        ann = _from_corners_checked(resolve_class(cname), pts, OBB)
        return (ann, "dota") if ann else None

    all_numeric = all(v is not None for v in nums)

    # 2. All-numeric 9 tokens
    if n == 9 and all_numeric:
        vals = [float(v) for v in nums]
        id0 = _int_id(t[0])
        id8 = _int_id(t[8])
        if id0 is not None and _all_in_unit(vals[1:9]):
            pts = np.array(vals[1:9], dtype=np.float64).reshape(4, 2) * [fw, fh]
            ann = _from_corners_checked(resolve_class(id0), pts, OBB)
            return (ann, "yolo_obb") if ann else None
        if id8 is not None and (
            id0 is None
            or (vals[0] > 10.0 and vals[8] <= 10.0)
            or (vals[8] < 10.0 and "." in t[0])
        ):
            pts = np.array(vals[:8], dtype=np.float64).reshape(4, 2)
            ann = _from_corners_checked(resolve_class(id8), pts, OBB)
            return (ann, "dota") if ann else None
        if id0 is not None:
            pts = np.array(vals[1:9], dtype=np.float64).reshape(4, 2)
            ann = _from_corners_checked(resolve_class(id0), pts, OBB)
            return (ann, "other") if ann else None
        return None

    # 3. All-numeric 10 tokens
    if n == 10 and all_numeric:
        vals = [float(v) for v in nums]
        id0 = _int_id(t[0])
        id8 = _int_id(t[8])
        if id0 is not None and _all_in_unit(vals[1:9]) and 0.0 <= vals[9] <= 1.0:
            pts = np.array(vals[1:9], dtype=np.float64).reshape(4, 2) * [fw, fh]
            ann = _from_corners_checked(resolve_class(id0), pts, OBB)
            return (ann, "yolo_obb") if ann else None
        if id8 is not None and t[9] in ("0", "1"):
            pts = np.array(vals[:8], dtype=np.float64).reshape(4, 2)
            ann = _from_corners_checked(resolve_class(id8), pts, OBB)
            return (ann, "dota") if ann else None
        if id0 is not None and 0.0 <= vals[9] <= 1.0:
            pts = np.array(vals[1:9], dtype=np.float64).reshape(4, 2)
            ann = _from_corners_checked(resolve_class(id0), pts, OBB)
            return (ann, "other") if ann else None
        return None

    # 4. Text class + 8 corners
    if n in (9, 10) and nums[0] is None and all(v is not None for v in nums[1:9]) and (n == 9 or nums[9] is not None):
        coords = [float(v) for v in nums[1:9]]
        pts = np.array(coords, dtype=np.float64).reshape(4, 2)
        if _all_in_unit(coords) and width > 10 and height > 10:
            pts = pts * [fw, fh]
        ann = _from_corners_checked(resolve_class(t[0]), pts, OBB)
        return (ann, "other") if ann else None

    # 5. All-numeric 8 tokens (4 corners, no class)
    if n == 8 and all_numeric:
        coords = [float(v) for v in nums]
        pts = np.array(coords, dtype=np.float64).reshape(4, 2)
        if _all_in_unit(coords) and width > 10 and height > 10:
            pts = pts * [fw, fh]
        ann = _from_corners_checked(resolve_class(0), pts, OBB)
        return (ann, "other") if ann else None

    # 6. All-numeric 5 tokens (YOLO BBox)
    if n == 5 and all_numeric:
        id0 = _int_id(t[0])
        if id0 is None:
            return None
        v1, v2, v3, v4 = (float(v) for v in nums[1:5])
        c = resolve_class(id0)
        if _all_in_unit((v1, v2, v3, v4)):
            ann = _valid_ann(Annotation(c, v1 * fw, v2 * fh, v3 * fw, v4 * fh, 0.0, BBOX))
        elif v3 > v1 and v4 > v2 and (v1 + v3 / 2.0 > fw * 1.05 or v2 + v4 / 2.0 > fh * 1.05):
            ann = _valid_ann(Annotation(c, (v1 + v3) / 2.0, (v2 + v4) / 2.0, v3 - v1, v4 - v2, 0.0, BBOX))
        else:
            ann = _valid_ann(Annotation(c, v1, v2, v3, v4, 0.0, BBOX))
        return (ann, "other") if ann else None

    # 7. All-numeric 6 tokens (YOLO BBox + conf, or OBB cls cx cy w h angle)
    if n == 6 and all_numeric:
        id0 = _int_id(t[0])
        if id0 is None:
            return None
        v1, v2, v3, v4, v5 = (float(v) for v in nums[1:6])
        c = resolve_class(id0)
        if _all_in_unit((v1, v2, v3, v4)) and 0.0 <= v5 <= 1.0:
            ann = _valid_ann(Annotation(c, v1 * fw, v2 * fh, v3 * fw, v4 * fh, 0.0, BBOX))
        elif _all_in_unit((v1, v2, v3, v4)):
            ann = _valid_ann(Annotation(c, v1 * fw, v2 * fh, v3 * fw, v4 * fh, v5, OBB))
        else:
            ann = _valid_ann(Annotation(c, v1, v2, v3, v4, v5, OBB))
        return (ann, "other") if ann else None

    # 8. All-numeric YOLO-Seg polygon (odd >= 7, len != 9)
    if n >= 7 and n % 2 == 1 and n != 9 and all_numeric:
        id0 = _int_id(t[0])
        if id0 is None:
            return None
        coords = [float(v) for v in nums[1:]]
        pts = np.array(coords, dtype=np.float64).reshape(-1, 2)
        if _all_in_unit(coords) and width > 10 and height > 10:
            pts = pts * [fw, fh]
        ann = _from_corners_checked(resolve_class(id0), pts, OBB)
        return (ann, "other") if ann else None

    # 9. KITTI format (>= 15 tokens: type truncated occluded alpha x1 y1 x2 y2 ...)
    if n >= 15 and nums[0] is None and all(v is not None for v in nums[1:15]):
        x1, y1, x2, y2 = (float(v) for v in nums[4:8])
        if x2 > x1 and y2 > y1:
            ann = _valid_ann(Annotation(
                resolve_class(t[0]), (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1, 0.0, BBOX,
            ))
            return (ann, "other") if ann else None
        return None

    # 10a. Text class + 4 numbers or 4 numbers + Text class
    if n == 5 and (
        (nums[0] is None and all(v is not None for v in nums[1:5]))
        or (nums[4] is None and all(v is not None for v in nums[0:4]))
    ):
        if nums[0] is None:
            cname = t[0]
            n1, n2, n3, n4 = (float(v) for v in nums[1:5])
        else:
            cname = t[4]
            n1, n2, n3, n4 = (float(v) for v in nums[0:4])
        c = resolve_class(cname)
        if _all_in_unit((n1, n2, n3, n4)) and width > 10 and height > 10:
            ann = _valid_ann(Annotation(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BBOX))
        elif n3 > n1 and n4 > n2:
            ann = _valid_ann(Annotation(c, (n1 + n3) / 2.0, (n2 + n4) / 2.0, n3 - n1, n4 - n2, 0.0, BBOX))
        else:
            ann = _valid_ann(Annotation(c, n1 + n3 / 2.0, n2 + n4 / 2.0, n3, n4, 0.0, BBOX))
        return (ann, "other") if ann else None

    # 10b. Text class + 5 numbers
    if n == 6 and nums[0] is None and all(v is not None for v in nums[1:6]):
        cname = t[0]
        n1, n2, n3, n4, n5 = (float(v) for v in nums[1:6])
        c = resolve_class(cname)
        if 0.0 <= n1 <= 1.0 and max(abs(v) for v in (n2, n3, n4, n5)) > 1.05 and n4 > n2 and n5 > n3:
            ann = _valid_ann(Annotation(c, (n2 + n4) / 2.0, (n3 + n5) / 2.0, n4 - n2, n5 - n3, 0.0, BBOX))
        elif _all_in_unit((n1, n2, n3, n4)) and 0.0 <= n5 <= 1.0 and width > 10 and height > 10:
            ann = _valid_ann(Annotation(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BBOX))
        elif _all_in_unit((n1, n2, n3, n4)) and width > 10 and height > 10:
            ann = _valid_ann(Annotation(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, n5, OBB))
        else:
            ann = _valid_ann(Annotation(c, n1, n2, n3, n4, n5, OBB))
        return (ann, "other") if ann else None

    # 10c. 5 numbers + Text class
    if n == 6 and nums[5] is None and all(v is not None for v in nums[0:5]):
        cname = t[5]
        n1, n2, n3, n4, n5 = (float(v) for v in nums[0:5])
        c = resolve_class(cname)
        if _all_in_unit((n1, n2, n3, n4)) and 0.0 <= n5 <= 1.0 and width > 10 and height > 10:
            ann = _valid_ann(Annotation(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BBOX))
        elif _all_in_unit((n1, n2, n3, n4)) and width > 10 and height > 10:
            ann = _valid_ann(Annotation(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, n5, OBB))
        else:
            ann = _valid_ann(Annotation(c, n1, n2, n3, n4, n5, OBB))
        return (ann, "other") if ann else None

    # 11. All-numeric 4 tokens (no class)
    if n == 4 and all_numeric:
        n1, n2, n3, n4 = (float(v) for v in nums)
        c = resolve_class(0)
        if _all_in_unit((n1, n2, n3, n4)) and width > 10 and height > 10:
            ann = _valid_ann(Annotation(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BBOX))
        elif n3 > n1 and n4 > n2:
            ann = _valid_ann(Annotation(c, (n1 + n3) / 2.0, (n2 + n4) / 2.0, n3 - n1, n4 - n2, 0.0, BBOX))
        else:
            ann = _valid_ann(Annotation(c, n1 + n3 / 2.0, n2 + n4 / 2.0, n3, n4, 0.0, BBOX))
        return (ann, "other") if ann else None

    return None


@dataclass
class _TxtParseResult:
    anns: list[Annotation] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)
    recognized_empty: bool = False
    saw_dota_header: bool = False


def _parse_txt_content(raw: str, width: int, height: int, resolve_class) -> _TxtParseResult:
    text = _strip_bom(raw)
    res = _TxtParseResult()
    if text.strip() == "":
        res.recognized_empty = True
        return res

    had_non_comment_line = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        t = _tokenize_txt_line(s)
        if not t:
            continue
        low0 = t[0].lower()
        if low0.startswith(("imagesource", "gsd")):
            res.saw_dota_header = True
            continue
        had_non_comment_line = True
        parsed = _parse_txt_line(t, width, height, resolve_class)
        if parsed is not None:
            ann, tag = parsed
            res.anns.append(ann)
            res.tags.add(tag)

    if res.saw_dota_header and not res.anns and not had_non_comment_line:
        res.recognized_empty = True

    if not res.anns and text.lstrip().startswith(("{", "[")):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if data is not None:
            jres = _parse_per_image_json_obj(data, width, height, resolve_class)
            if jres.anns or jres.recognized_empty:
                res.anns = jres.anns
                if jres.anns:
                    res.tags.add("other")
                res.recognized_empty = res.recognized_empty or jres.recognized_empty
    return res


def parse_label_file(path: Path, width: int, height: int, resolve_class) -> list[Annotation]:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(_strip_bom(raw))
        except ValueError:
            return []
        return _parse_per_image_json_obj(data, width, height, resolve_class).anns
    return _parse_txt_content(raw, width, height, resolve_class).anns


def _detect_format(path: Path) -> str | None:
    try:
        raw = _strip_bom(path.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None
    tags: list[str] = []
    saw_dota_header = False
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        t = _tokenize_txt_line(s)
        if not t:
            continue
        if t[0].lower().startswith(("imagesource", "gsd")):
            saw_dota_header = True
            continue
        parsed = _parse_txt_line(t, 1000, 1000, lambda _: 0)
        if parsed is None:
            return None
        tags.append(parsed[1])
    if not tags:
        return "dota" if saw_dota_header else None
    if all(tag == "yolo_obb" for tag in tags):
        return "yolo_obb"
    if all(tag == "dota" for tag in tags):
        return "dota"
    return None


# --------------------------------------------------------------------------- Image matching for JSON
class _ImageLookup:
    def __init__(self, images: list[str]):
        self.images = images
        self.exact: set[str] = set(images)
        self.by_lower: dict[str, list[str]] = {}
        self.by_stem_lower: dict[str, list[str]] = {}
        self.stem_counts: dict[str, int] = {}
        for name in images:
            self.by_lower.setdefault(name.lower(), []).append(name)
            stem = Path(name).stem
            self.stem_counts[stem] = self.stem_counts.get(stem, 0) + 1
            self.by_stem_lower.setdefault(stem.lower(), []).append(name)

    def match(self, raw_name: str | None) -> str | None:
        if not raw_name or not isinstance(raw_name, str):
            return None
        s = raw_name.strip()
        if not s:
            return None
        candidates: list[str] = []
        if "?" in s:
            base_part, q_part = s.split("?", 1)
            qs = urllib.parse.parse_qs(q_part)
            for dval in qs.get("d", []):
                if dval:
                    candidates.append(dval)
            candidates.append(base_part)
        else:
            candidates.append(s)

        for cand in candidates:
            decoded = urllib.parse.unquote(cand).replace("\\", "/").strip()
            base = decoded.rsplit("/", 1)[-1].strip()
            if not base:
                continue
            if base in self.exact:
                return base
            low_matches = self.by_lower.get(base.lower())
            if low_matches and len(low_matches) == 1:
                return low_matches[0]
            m = re.match(r"^[0-9a-fA-F]{6,}(?:-[0-9a-fA-F]{4,})*-(.+)$", base)
            if m:
                stripped = m.group(1)
                if stripped in self.exact:
                    return stripped
                s_low = self.by_lower.get(stripped.lower())
                if s_low and len(s_low) == 1:
                    return s_low[0]
                st = Path(stripped).stem.lower()
                st_matches = self.by_stem_lower.get(st)
                if st_matches and len(st_matches) == 1:
                    return st_matches[0]
            stem = Path(base).stem.lower()
            st_matches = self.by_stem_lower.get(stem)
            if st_matches and len(st_matches) == 1:
                return st_matches[0]
        return None


# --------------------------------------------------------------------------- .json parsing helpers
def _resolve_json_class(item: dict, resolve_class, cat_map: dict | None = None):
    if cat_map is not None:
        for key in ("category_id", "categoryId", "class_id", "classId", "cls", "label_id", "labelId"):
            if key in item and item[key] is not None and not isinstance(item[key], bool):
                v = item[key]
                if v in cat_map:
                    return resolve_class(str(cat_map[v]))
                sv = str(v)
                if sv in cat_map:
                    return resolve_class(str(cat_map[sv]))
                iv = _int_id(sv)
                if iv is not None and iv in cat_map:
                    return resolve_class(str(cat_map[iv]))

    for key in (
        "label", "class_name", "className", "classTitle",
        "category_name", "categoryName", "category", "class", "name", "title",
    ):
        if key not in item or item[key] is None:
            continue
        v = item[key]
        if isinstance(v, bool):
            continue
        if isinstance(v, str):
            s = v.strip()
            if s:
                return resolve_class(s)
        elif isinstance(v, int):
            if v >= 0:
                return resolve_class(v)
        elif isinstance(v, dict):
            for sub in ("name", "label", "title"):
                sv = v.get(sub)
                if isinstance(sv, str) and sv.strip():
                    return resolve_class(sv.strip())

    for key in ("cls", "class_id", "classId", "category_id", "categoryId", "label_id", "labelId"):
        if key not in item or item[key] is None or isinstance(item[key], bool):
            continue
        v = item[key]
        if isinstance(v, int) and v >= 0:
            return resolve_class(v)
        if isinstance(v, float) and math.isfinite(v) and v >= 0 and abs(v - round(v)) < 1e-6:
            return resolve_class(int(round(v)))
        if isinstance(v, str):
            sv = v.strip()
            iv = _int_id(sv)
            if iv is not None:
                return resolve_class(iv)
            if sv:
                return resolve_class(sv)

    return resolve_class(0)


def _should_denormalize(coords, w_val: float | None, h_val: float | None,
                        width: int, height: int, explicit_norm: bool | None) -> bool:
    if explicit_norm is True:
        return width > 0 and height > 0
    if explicit_norm is False:
        return False
    if width <= 10 or height <= 10:
        return False
    if not coords or not all(0.0 <= v <= 1.0 for v in coords):
        return False
    if not any(0.0 < v < 1.0 for v in coords):
        return False
    if w_val is not None and w_val > 1.0:
        return False
    if h_val is not None and h_val > 1.0:
        return False
    return True


def _parse_point_pairs(raw_pts: Any) -> list[list[float]] | None:
    if not isinstance(raw_pts, list) or not raw_pts:
        return None
    if all(isinstance(p, (int, float)) and not isinstance(p, bool) for p in raw_pts):
        if len(raw_pts) >= 4 and len(raw_pts) % 2 == 0:
            nums = [_json_num(v) for v in raw_pts]
            if all(v is not None for v in nums):
                return [[float(nums[i]), float(nums[i + 1])] for i in range(0, len(nums), 2)]
        return None
    pairs: list[list[float]] = []
    for p in raw_pts:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            x, y = _json_num(p[0]), _json_num(p[1])
            if x is None or y is None:
                return None
            pairs.append([x, y])
        elif isinstance(p, dict) and "x" in p and "y" in p:
            x, y = _json_num(p["x"]), _json_num(p["y"])
            if x is None or y is None:
                return None
            pairs.append([x, y])
        else:
            return None
    return pairs if pairs else None


def _extract_polygons(raw_seg: Any) -> list[np.ndarray]:
    polys: list[np.ndarray] = []
    if not isinstance(raw_seg, list) or not raw_seg:
        return polys
    # Flat list of numbers [x1, y1, ...]
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_seg):
        if len(raw_seg) >= 6 and len(raw_seg) % 2 == 0:
            nums = [_json_num(v) for v in raw_seg]
            if all(v is not None for v in nums):
                polys.append(np.array(nums, dtype=np.float64).reshape(-1, 2))
        return polys
    # List of [x, y] pairs
    if all(isinstance(p, (list, tuple)) and len(p) == 2 and all(_json_num(v) is not None for v in p) for p in raw_seg):
        if len(raw_seg) >= 3:
            polys.append(np.array([[_json_num(p[0]), _json_num(p[1])] for p in raw_seg], dtype=np.float64))
        return polys
    # Nested list of polygons (COCO style)
    for sub in raw_seg:
        if isinstance(sub, dict):  # RLE
            continue
        if isinstance(sub, list):
            if len(sub) >= 6 and len(sub) % 2 == 0 and all(_json_num(v) is not None for v in sub):
                polys.append(np.array([_json_num(v) for v in sub], dtype=np.float64).reshape(-1, 2))
            else:
                pairs = _parse_point_pairs(sub)
                if pairs and len(pairs) >= 3:
                    polys.append(np.array(pairs, dtype=np.float64))
    return polys


def _parse_generic_item(
    it: dict,
    width: int,
    height: int,
    resolve_class,
    in_predictions: bool = False,
) -> Annotation | None:
    c = _resolve_json_class(it, resolve_class)
    explicit_norm = it.get("normalized") if isinstance(it.get("normalized"), bool) else None
    kind_hint = str(it.get("kind") or "").lower()
    fw, fh = float(width), float(height)

    # 1. rbox / rotated_box / rotated_bbox
    for rk in ("rbox", "rotated_box", "rotated_bbox"):
        if rk in it and it[rk] is not None:
            rv = it[rk]
            if isinstance(rv, list) and len(rv) == 5:
                nums = [_json_num(x) for x in rv]
                if all(v is not None for v in nums):
                    cx, cy, w, h, ang = (float(v) for v in nums)
                    if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
                        cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
                    kind = BBOX if kind_hint == "bbox" and abs(ang) < 1e-6 else OBB
                    return _valid_ann(Annotation(c, cx, cy, w, h, ang, kind))
            elif isinstance(rv, dict):
                cx = _json_num(rv.get("cx") if "cx" in rv else rv.get("x"))
                cy = _json_num(rv.get("cy") if "cy" in rv else rv.get("y"))
                w = _json_num(rv.get("w") if "w" in rv else rv.get("width"))
                h = _json_num(rv.get("h") if "h" in rv else rv.get("height"))
                ang = _json_num(rv.get("angle") if "angle" in rv else rv.get("rotation")) or 0.0
                if cx is not None and cy is not None and w is not None and h is not None:
                    if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
                        cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
                    return _valid_ann(Annotation(c, cx, cy, w, h, ang, OBB))

    # 2. obb
    if "obb" in it and it["obb"] is not None:
        ov = it["obb"]
        if isinstance(ov, list):
            if len(ov) == 5 and all(_json_num(x) is not None for x in ov):
                cx, cy, w, h, ang = (float(_json_num(x)) for x in ov)
                if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
                    cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
                return _valid_ann(Annotation(c, cx, cy, w, h, ang, OBB))
            if len(ov) == 8 and all(_json_num(x) is not None for x in ov):
                coords = [float(_json_num(x)) for x in ov]
                pts = np.array(coords, dtype=np.float64).reshape(4, 2)
                if _should_denormalize(coords, None, None, width, height, explicit_norm):
                    pts = pts * [fw, fh]
                return _from_corners_checked(c, pts, OBB)
            pairs = _parse_point_pairs(ov)
            if pairs and len(pairs) >= 3:
                arr = np.array(pairs, dtype=np.float64)
                flat = arr.reshape(-1).tolist()
                if _should_denormalize(flat, None, None, width, height, explicit_norm):
                    arr = arr * [fw, fh]
                return _from_corners_checked(c, arr, OBB)

    # 3. points / polygon / poly / corners / quad / segmentation
    for pk in ("points", "polygon", "poly", "corners", "quad", "segmentation"):
        if pk in it and it[pk] is not None:
            raw_poly = it[pk]
            polys = _extract_polygons(raw_poly)
            if polys:
                best = max(polys, key=geometry.polygon_area)
                flat = best.reshape(-1).tolist()
                if _should_denormalize(flat, None, None, width, height, explicit_norm):
                    best = best * [fw, fh]
                if len(best) == 4 and _is_axis_aligned_rect(best) and kind_hint != "obb":
                    return _from_corners_checked(c, best, BBOX)
                return _from_corners_checked(c, best, OBB)
            pairs = _parse_point_pairs(raw_poly)
            if pairs and len(pairs) == 2:
                arr = np.array(pairs, dtype=np.float64)
                flat = arr.reshape(-1).tolist()
                if _should_denormalize(flat, None, None, width, height, explicit_norm):
                    arr = arr * [fw, fh]
                return _from_corners_checked(c, arr, BBOX)

    # 4. coordinates (CreateML style: center x, y, w, h)
    if isinstance(it.get("coordinates"), dict):
        cd = it["coordinates"]
        cx = _json_num(cd.get("x") if "x" in cd else cd.get("cx"))
        cy = _json_num(cd.get("y") if "y" in cd else cd.get("cy"))
        w = _json_num(cd.get("width") if "width" in cd else cd.get("w"))
        h = _json_num(cd.get("height") if "height" in cd else cd.get("h"))
        if cx is not None and cy is not None and w is not None and h is not None:
            if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
                cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
            return _valid_ann(Annotation(c, cx, cy, w, h, 0.0, BBOX))

    # 5. xyxy / box_2d
    for xk in ("xyxy", "box_2d"):
        if isinstance(it.get(xk), list) and len(it[xk]) == 4:
            nums = [_json_num(v) for v in it[xk]]
            if all(v is not None for v in nums):
                x1, y1, x2, y2 = (float(v) for v in nums)
                if _should_denormalize((x1, y1, x2, y2), abs(x2 - x1), abs(y2 - y1), width, height, explicit_norm):
                    x1, y1, x2, y2 = x1 * fw, y1 * fh, x2 * fw, y2 * fh
                return _valid_ann(Annotation(c, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1, 0.0, BBOX))

    # 6. bbox / box / rect / bndbox
    for bk in ("bbox", "box", "rect", "bndbox"):
        if bk in it and it[bk] is not None:
            bv = it[bk]
            if isinstance(bv, list):
                nums = [_json_num(v) for v in bv]
                if len(nums) == 5 and all(v is not None for v in nums):
                    cx, cy, w, h, ang = (float(v) for v in nums)
                    if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
                        cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
                    return _valid_ann(Annotation(c, cx, cy, w, h, ang, OBB))
                if len(nums) == 4 and all(v is not None for v in nums):
                    a, b, d1, d2 = (float(v) for v in nums)
                    fmt_hint = str(it.get("box_format") or it.get("format") or "").lower()
                    if bk == "bndbox" or fmt_hint == "xyxy":
                        if _should_denormalize((a, b, d1, d2), abs(d1 - a), abs(d2 - b), width, height, explicit_norm):
                            a, b, d1, d2 = a * fw, b * fh, d1 * fw, d2 * fh
                        return _valid_ann(Annotation(c, (a + d1) / 2.0, (b + d2) / 2.0, d1 - a, d2 - b, 0.0, BBOX))
                    if fmt_hint == "cxcywh":
                        if _should_denormalize((a, b, d1, d2), d1, d2, width, height, explicit_norm):
                            a, b, d1, d2 = a * fw, b * fh, d1 * fw, d2 * fh
                        return _valid_ann(Annotation(c, a, b, d1, d2, 0.0, BBOX))
                    if _should_denormalize((a, b, d1, d2), d1, d2, width, height, explicit_norm):
                        a, b, d1, d2 = a * fw, b * fh, d1 * fw, d2 * fh
                    return _valid_ann(Annotation(c, a + d1 / 2.0, b + d2 / 2.0, d1, d2, 0.0, BBOX))
            elif isinstance(bv, dict):
                sub = dict(bv)
                if explicit_norm is not None and "normalized" not in sub:
                    sub["normalized"] = explicit_norm
                if "cls" not in sub and "label" not in sub:
                    sub["cls"] = c
                    ann = _parse_generic_item(sub, width, height, lambda _: c, in_predictions=in_predictions)
                else:
                    ann = _parse_generic_item(sub, width, height, resolve_class, in_predictions=in_predictions)
                if ann is not None:
                    return ann

    # 7. cxcywh
    if isinstance(it.get("cxcywh"), list) and len(it["cxcywh"]) == 4:
        nums = [_json_num(v) for v in it["cxcywh"]]
        if all(v is not None for v in nums):
            cx, cy, w, h = (float(v) for v in nums)
            if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
                cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
            return _valid_ann(Annotation(c, cx, cy, w, h, 0.0, BBOX))

    # 8. xywh
    if isinstance(it.get("xywh"), list) and len(it["xywh"]) == 4:
        nums = [_json_num(v) for v in it["xywh"]]
        if all(v is not None for v in nums):
            x, y, w, h = (float(v) for v in nums)
            if _should_denormalize((x, y, w, h), w, h, width, height, explicit_norm):
                x, y, w, h = x * fw, y * fh, w * fw, h * fh
            return _valid_ann(Annotation(c, x + w / 2.0, y + h / 2.0, w, h, 0.0, BBOX))

    # 9. Direct keys
    cx = _json_num(it.get("cx"))
    cy = _json_num(it.get("cy"))
    w = _json_num(it.get("w") if "w" in it else it.get("width"))
    h = _json_num(it.get("h") if "h" in it else it.get("height"))
    ang = _json_num(it.get("angle") if "angle" in it else it.get("rotation"))
    if cx is not None and cy is not None and w is not None and h is not None:
        if _should_denormalize((cx, cy, w, h), w, h, width, height, explicit_norm):
            cx, cy, w, h = cx * fw, cy * fh, w * fw, h * fh
        a_val = ang or 0.0
        kind = OBB if (kind_hint == "obb" or abs(a_val) > 1e-6) else BBOX
        return _valid_ann(Annotation(c, cx, cy, w, h, a_val, kind))

    xmin = _json_num(it.get("xmin") if "xmin" in it else it.get("x_min"))
    ymin = _json_num(it.get("ymin") if "ymin" in it else it.get("y_min"))
    xmax = _json_num(it.get("xmax") if "xmax" in it else it.get("x_max"))
    ymax = _json_num(it.get("ymax") if "ymax" in it else it.get("y_max"))
    if xmin is not None and ymin is not None and xmax is not None and ymax is not None:
        if _should_denormalize((xmin, ymin, xmax, ymax), abs(xmax - xmin), abs(ymax - ymin), width, height, explicit_norm):
            xmin, ymin, xmax, ymax = xmin * fw, ymin * fh, xmax * fw, ymax * fh
        return _valid_ann(Annotation(c, (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin, 0.0, BBOX))

    x1 = _json_num(it.get("x1"))
    y1 = _json_num(it.get("y1"))
    x2 = _json_num(it.get("x2"))
    y2 = _json_num(it.get("y2"))
    x3 = _json_num(it.get("x3"))
    y3 = _json_num(it.get("y3"))
    x4 = _json_num(it.get("x4"))
    y4 = _json_num(it.get("y4"))
    if all(v is not None for v in (x1, y1, x2, y2, x3, y3, x4, y4)):
        coords = [x1, y1, x2, y2, x3, y3, x4, y4]
        pts = np.array(coords, dtype=np.float64).reshape(4, 2)
        if _should_denormalize(coords, None, None, width, height, explicit_norm):
            pts = pts * [fw, fh]
        return _from_corners_checked(c, pts, OBB)
    if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
        if _should_denormalize((x1, y1, x2, y2), abs(x2 - x1), abs(y2 - y1), width, height, explicit_norm):
            x1, y1, x2, y2 = x1 * fw, y1 * fh, x2 * fw, y2 * fh
        return _valid_ann(Annotation(c, (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1, 0.0, BBOX))

    x = _json_num(it.get("x"))
    y = _json_num(it.get("y"))
    if x is not None and y is not None and w is not None and h is not None:
        if _should_denormalize((x, y, w, h), w, h, width, height, explicit_norm):
            x, y, w, h = x * fw, y * fh, w * fw, h * fh
        is_center = in_predictions and any(k in it for k in ("confidence", "detection_id", "class_id"))
        cx_v = x if is_center else x + w / 2.0
        cy_v = y if is_center else y + h / 2.0
        a_val = ang or 0.0
        kind = OBB if (kind_hint == "obb" or ang is not None) else BBOX
        return _valid_ann(Annotation(c, cx_v, cy_v, w, h, a_val, kind))

    return None


@dataclass
class _JsonParseResult:
    anns: list[Annotation] = field(default_factory=list)
    recognized_empty: bool = False
    is_dataset: bool = False
    image_path: str | None = None
    width_hint: int = 0
    height_hint: int = 0


def _is_dataset_json_obj(data: Any) -> bool:
    if isinstance(data, dict):
        if isinstance(data.get("images"), list) and isinstance(data.get("annotations"), list):
            return True
        if isinstance(data.get("_via_img_metadata"), dict):
            return True
        # Direct VIA dict: values are dicts with "filename" (str) and "regions"
        vals = [v for v in data.values() if isinstance(v, dict)]
        if vals and any(isinstance(v.get("filename"), str) and "regions" in v for v in vals):
            return True
    elif isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        first = data[0]
        if any(k in first for k in ("image", "image_name", "file_name", "filename")) and isinstance(first.get("annotations"), list):
            return True
        if isinstance(first.get("data"), dict) and any(k in first for k in ("annotations", "completions", "predictions")):
            return True
    return False


def _parse_labelme_shapes(shapes: list, resolve_class) -> list[Annotation]:
    anns: list[Annotation] = []
    for s in shapes:
        if not isinstance(s, dict):
            continue
        pairs = _parse_point_pairs(s.get("points"))
        if not pairs:
            continue
        lbl = str(s.get("label") or "").strip()
        c = resolve_class(lbl) if lbl else resolve_class(0)
        stype = str(s.get("shape_type") or "").lower()
        if len(pairs) == 2:
            p0, p1 = pairs[0], pairs[1]
            if stype == "circle":
                r = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                ann = _valid_ann(Annotation(c, p0[0], p0[1], 2.0 * r, 2.0 * r, 0.0, BBOX))
            else:
                x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
                y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
                ann = _valid_ann(Annotation(c, (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0, 0.0, BBOX))
        elif len(pairs) >= 3:
            arr = np.array(pairs, dtype=np.float64)
            if stype in _LABELME_OBB_TYPES:
                ann = _from_corners_checked(c, arr, OBB)
            elif stype == "rectangle" and len(arr) == 4 and _is_axis_aligned_rect(arr):
                ann = _from_corners_checked(c, arr, BBOX)
            else:
                ann = _from_corners_checked(c, arr, OBB)
        else:
            ann = None
        if ann is not None:
            anns.append(ann)
    return anns


def _parse_supervisely_objects(objects: list, resolve_class) -> list[Annotation]:
    anns: list[Annotation] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        pts_obj = obj.get("points")
        ext = pts_obj.get("exterior") if isinstance(pts_obj, dict) else None
        pairs = _parse_point_pairs(ext)
        if not pairs:
            continue
        c = _resolve_json_class(obj, resolve_class)
        gtype = str(obj.get("geometryType") or "").lower()
        if len(pairs) == 2:
            p0, p1 = pairs[0], pairs[1]
            x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
            y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
            ann = _valid_ann(Annotation(c, (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0, 0.0, BBOX))
        elif len(pairs) >= 3:
            arr = np.array(pairs, dtype=np.float64)
            if gtype == "rectangle" and len(arr) == 4 and _is_axis_aligned_rect(arr):
                ann = _from_corners_checked(c, arr, BBOX)
            else:
                ann = _from_corners_checked(c, arr, OBB)
        else:
            ann = None
        if ann is not None:
            anns.append(ann)
    return anns


def _size_hints_from_dict(data: dict) -> tuple[int, int]:
    w = _json_num(data.get("width") if "width" in data else data.get("imageWidth"))
    h = _json_num(data.get("height") if "height" in data else data.get("imageHeight"))
    if (w is None or h is None) and isinstance(data.get("image"), dict):
        w = w or _json_num(data["image"].get("width"))
        h = h or _json_num(data["image"].get("height"))
    if (w is None or h is None) and isinstance(data.get("size"), dict):
        w = w or _json_num(data["size"].get("width"))
        h = h or _json_num(data["size"].get("height"))
    return (int(w) if w and w > 0 else 0, int(h) if h and h > 0 else 0)


def _parse_per_image_json_obj(data: Any, width: int, height: int, resolve_class) -> _JsonParseResult:
    res = _JsonParseResult()
    if _is_dataset_json_obj(data):
        res.is_dataset = True
        return res

    if isinstance(data, list):
        if not data:
            res.recognized_empty = True
            return res
        if all(isinstance(x, dict) for x in data):
            for it in data:
                ann = _parse_generic_item(it, width, height, resolve_class, in_predictions=False)
                if ann is not None:
                    res.anns.append(ann)
        return res

    if not isinstance(data, dict):
        return res

    res.width_hint, res.height_hint = _size_hints_from_dict(data)
    eff_w = width if width > 0 else res.width_hint
    eff_h = height if height > 0 else res.height_hint
    if isinstance(data.get("imagePath"), str):
        res.image_path = data["imagePath"]

    # 1. LabelMe / X-AnyLabeling
    if isinstance(data.get("shapes"), list):
        res.anns = _parse_labelme_shapes(data["shapes"], resolve_class)
        if not res.anns and any(k in data for k in ("imagePath", "imageHeight", "imageWidth", "version")):
            res.recognized_empty = True
        return res

    # 2. Supervisely
    if isinstance(data.get("objects"), list) and isinstance(data.get("size"), dict):
        res.anns = _parse_supervisely_objects(data["objects"], resolve_class)
        if not res.anns:
            res.recognized_empty = True
        return res

    # 3. RotaLabel native per-image JSON or generic dict container
    for key in _GENERIC_LIST_KEYS:
        val = data.get(key)
        if isinstance(val, list):
            in_preds = key == "predictions"
            for it in val:
                if isinstance(it, dict):
                    ann = _parse_generic_item(it, eff_w, eff_h, resolve_class, in_predictions=in_preds)
                    if ann is not None:
                        res.anns.append(ann)
            if not res.anns:
                if key == "annotations" and "width" in data and "height" in data:
                    res.recognized_empty = True
                elif len(val) == 0:
                    res.recognized_empty = True
            return res

    return res


def _json_needs_image_size(data: Any) -> bool:
    """Quick check if a per-image JSON contains coordinates that could be normalized or size-dependent."""
    if isinstance(data, dict):
        if isinstance(data.get("shapes"), list) or isinstance(data.get("objects"), list) and isinstance(data.get("size"), dict):
            return False
        return True
    return isinstance(data, list) and bool(data)


# --------------------------------------------------------------------------- Dataset-level JSON parsing
@dataclass
class _DatasetEntry:
    anns: list[Annotation] = field(default_factory=list)
    recognized_empty: bool = False


@dataclass
class _DatasetParseResult:
    entries: dict[str, _DatasetEntry] = field(default_factory=dict)
    ordered_categories: list[str] = field(default_factory=list)


def _parse_coco_dataset(
    data: dict,
    lookup: _ImageLookup,
    get_size,
    resolve_class,
) -> _DatasetParseResult | None:
    if not (isinstance(data.get("images"), list) and isinstance(data.get("annotations"), list)):
        return None
    cat_map: dict[Any, str] = {}
    ordered_cats: list[str] = []
    if isinstance(data.get("categories"), list):
        def _cat_sort_key(c):
            if not isinstance(c, dict):
                return (1, 0.0, "")
            cid = _json_num(c.get("id"))
            return (0, cid, "") if cid is not None else (1, 0.0, str(c.get("id", "")))
        sorted_cats = sorted(data["categories"], key=_cat_sort_key)
        for cat in sorted_cats:
            if not isinstance(cat, dict) or cat.get("name") is None:
                continue
            cname = str(cat["name"]).strip()
            if not cname:
                continue
            ordered_cats.append(cname)
            cid = cat.get("id")
            if cid is not None:
                cat_map[cid] = cname
                cat_map[str(cid)] = cname
                iv = _int_id(str(cid))
                if iv is not None:
                    cat_map[iv] = cname

    img_id_to_info: dict[Any, tuple[str, int, int]] = {}
    entries: dict[str, _DatasetEntry] = {}
    for im in data["images"]:
        if not isinstance(im, dict):
            continue
        matched = None
        for fk in ("file_name", "filename", "name", "path"):
            matched = lookup.match(im.get(fk))
            if matched is not None:
                break
        if matched is None:
            continue
        w = int(_json_num(im.get("width")) or 0)
        h = int(_json_num(im.get("height")) or 0)
        iid = im.get("id")
        if iid is not None:
            info = (matched, w, h)
            img_id_to_info[iid] = info
            img_id_to_info[str(iid)] = info
        entries.setdefault(matched, _DatasetEntry(recognized_empty=True))

    if not entries:
        return None

    # Pre-register ordered COCO categories before resolving annotations
    for cname in ordered_cats:
        resolve_class(cname)

    for ann_d in data["annotations"]:
        if not isinstance(ann_d, dict):
            continue
        iid = ann_d.get("image_id")
        info = img_id_to_info.get(iid) or img_id_to_info.get(str(iid))
        if info is None:
            continue
        img_name, iw, ih = info
        if iw <= 0 or ih <= 0:
            iw, ih = get_size(img_name)
        c = _resolve_json_class(ann_d, resolve_class, cat_map=cat_map)
        kind_hint = str(ann_d.get("kind") or "").lower()
        parsed: Annotation | None = None

        # 1. rbox
        rbox = ann_d.get("rbox")
        if isinstance(rbox, list) and len(rbox) == 5:
            nums = [_json_num(v) for v in rbox]
            if all(v is not None for v in nums):
                cx, cy, bw, bh, ang = (float(v) for v in nums)
                kind = BBOX if kind_hint == "bbox" and abs(ang) < 1e-6 else OBB
                parsed = _valid_ann(Annotation(c, cx, cy, bw, bh, ang, kind))

        # 2. obb
        if parsed is None and "obb" in ann_d and ann_d["obb"] is not None:
            ov = ann_d["obb"]
            if isinstance(ov, list) and len(ov) == 5 and all(_json_num(v) is not None for v in ov):
                cx, cy, bw, bh, ang = (float(_json_num(v)) for v in ov)
                parsed = _valid_ann(Annotation(c, cx, cy, bw, bh, ang, OBB))
            elif isinstance(ov, list) and len(ov) == 8 and all(_json_num(v) is not None for v in ov):
                pts = np.array([float(_json_num(v)) for v in ov], dtype=np.float64).reshape(4, 2)
                parsed = _from_corners_checked(c, pts, OBB)

        # 3. kind == "bbox" and bbox (4 nums)
        if parsed is None and kind_hint == "bbox" and isinstance(ann_d.get("bbox"), list) and len(ann_d["bbox"]) == 4:
            nums = [_json_num(v) for v in ann_d["bbox"]]
            if all(v is not None for v in nums):
                bx, by, bw, bh = (float(v) for v in nums)
                parsed = _valid_ann(Annotation(c, bx + bw / 2.0, by + bh / 2.0, bw, bh, 0.0, BBOX))

        # 4. segmentation
        if parsed is None and "segmentation" in ann_d:
            polys = _extract_polygons(ann_d["segmentation"])
            if polys:
                best = max(polys, key=geometry.polygon_area)
                if len(best) == 4 and _is_axis_aligned_rect(best) and kind_hint != "obb":
                    parsed = _from_corners_checked(c, best, BBOX)
                else:
                    parsed = _from_corners_checked(c, best, OBB)

        # 5. bbox fallback (5 nums or 4 nums)
        if parsed is None and isinstance(ann_d.get("bbox"), list):
            bv = ann_d["bbox"]
            nums = [_json_num(v) for v in bv]
            if len(nums) == 5 and all(v is not None for v in nums):
                cx, cy, bw, bh, ang = (float(v) for v in nums)
                parsed = _valid_ann(Annotation(c, cx, cy, bw, bh, ang, OBB))
            elif len(nums) == 4 and all(v is not None for v in nums):
                bx, by, bw, bh = (float(v) for v in nums)
                parsed = _valid_ann(Annotation(c, bx + bw / 2.0, by + bh / 2.0, bw, bh, 0.0, BBOX))

        if parsed is not None:
            entries[img_name].anns.append(parsed)

    return _DatasetParseResult(entries=entries, ordered_categories=ordered_cats)


def _parse_createml_dataset(data: list, lookup: _ImageLookup, get_size, resolve_class) -> _DatasetParseResult | None:
    entries: dict[str, _DatasetEntry] = {}
    matched_any = False
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("annotations"), list):
            continue
        img_raw = None
        for k in ("image", "image_name", "file_name", "filename"):
            if isinstance(item.get(k), str):
                img_raw = item[k]
                break
        matched = lookup.match(img_raw)
        if matched is None:
            continue
        matched_any = True
        ent = entries.setdefault(matched, _DatasetEntry(recognized_empty=True))
        iw, ih = get_size(matched)
        for ann_d in item["annotations"]:
            if not isinstance(ann_d, dict):
                continue
            parsed = _parse_generic_item(ann_d, iw, ih, resolve_class)
            if parsed is not None:
                ent.anns.append(parsed)
    return _DatasetParseResult(entries=entries) if matched_any else None


def _parse_label_studio_dataset(data: list, lookup: _ImageLookup, get_size, resolve_class) -> _DatasetParseResult | None:
    entries: dict[str, _DatasetEntry] = {}
    matched_any = False
    for task in data:
        if not isinstance(task, dict) or not isinstance(task.get("data"), dict):
            continue
        tdata = task["data"]
        img_raw = None
        for k in ("image", "img"):
            if isinstance(tdata.get(k), str):
                img_raw = tdata[k]
                break
        if img_raw is None:
            for v in tdata.values():
                if isinstance(v, str):
                    img_raw = v
                    break
        matched = lookup.match(img_raw)
        if matched is None:
            continue
        matched_any = True
        ent = entries.setdefault(matched, _DatasetEntry(recognized_empty=True))
        iw, ih = get_size(matched)

        results_to_parse: list[dict] = []
        for container_key in ("annotations", "completions", "predictions"):
            container = task.get(container_key)
            if isinstance(container, list) and container:
                picked = None
                for entry in container:
                    if isinstance(entry, dict) and isinstance(entry.get("result"), list):
                        if picked is None:
                            picked = entry["result"]
                        if entry["result"]:
                            picked = entry["result"]
                            break
                if picked is not None:
                    results_to_parse = picked
                    break

        for r in results_to_parse:
            if not isinstance(r, dict) or not isinstance(r.get("value"), dict):
                continue
            val = r["value"]
            ow = _json_num(r.get("original_width"))
            oh = _json_num(r.get("original_height"))
            eff_w = float(ow) if ow and ow > 0 else float(iw)
            eff_h = float(oh) if oh and oh > 0 else float(ih)
            rtype = str(r.get("type") or "").lower()

            lbls = None
            for lk in ("rectanglelabels", "polygonlabels", "labels"):
                if isinstance(val.get(lk), list) and val[lk]:
                    lbls = val[lk]
                    break
            if lbls is None and isinstance(r.get("labels"), list) and r["labels"]:
                lbls = r["labels"]
            c = resolve_class(str(lbls[0]).strip()) if lbls and str(lbls[0]).strip() else resolve_class(0)

            ann: Annotation | None = None
            if (
                "rectanglelabels" in val
                or rtype == "rectanglelabels"
                or all(k in val for k in ("x", "y", "width", "height"))
            ) and "points" not in val:
                x = _json_num(val.get("x"))
                y = _json_num(val.get("y"))
                bw_pct = _json_num(val.get("width"))
                bh_pct = _json_num(val.get("height"))
                rot = _json_num(val.get("rotation")) or 0.0
                if None not in (x, y, bw_pct, bh_pct) and eff_w > 0 and eff_h > 0:
                    x0 = x / 100.0 * eff_w
                    y0 = y / 100.0 * eff_h
                    bw = bw_pct / 100.0 * eff_w
                    bh = bh_pct / 100.0 * eff_h
                    rad = math.radians(rot)
                    cx = x0 + (bw / 2.0) * math.cos(rad) - (bh / 2.0) * math.sin(rad)
                    cy = y0 + (bw / 2.0) * math.sin(rad) + (bh / 2.0) * math.cos(rad)
                    kind = OBB if abs(rot) > 1e-6 else BBOX
                    ann = _valid_ann(Annotation(c, cx, cy, bw, bh, rot, kind))
            elif ("polygonlabels" in val or "points" in val or rtype == "polygonlabels") and isinstance(val.get("points"), list):
                pairs = _parse_point_pairs(val["points"])
                if pairs and len(pairs) >= 3 and eff_w > 0 and eff_h > 0:
                    pts = np.array([[px / 100.0 * eff_w, py / 100.0 * eff_h] for px, py in pairs], dtype=np.float64)
                    ann = _from_corners_checked(c, pts, OBB)
            if ann is not None:
                ent.anns.append(ann)

    return _DatasetParseResult(entries=entries) if matched_any else None


def _via_class(ra: Any, resolve_class) -> int:
    if isinstance(ra, dict):
        for k in ("label", "class", "name", "category", "type", "object"):
            v = ra.get(k)
            if isinstance(v, str) and v.strip():
                return resolve_class(v.strip())
            if isinstance(v, dict):
                for sk in ("name", "label"):
                    sv = v.get(sk)
                    if isinstance(sv, str) and sv.strip():
                        return resolve_class(sv.strip())
        for v in ra.values():
            if isinstance(v, str) and v.strip():
                return resolve_class(v.strip())
    return resolve_class(0)


def _parse_via_dataset(data: dict, lookup: _ImageLookup, resolve_class) -> _DatasetParseResult | None:
    meta = data.get("_via_img_metadata") if isinstance(data.get("_via_img_metadata"), dict) else data
    entries: dict[str, _DatasetEntry] = {}
    matched_any = False
    for v in meta.values():
        if not isinstance(v, dict) or not isinstance(v.get("filename"), str) or "regions" not in v:
            continue
        matched = lookup.match(v["filename"])
        if matched is None:
            continue
        matched_any = True
        ent = entries.setdefault(matched, _DatasetEntry(recognized_empty=True))
        regs = v["regions"]
        reg_list = list(regs.values()) if isinstance(regs, dict) else (regs if isinstance(regs, list) else [])
        for reg in reg_list:
            if not isinstance(reg, dict):
                continue
            sa = reg.get("shape_attributes") or {}
            ra = reg.get("region_attributes") or {}
            if not isinstance(sa, dict):
                continue
            c = _via_class(ra, resolve_class)
            sname = str(sa.get("name") or "").lower()
            ann: Annotation | None = None
            if sname == "rect" or all(k in sa for k in ("x", "y", "width", "height")):
                x, y = _json_num(sa.get("x")), _json_num(sa.get("y"))
                bw, bh = _json_num(sa.get("width")), _json_num(sa.get("height"))
                if None not in (x, y, bw, bh):
                    ann = _valid_ann(Annotation(c, x + bw / 2.0, y + bh / 2.0, bw, bh, 0.0, BBOX))
            elif sname in ("polygon", "polyline") or ("all_points_x" in sa and "all_points_y" in sa):
                xs, ys = sa.get("all_points_x"), sa.get("all_points_y")
                if isinstance(xs, list) and isinstance(ys, list) and len(xs) >= 3 and len(xs) == len(ys):
                    pxs = [_json_num(p) for p in xs]
                    pys = [_json_num(p) for p in ys]
                    if all(p is not None for p in pxs) and all(p is not None for p in pys):
                        pts = np.array(list(zip(pxs, pys)), dtype=np.float64)
                        ann = _from_corners_checked(c, pts, OBB)
            elif sname == "circle" or all(k in sa for k in ("cx", "cy", "r")):
                cx, cy, r = _json_num(sa.get("cx")), _json_num(sa.get("cy")), _json_num(sa.get("r"))
                if None not in (cx, cy, r):
                    ann = _valid_ann(Annotation(c, cx, cy, 2.0 * r, 2.0 * r, 0.0, BBOX))
            if ann is not None:
                ent.anns.append(ann)
    return _DatasetParseResult(entries=entries) if matched_any else None


def _parse_dataset_json_obj(
    data: Any,
    lookup: _ImageLookup,
    get_size,
    resolve_class,
    allow_single_labelme: bool = True,
) -> _DatasetParseResult | None:
    if isinstance(data, dict):
        coco = _parse_coco_dataset(data, lookup, get_size, resolve_class)
        if coco is not None:
            return coco
        via = _parse_via_dataset(data, lookup, resolve_class)
        if via is not None:
            return via
        if allow_single_labelme and isinstance(data.get("shapes"), list) and isinstance(data.get("imagePath"), str):
            matched = lookup.match(data["imagePath"])
            if matched is not None:
                anns = _parse_labelme_shapes(data["shapes"], resolve_class)
                return _DatasetParseResult(
                    entries={matched: _DatasetEntry(anns=anns, recognized_empty=not anns)}
                )
        # Image-filename map: { "a.png": [...], "b.png": {"annotations": [...]} }
        entries: dict[str, _DatasetEntry] = {}
        matched_any = False
        for k, val in data.items():
            matched = lookup.match(k)
            if matched is None:
                continue
            iw, ih = get_size(matched)
            if isinstance(val, list):
                matched_any = True
                ent = entries.setdefault(matched, _DatasetEntry(recognized_empty=not val))
                for it in val:
                    if isinstance(it, dict):
                        ann = _parse_generic_item(it, iw, ih, resolve_class)
                        if ann is not None:
                            ent.anns.append(ann)
            elif isinstance(val, dict):
                jres = _parse_per_image_json_obj(val, iw, ih, resolve_class)
                if jres.anns or jres.recognized_empty:
                    matched_any = True
                    ent = entries.setdefault(matched, _DatasetEntry(recognized_empty=jres.recognized_empty and not jres.anns))
                    ent.anns.extend(jres.anns)
        return _DatasetParseResult(entries=entries) if matched_any else None

    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        cml = _parse_createml_dataset(data, lookup, get_size, resolve_class)
        if cml is not None:
            return cml
        ls = _parse_label_studio_dataset(data, lookup, get_size, resolve_class)
        if ls is not None:
            return ls
    return None


# --------------------------------------------------------------------------- Directory scanning & public API
@dataclass
class _LabelDirIndex:
    txt_by_lower: dict[str, Path]
    json_by_lower: dict[str, Path]
    lookup: _ImageLookup
    per_txt: dict[str, Path]
    per_json: dict[str, tuple[Path, bool]]  # (path, matched_by_stem_only)
    extra_jsons: list[Path]


def _scan_label_dir(label_dir: Path, images: list[str]) -> _LabelDirIndex:
    txt_by_lower: dict[str, Path] = {}
    json_by_lower: dict[str, Path] = {}
    try:
        children = sorted(label_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        children = []
    for p in children:
        if not p.is_file():
            continue
        low = p.name.lower()
        ext = p.suffix.lower()
        if ext == ".txt" and low not in RESERVED_TXT:
            txt_by_lower[low] = p
        elif ext == ".json" and low not in RESERVED_JSON:
            json_by_lower[low] = p

    lookup = _ImageLookup(images)
    per_txt: dict[str, Path] = {}
    per_json: dict[str, tuple[Path, bool]] = {}
    matched_json_paths: set[Path] = set()

    for name in images:
        stem = Path(name).stem
        t_exact = txt_by_lower.get(f"{name}.txt".lower())
        if t_exact is not None:
            per_txt[name] = t_exact
        else:
            t_stem = txt_by_lower.get(f"{stem}.txt".lower())
            if t_stem is not None:
                per_txt[name] = t_stem

        j_exact = json_by_lower.get(f"{name}.json".lower())
        if j_exact is not None:
            per_json[name] = (j_exact, False)
            matched_json_paths.add(j_exact)
        else:
            j_stem = json_by_lower.get(f"{stem}.json".lower())
            if j_stem is not None:
                per_json[name] = (j_stem, True)
                matched_json_paths.add(j_stem)

    # Include ALL .json files in dataset check (handles train.json COCO even if train.png exists),
    # while skipping single-image LabelMe matching for files already assigned to per_json.
    extra_jsons = list(json_by_lower.values())
    return _LabelDirIndex(
        txt_by_lower=txt_by_lower,
        json_by_lower=json_by_lower,
        lookup=lookup,
        per_txt=per_txt,
        per_json=per_json,
        extra_jsons=extra_jsons,
    )


def _get_image_size(project, name: str, dims_cache: dict[str, tuple[int, int]],
                    hint_w: int = 0, hint_h: int = 0) -> tuple[int, int]:
    ia = project.annotations.get(name)
    if ia is not None and ia.width and ia.height:
        return ia.width, ia.height
    if name in dims_cache:
        return dims_cache[name]
    img = imageio.imread(project.image_path(name))
    if img is not None:
        h, w = img.shape[:2]
        dims_cache[name] = (w, h)
        return w, h
    if hint_w > 0 and hint_h > 0:
        return hint_w, hint_h
    return 0, 0


def _collect_dataset_entries(
    index: _LabelDirIndex,
    project,
    dims_cache: dict[str, tuple[int, int]],
    resolve_class,
    json_cache: dict[Path, Any] | None = None,
) -> dict[str, _DatasetEntry]:
    merged: dict[str, _DatasetEntry] = {}
    matched_per_json_paths = {p for p, _ in index.per_json.values()}
    for jp in index.extra_jsons:
        if json_cache is not None and jp in json_cache:
            data = json_cache[jp]
        else:
            try:
                data = json.loads(_strip_bom(jp.read_text(encoding="utf-8", errors="ignore")))
            except (OSError, ValueError):
                data = None
            if json_cache is not None:
                json_cache[jp] = data
        if data is None:
            continue
        allow_lm = jp not in matched_per_json_paths
        res = _parse_dataset_json_obj(
            data,
            index.lookup,
            lambda nm: _get_image_size(project, nm, dims_cache),
            resolve_class,
            allow_single_labelme=allow_lm,
        )
        if res is None:
            continue
        for img_name, ent in res.entries.items():
            cur = merged.setdefault(img_name, _DatasetEntry())
            if ent.anns:
                cur.anns.extend(ent.anns)
            if ent.recognized_empty:
                cur.recognized_empty = True
    return merged


def _eval_per_image_json(
    jp: Path,
    by_stem_only: bool,
    name: str,
    index: _LabelDirIndex,
    project,
    dims_cache: dict[str, tuple[int, int]],
    resolve_class,
    json_cache: dict[Path, Any] | None = None,
) -> _JsonParseResult | None:
    if json_cache is not None and jp in json_cache:
        data = json_cache[jp]
    else:
        try:
            data = json.loads(_strip_bom(jp.read_text(encoding="utf-8", errors="ignore")))
        except (OSError, ValueError):
            data = None
        if json_cache is not None:
            json_cache[jp] = data
    if data is None or _is_dataset_json_obj(data):
        return None
    if isinstance(data, dict) and isinstance(data.get("imagePath"), str):
        matched_ip = index.lookup.match(data["imagePath"])
        if matched_ip is not None and matched_ip != name and by_stem_only:
            return None
    w, h = 0, 0
    if _json_needs_image_size(data):
        hint_w, hint_h = _size_hints_from_dict(data) if isinstance(data, dict) else (0, 0)
        w, h = _get_image_size(project, name, dims_cache, hint_w, hint_h)
    return _parse_per_image_json_obj(data, w, h, resolve_class)


def _detect_folder_labels_detail(project, label_dir: str | Path) -> tuple[str | None, bool]:
    """Return ``(adapted_format, all_sources_are_dota)``."""
    label_dir = Path(label_dir)
    index = _scan_label_dir(label_dir, project.images)
    dims_cache: dict[str, tuple[int, int]] = {}
    json_cache: dict[Path, Any] = {}
    dummy = lambda _: 0

    dataset_entries = _collect_dataset_entries(index, project, dims_cache, dummy, json_cache=json_cache)

    has_boxes = False
    has_recognized_empty = False
    has_yolo_obb = False
    has_dota = False
    has_other = False
    has_json = False

    for name in project.images:
        tf = index.per_txt.get(name)
        if tf is not None:
            try:
                raw = tf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                raw = ""
            w, h = _get_image_size(project, name, dims_cache)
            if w > 0 and h > 0:
                tres = _parse_txt_content(raw, w, h, dummy)
                if tres.anns:
                    has_boxes = True
                    if "yolo_obb" in tres.tags:
                        has_yolo_obb = True
                    if "dota" in tres.tags:
                        has_dota = True
                    if "other" in tres.tags:
                        has_other = True
                    continue
                if tres.recognized_empty:
                    has_recognized_empty = True
                    if tres.saw_dota_header:
                        has_dota = True

        jf_info = index.per_json.get(name)
        if jf_info is not None:
            jp, by_stem_only = jf_info
            jres = _eval_per_image_json(jp, by_stem_only, name, index, project, dims_cache, dummy, json_cache=json_cache)
            if jres is not None:
                if jres.anns:
                    has_boxes = True
                    has_json = True
                    continue
                if jres.recognized_empty:
                    has_recognized_empty = True
                    has_json = True

        dent = dataset_entries.get(name)
        if dent is not None:
            if dent.anns:
                has_boxes = True
                has_json = True
            elif dent.recognized_empty:
                has_recognized_empty = True
                has_json = True

    if not has_boxes and not has_recognized_empty:
        return None, False
    if has_yolo_obb and not has_dota and not has_other and not has_json:
        return "yolo_obb", False
    pure_dota = has_dota and not has_yolo_obb and not has_other and not has_json
    return "dota", pure_dota


def detect_folder_labels(project, label_dir: str | Path) -> str | None:
    """Detect whether ``label_dir`` contains valid .txt / .json annotations for ``project``.

    Returns ``"yolo_obb"`` if every non-empty source is pure YOLO-OBB (9 or 10 tokens),
    ``"dota"`` if any other valid/adapted annotation or recognized empty label file is found,
    or ``None`` if no valid annotations or recognized empty label files exist.
    """
    return _detect_folder_labels_detail(project, label_dir)[0]


def _make_class_resolver(project, names: list[str] | None):
    def resolve_class(key):
        if isinstance(key, str):
            return project.class_index(key, create=True)
        if names:
            name = names[key] if 0 <= key < len(names) else f"class_{key}"
            return project.class_index(str(name), create=True)
        while key >= len(project.classes):
            project.add_class(f"class_{len(project.classes)}")
        return key
    return resolve_class


def _import_from_dir(
    project,
    label_dir: Path,
    target_images: list[str],
    overwrite: bool,
    allow_empty: bool,
) -> tuple[int, int]:
    names = _read_names(label_dir)
    resolve_class = _make_class_resolver(project, names)
    index = _scan_label_dir(label_dir, project.images)
    dims_cache: dict[str, tuple[int, int]] = {}
    json_cache: dict[Path, Any] = {}

    dataset_entries = _collect_dataset_entries(
        index, project, dims_cache, resolve_class, json_cache=json_cache,
    )

    updated = boxes = 0
    for name in target_images:
        chosen_anns: list[Annotation] | None = None
        is_empty_negative = False

        # 1. Per-image .txt
        tf = index.per_txt.get(name)
        if tf is not None:
            ia_existing = project.annotations.get(name)
            w, h = _get_image_size(project, name, dims_cache)
            if w > 0 and h > 0:
                try:
                    raw = tf.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    raw = ""
                tres = _parse_txt_content(raw, w, h, resolve_class)
                if tres.anns:
                    chosen_anns = tres.anns
                elif tres.recognized_empty:
                    is_empty_negative = True
            elif ia_existing is None:
                # Image unreadable on disk -> skip just like original importer
                continue

        # 2. Per-image .json (when .txt had no boxes)
        if chosen_anns is None:
            jf_info = index.per_json.get(name)
            if jf_info is not None:
                jp, by_stem_only = jf_info
                jres = _eval_per_image_json(
                    jp, by_stem_only, name, index, project, dims_cache, resolve_class, json_cache=json_cache,
                )
                if jres is not None:
                    if jres.anns:
                        chosen_anns = jres.anns
                    elif jres.recognized_empty:
                        is_empty_negative = True

        # 3. Dataset-level .json entry
        if chosen_anns is None:
            dent = dataset_entries.get(name)
            if dent is not None:
                if dent.anns:
                    chosen_anns = dent.anns
                elif dent.recognized_empty:
                    is_empty_negative = True

        if chosen_anns is None:
            if not (allow_empty and is_empty_negative):
                continue
            chosen_anns = []

        w, h = _get_image_size(project, name, dims_cache)
        if w <= 0 or h <= 0:
            continue

        ia = project.get(name)
        ia.width, ia.height = w, h
        ia.annotations = list(chosen_anns) if overwrite else ia.annotations + list(chosen_anns)
        project.save_annotations(name, keep_empty=True)
        updated += 1
        boxes += len(chosen_anns)

    return updated, boxes


def import_labels(project, label_dir: str | Path, overwrite: bool = True) -> tuple[int, int]:
    """Import all matching .txt and .json annotations from ``label_dir``.

    Returns (images_updated, boxes_imported).
    """
    label_dir = Path(label_dir)

    # Remember where labels came from so future edits overwrite them in-place
    try:
        rel = label_dir.resolve().relative_to(project.root.resolve()).as_posix()
        project.settings["label_dir"] = "" if rel == "." else rel
    except ValueError:
        project.settings["label_dir"] = str(label_dir.resolve())

    detected_fmt, pure_dota = _detect_folder_labels_detail(project, label_dir)
    if detected_fmt == "yolo_obb":
        project.settings["label_format"] = "yolo_obb"
    elif detected_fmt == "dota" and ("label_format" not in project.settings or pure_dota):
        project.settings["label_format"] = "dota"

    updated, boxes = _import_from_dir(
        project, label_dir, project.images, overwrite=overwrite, allow_empty=True,
    )
    project.save_meta()
    return updated, boxes


def import_missing_labels(project, label_dir: str | Path, missing_images: list[str]) -> tuple[int, int]:
    """Import non-empty .txt / .json annotations only for images lacking saved RotaLabel annotations."""
    if not missing_images:
        return 0, 0
    label_dir = Path(label_dir)
    updated, boxes = _import_from_dir(
        project, label_dir, missing_images, overwrite=True, allow_empty=False,
    )
    if updated:
        project.save_meta()
    return updated, boxes
