//! Import and adapt annotation files (`.txt` and `.json`) into a RotaLabel project.
//!
//! Supported `.txt` formats (detected per line; whitespace- or comma-separated):
//!   - YOLO BBox (`cls cx cy w h` normalized, or pixel `xywh` / `xyxy`)
//!   - YOLO BBox + conf (6 tokens) / OBB (6 tokens: `cls cx cy w h angle`)
//!   - YOLO-OBB (`cls x1 y1 ... x4 y4` normalized, 9 or 10 tokens with conf)
//!   - YOLO-Seg polygons (odd >= 7 tokens: `cls x1 y1 ... xn yn`)
//!   - DOTA (8 corners + class name [+ difficult/conf], optional `imagesource`/`gsd` headers)
//!   - Text-class + 4/5/8 coords, 4/8 coords without class, KITTI (>= 15 tokens)
//!
//! Supported `.json` formats (per-image and dataset-level):
//!   - RotaLabel native annotations JSON
//!   - LabelMe / X-AnyLabeling / AnyLabeling
//!   - COCO / COCO-OBB / Roboflow COCO / MMRotate COCO
//!   - CreateML / Apple Vision
//!   - Label Studio
//!   - VGG Image Annotator (VIA)
//!   - Supervisely
//!   - Generic / custom / Roboflow inference JSON

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::geometry;
use crate::imageio;
use crate::model::{Annotation, BoxKind};
use crate::project_io::{clean_path, Project, DOTA, YOLO_OBB};

const RESERVED_TXT: &[&str] = &["classes.txt", "predefined_classes.txt", "obj.names", "readme.txt"];
const RESERVED_JSON: &[&str] = &["project.json", "version.json"];
const GENERIC_LIST_KEYS: &[&str] = &[
    "annotations",
    "objects",
    "boxes",
    "bboxes",
    "detections",
    "predictions",
    "labels",
    "regions",
    "shapes",
    "items",
];

pub enum ClassKey<'a> {
    Id(usize),
    Name(&'a str),
}

fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

fn parse_num(s: &str) -> Option<f64> {
    let v = s.parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

fn json_num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Value::String(s) => parse_num(s.trim()),
        _ => None,
    }
}

fn int_id(s: &str) -> Option<usize> {
    let v = parse_num(s)?;
    if v >= 0.0 && (v - v.round()).abs() < 1e-6 && v <= 1e9 {
        Some(v.round() as usize)
    } else {
        None
    }
}

fn all_in_unit(vals: &[f64]) -> bool {
    vals.iter().all(|&v| (-0.5..=1.5).contains(&v))
}

fn any_frac(vals: &[f64]) -> bool {
    vals.iter().any(|&v| (v - v.round()).abs() > 1e-6)
}

fn valid_ann(ann: Annotation) -> Option<Annotation> {
    if !(ann.cx.is_finite()
        && ann.cy.is_finite()
        && ann.w.is_finite()
        && ann.h.is_finite()
        && ann.angle.is_finite())
    {
        return None;
    }
    if ann.w <= 1e-6 || ann.h <= 1e-6 {
        return None;
    }
    let angle = if ann.kind == BoxKind::Obb {
        geometry::normalize_angle(ann.angle)
    } else {
        0.0
    };
    Some(Annotation::new(ann.cls, ann.cx, ann.cy, ann.w, ann.h, angle, ann.kind))
}

fn is_axis_aligned_rect(pts: &[[f64; 2]]) -> bool {
    if pts.len() != 4 {
        return false;
    }
    let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
    xs.sort_by(|a, b| a.total_cmp(b));
    ys.sort_by(|a, b| a.total_cmp(b));
    (xs[0] - xs[1]).abs() <= 1e-2
        && (xs[2] - xs[3]).abs() <= 1e-2
        && (ys[0] - ys[1]).abs() <= 1e-2
        && (ys[2] - ys[3]).abs() <= 1e-2
        && (xs[2] - xs[0]) > 1e-6
        && (ys[2] - ys[0]) > 1e-6
}

fn from_corners_checked(cls: usize, pts: &[[f64; 2]], kind: BoxKind) -> Option<Annotation> {
    if kind == BoxKind::Obb && pts.len() < 3 {
        return None;
    }
    valid_ann(Annotation::from_corners(cls, pts, kind))
}

pub fn read_names(label_dir: &Path) -> Option<Vec<String>> {
    let mut txt_cands = vec![label_dir.join("classes.txt")];
    if let Some(p) = label_dir.parent() {
        txt_cands.push(p.join("classes.txt"));
    }
    for cand in txt_cands {
        if cand.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&cand) {
                let names: Vec<String> = strip_bom(&raw)
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                return Some(names);
            }
        }
    }

    let mut yaml_cands = vec![label_dir.join("data.yaml")];
    if let Some(p) = label_dir.parent() {
        yaml_cands.push(p.join("data.yaml"));
        if let Some(pp) = p.parent() {
            yaml_cands.push(pp.join("data.yaml"));
        }
    }
    for cand in yaml_cands {
        if cand.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&cand) {
                if let Ok(val) = serde_yaml::from_str::<serde_yaml::Value>(strip_bom(&raw)) {
                    if let Some(names) = val.get("names") {
                        match names {
                            serde_yaml::Value::Mapping(map) => {
                                let mut entries: Vec<(i64, String, String)> = map
                                    .iter()
                                    .filter_map(|(k, v)| {
                                        let ks = match k {
                                            serde_yaml::Value::Number(n) => {
                                                return Some((
                                                    n.as_i64().unwrap_or(0),
                                                    String::new(),
                                                    yaml_val_to_string(v),
                                                ));
                                            }
                                            serde_yaml::Value::String(s) => s.clone(),
                                            _ => return None,
                                        };
                                        let ki = ks.parse::<i64>().unwrap_or(i64::MAX);
                                        Some((ki, ks, yaml_val_to_string(v)))
                                    })
                                    .collect();
                                entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                                return Some(entries.into_iter().map(|e| e.2).collect());
                            }
                            serde_yaml::Value::Sequence(seq) => {
                                return Some(seq.iter().map(yaml_val_to_string).collect());
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    for fname in ["predefined_classes.txt", "obj.names"] {
        let mut cands = vec![label_dir.join(fname)];
        if let Some(p) = label_dir.parent() {
            cands.push(p.join(fname));
        }
        for cand in cands {
            if cand.is_file() {
                if let Ok(raw) = std::fs::read_to_string(&cand) {
                    let names: Vec<String> = strip_bom(&raw)
                        .lines()
                        .map(|l| l.trim().to_string())
                        .filter(|l| !l.is_empty())
                        .collect();
                    if !names.is_empty() {
                        return Some(names);
                    }
                }
            }
        }
    }
    None
}

fn yaml_val_to_string(v: &serde_yaml::Value) -> String {
    match v {
        serde_yaml::Value::String(s) => s.clone(),
        serde_yaml::Value::Number(n) => n.to_string(),
        serde_yaml::Value::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

// --------------------------------------------------------------------------- .txt parsing
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LineTag {
    YoloObb,
    Dota,
    Other,
}

fn tokenize_txt_line(line: &str) -> Vec<String> {
    let comma_count = line.bytes().filter(|&b| b == b',').count();
    if comma_count >= 3 {
        let mut parts: Vec<String> = line.split(',').map(|p| p.trim().to_string()).collect();
        if parts.last().map(|s| s.is_empty()).unwrap_or(false) {
            parts.pop();
        }
        parts.into_iter().filter(|s| !s.is_empty()).collect()
    } else {
        line.split_whitespace().map(|s| s.to_string()).collect()
    }
}

fn parse_txt_line<F>(
    t: &[String],
    width: u32,
    height: u32,
    resolve_class: &mut F,
) -> Option<(Annotation, LineTag)>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let n = t.len();
    if n == 0 {
        return None;
    }
    let fw = width as f64;
    let fh = height as f64;
    let nums: Vec<Option<f64>> = t.iter().map(|s| parse_num(s)).collect();

    // 1. DOTA with textual class: >= 9 tokens, first 8 numeric, token[8] not numeric
    if n >= 9 && nums[..8].iter().all(|v| v.is_some()) && nums[8].is_none() {
        let vals8: Vec<f64> = nums[..8].iter().map(|v| v.unwrap()).collect();
        let unit8 = vals8.iter().all(|&v| (-0.25..=1.25).contains(&v));
        let scale = unit8 && width > 10 && height > 10 && any_frac(&vals8);
        let mut pts = [[0.0; 2]; 4];
        for i in 0..4 {
            pts[i][0] = vals8[i * 2] * if scale { fw } else { 1.0 };
            pts[i][1] = vals8[1 + i * 2] * if scale { fh } else { 1.0 };
        }
        let cname = if n == 9 {
            t[8].clone()
        } else if nums[n - 1].is_some() {
            t[8..n - 1].join("_")
        } else {
            t[8..].join("_")
        };
        let c = resolve_class(ClassKey::Name(&cname));
        let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
        return Some((ann, LineTag::Dota));
    }

    let all_numeric = nums.iter().all(|v| v.is_some());

    // 2. All-numeric 9 tokens
    if n == 9 && all_numeric {
        let vals: Vec<f64> = nums.iter().map(|v| v.unwrap()).collect();
        let id0 = int_id(&t[0]);
        let id8 = int_id(&t[8]);
        if let Some(id) = id0 {
            if all_in_unit(&vals[1..9]) {
                let c = resolve_class(ClassKey::Id(id));
                let mut pts = [[0.0; 2]; 4];
                for i in 0..4 {
                    pts[i][0] = vals[1 + i * 2] * fw;
                    pts[i][1] = vals[2 + i * 2] * fh;
                }
                let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
                return Some((ann, LineTag::YoloObb));
            }
        }
        if let Some(id) = id8 {
            if id0.is_none()
                || (vals[0] > 10.0 && vals[8] <= 10.0)
                || (vals[8] < 10.0 && t[0].contains('.'))
            {
                let c = resolve_class(ClassKey::Id(id));
                let mut pts = [[0.0; 2]; 4];
                for i in 0..4 {
                    pts[i][0] = vals[i * 2];
                    pts[i][1] = vals[1 + i * 2];
                }
                let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
                return Some((ann, LineTag::Dota));
            }
        }
        if let Some(id) = id0 {
            let c = resolve_class(ClassKey::Id(id));
            let mut pts = [[0.0; 2]; 4];
            for i in 0..4 {
                pts[i][0] = vals[1 + i * 2];
                pts[i][1] = vals[2 + i * 2];
            }
            let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
            return Some((ann, LineTag::Other));
        }
        return None;
    }

    // 3. All-numeric 10 tokens
    if n == 10 && all_numeric {
        let vals: Vec<f64> = nums.iter().map(|v| v.unwrap()).collect();
        let id0 = int_id(&t[0]);
        let id8 = int_id(&t[8]);
        if let Some(id) = id0 {
            if all_in_unit(&vals[1..9]) && (0.0..=1.0).contains(&vals[9]) {
                let c = resolve_class(ClassKey::Id(id));
                let mut pts = [[0.0; 2]; 4];
                for i in 0..4 {
                    pts[i][0] = vals[1 + i * 2] * fw;
                    pts[i][1] = vals[2 + i * 2] * fh;
                }
                let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
                return Some((ann, LineTag::YoloObb));
            }
        }
        if let Some(id) = id8 {
            if t[9] == "0" || t[9] == "1" {
                let c = resolve_class(ClassKey::Id(id));
                let mut pts = [[0.0; 2]; 4];
                for i in 0..4 {
                    pts[i][0] = vals[i * 2];
                    pts[i][1] = vals[1 + i * 2];
                }
                let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
                return Some((ann, LineTag::Dota));
            }
        }
        if let Some(id) = id0 {
            if (0.0..=1.0).contains(&vals[9]) {
                let c = resolve_class(ClassKey::Id(id));
                let mut pts = [[0.0; 2]; 4];
                for i in 0..4 {
                    pts[i][0] = vals[1 + i * 2];
                    pts[i][1] = vals[2 + i * 2];
                }
                let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
                return Some((ann, LineTag::Other));
            }
        }
        return None;
    }

    // 4. Text class + 8 corners
    if (n == 9 || n == 10)
        && nums[0].is_none()
        && nums[1..9].iter().all(|v| v.is_some())
        && (n == 9 || nums[9].is_some())
    {
        let coords: Vec<f64> = nums[1..9].iter().map(|v| v.unwrap()).collect();
        let scale = all_in_unit(&coords) && width > 10 && height > 10;
        let mut pts = [[0.0; 2]; 4];
        for i in 0..4 {
            pts[i][0] = coords[i * 2] * if scale { fw } else { 1.0 };
            pts[i][1] = coords[1 + i * 2] * if scale { fh } else { 1.0 };
        }
        let c = resolve_class(ClassKey::Name(&t[0]));
        let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
        return Some((ann, LineTag::Other));
    }

    // 5. All-numeric 8 tokens (4 corners, no class)
    if n == 8 && all_numeric {
        let coords: Vec<f64> = nums.iter().map(|v| v.unwrap()).collect();
        let scale = all_in_unit(&coords) && width > 10 && height > 10;
        let mut pts = [[0.0; 2]; 4];
        for i in 0..4 {
            pts[i][0] = coords[i * 2] * if scale { fw } else { 1.0 };
            pts[i][1] = coords[1 + i * 2] * if scale { fh } else { 1.0 };
        }
        let c = resolve_class(ClassKey::Id(0));
        let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
        return Some((ann, LineTag::Other));
    }

    // 6. All-numeric 5 tokens (YOLO BBox)
    if n == 5 && all_numeric {
        let id0 = int_id(&t[0])?;
        let vals: Vec<f64> = nums[1..5].iter().map(|v| v.unwrap()).collect();
        let (v1, v2, v3, v4) = (vals[0], vals[1], vals[2], vals[3]);
        let c = resolve_class(ClassKey::Id(id0));
        let ann = if all_in_unit(&vals) {
            valid_ann(Annotation::new(c, v1 * fw, v2 * fh, v3 * fw, v4 * fh, 0.0, BoxKind::Bbox))?
        } else if v3 > v1 && v4 > v2 && (v1 + v3 / 2.0 > fw * 1.05 || v2 + v4 / 2.0 > fh * 1.05) {
            valid_ann(Annotation::new(
                c,
                (v1 + v3) / 2.0,
                (v2 + v4) / 2.0,
                v3 - v1,
                v4 - v2,
                0.0,
                BoxKind::Bbox,
            ))?
        } else {
            valid_ann(Annotation::new(c, v1, v2, v3, v4, 0.0, BoxKind::Bbox))?
        };
        return Some((ann, LineTag::Other));
    }

    // 7. All-numeric 6 tokens (YOLO BBox + conf, or OBB cls cx cy w h angle)
    if n == 6 && all_numeric {
        let id0 = int_id(&t[0])?;
        let vals: Vec<f64> = nums[1..6].iter().map(|v| v.unwrap()).collect();
        let (v1, v2, v3, v4, v5) = (vals[0], vals[1], vals[2], vals[3], vals[4]);
        let c = resolve_class(ClassKey::Id(id0));
        let ann = if all_in_unit(&vals[..4]) && (0.0..=1.0).contains(&v5) {
            valid_ann(Annotation::new(c, v1 * fw, v2 * fh, v3 * fw, v4 * fh, 0.0, BoxKind::Bbox))?
        } else if all_in_unit(&vals[..4]) {
            valid_ann(Annotation::new(c, v1 * fw, v2 * fh, v3 * fw, v4 * fh, v5, BoxKind::Obb))?
        } else {
            valid_ann(Annotation::new(c, v1, v2, v3, v4, v5, BoxKind::Obb))?
        };
        return Some((ann, LineTag::Other));
    }

    // 8. All-numeric YOLO-Seg polygon (odd >= 7, len != 9)
    if n >= 7 && n % 2 == 1 && n != 9 && all_numeric {
        let id0 = int_id(&t[0])?;
        let coords: Vec<f64> = nums[1..].iter().map(|v| v.unwrap()).collect();
        let scale = all_in_unit(&coords) && width > 10 && height > 10;
        let pts: Vec<[f64; 2]> = coords
            .chunks_exact(2)
            .map(|p| [p[0] * if scale { fw } else { 1.0 }, p[1] * if scale { fh } else { 1.0 }])
            .collect();
        let c = resolve_class(ClassKey::Id(id0));
        let ann = from_corners_checked(c, &pts, BoxKind::Obb)?;
        return Some((ann, LineTag::Other));
    }

    // 9. KITTI format (>= 15 tokens)
    if n >= 15 && nums[0].is_none() && nums[1..15].iter().all(|v| v.is_some()) {
        let x1 = nums[4].unwrap();
        let y1 = nums[5].unwrap();
        let x2 = nums[6].unwrap();
        let y2 = nums[7].unwrap();
        if x2 > x1 && y2 > y1 {
            let c = resolve_class(ClassKey::Name(&t[0]));
            let ann = valid_ann(Annotation::new(
                c,
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
                x2 - x1,
                y2 - y1,
                0.0,
                BoxKind::Bbox,
            ))?;
            return Some((ann, LineTag::Other));
        }
        return None;
    }

    // 10a. Text class + 4 numbers or 4 numbers + Text class
    if n == 5
        && ((nums[0].is_none() && nums[1..5].iter().all(|v| v.is_some()))
            || (nums[4].is_none() && nums[0..4].iter().all(|v| v.is_some())))
    {
        let (cname, vals) = if nums[0].is_none() {
            (&t[0], &nums[1..5])
        } else {
            (&t[4], &nums[0..4])
        };
        let (n1, n2, n3, n4) = (
            vals[0].unwrap(),
            vals[1].unwrap(),
            vals[2].unwrap(),
            vals[3].unwrap(),
        );
        let c = resolve_class(ClassKey::Name(cname));
        let ann = if all_in_unit(&[n1, n2, n3, n4]) && width > 10 && height > 10 {
            valid_ann(Annotation::new(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BoxKind::Bbox))?
        } else if n3 > n1 && n4 > n2 {
            valid_ann(Annotation::new(
                c,
                (n1 + n3) / 2.0,
                (n2 + n4) / 2.0,
                n3 - n1,
                n4 - n2,
                0.0,
                BoxKind::Bbox,
            ))?
        } else {
            valid_ann(Annotation::new(
                c,
                n1 + n3 / 2.0,
                n2 + n4 / 2.0,
                n3,
                n4,
                0.0,
                BoxKind::Bbox,
            ))?
        };
        return Some((ann, LineTag::Other));
    }

    // 10b. Text class + 5 numbers
    if n == 6 && nums[0].is_none() && nums[1..6].iter().all(|v| v.is_some()) {
        let cname = &t[0];
        let (n1, n2, n3, n4, n5) = (
            nums[1].unwrap(),
            nums[2].unwrap(),
            nums[3].unwrap(),
            nums[4].unwrap(),
            nums[5].unwrap(),
        );
        let c = resolve_class(ClassKey::Name(cname));
        let max_box = [n2.abs(), n3.abs(), n4.abs(), n5.abs()]
            .into_iter()
            .fold(0.0_f64, f64::max);
        let ann = if (0.0..=1.0).contains(&n1) && max_box > 1.05 && n4 > n2 && n5 > n3 {
            valid_ann(Annotation::new(
                c,
                (n2 + n4) / 2.0,
                (n3 + n5) / 2.0,
                n4 - n2,
                n5 - n3,
                0.0,
                BoxKind::Bbox,
            ))?
        } else if all_in_unit(&[n1, n2, n3, n4]) && (0.0..=1.0).contains(&n5) && width > 10 && height > 10 {
            valid_ann(Annotation::new(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BoxKind::Bbox))?
        } else if all_in_unit(&[n1, n2, n3, n4]) && width > 10 && height > 10 {
            valid_ann(Annotation::new(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, n5, BoxKind::Obb))?
        } else {
            valid_ann(Annotation::new(c, n1, n2, n3, n4, n5, BoxKind::Obb))?
        };
        return Some((ann, LineTag::Other));
    }

    // 10c. 5 numbers + Text class
    if n == 6 && nums[5].is_none() && nums[0..5].iter().all(|v| v.is_some()) {
        let cname = &t[5];
        let (n1, n2, n3, n4, n5) = (
            nums[0].unwrap(),
            nums[1].unwrap(),
            nums[2].unwrap(),
            nums[3].unwrap(),
            nums[4].unwrap(),
        );
        let c = resolve_class(ClassKey::Name(cname));
        let ann = if all_in_unit(&[n1, n2, n3, n4]) && (0.0..=1.0).contains(&n5) && width > 10 && height > 10 {
            valid_ann(Annotation::new(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BoxKind::Bbox))?
        } else if all_in_unit(&[n1, n2, n3, n4]) && width > 10 && height > 10 {
            valid_ann(Annotation::new(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, n5, BoxKind::Obb))?
        } else {
            valid_ann(Annotation::new(c, n1, n2, n3, n4, n5, BoxKind::Obb))?
        };
        return Some((ann, LineTag::Other));
    }

    // 11. All-numeric 4 tokens (no class)
    if n == 4 && all_numeric {
        let (n1, n2, n3, n4) = (
            nums[0].unwrap(),
            nums[1].unwrap(),
            nums[2].unwrap(),
            nums[3].unwrap(),
        );
        let c = resolve_class(ClassKey::Id(0));
        let ann = if all_in_unit(&[n1, n2, n3, n4]) && width > 10 && height > 10 {
            valid_ann(Annotation::new(c, n1 * fw, n2 * fh, n3 * fw, n4 * fh, 0.0, BoxKind::Bbox))?
        } else if n3 > n1 && n4 > n2 {
            valid_ann(Annotation::new(
                c,
                (n1 + n3) / 2.0,
                (n2 + n4) / 2.0,
                n3 - n1,
                n4 - n2,
                0.0,
                BoxKind::Bbox,
            ))?
        } else {
            valid_ann(Annotation::new(
                c,
                n1 + n3 / 2.0,
                n2 + n4 / 2.0,
                n3,
                n4,
                0.0,
                BoxKind::Bbox,
            ))?
        };
        return Some((ann, LineTag::Other));
    }

    None
}

#[derive(Default)]
struct TxtParseResult {
    anns: Vec<Annotation>,
    has_yolo_obb: bool,
    has_dota: bool,
    has_other: bool,
    recognized_empty: bool,
    saw_dota_header: bool,
}

fn parse_txt_content<F>(
    raw: &str,
    width: u32,
    height: u32,
    resolve_class: &mut F,
) -> TxtParseResult
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let text = strip_bom(raw);
    let mut res = TxtParseResult::default();
    if text.trim().is_empty() {
        res.recognized_empty = true;
        return res;
    }

    let mut had_non_comment_line = false;
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("//") {
            continue;
        }
        let t = tokenize_txt_line(s);
        if t.is_empty() {
            continue;
        }
        let low0 = t[0].to_ascii_lowercase();
        if low0.starts_with("imagesource") || low0.starts_with("gsd") {
            res.saw_dota_header = true;
            continue;
        }
        had_non_comment_line = true;
        if let Some((ann, tag)) = parse_txt_line(&t, width, height, resolve_class) {
            res.anns.push(ann);
            match tag {
                LineTag::YoloObb => res.has_yolo_obb = true,
                LineTag::Dota => res.has_dota = true,
                LineTag::Other => res.has_other = true,
            }
        }
    }

    if res.saw_dota_header && res.anns.is_empty() && !had_non_comment_line {
        res.recognized_empty = true;
    }

    let trimmed = text.trim_start();
    if res.anns.is_empty() && (trimmed.starts_with('{') || trimmed.starts_with('[')) {
        if let Ok(val) = serde_json::from_str::<Value>(text) {
            let jres = parse_per_image_json_obj(&val, width, height, resolve_class);
            if !jres.anns.is_empty() || jres.recognized_empty {
                res.anns = jres.anns;
                if !res.anns.is_empty() {
                    res.has_other = true;
                }
                res.recognized_empty = res.recognized_empty || jres.recognized_empty;
            }
        }
    }

    res
}

pub fn detect_format(path: &Path) -> Option<&'static str> {
    let raw = std::fs::read_to_string(path).ok()?;
    let text = strip_bom(&raw);
    let mut tags = Vec::new();
    let mut saw_dota_header = false;
    let mut dummy = |_: ClassKey<'_>| 0usize;

    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("//") {
            continue;
        }
        let t = tokenize_txt_line(s);
        if t.is_empty() {
            continue;
        }
        let low0 = t[0].to_ascii_lowercase();
        if low0.starts_with("imagesource") || low0.starts_with("gsd") {
            saw_dota_header = true;
            continue;
        }
        let (_, tag) = parse_txt_line(&t, 1000, 1000, &mut dummy)?;
        tags.push(tag);
    }

    if tags.is_empty() {
        return saw_dota_header.then_some(DOTA);
    }
    if tags.iter().all(|&t| t == LineTag::YoloObb) {
        return Some(YOLO_OBB);
    }
    if tags.iter().all(|&t| t == LineTag::Dota) {
        return Some(DOTA);
    }
    None
}

pub fn parse_label_file<F>(
    path: &Path,
    width: u32,
    height: u32,
    mut resolve_class: F,
) -> Vec<Annotation>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    if is_json {
        if let Ok(val) = serde_json::from_str::<Value>(strip_bom(&raw)) {
            return parse_per_image_json_obj(&val, width, height, &mut resolve_class).anns;
        }
        return Vec::new();
    }
    parse_txt_content(&raw, width, height, &mut resolve_class).anns
}

// --------------------------------------------------------------------------- Image matching for JSON
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (h1, h2) {
                out.push(((a << 4) | b) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn strip_hash_prefix(base: &str) -> Option<&str> {
    let (first, after) = base.split_once('-')?;
    if first.len() < 6 || !first.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut rest = after;
    while let Some((seg, more)) = rest.split_once('-') {
        if seg.len() >= 4 && seg.bytes().all(|b| b.is_ascii_hexdigit()) && !more.is_empty() {
            rest = more;
        } else {
            break;
        }
    }
    (!rest.is_empty()).then_some(rest)
}

struct ImageLookup {
    exact: HashSet<String>,
    by_lower: HashMap<String, Vec<String>>,
    by_stem_lower: HashMap<String, Vec<String>>,
}

impl ImageLookup {
    fn new(images: &[String]) -> Self {
        let mut exact = HashSet::with_capacity(images.len());
        let mut by_lower: HashMap<String, Vec<String>> = HashMap::new();
        let mut by_stem_lower: HashMap<String, Vec<String>> = HashMap::new();
        for name in images {
            exact.insert(name.clone());
            by_lower
                .entry(name.to_ascii_lowercase())
                .or_default()
                .push(name.clone());
            let stem = Path::new(name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(name)
                .to_ascii_lowercase();
            by_stem_lower.entry(stem).or_default().push(name.clone());
        }
        Self {
            exact,
            by_lower,
            by_stem_lower,
        }
    }

    fn match_name(&self, raw_opt: Option<&str>) -> Option<String> {
        let s = raw_opt?.trim();
        if s.is_empty() {
            return None;
        }
        let mut candidates: Vec<String> = Vec::new();
        if let Some((base_part, q_part)) = s.split_once('?') {
            for param in q_part.split('&') {
                if let Some(dval) = param.strip_prefix("d=") {
                    if !dval.is_empty() {
                        candidates.push(dval.to_string());
                    }
                }
            }
            candidates.push(base_part.to_string());
        } else {
            candidates.push(s.to_string());
        }

        for cand in candidates {
            let decoded = percent_decode(&cand).replace('\\', "/");
            let base = decoded.rsplit('/').next().unwrap_or("").trim();
            if base.is_empty() {
                continue;
            }
            if self.exact.contains(base) {
                return Some(base.to_string());
            }
            if let Some(m) = self.by_lower.get(&base.to_ascii_lowercase()) {
                if m.len() == 1 {
                    return Some(m[0].clone());
                }
            }
            if let Some(stripped) = strip_hash_prefix(base) {
                if self.exact.contains(stripped) {
                    return Some(stripped.to_string());
                }
                if let Some(m) = self.by_lower.get(&stripped.to_ascii_lowercase()) {
                    if m.len() == 1 {
                        return Some(m[0].clone());
                    }
                }
                let st = Path::new(stripped)
                    .file_stem()
                    .and_then(|x| x.to_str())
                    .unwrap_or(stripped)
                    .to_ascii_lowercase();
                if let Some(m) = self.by_stem_lower.get(&st) {
                    if m.len() == 1 {
                        return Some(m[0].clone());
                    }
                }
            }
            let stem = Path::new(base)
                .file_stem()
                .and_then(|x| x.to_str())
                .unwrap_or(base)
                .to_ascii_lowercase();
            if let Some(m) = self.by_stem_lower.get(&stem) {
                if m.len() == 1 {
                    return Some(m[0].clone());
                }
            }
        }
        None
    }
}

// --------------------------------------------------------------------------- .json helpers
fn resolve_json_class(
    item: &serde_json::Map<String, Value>,
    resolve_class: &mut dyn FnMut(ClassKey<'_>) -> usize,
    cat_map: Option<&HashMap<String, String>>,
) -> usize {
    if let Some(cmap) = cat_map {
        for key in [
            "category_id",
            "categoryId",
            "class_id",
            "classId",
            "cls",
            "label_id",
            "labelId",
        ] {
            if let Some(v) = item.get(key) {
                if v.is_null() || v.is_boolean() {
                    continue;
                }
                let key_str = match v {
                    Value::String(s) => s.trim().to_string(),
                    Value::Number(n) => {
                        if let Some(u) = n.as_u64() {
                            u.to_string()
                        } else if let Some(f) = n.as_f64() {
                            if f >= 0.0 && (f - f.round()).abs() < 1e-6 {
                                (f.round() as u64).to_string()
                            } else {
                                n.to_string()
                            }
                        } else {
                            n.to_string()
                        }
                    }
                    _ => continue,
                };
                if let Some(cname) = cmap.get(&key_str) {
                    return resolve_class(ClassKey::Name(cname));
                }
            }
        }
    }

    for key in [
        "label",
        "class_name",
        "className",
        "classTitle",
        "category_name",
        "categoryName",
        "category",
        "class",
        "name",
        "title",
    ] {
        let Some(v) = item.get(key) else {
            continue;
        };
        if v.is_null() || v.is_boolean() {
            continue;
        }
        match v {
            Value::String(s) => {
                let st = s.trim();
                if !st.is_empty() {
                    return resolve_class(ClassKey::Name(st));
                }
            }
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    return resolve_class(ClassKey::Id(u as usize));
                }
                if let Some(f) = n.as_f64() {
                    if f >= 0.0 && (f - f.round()).abs() < 1e-6 {
                        return resolve_class(ClassKey::Id(f.round() as usize));
                    }
                }
            }
            Value::Object(map) => {
                for sub in ["name", "label", "title"] {
                    if let Some(Value::String(sv)) = map.get(sub) {
                        let st = sv.trim();
                        if !st.is_empty() {
                            return resolve_class(ClassKey::Name(st));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for key in [
        "cls",
        "class_id",
        "classId",
        "category_id",
        "categoryId",
        "label_id",
        "labelId",
    ] {
        let Some(v) = item.get(key) else {
            continue;
        };
        if v.is_null() || v.is_boolean() {
            continue;
        }
        match v {
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    return resolve_class(ClassKey::Id(u as usize));
                }
                if let Some(f) = n.as_f64() {
                    if f >= 0.0 && (f - f.round()).abs() < 1e-6 {
                        return resolve_class(ClassKey::Id(f.round() as usize));
                    }
                }
            }
            Value::String(s) => {
                let st = s.trim();
                if let Some(id) = int_id(st) {
                    return resolve_class(ClassKey::Id(id));
                }
                if !st.is_empty() {
                    return resolve_class(ClassKey::Name(st));
                }
            }
            _ => {}
        }
    }

    resolve_class(ClassKey::Id(0))
}

fn should_denormalize(
    coords: &[f64],
    w_val: Option<f64>,
    h_val: Option<f64>,
    width: u32,
    height: u32,
    explicit_norm: Option<bool>,
) -> bool {
    if let Some(flag) = explicit_norm {
        return flag && width > 0 && height > 0;
    }
    if width <= 10 || height <= 10 || coords.is_empty() {
        return false;
    }
    if !coords.iter().all(|&v| (0.0..=1.0).contains(&v)) {
        return false;
    }
    if !coords.iter().any(|&v| v > 0.0 && v < 1.0) {
        return false;
    }
    if w_val.map(|w| w > 1.0).unwrap_or(false) || h_val.map(|h| h > 1.0).unwrap_or(false) {
        return false;
    }
    true
}

fn parse_point_pairs(raw: &Value) -> Option<Vec<[f64; 2]>> {
    let arr = raw.as_array()?;
    if arr.is_empty() {
        return None;
    }
    if arr.iter().all(|v| v.is_number()) {
        if arr.len() >= 4 && arr.len() % 2 == 0 {
            let nums: Option<Vec<f64>> = arr.iter().map(json_num).collect();
            let nums = nums?;
            return Some(nums.chunks_exact(2).map(|c| [c[0], c[1]]).collect());
        }
        return None;
    }
    let mut pairs = Vec::with_capacity(arr.len());
    for p in arr {
        if let Some(pa) = p.as_array() {
            if pa.len() >= 2 {
                pairs.push([json_num(&pa[0])?, json_num(&pa[1])?]);
                continue;
            }
            return None;
        } else if let Some(obj) = p.as_object() {
            let x = obj.get("x").and_then(json_num)?;
            let y = obj.get("y").and_then(json_num)?;
            pairs.push([x, y]);
        } else {
            return None;
        }
    }
    (!pairs.is_empty()).then_some(pairs)
}

fn extract_polygons(raw: &Value) -> Vec<Vec<[f64; 2]>> {
    let mut polys = Vec::new();
    let Some(arr) = raw.as_array() else {
        return polys;
    };
    if arr.is_empty() {
        return polys;
    }
    if arr.iter().all(|v| v.is_number()) {
        if arr.len() >= 6 && arr.len() % 2 == 0 {
            if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                polys.push(nums.chunks_exact(2).map(|c| [c[0], c[1]]).collect());
            }
        }
        return polys;
    }
    if arr.len() >= 3
        && arr.iter().all(|p| {
            p.as_array()
                .map(|pa| pa.len() == 2 && json_num(&pa[0]).is_some() && json_num(&pa[1]).is_some())
                .unwrap_or(false)
        })
    {
        let pts: Vec<[f64; 2]> = arr
            .iter()
            .map(|p| {
                let pa = p.as_array().unwrap();
                [json_num(&pa[0]).unwrap(), json_num(&pa[1]).unwrap()]
            })
            .collect();
        polys.push(pts);
        return polys;
    }
    for sub in arr {
        if sub.is_object() {
            continue;
        }
        if let Some(sarr) = sub.as_array() {
            if sarr.len() >= 6
                && sarr.len() % 2 == 0
                && sarr.iter().all(|v| json_num(v).is_some())
            {
                let nums: Vec<f64> = sarr.iter().map(|v| json_num(v).unwrap()).collect();
                polys.push(nums.chunks_exact(2).map(|c| [c[0], c[1]]).collect());
            } else if let Some(pairs) = parse_point_pairs(sub) {
                if pairs.len() >= 3 {
                    polys.push(pairs);
                }
            }
        }
    }
    polys
}

fn best_polygon(polys: Vec<Vec<[f64; 2]>>) -> Option<Vec<[f64; 2]>> {
    polys
        .into_iter()
        .max_by(|a, b| geometry::polygon_area(a).total_cmp(&geometry::polygon_area(b)))
}

fn parse_generic_item(
    it: &serde_json::Map<String, Value>,
    width: u32,
    height: u32,
    resolve_class: &mut dyn FnMut(ClassKey<'_>) -> usize,
    in_predictions: bool,
) -> Option<Annotation> {
    let c = resolve_json_class(it, resolve_class, None);
    let explicit_norm = it.get("normalized").and_then(|v| v.as_bool());
    let kind_hint = it
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fw = width as f64;
    let fh = height as f64;

    // 1. rbox / rotated_box / rotated_bbox
    for rk in ["rbox", "rotated_box", "rotated_bbox"] {
        if let Some(rv) = it.get(rk) {
            if let Some(arr) = rv.as_array() {
                if arr.len() == 5 {
                    if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                        let (mut cx, mut cy, mut w, mut h, ang) =
                            (nums[0], nums[1], nums[2], nums[3], nums[4]);
                        if should_denormalize(
                            &[cx, cy, w, h],
                            Some(w),
                            Some(h),
                            width,
                            height,
                            explicit_norm,
                        ) {
                            cx *= fw;
                            cy *= fh;
                            w *= fw;
                            h *= fh;
                        }
                        let kind = if kind_hint == "bbox" && ang.abs() < 1e-6 {
                            BoxKind::Bbox
                        } else {
                            BoxKind::Obb
                        };
                        return valid_ann(Annotation::new(c, cx, cy, w, h, ang, kind));
                    }
                }
            } else if let Some(obj) = rv.as_object() {
                let cx = obj.get("cx").or_else(|| obj.get("x")).and_then(json_num);
                let cy = obj.get("cy").or_else(|| obj.get("y")).and_then(json_num);
                let w = obj.get("w").or_else(|| obj.get("width")).and_then(json_num);
                let h = obj.get("h").or_else(|| obj.get("height")).and_then(json_num);
                let ang = obj
                    .get("angle")
                    .or_else(|| obj.get("rotation"))
                    .and_then(json_num)
                    .unwrap_or(0.0);
                if let (Some(mut cx), Some(mut cy), Some(mut w), Some(mut h)) = (cx, cy, w, h) {
                    if should_denormalize(
                        &[cx, cy, w, h],
                        Some(w),
                        Some(h),
                        width,
                        height,
                        explicit_norm,
                    ) {
                        cx *= fw;
                        cy *= fh;
                        w *= fw;
                        h *= fh;
                    }
                    return valid_ann(Annotation::new(c, cx, cy, w, h, ang, BoxKind::Obb));
                }
            }
        }
    }

    // 2. obb
    if let Some(ov) = it.get("obb") {
        if let Some(arr) = ov.as_array() {
            if arr.len() == 5 && arr.iter().all(|v| json_num(v).is_some()) {
                let nums: Vec<f64> = arr.iter().map(|v| json_num(v).unwrap()).collect();
                let (mut cx, mut cy, mut w, mut h, ang) =
                    (nums[0], nums[1], nums[2], nums[3], nums[4]);
                if should_denormalize(
                    &[cx, cy, w, h],
                    Some(w),
                    Some(h),
                    width,
                    height,
                    explicit_norm,
                ) {
                    cx *= fw;
                    cy *= fh;
                    w *= fw;
                    h *= fh;
                }
                return valid_ann(Annotation::new(c, cx, cy, w, h, ang, BoxKind::Obb));
            }
            if arr.len() == 8 && arr.iter().all(|v| json_num(v).is_some()) {
                let coords: Vec<f64> = arr.iter().map(|v| json_num(v).unwrap()).collect();
                let scale = should_denormalize(&coords, None, None, width, height, explicit_norm);
                let mut pts = [[0.0; 2]; 4];
                for i in 0..4 {
                    pts[i][0] = coords[i * 2] * if scale { fw } else { 1.0 };
                    pts[i][1] = coords[1 + i * 2] * if scale { fh } else { 1.0 };
                }
                return from_corners_checked(c, &pts, BoxKind::Obb);
            }
            if let Some(mut pairs) = parse_point_pairs(ov) {
                if pairs.len() >= 3 {
                    let flat: Vec<f64> = pairs.iter().flat_map(|p| [p[0], p[1]]).collect();
                    if should_denormalize(&flat, None, None, width, height, explicit_norm) {
                        for p in &mut pairs {
                            p[0] *= fw;
                            p[1] *= fh;
                        }
                    }
                    return from_corners_checked(c, &pairs, BoxKind::Obb);
                }
            }
        }
    }

    // 3. points / polygon / poly / corners / quad / segmentation
    for pk in ["points", "polygon", "poly", "corners", "quad", "segmentation"] {
        if let Some(raw_poly) = it.get(pk) {
            if let Some(mut best) = best_polygon(extract_polygons(raw_poly)) {
                let flat: Vec<f64> = best.iter().flat_map(|p| [p[0], p[1]]).collect();
                if should_denormalize(&flat, None, None, width, height, explicit_norm) {
                    for p in &mut best {
                        p[0] *= fw;
                        p[1] *= fh;
                    }
                }
                if best.len() == 4 && is_axis_aligned_rect(&best) && kind_hint != "obb" {
                    return from_corners_checked(c, &best, BoxKind::Bbox);
                }
                return from_corners_checked(c, &best, BoxKind::Obb);
            }
            if let Some(mut pairs) = parse_point_pairs(raw_poly) {
                if pairs.len() == 2 {
                    let flat = [pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1]];
                    if should_denormalize(&flat, None, None, width, height, explicit_norm) {
                        for p in &mut pairs {
                            p[0] *= fw;
                            p[1] *= fh;
                        }
                    }
                    return from_corners_checked(c, &pairs, BoxKind::Bbox);
                }
            }
        }
    }

    // 4. coordinates (CreateML style)
    if let Some(cd) = it.get("coordinates").and_then(|v| v.as_object()) {
        let cx = cd.get("x").or_else(|| cd.get("cx")).and_then(json_num);
        let cy = cd.get("y").or_else(|| cd.get("cy")).and_then(json_num);
        let w = cd.get("width").or_else(|| cd.get("w")).and_then(json_num);
        let h = cd.get("height").or_else(|| cd.get("h")).and_then(json_num);
        if let (Some(mut cx), Some(mut cy), Some(mut w), Some(mut h)) = (cx, cy, w, h) {
            if should_denormalize(
                &[cx, cy, w, h],
                Some(w),
                Some(h),
                width,
                height,
                explicit_norm,
            ) {
                cx *= fw;
                cy *= fh;
                w *= fw;
                h *= fh;
            }
            return valid_ann(Annotation::new(c, cx, cy, w, h, 0.0, BoxKind::Bbox));
        }
    }

    // 5. xyxy / box_2d
    for xk in ["xyxy", "box_2d"] {
        if let Some(arr) = it.get(xk).and_then(|v| v.as_array()) {
            if arr.len() == 4 {
                if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                    let (mut x1, mut y1, mut x2, mut y2) = (nums[0], nums[1], nums[2], nums[3]);
                    if should_denormalize(
                        &[x1, y1, x2, y2],
                        Some((x2 - x1).abs()),
                        Some((y2 - y1).abs()),
                        width,
                        height,
                        explicit_norm,
                    ) {
                        x1 *= fw;
                        y1 *= fh;
                        x2 *= fw;
                        y2 *= fh;
                    }
                    return valid_ann(Annotation::new(
                        c,
                        (x1 + x2) / 2.0,
                        (y1 + y2) / 2.0,
                        x2 - x1,
                        y2 - y1,
                        0.0,
                        BoxKind::Bbox,
                    ));
                }
            }
        }
    }

    // 6. bbox / box / rect / bndbox
    for bk in ["bbox", "box", "rect", "bndbox"] {
        if let Some(bv) = it.get(bk) {
            if let Some(arr) = bv.as_array() {
                if arr.len() == 5 {
                    if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                        let (mut cx, mut cy, mut w, mut h, ang) =
                            (nums[0], nums[1], nums[2], nums[3], nums[4]);
                        if should_denormalize(
                            &[cx, cy, w, h],
                            Some(w),
                            Some(h),
                            width,
                            height,
                            explicit_norm,
                        ) {
                            cx *= fw;
                            cy *= fh;
                            w *= fw;
                            h *= fh;
                        }
                        return valid_ann(Annotation::new(c, cx, cy, w, h, ang, BoxKind::Obb));
                    }
                } else if arr.len() == 4 {
                    if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                        let (mut a, mut b, mut d1, mut d2) = (nums[0], nums[1], nums[2], nums[3]);
                        let fmt_hint = it
                            .get("box_format")
                            .or_else(|| it.get("format"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if bk == "bndbox" || fmt_hint == "xyxy" {
                            if should_denormalize(
                                &[a, b, d1, d2],
                                Some((d1 - a).abs()),
                                Some((d2 - b).abs()),
                                width,
                                height,
                                explicit_norm,
                            ) {
                                a *= fw;
                                b *= fh;
                                d1 *= fw;
                                d2 *= fh;
                            }
                            return valid_ann(Annotation::new(
                                c,
                                (a + d1) / 2.0,
                                (b + d2) / 2.0,
                                d1 - a,
                                d2 - b,
                                0.0,
                                BoxKind::Bbox,
                            ));
                        }
                        if fmt_hint == "cxcywh" {
                            if should_denormalize(
                                &[a, b, d1, d2],
                                Some(d1),
                                Some(d2),
                                width,
                                height,
                                explicit_norm,
                            ) {
                                a *= fw;
                                b *= fh;
                                d1 *= fw;
                                d2 *= fh;
                            }
                            return valid_ann(Annotation::new(c, a, b, d1, d2, 0.0, BoxKind::Bbox));
                        }
                        if should_denormalize(
                            &[a, b, d1, d2],
                            Some(d1),
                            Some(d2),
                            width,
                            height,
                            explicit_norm,
                        ) {
                            a *= fw;
                            b *= fh;
                            d1 *= fw;
                            d2 *= fh;
                        }
                        return valid_ann(Annotation::new(
                            c,
                            a + d1 / 2.0,
                            b + d2 / 2.0,
                            d1,
                            d2,
                            0.0,
                            BoxKind::Bbox,
                        ));
                    }
                }
            } else if let Some(obj) = bv.as_object() {
                let mut sub = obj.clone();
                if let Some(flag) = explicit_norm {
                    sub.entry("normalized".to_string())
                        .or_insert(Value::Bool(flag));
                }
                let ann = if !sub.contains_key("cls") && !sub.contains_key("label") {
                    sub.insert("cls".to_string(), Value::from(c as u64));
                    let mut fixed = |_: ClassKey<'_>| c;
                    parse_generic_item(&sub, width, height, &mut fixed, in_predictions)
                } else {
                    parse_generic_item(&sub, width, height, resolve_class, in_predictions)
                };
                if ann.is_some() {
                    return ann;
                }
            }
        }
    }

    // 7. cxcywh
    if let Some(arr) = it.get("cxcywh").and_then(|v| v.as_array()) {
        if arr.len() == 4 {
            if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                let (mut cx, mut cy, mut w, mut h) = (nums[0], nums[1], nums[2], nums[3]);
                if should_denormalize(
                    &[cx, cy, w, h],
                    Some(w),
                    Some(h),
                    width,
                    height,
                    explicit_norm,
                ) {
                    cx *= fw;
                    cy *= fh;
                    w *= fw;
                    h *= fh;
                }
                return valid_ann(Annotation::new(c, cx, cy, w, h, 0.0, BoxKind::Bbox));
            }
        }
    }

    // 8. xywh
    if let Some(arr) = it.get("xywh").and_then(|v| v.as_array()) {
        if arr.len() == 4 {
            if let Some(nums) = arr.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                let (mut x, mut y, mut w, mut h) = (nums[0], nums[1], nums[2], nums[3]);
                if should_denormalize(
                    &[x, y, w, h],
                    Some(w),
                    Some(h),
                    width,
                    height,
                    explicit_norm,
                ) {
                    x *= fw;
                    y *= fh;
                    w *= fw;
                    h *= fh;
                }
                return valid_ann(Annotation::new(
                    c,
                    x + w / 2.0,
                    y + h / 2.0,
                    w,
                    h,
                    0.0,
                    BoxKind::Bbox,
                ));
            }
        }
    }

    // 9. Direct keys
    let w_opt = it.get("w").or_else(|| it.get("width")).and_then(json_num);
    let h_opt = it.get("h").or_else(|| it.get("height")).and_then(json_num);
    let ang_opt = it
        .get("angle")
        .or_else(|| it.get("rotation"))
        .and_then(json_num);

    if let (Some(mut cx), Some(mut cy), Some(mut w), Some(mut h)) = (
        it.get("cx").and_then(json_num),
        it.get("cy").and_then(json_num),
        w_opt,
        h_opt,
    ) {
        if should_denormalize(
            &[cx, cy, w, h],
            Some(w),
            Some(h),
            width,
            height,
            explicit_norm,
        ) {
            cx *= fw;
            cy *= fh;
            w *= fw;
            h *= fh;
        }
        let ang = ang_opt.unwrap_or(0.0);
        let kind = if kind_hint == "obb" || ang.abs() > 1e-6 {
            BoxKind::Obb
        } else {
            BoxKind::Bbox
        };
        return valid_ann(Annotation::new(c, cx, cy, w, h, ang, kind));
    }

    if let (Some(mut xmin), Some(mut ymin), Some(mut xmax), Some(mut ymax)) = (
        it.get("xmin").or_else(|| it.get("x_min")).and_then(json_num),
        it.get("ymin").or_else(|| it.get("y_min")).and_then(json_num),
        it.get("xmax").or_else(|| it.get("x_max")).and_then(json_num),
        it.get("ymax").or_else(|| it.get("y_max")).and_then(json_num),
    ) {
        if should_denormalize(
            &[xmin, ymin, xmax, ymax],
            Some((xmax - xmin).abs()),
            Some((ymax - ymin).abs()),
            width,
            height,
            explicit_norm,
        ) {
            xmin *= fw;
            ymin *= fh;
            xmax *= fw;
            ymax *= fh;
        }
        return valid_ann(Annotation::new(
            c,
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            xmax - xmin,
            ymax - ymin,
            0.0,
            BoxKind::Bbox,
        ));
    }

    let x1 = it.get("x1").and_then(json_num);
    let y1 = it.get("y1").and_then(json_num);
    let x2 = it.get("x2").and_then(json_num);
    let y2 = it.get("y2").and_then(json_num);
    let x3 = it.get("x3").and_then(json_num);
    let y3 = it.get("y3").and_then(json_num);
    let x4 = it.get("x4").and_then(json_num);
    let y4 = it.get("y4").and_then(json_num);
    if let (
        Some(x1),
        Some(y1),
        Some(x2),
        Some(y2),
        Some(x3),
        Some(y3),
        Some(x4),
        Some(y4),
    ) = (x1, y1, x2, y2, x3, y3, x4, y4)
    {
        let coords = [x1, y1, x2, y2, x3, y3, x4, y4];
        let scale = should_denormalize(&coords, None, None, width, height, explicit_norm);
        let sx = if scale { fw } else { 1.0 };
        let sy = if scale { fh } else { 1.0 };
        let pts = [[x1 * sx, y1 * sy], [x2 * sx, y2 * sy], [x3 * sx, y3 * sy], [x4 * sx, y4 * sy]];
        return from_corners_checked(c, &pts, BoxKind::Obb);
    }
    if let (Some(mut x1), Some(mut y1), Some(mut x2), Some(mut y2)) = (x1, y1, x2, y2) {
        if should_denormalize(
            &[x1, y1, x2, y2],
            Some((x2 - x1).abs()),
            Some((y2 - y1).abs()),
            width,
            height,
            explicit_norm,
        ) {
            x1 *= fw;
            y1 *= fh;
            x2 *= fw;
            y2 *= fh;
        }
        return valid_ann(Annotation::new(
            c,
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            x2 - x1,
            y2 - y1,
            0.0,
            BoxKind::Bbox,
        ));
    }

    if let (Some(mut x), Some(mut y), Some(mut w), Some(mut h)) = (
        it.get("x").and_then(json_num),
        it.get("y").and_then(json_num),
        w_opt,
        h_opt,
    ) {
        if should_denormalize(
            &[x, y, w, h],
            Some(w),
            Some(h),
            width,
            height,
            explicit_norm,
        ) {
            x *= fw;
            y *= fh;
            w *= fw;
            h *= fh;
        }
        let is_center = in_predictions
            && ["confidence", "detection_id", "class_id"]
                .iter()
                .any(|k| it.contains_key(*k));
        let cx_v = if is_center { x } else { x + w / 2.0 };
        let cy_v = if is_center { y } else { y + h / 2.0 };
        let ang = ang_opt.unwrap_or(0.0);
        let kind = if kind_hint == "obb" || ang_opt.is_some() {
            BoxKind::Obb
        } else {
            BoxKind::Bbox
        };
        return valid_ann(Annotation::new(c, cx_v, cy_v, w, h, ang, kind));
    }

    None
}

#[derive(Default)]
struct JsonParseResult {
    anns: Vec<Annotation>,
    recognized_empty: bool,
    is_dataset: bool,
}

fn is_dataset_json_obj(data: &Value) -> bool {
    match data {
        Value::Object(map) => {
            if map.get("images").map(|v| v.is_array()).unwrap_or(false)
                && map.get("annotations").map(|v| v.is_array()).unwrap_or(false)
            {
                return true;
            }
            if map.get("_via_img_metadata").map(|v| v.is_object()).unwrap_or(false) {
                return true;
            }
            map.values().any(|v| {
                v.as_object()
                    .map(|o| {
                        o.get("filename").map(|f| f.is_string()).unwrap_or(false)
                            && o.contains_key("regions")
                    })
                    .unwrap_or(false)
            })
        }
        Value::Array(arr) if !arr.is_empty() && arr.iter().all(|v| v.is_object()) => {
            let first = arr[0].as_object().unwrap();
            if ["image", "image_name", "file_name", "filename"]
                .iter()
                .any(|k| first.contains_key(*k))
                && first.get("annotations").map(|v| v.is_array()).unwrap_or(false)
            {
                return true;
            }
            first.get("data").map(|v| v.is_object()).unwrap_or(false)
                && ["annotations", "completions", "predictions"]
                    .iter()
                    .any(|k| first.contains_key(*k))
        }
        _ => false,
    }
}

fn parse_labelme_shapes<F>(shapes: &[Value], resolve_class: &mut F) -> Vec<Annotation>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let mut anns = Vec::new();
    for s in shapes {
        let Some(obj) = s.as_object() else {
            continue;
        };
        let Some(pairs) = obj.get("points").and_then(parse_point_pairs) else {
            continue;
        };
        let lbl = obj
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let c = if !lbl.is_empty() {
            resolve_class(ClassKey::Name(lbl))
        } else {
            resolve_class(ClassKey::Id(0))
        };
        let stype = obj
            .get("shape_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ann = if pairs.len() == 2 {
            let (p0, p1) = (pairs[0], pairs[1]);
            if stype == "circle" {
                let r = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                valid_ann(Annotation::new(c, p0[0], p0[1], 2.0 * r, 2.0 * r, 0.0, BoxKind::Bbox))
            } else {
                let x0 = p0[0].min(p1[0]);
                let x1 = p0[0].max(p1[0]);
                let y0 = p0[1].min(p1[1]);
                let y1 = p0[1].max(p1[1]);
                valid_ann(Annotation::new(
                    c,
                    (x0 + x1) / 2.0,
                    (y0 + y1) / 2.0,
                    x1 - x0,
                    y1 - y0,
                    0.0,
                    BoxKind::Bbox,
                ))
            }
        } else if pairs.len() >= 3 {
            if matches!(stype.as_str(), "rotation" | "obb" | "rotated_box") {
                from_corners_checked(c, &pairs, BoxKind::Obb)
            } else if stype == "rectangle" && pairs.len() == 4 && is_axis_aligned_rect(&pairs) {
                from_corners_checked(c, &pairs, BoxKind::Bbox)
            } else {
                from_corners_checked(c, &pairs, BoxKind::Obb)
            }
        } else {
            None
        };
        if let Some(a) = ann {
            anns.push(a);
        }
    }
    anns
}

fn parse_supervisely_objects<F>(objects: &[Value], resolve_class: &mut F) -> Vec<Annotation>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let mut anns = Vec::new();
    for obj in objects {
        let Some(map) = obj.as_object() else {
            continue;
        };
        let Some(ext) = map
            .get("points")
            .and_then(|p| p.as_object())
            .and_then(|p| p.get("exterior"))
        else {
            continue;
        };
        let Some(pairs) = parse_point_pairs(ext) else {
            continue;
        };
        let c = resolve_json_class(map, resolve_class, None);
        let gtype = map
            .get("geometryType")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ann = if pairs.len() == 2 {
            let (p0, p1) = (pairs[0], pairs[1]);
            let x0 = p0[0].min(p1[0]);
            let x1 = p0[0].max(p1[0]);
            let y0 = p0[1].min(p1[1]);
            let y1 = p0[1].max(p1[1]);
            valid_ann(Annotation::new(
                c,
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0,
                x1 - x0,
                y1 - y0,
                0.0,
                BoxKind::Bbox,
            ))
        } else if pairs.len() >= 3 {
            if gtype == "rectangle" && pairs.len() == 4 && is_axis_aligned_rect(&pairs) {
                from_corners_checked(c, &pairs, BoxKind::Bbox)
            } else {
                from_corners_checked(c, &pairs, BoxKind::Obb)
            }
        } else {
            None
        };
        if let Some(a) = ann {
            anns.push(a);
        }
    }
    anns
}

fn size_hints_from_dict(map: &serde_json::Map<String, Value>) -> (u32, u32) {
    let mut w = map
        .get("width")
        .or_else(|| map.get("imageWidth"))
        .and_then(json_num);
    let mut h = map
        .get("height")
        .or_else(|| map.get("imageHeight"))
        .and_then(json_num);
    if (w.is_none() || h.is_none()) && map.get("image").map(|v| v.is_object()).unwrap_or(false) {
        let im = map.get("image").unwrap().as_object().unwrap();
        w = w.or_else(|| im.get("width").and_then(json_num));
        h = h.or_else(|| im.get("height").and_then(json_num));
    }
    if (w.is_none() || h.is_none()) && map.get("size").map(|v| v.is_object()).unwrap_or(false) {
        let sz = map.get("size").unwrap().as_object().unwrap();
        w = w.or_else(|| sz.get("width").and_then(json_num));
        h = h.or_else(|| sz.get("height").and_then(json_num));
    }
    (
        w.filter(|&x| x > 0.0).map(|x| x as u32).unwrap_or(0),
        h.filter(|&x| x > 0.0).map(|x| x as u32).unwrap_or(0),
    )
}

fn parse_per_image_json_obj<F>(
    data: &Value,
    width: u32,
    height: u32,
    resolve_class: &mut F,
) -> JsonParseResult
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let mut res = JsonParseResult::default();
    if is_dataset_json_obj(data) {
        res.is_dataset = true;
        return res;
    }

    if let Some(arr) = data.as_array() {
        if arr.is_empty() {
            res.recognized_empty = true;
            return res;
        }
        if arr.iter().all(|v| v.is_object()) {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    if let Some(ann) = parse_generic_item(obj, width, height, resolve_class, false) {
                        res.anns.push(ann);
                    }
                }
            }
        }
        return res;
    }

    let Some(map) = data.as_object() else {
        return res;
    };

    let (hw, hh) = size_hints_from_dict(map);
    let eff_w = if width > 0 { width } else { hw };
    let eff_h = if height > 0 { height } else { hh };

    // 1. LabelMe / X-AnyLabeling
    if let Some(Value::Array(shapes)) = map.get("shapes") {
        res.anns = parse_labelme_shapes(shapes, resolve_class);
        if res.anns.is_empty()
            && ["imagePath", "imageHeight", "imageWidth", "version"]
                .iter()
                .any(|k| map.contains_key(*k))
        {
            res.recognized_empty = true;
        }
        return res;
    }

    // 2. Supervisely
    if let (Some(Value::Array(objects)), Some(Value::Object(_))) =
        (map.get("objects"), map.get("size"))
    {
        res.anns = parse_supervisely_objects(objects, resolve_class);
        if res.anns.is_empty() {
            res.recognized_empty = true;
        }
        return res;
    }

    // 3. RotaLabel native or generic container
    for key in GENERIC_LIST_KEYS {
        if let Some(Value::Array(list)) = map.get(*key) {
            let in_preds = *key == "predictions";
            for it in list {
                if let Some(obj) = it.as_object() {
                    if let Some(ann) =
                        parse_generic_item(obj, eff_w, eff_h, resolve_class, in_preds)
                    {
                        res.anns.push(ann);
                    }
                }
            }
            if res.anns.is_empty() {
                if (*key == "annotations"
                    && map.contains_key("width")
                    && map.contains_key("height"))
                    || list.is_empty()
                {
                    res.recognized_empty = true;
                }
            }
            return res;
        }
    }

    res
}

fn json_needs_image_size(data: &Value) -> bool {
    if let Some(map) = data.as_object() {
        if map.get("shapes").map(|v| v.is_array()).unwrap_or(false)
            || (map.get("objects").map(|v| v.is_array()).unwrap_or(false)
                && map.get("size").map(|v| v.is_object()).unwrap_or(false))
        {
            return false;
        }
        return true;
    }
    data.as_array().map(|a| !a.is_empty()).unwrap_or(false)
}

// --------------------------------------------------------------------------- Dataset-level JSON parsing
#[derive(Default)]
struct DatasetEntry {
    anns: Vec<Annotation>,
    recognized_empty: bool,
}

fn parse_coco_dataset<F, S>(
    map: &serde_json::Map<String, Value>,
    lookup: &ImageLookup,
    get_size: &mut S,
    resolve_class: &mut F,
) -> Option<HashMap<String, DatasetEntry>>
where
    F: FnMut(ClassKey<'_>) -> usize,
    S: FnMut(&str) -> (u32, u32),
{
    let images_arr = map.get("images")?.as_array()?;
    let anns_arr = map.get("annotations")?.as_array()?;

    let mut cat_map: HashMap<String, String> = HashMap::new();
    let mut ordered_cats: Vec<String> = Vec::new();
    if let Some(Value::Array(cats)) = map.get("categories") {
        let mut cat_items: Vec<(u8, f64, String, String)> = Vec::new();
        for c in cats {
            let Some(cm) = c.as_object() else {
                continue;
            };
            let Some(name_val) = cm.get("name") else {
                continue;
            };
            let cname = match name_val {
                Value::String(s) => s.trim().to_string(),
                Value::Number(n) => n.to_string(),
                _ => continue,
            };
            if cname.is_empty() {
                continue;
            }
            let id_val = cm.get("id");
            let id_num = id_val.and_then(json_num);
            let id_str = match id_val {
                Some(Value::Number(n)) => {
                    if let Some(u) = n.as_u64() {
                        u.to_string()
                    } else if let Some(f) = n.as_f64() {
                        if f >= 0.0 && (f - f.round()).abs() < 1e-6 {
                            (f.round() as u64).to_string()
                        } else {
                            n.to_string()
                        }
                    } else {
                        n.to_string()
                    }
                }
                Some(Value::String(s)) => s.trim().to_string(),
                _ => String::new(),
            };
            let (grp, num_k) = match id_num {
                Some(v) => (0u8, v),
                None => (1u8, 0.0),
            };
            cat_items.push((grp, num_k, id_str, cname));
        }
        cat_items.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for (_, _, id_str, cname) in cat_items {
            ordered_cats.push(cname.clone());
            if !id_str.is_empty() {
                cat_map.insert(id_str, cname);
            }
        }
    }

    let mut img_id_to_info: HashMap<String, (String, u32, u32)> = HashMap::new();
    let mut entries: HashMap<String, DatasetEntry> = HashMap::new();

    for im in images_arr {
        let Some(imm) = im.as_object() else {
            continue;
        };
        let mut matched = None;
        for fk in ["file_name", "filename", "name", "path"] {
            if let Some(s) = imm.get(fk).and_then(|v| v.as_str()) {
                matched = lookup.match_name(Some(s));
                if matched.is_some() {
                    break;
                }
            }
        }
        let Some(img_name) = matched else {
            continue;
        };
        let w = imm
            .get("width")
            .and_then(json_num)
            .filter(|&v| v > 0.0)
            .map(|v| v as u32)
            .unwrap_or(0);
        let h = imm
            .get("height")
            .and_then(json_num)
            .filter(|&v| v > 0.0)
            .map(|v| v as u32)
            .unwrap_or(0);
        if let Some(iid) = imm.get("id") {
            let iid_str = match iid {
                Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        u.to_string()
                    } else if let Some(f) = n.as_f64() {
                        if f >= 0.0 && (f - f.round()).abs() < 1e-6 {
                            (f.round() as u64).to_string()
                        } else {
                            n.to_string()
                        }
                    } else {
                        n.to_string()
                    }
                }
                Value::String(s) => s.trim().to_string(),
                _ => String::new(),
            };
            if !iid_str.is_empty() {
                img_id_to_info.insert(iid_str, (img_name.clone(), w, h));
            }
        }
        entries
            .entry(img_name)
            .or_insert_with(|| DatasetEntry {
                anns: Vec::new(),
                recognized_empty: true,
            });
    }

    if entries.is_empty() {
        return None;
    }

    for cname in &ordered_cats {
        resolve_class(ClassKey::Name(cname));
    }

    for ann_v in anns_arr {
        let Some(ann_d) = ann_v.as_object() else {
            continue;
        };
        let Some(iid_val) = ann_d.get("image_id") else {
            continue;
        };
        let iid_str = match iid_val {
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    u.to_string()
                } else if let Some(f) = n.as_f64() {
                    if f >= 0.0 && (f - f.round()).abs() < 1e-6 {
                        (f.round() as u64).to_string()
                    } else {
                        n.to_string()
                    }
                } else {
                    n.to_string()
                }
            }
            Value::String(s) => s.trim().to_string(),
            _ => continue,
        };
        let Some((img_name, iw, ih)) = img_id_to_info.get(&iid_str).cloned() else {
            continue;
        };
        if iw == 0 || ih == 0 {
            let _ = get_size(&img_name);
        }
        let c = resolve_json_class(ann_d, resolve_class, Some(&cat_map));
        let kind_hint = ann_d
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut parsed: Option<Annotation> = None;

        // 1. rbox
        if let Some(Value::Array(rbox)) = ann_d.get("rbox") {
            if rbox.len() == 5 {
                if let Some(nums) = rbox.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                    let kind = if kind_hint == "bbox" && nums[4].abs() < 1e-6 {
                        BoxKind::Bbox
                    } else {
                        BoxKind::Obb
                    };
                    parsed = valid_ann(Annotation::new(
                        c, nums[0], nums[1], nums[2], nums[3], nums[4], kind,
                    ));
                }
            }
        }

        // 2. obb
        if parsed.is_none() {
            if let Some(Value::Array(ov)) = ann_d.get("obb") {
                if ov.len() == 5 && ov.iter().all(|v| json_num(v).is_some()) {
                    let nums: Vec<f64> = ov.iter().map(|v| json_num(v).unwrap()).collect();
                    parsed = valid_ann(Annotation::new(
                        c, nums[0], nums[1], nums[2], nums[3], nums[4], BoxKind::Obb,
                    ));
                } else if ov.len() == 8 && ov.iter().all(|v| json_num(v).is_some()) {
                    let coords: Vec<f64> = ov.iter().map(|v| json_num(v).unwrap()).collect();
                    let pts = [
                        [coords[0], coords[1]],
                        [coords[2], coords[3]],
                        [coords[4], coords[5]],
                        [coords[6], coords[7]],
                    ];
                    parsed = from_corners_checked(c, &pts, BoxKind::Obb);
                }
            }
        }

        // 3. kind == "bbox" and bbox (4 nums)
        if parsed.is_none() && kind_hint == "bbox" {
            if let Some(Value::Array(bv)) = ann_d.get("bbox") {
                if bv.len() == 4 {
                    if let Some(nums) = bv.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                        parsed = valid_ann(Annotation::new(
                            c,
                            nums[0] + nums[2] / 2.0,
                            nums[1] + nums[3] / 2.0,
                            nums[2],
                            nums[3],
                            0.0,
                            BoxKind::Bbox,
                        ));
                    }
                }
            }
        }

        // 4. segmentation
        if parsed.is_none() {
            if let Some(seg) = ann_d.get("segmentation") {
                if let Some(best) = best_polygon(extract_polygons(seg)) {
                    if best.len() == 4 && is_axis_aligned_rect(&best) && kind_hint != "obb" {
                        parsed = from_corners_checked(c, &best, BoxKind::Bbox);
                    } else {
                        parsed = from_corners_checked(c, &best, BoxKind::Obb);
                    }
                }
            }
        }

        // 5. bbox fallback
        if parsed.is_none() {
            if let Some(Value::Array(bv)) = ann_d.get("bbox") {
                if bv.len() == 5 {
                    if let Some(nums) = bv.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                        parsed = valid_ann(Annotation::new(
                            c, nums[0], nums[1], nums[2], nums[3], nums[4], BoxKind::Obb,
                        ));
                    }
                } else if bv.len() == 4 {
                    if let Some(nums) = bv.iter().map(json_num).collect::<Option<Vec<f64>>>() {
                        parsed = valid_ann(Annotation::new(
                            c,
                            nums[0] + nums[2] / 2.0,
                            nums[1] + nums[3] / 2.0,
                            nums[2],
                            nums[3],
                            0.0,
                            BoxKind::Bbox,
                        ));
                    }
                }
            }
        }

        if let Some(a) = parsed {
            entries.get_mut(&img_name).unwrap().anns.push(a);
        }
    }

    Some(entries)
}

fn parse_createml_dataset<F, S>(
    arr: &[Value],
    lookup: &ImageLookup,
    get_size: &mut S,
    resolve_class: &mut F,
) -> Option<HashMap<String, DatasetEntry>>
where
    F: FnMut(ClassKey<'_>) -> usize,
    S: FnMut(&str) -> (u32, u32),
{
    let mut entries: HashMap<String, DatasetEntry> = HashMap::new();
    let mut matched_any = false;
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(Value::Array(anns)) = obj.get("annotations") else {
            continue;
        };
        let img_raw = ["image", "image_name", "file_name", "filename"]
            .iter()
            .find_map(|k| obj.get(*k).and_then(|v| v.as_str()));
        let Some(matched) = lookup.match_name(img_raw) else {
            continue;
        };
        matched_any = true;
        let ent = entries.entry(matched.clone()).or_insert_with(|| DatasetEntry {
            anns: Vec::new(),
            recognized_empty: true,
        });
        let (iw, ih) = get_size(&matched);
        for ann_v in anns {
            if let Some(ann_obj) = ann_v.as_object() {
                if let Some(a) = parse_generic_item(ann_obj, iw, ih, resolve_class, false) {
                    ent.anns.push(a);
                }
            }
        }
    }
    matched_any.then_some(entries)
}

fn parse_label_studio_dataset<F, S>(
    arr: &[Value],
    lookup: &ImageLookup,
    get_size: &mut S,
    resolve_class: &mut F,
) -> Option<HashMap<String, DatasetEntry>>
where
    F: FnMut(ClassKey<'_>) -> usize,
    S: FnMut(&str) -> (u32, u32),
{
    let mut entries: HashMap<String, DatasetEntry> = HashMap::new();
    let mut matched_any = false;
    for task in arr {
        let Some(tobj) = task.as_object() else {
            continue;
        };
        let Some(tdata) = tobj.get("data").and_then(|v| v.as_object()) else {
            continue;
        };
        let img_raw = tdata
            .get("image")
            .or_else(|| tdata.get("img"))
            .and_then(|v| v.as_str())
            .or_else(|| tdata.values().find_map(|v| v.as_str()));
        let Some(matched) = lookup.match_name(img_raw) else {
            continue;
        };
        matched_any = true;
        let ent = entries.entry(matched.clone()).or_insert_with(|| DatasetEntry {
            anns: Vec::new(),
            recognized_empty: true,
        });
        let (iw, ih) = get_size(&matched);

        let mut results: Vec<Value> = Vec::new();
        for ckey in ["annotations", "completions", "predictions"] {
            if let Some(Value::Array(container)) = tobj.get(ckey) {
                if !container.is_empty() {
                    let mut picked: Option<&Vec<Value>> = None;
                    for entry in container {
                        if let Some(Value::Array(r)) = entry.get("result") {
                            if picked.is_none() {
                                picked = Some(r);
                            }
                            if !r.is_empty() {
                                picked = Some(r);
                                break;
                            }
                        }
                    }
                    if let Some(p) = picked {
                        results = p.clone();
                        break;
                    }
                }
            }
        }

        for r in &results {
            let Some(robj) = r.as_object() else {
                continue;
            };
            let Some(val) = robj.get("value").and_then(|v| v.as_object()) else {
                continue;
            };
            let ow = robj.get("original_width").and_then(json_num);
            let oh = robj.get("original_height").and_then(json_num);
            let eff_w = ow.filter(|&v| v > 0.0).unwrap_or(iw as f64);
            let eff_h = oh.filter(|&v| v > 0.0).unwrap_or(ih as f64);
            let rtype = robj
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            let lbls = ["rectanglelabels", "polygonlabels", "labels"]
                .iter()
                .find_map(|k| val.get(*k).and_then(|v| v.as_array()).filter(|a| !a.is_empty()))
                .or_else(|| {
                    robj.get("labels")
                        .and_then(|v| v.as_array())
                        .filter(|a| !a.is_empty())
                });
            let c = if let Some(arr_l) = lbls {
                let s = arr_l[0].as_str().unwrap_or("").trim();
                if !s.is_empty() {
                    resolve_class(ClassKey::Name(s))
                } else {
                    resolve_class(ClassKey::Id(0))
                }
            } else {
                resolve_class(ClassKey::Id(0))
            };

            let mut parsed: Option<Annotation> = None;
            if (val.contains_key("rectanglelabels")
                || rtype == "rectanglelabels"
                || (val.contains_key("x")
                    && val.contains_key("y")
                    && val.contains_key("width")
                    && val.contains_key("height")))
                && !val.contains_key("points")
            {
                if let (Some(x), Some(y), Some(bw_pct), Some(bh_pct)) = (
                    val.get("x").and_then(json_num),
                    val.get("y").and_then(json_num),
                    val.get("width").and_then(json_num),
                    val.get("height").and_then(json_num),
                ) {
                    if eff_w > 0.0 && eff_h > 0.0 {
                        let rot = val.get("rotation").and_then(json_num).unwrap_or(0.0);
                        let x0 = x / 100.0 * eff_w;
                        let y0 = y / 100.0 * eff_h;
                        let bw = bw_pct / 100.0 * eff_w;
                        let bh = bh_pct / 100.0 * eff_h;
                        let rad = rot.to_radians();
                        let cx = x0 + (bw / 2.0) * rad.cos() - (bh / 2.0) * rad.sin();
                        let cy = y0 + (bw / 2.0) * rad.sin() + (bh / 2.0) * rad.cos();
                        let kind = if rot.abs() > 1e-6 {
                            BoxKind::Obb
                        } else {
                            BoxKind::Bbox
                        };
                        parsed = valid_ann(Annotation::new(c, cx, cy, bw, bh, rot, kind));
                    }
                }
            } else if val.contains_key("polygonlabels")
                || val.contains_key("points")
                || rtype == "polygonlabels"
            {
                if let Some(pts_raw) = val.get("points") {
                    if let Some(pairs) = parse_point_pairs(pts_raw) {
                        if pairs.len() >= 3 && eff_w > 0.0 && eff_h > 0.0 {
                            let pts: Vec<[f64; 2]> = pairs
                                .into_iter()
                                .map(|p| [p[0] / 100.0 * eff_w, p[1] / 100.0 * eff_h])
                                .collect();
                            parsed = from_corners_checked(c, &pts, BoxKind::Obb);
                        }
                    }
                }
            }
            if let Some(a) = parsed {
                ent.anns.push(a);
            }
        }
    }
    matched_any.then_some(entries)
}

fn via_class<F>(ra: Option<&serde_json::Map<String, Value>>, resolve_class: &mut F) -> usize
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    if let Some(map) = ra {
        for k in ["label", "class", "name", "category", "type", "object"] {
            if let Some(v) = map.get(k) {
                if let Some(s) = v.as_str() {
                    let st = s.trim();
                    if !st.is_empty() {
                        return resolve_class(ClassKey::Name(st));
                    }
                } else if let Some(obj) = v.as_object() {
                    for sk in ["name", "label"] {
                        if let Some(sv) = obj.get(sk).and_then(|x| x.as_str()) {
                            let st = sv.trim();
                            if !st.is_empty() {
                                return resolve_class(ClassKey::Name(st));
                            }
                        }
                    }
                }
            }
        }
        for v in map.values() {
            if let Some(s) = v.as_str() {
                let st = s.trim();
                if !st.is_empty() {
                    return resolve_class(ClassKey::Name(st));
                }
            }
        }
    }
    resolve_class(ClassKey::Id(0))
}

fn parse_via_dataset<F>(
    map: &serde_json::Map<String, Value>,
    lookup: &ImageLookup,
    resolve_class: &mut F,
) -> Option<HashMap<String, DatasetEntry>>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let meta = map
        .get("_via_img_metadata")
        .and_then(|v| v.as_object())
        .unwrap_or(map);
    let mut entries: HashMap<String, DatasetEntry> = HashMap::new();
    let mut matched_any = false;
    for v in meta.values() {
        let Some(obj) = v.as_object() else {
            continue;
        };
        let Some(fname) = obj.get("filename").and_then(|f| f.as_str()) else {
            continue;
        };
        let Some(regs_val) = obj.get("regions") else {
            continue;
        };
        let Some(matched) = lookup.match_name(Some(fname)) else {
            continue;
        };
        matched_any = true;
        let ent = entries.entry(matched).or_insert_with(|| DatasetEntry {
            anns: Vec::new(),
            recognized_empty: true,
        });
        let reg_list: Vec<&Value> = match regs_val {
            Value::Array(a) => a.iter().collect(),
            Value::Object(m) => m.values().collect(),
            _ => Vec::new(),
        };
        for reg in reg_list {
            let Some(rm) = reg.as_object() else {
                continue;
            };
            let Some(sa) = rm.get("shape_attributes").and_then(|x| x.as_object()) else {
                continue;
            };
            let ra = rm.get("region_attributes").and_then(|x| x.as_object());
            let c = via_class(ra, resolve_class);
            let sname = sa
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let ann = if sname == "rect"
                || (sa.contains_key("x")
                    && sa.contains_key("y")
                    && sa.contains_key("width")
                    && sa.contains_key("height"))
            {
                if let (Some(x), Some(y), Some(bw), Some(bh)) = (
                    sa.get("x").and_then(json_num),
                    sa.get("y").and_then(json_num),
                    sa.get("width").and_then(json_num),
                    sa.get("height").and_then(json_num),
                ) {
                    valid_ann(Annotation::new(
                        c,
                        x + bw / 2.0,
                        y + bh / 2.0,
                        bw,
                        bh,
                        0.0,
                        BoxKind::Bbox,
                    ))
                } else {
                    None
                }
            } else if sname == "polygon"
                || sname == "polyline"
                || (sa.contains_key("all_points_x") && sa.contains_key("all_points_y"))
            {
                if let (Some(Value::Array(xs)), Some(Value::Array(ys))) =
                    (sa.get("all_points_x"), sa.get("all_points_y"))
                {
                    if xs.len() >= 3 && xs.len() == ys.len() {
                        let pts: Option<Vec<[f64; 2]>> = xs
                            .iter()
                            .zip(ys.iter())
                            .map(|(px, py)| Some([json_num(px)?, json_num(py)?]))
                            .collect();
                        pts.and_then(|p| from_corners_checked(c, &p, BoxKind::Obb))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if sname == "circle"
                || (sa.contains_key("cx") && sa.contains_key("cy") && sa.contains_key("r"))
            {
                if let (Some(cx), Some(cy), Some(r)) = (
                    sa.get("cx").and_then(json_num),
                    sa.get("cy").and_then(json_num),
                    sa.get("r").and_then(json_num),
                ) {
                    valid_ann(Annotation::new(
                        c,
                        cx,
                        cy,
                        2.0 * r,
                        2.0 * r,
                        0.0,
                        BoxKind::Bbox,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(a) = ann {
                ent.anns.push(a);
            }
        }
    }
    matched_any.then_some(entries)
}

fn parse_dataset_json_obj<F, S>(
    data: &Value,
    lookup: &ImageLookup,
    get_size: &mut S,
    resolve_class: &mut F,
    allow_single_labelme: bool,
) -> Option<HashMap<String, DatasetEntry>>
where
    F: FnMut(ClassKey<'_>) -> usize,
    S: FnMut(&str) -> (u32, u32),
{
    if let Some(map) = data.as_object() {
        if let Some(coco) = parse_coco_dataset(map, lookup, get_size, resolve_class) {
            return Some(coco);
        }
        if let Some(via) = parse_via_dataset(map, lookup, resolve_class) {
            return Some(via);
        }
        if allow_single_labelme {
            if let (Some(Value::Array(shapes)), Some(Value::String(ip))) =
                (map.get("shapes"), map.get("imagePath"))
            {
                if let Some(matched) = lookup.match_name(Some(ip)) {
                    let anns = parse_labelme_shapes(shapes, resolve_class);
                    let mut entries = HashMap::new();
                    let rec_empty = anns.is_empty();
                    entries.insert(
                        matched,
                        DatasetEntry {
                            anns,
                            recognized_empty: rec_empty,
                        },
                    );
                    return Some(entries);
                }
            }
        }
        // Image-filename map
        let mut entries: HashMap<String, DatasetEntry> = HashMap::new();
        let mut matched_any = false;
        for (k, val) in map {
            let Some(matched) = lookup.match_name(Some(k)) else {
                continue;
            };
            let (iw, ih) = get_size(&matched);
            if let Some(arr) = val.as_array() {
                matched_any = true;
                let ent = entries.entry(matched).or_insert_with(|| DatasetEntry {
                    anns: Vec::new(),
                    recognized_empty: arr.is_empty(),
                });
                for it in arr {
                    if let Some(obj) = it.as_object() {
                        if let Some(a) = parse_generic_item(obj, iw, ih, resolve_class, false) {
                            ent.anns.push(a);
                        }
                    }
                }
            } else if val.is_object() {
                let jres = parse_per_image_json_obj(val, iw, ih, resolve_class);
                if !jres.anns.is_empty() || jres.recognized_empty {
                    matched_any = true;
                    let empty_flag = jres.recognized_empty && jres.anns.is_empty();
                    let ent = entries.entry(matched).or_default();
                    ent.anns.extend(jres.anns);
                    if empty_flag {
                        ent.recognized_empty = true;
                    }
                }
            }
        }
        return matched_any.then_some(entries);
    }

    if let Some(arr) = data.as_array() {
        if !arr.is_empty() && arr.iter().all(|v| v.is_object()) {
            if let Some(cml) = parse_createml_dataset(arr, lookup, get_size, resolve_class) {
                return Some(cml);
            }
            if let Some(ls) = parse_label_studio_dataset(arr, lookup, get_size, resolve_class) {
                return Some(ls);
            }
        }
    }
    None
}

// --------------------------------------------------------------------------- Directory scanning & API
struct LabelDirIndex {
    lookup: ImageLookup,
    per_txt: HashMap<String, PathBuf>,
    per_json: HashMap<String, (PathBuf, bool)>,
    extra_jsons: Vec<PathBuf>,
}

fn scan_label_dir(label_dir: &Path, images: &[String]) -> LabelDirIndex {
    let mut txt_by_lower: HashMap<String, PathBuf> = HashMap::new();
    let mut json_by_lower: HashMap<String, PathBuf> = HashMap::new();

    if let Ok(rd) = std::fs::read_dir(label_dir) {
        let mut paths: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_file())
            .collect();
        paths.sort_by(|a, b| {
            a.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase()
                .cmp(
                    &b.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase(),
                )
        });
        for p in paths {
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let low = fname.to_ascii_lowercase();
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if ext == "txt" && !RESERVED_TXT.contains(&low.as_str()) {
                txt_by_lower.insert(low, p);
            } else if ext == "json" && !RESERVED_JSON.contains(&low.as_str()) {
                json_by_lower.insert(low, p);
            }
        }
    }

    let lookup = ImageLookup::new(images);
    let mut per_txt = HashMap::new();
    let mut per_json = HashMap::new();

    for name in images {
        let stem = Path::new(name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name);
        let t_exact = format!("{name}.txt").to_ascii_lowercase();
        let t_stem = format!("{stem}.txt").to_ascii_lowercase();
        if let Some(p) = txt_by_lower.get(&t_exact).or_else(|| txt_by_lower.get(&t_stem)) {
            per_txt.insert(name.clone(), p.clone());
        }

        let j_exact = format!("{name}.json").to_ascii_lowercase();
        let j_stem = format!("{stem}.json").to_ascii_lowercase();
        if let Some(p) = json_by_lower.get(&j_exact) {
            per_json.insert(name.clone(), (p.clone(), false));
        } else if let Some(p) = json_by_lower.get(&j_stem) {
            per_json.insert(name.clone(), (p.clone(), true));
        }
    }

    let mut extra_jsons: Vec<PathBuf> = json_by_lower.into_values().collect();
    extra_jsons.sort_by(|a, b| {
        a.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .cmp(
                &b.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase(),
            )
    });

    LabelDirIndex {
        lookup,
        per_txt,
        per_json,
        extra_jsons,
    }
}

fn get_image_size(
    project_ann: &HashMap<String, crate::model::ImageAnnotations>,
    image_path: &Path,
    name: &str,
    dims_cache: &mut HashMap<String, (u32, u32)>,
    hint_w: u32,
    hint_h: u32,
) -> (u32, u32) {
    if let Some(ia) = project_ann.get(name) {
        if ia.width > 0 && ia.height > 0 {
            return (ia.width, ia.height);
        }
    }
    if let Some(&sz) = dims_cache.get(name) {
        return sz;
    }
    if let Some(img) = imageio::imread(image_path) {
        let sz = (img.width(), img.height());
        dims_cache.insert(name.to_string(), sz);
        return sz;
    }
    if hint_w > 0 && hint_h > 0 {
        return (hint_w, hint_h);
    }
    (0, 0)
}

fn load_json_cached<'a>(
    jp: &Path,
    cache: &'a mut HashMap<PathBuf, Option<Value>>,
) -> Option<&'a Value> {
    if !cache.contains_key(jp) {
        let parsed = std::fs::read_to_string(jp)
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(strip_bom(&raw)).ok());
        cache.insert(jp.to_path_buf(), parsed);
    }
    cache.get(jp).and_then(|v| v.as_ref())
}

fn collect_dataset_entries<F>(
    index: &LabelDirIndex,
    project: &Project,
    dims_cache: &mut HashMap<String, (u32, u32)>,
    resolve_class: &mut F,
    json_cache: &mut HashMap<PathBuf, Option<Value>>,
) -> HashMap<String, DatasetEntry>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let mut merged: HashMap<String, DatasetEntry> = HashMap::new();
    let matched_per_json: HashSet<PathBuf> = index
        .per_json
        .values()
        .map(|(p, _)| p.clone())
        .collect();

    for jp in &index.extra_jsons {
        let Some(data) = load_json_cached(jp, json_cache).cloned() else {
            continue;
        };
        let allow_lm = !matched_per_json.contains(jp);
        let mut get_sz = |nm: &str| {
            get_image_size(
                &project.annotations,
                &project.image_path(nm),
                nm,
                dims_cache,
                0,
                0,
            )
        };
        let Some(entries) =
            parse_dataset_json_obj(&data, &index.lookup, &mut get_sz, resolve_class, allow_lm)
        else {
            continue;
        };
        for (img_name, ent) in entries {
            let cur = merged.entry(img_name).or_default();
            cur.anns.extend(ent.anns);
            if ent.recognized_empty {
                cur.recognized_empty = true;
            }
        }
    }
    merged
}

fn eval_per_image_json<F>(
    jp: &Path,
    by_stem_only: bool,
    name: &str,
    index: &LabelDirIndex,
    project: &Project,
    dims_cache: &mut HashMap<String, (u32, u32)>,
    resolve_class: &mut F,
    json_cache: &mut HashMap<PathBuf, Option<Value>>,
) -> Option<JsonParseResult>
where
    F: FnMut(ClassKey<'_>) -> usize,
{
    let data = load_json_cached(jp, json_cache)?.clone();
    if is_dataset_json_obj(&data) {
        return None;
    }
    if let Some(ip) = data.get("imagePath").and_then(|v| v.as_str()) {
        if let Some(matched_ip) = index.lookup.match_name(Some(ip)) {
            if matched_ip != name && by_stem_only {
                return None;
            }
        }
    }
    let (w, h) = if json_needs_image_size(&data) {
        let (hw, hh) = data
            .as_object()
            .map(size_hints_from_dict)
            .unwrap_or((0, 0));
        get_image_size(
            &project.annotations,
            &project.image_path(name),
            name,
            dims_cache,
            hw,
            hh,
        )
    } else {
        (0, 0)
    };
    Some(parse_per_image_json_obj(&data, w, h, resolve_class))
}

fn detect_folder_labels_detail(project: &Project, label_dir: &Path) -> (Option<&'static str>, bool) {
    let index = scan_label_dir(label_dir, &project.images);
    let mut dims_cache = HashMap::new();
    let mut json_cache = HashMap::new();
    let mut dummy = |_: ClassKey<'_>| 0usize;

    let dataset_entries = collect_dataset_entries(
        &index,
        project,
        &mut dims_cache,
        &mut dummy,
        &mut json_cache,
    );

    let mut has_boxes = false;
    let mut has_recognized_empty = false;
    let mut has_yolo_obb = false;
    let mut has_dota = false;
    let mut has_other = false;
    let mut has_json = false;

    for name in &project.images {
        if let Some(tf) = index.per_txt.get(name) {
            if let Ok(raw) = std::fs::read_to_string(tf) {
                let (w, h) = get_image_size(
                    &project.annotations,
                    &project.image_path(name),
                    name,
                    &mut dims_cache,
                    0,
                    0,
                );
                if w > 0 && h > 0 {
                    let tres = parse_txt_content(&raw, w, h, &mut dummy);
                    if !tres.anns.is_empty() {
                        has_boxes = true;
                        has_yolo_obb |= tres.has_yolo_obb;
                        has_dota |= tres.has_dota;
                        has_other |= tres.has_other;
                        continue;
                    }
                    if tres.recognized_empty {
                        has_recognized_empty = true;
                        if tres.saw_dota_header {
                            has_dota = true;
                        }
                    }
                }
            }
        }

        if let Some((jp, by_stem_only)) = index.per_json.get(name) {
            if let Some(jres) = eval_per_image_json(
                jp,
                *by_stem_only,
                name,
                &index,
                project,
                &mut dims_cache,
                &mut dummy,
                &mut json_cache,
            ) {
                if !jres.anns.is_empty() {
                    has_boxes = true;
                    has_json = true;
                    continue;
                }
                if jres.recognized_empty {
                    has_recognized_empty = true;
                    has_json = true;
                }
            }
        }

        if let Some(dent) = dataset_entries.get(name) {
            if !dent.anns.is_empty() {
                has_boxes = true;
                has_json = true;
            } else if dent.recognized_empty {
                has_recognized_empty = true;
                has_json = true;
            }
        }
    }

    if !has_boxes && !has_recognized_empty {
        return (None, false);
    }
    if has_yolo_obb && !has_dota && !has_other && !has_json {
        return (Some(YOLO_OBB), false);
    }
    let pure_dota = has_dota && !has_yolo_obb && !has_other && !has_json;
    (Some(DOTA), pure_dota)
}

pub fn detect_folder_labels(project: &Project, label_dir: &Path) -> Option<&'static str> {
    detect_folder_labels_detail(project, label_dir).0
}

fn resolve_for_project(
    project: &mut Project,
    names: Option<&Vec<String>>,
    key: ClassKey<'_>,
) -> usize {
    match key {
        ClassKey::Name(cname) => project.class_index(cname, true).unwrap_or(0),
        ClassKey::Id(id) => {
            if let Some(ns) = names {
                let cname = ns
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| format!("class_{id}"));
                project.class_index(&cname, true).unwrap_or(0)
            } else {
                while id >= project.classes.len() {
                    let cname = format!("class_{}", project.classes.len());
                    project.add_class(cname);
                }
                id
            }
        }
    }
}

fn import_from_dir(
    project: &mut Project,
    label_dir: &Path,
    target_images: &[String],
    overwrite: bool,
    allow_empty: bool,
) -> (usize, usize) {
    let names = read_names(label_dir);
    let index = scan_label_dir(label_dir, &project.images);
    let mut dims_cache = HashMap::new();
    let mut json_cache = HashMap::new();

    // Collect dataset entries by borrowing project's read-only data first?
    // Since resolve_class needs &mut project, load & parse dataset jsons using a clone of
    // project's image_path/annotations lookup, or call collect_dataset_entries cleanly.
    let project_root = project.root.clone();
    let existing_dims: HashMap<String, (u32, u32)> = project
        .annotations
        .iter()
        .filter(|(_, ia)| ia.width > 0 && ia.height > 0)
        .map(|(k, ia)| (k.clone(), (ia.width, ia.height)))
        .collect();

    let mut dataset_entries: HashMap<String, DatasetEntry> = HashMap::new();
    let matched_per_json: HashSet<PathBuf> =
        index.per_json.values().map(|(p, _)| p.clone()).collect();
    for jp in &index.extra_jsons {
        let Some(data) = load_json_cached(jp, &mut json_cache).cloned() else {
            continue;
        };
        let allow_lm = !matched_per_json.contains(jp);
        let mut get_sz = |nm: &str| {
            if let Some(&sz) = existing_dims.get(nm) {
                return sz;
            }
            if let Some(&sz) = dims_cache.get(nm) {
                return sz;
            }
            if let Some(img) = imageio::imread(&project_root.join(nm)) {
                let sz = (img.width(), img.height());
                dims_cache.insert(nm.to_string(), sz);
                return sz;
            }
            (0, 0)
        };
        let mut res_cls = |k: ClassKey<'_>| resolve_for_project(project, names.as_ref(), k);
        if let Some(entries) =
            parse_dataset_json_obj(&data, &index.lookup, &mut get_sz, &mut res_cls, allow_lm)
        {
            for (img_name, ent) in entries {
                let cur = dataset_entries.entry(img_name).or_default();
                cur.anns.extend(ent.anns);
                if ent.recognized_empty {
                    cur.recognized_empty = true;
                }
            }
        }
    }

    let mut updated = 0usize;
    let mut boxes = 0usize;

    for name in target_images {
        let mut chosen_anns: Option<Vec<Annotation>> = None;
        let mut is_empty_negative = false;

        // 1. Per-image .txt
        if let Some(tf) = index.per_txt.get(name) {
            let (w, h) = get_image_size(
                &project.annotations,
                &project_root.join(name),
                name,
                &mut dims_cache,
                0,
                0,
            );
            if w > 0 && h > 0 {
                if let Ok(raw) = std::fs::read_to_string(tf) {
                    let mut res_cls =
                        |k: ClassKey<'_>| resolve_for_project(project, names.as_ref(), k);
                    let tres = parse_txt_content(&raw, w, h, &mut res_cls);
                    if !tres.anns.is_empty() {
                        chosen_anns = Some(tres.anns);
                    } else if tres.recognized_empty {
                        is_empty_negative = true;
                    }
                }
            } else if !project.annotations.contains_key(name) {
                continue;
            }
        }

        // 2. Per-image .json
        if chosen_anns.is_none() {
            if let Some((jp, by_stem_only)) = index.per_json.get(name) {
                if let Some(data) = load_json_cached(jp, &mut json_cache).cloned() {
                    if !is_dataset_json_obj(&data) {
                        let skip_wrong_stem = data
                            .get("imagePath")
                            .and_then(|v| v.as_str())
                            .and_then(|ip| index.lookup.match_name(Some(ip)))
                            .map(|m| m != *name && *by_stem_only)
                            .unwrap_or(false);
                        if !skip_wrong_stem {
                            let (w, h) = if json_needs_image_size(&data) {
                                let (hw, hh) = data
                                    .as_object()
                                    .map(size_hints_from_dict)
                                    .unwrap_or((0, 0));
                                get_image_size(
                                    &project.annotations,
                                    &project_root.join(name),
                                    name,
                                    &mut dims_cache,
                                    hw,
                                    hh,
                                )
                            } else {
                                (0, 0)
                            };
                            let mut res_cls =
                                |k: ClassKey<'_>| resolve_for_project(project, names.as_ref(), k);
                            let jres = parse_per_image_json_obj(&data, w, h, &mut res_cls);
                            if !jres.anns.is_empty() {
                                chosen_anns = Some(jres.anns);
                            } else if jres.recognized_empty {
                                is_empty_negative = true;
                            }
                        }
                    }
                }
            }
        }

        // 3. Dataset-level .json
        if chosen_anns.is_none() {
            if let Some(dent) = dataset_entries.remove(name) {
                if !dent.anns.is_empty() {
                    chosen_anns = Some(dent.anns);
                } else if dent.recognized_empty {
                    is_empty_negative = true;
                }
            }
        }

        let anns = match chosen_anns {
            Some(a) => a,
            None => {
                if !(allow_empty && is_empty_negative) {
                    continue;
                }
                Vec::new()
            }
        };

        let (w, h) = get_image_size(
            &project.annotations,
            &project_root.join(name),
            name,
            &mut dims_cache,
            0,
            0,
        );
        if w == 0 || h == 0 {
            continue;
        }

        let count = anns.len();
        {
            let ia = project.get_mut(name);
            ia.width = w;
            ia.height = h;
            if overwrite {
                ia.annotations = anns;
            } else {
                ia.annotations.extend(anns);
            }
        }
        project.save_annotations(name, true);
        updated += 1;
        boxes += count;
    }

    (updated, boxes)
}

/// Returns `(images_updated, boxes_imported)`.
pub fn import_labels(project: &mut Project, label_dir: &Path, overwrite: bool) -> (usize, usize) {
    let resolved = clean_path(label_dir);
    let root_clean = clean_path(&project.root);
    let dir_val = if let Ok(rel) = resolved.strip_prefix(&root_clean) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() || s == "." {
            String::new()
        } else {
            s
        }
    } else {
        resolved.to_string_lossy().to_string()
    };
    project
        .settings
        .insert("label_dir".to_string(), Value::String(dir_val));

    let (detected_fmt, pure_dota) = detect_folder_labels_detail(project, label_dir);
    if detected_fmt == Some(YOLO_OBB) {
        project
            .settings
            .insert("label_format".to_string(), Value::String(YOLO_OBB.to_string()));
    } else if detected_fmt == Some(DOTA)
        && (!project.settings.contains_key("label_format") || pure_dota)
    {
        project
            .settings
            .insert("label_format".to_string(), Value::String(DOTA.to_string()));
    }

    let images = project.images.clone();
    let (updated, boxes) = import_from_dir(project, label_dir, &images, overwrite, true);
    project.save_meta();
    (updated, boxes)
}

/// Import non-empty `.txt` / `.json` annotations only for images lacking saved RotaLabel annotations.
pub fn import_missing_labels(
    project: &mut Project,
    label_dir: &Path,
    missing_images: &[String],
) -> (usize, usize) {
    if missing_images.is_empty() {
        return (0, 0);
    }
    let (updated, boxes) = import_from_dir(project, label_dir, missing_images, true, false);
    if updated > 0 {
        project.save_meta();
    }
    (updated, boxes)
}
