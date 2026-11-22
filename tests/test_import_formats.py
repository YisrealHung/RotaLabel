"""Tests for automatic import and format adaptation of arbitrary .txt and .json annotation files."""
from __future__ import annotations

import json

import numpy as np
import pytest

from rotalabel import imageio, importers
from rotalabel.model import BBOX, OBB, Annotation
from rotalabel.project_io import Project

W, H = 200, 100


def _make_img(folder, name, w=W, h=H):
    folder.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(folder / name, np.zeros((h, w, 3), np.uint8))


def test_yolo_bbox_5tok_autoload_with_and_without_names(tmp_path):
    # With classes.txt
    r1 = tmp_path / "with_classes"
    _make_img(r1, "a.png")
    (r1 / "classes.txt").write_text("\ufeffcat\ndog\n", encoding="utf-8")
    (r1 / "a.txt").write_text("1 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    p1 = Project.open(r1)
    assert p1.label_format == "dota"
    assert p1.auto_imported == (1, 1)
    assert p1.class_names() == ["cat", "dog"]
    ann = p1.get("a.png").annotations[0]
    assert ann.kind == BBOX and ann.cls == 1
    assert (ann.cx, ann.cy, ann.w, ann.h) == pytest.approx((100.0, 50.0, 40.0, 40.0))
    assert (r1 / "a.txt").read_text(encoding="utf-8").startswith("imagesource:rotalabel")

    # With data.yaml and without classes.txt
    r2 = tmp_path / "with_yaml"
    _make_img(r2, "b.png")
    (r2 / "data.yaml").write_text("names:\n  0: apple\n  1: pear\n", encoding="utf-8")
    (r2 / "b.txt").write_text("0 0.25 0.5 0.1 0.2\n", encoding="utf-8")
    p2 = Project.open(r2)
    assert p2.class_names() == ["apple", "pear"]
    assert p2.get("b.png").annotations[0].cls == 0

    # Without any names file
    r3 = tmp_path / "no_names"
    _make_img(r3, "c.png")
    (r3 / "c.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    p3 = Project.open(r3)
    assert p3.class_names() == ["class_0", "class_1", "class_2"]
    assert p3.get("c.png").annotations[0].cls == 2


def test_yolo_bbox_conf_and_6tok_obb_norm_and_pixel(tmp_path):
    root = tmp_path / "six"
    _make_img(root, "a.png")
    (root / "classes.txt").write_text("item\n", encoding="utf-8")
    (root / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.4 0.95\n"     # YOLO bbox + conf (normalized, 0 <= conf <= 1)
        "0 0.3 0.5 0.2 0.2 30.0\n"     # normalized OBB (angle = 30)
        "0 120 60 40 20 -15.0\n",      # pixel OBB (angle = -15)
        encoding="utf-8",
    )
    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (1, 3)
    anns = p.get("a.png").annotations
    assert anns[0].kind == BBOX
    assert (anns[0].cx, anns[0].cy, anns[0].w, anns[0].h) == pytest.approx((100.0, 50.0, 40.0, 40.0))
    assert anns[1].kind == OBB and anns[1].angle == pytest.approx(30.0)
    assert (anns[1].cx, anns[1].cy, anns[1].w, anns[1].h) == pytest.approx((60.0, 50.0, 40.0, 20.0))
    assert anns[2].kind == OBB and anns[2].angle == pytest.approx(-15.0)
    assert (anns[2].cx, anns[2].cy, anns[2].w, anns[2].h) == pytest.approx((120.0, 60.0, 40.0, 20.0))


def test_yolo_obb_with_conf_stays_yolo_obb_and_rewrites_clean_9tok(tmp_path):
    root = tmp_path / "yobb_conf"
    _make_img(root, "a.png")
    (root / "classes.txt").write_text("nail\n", encoding="utf-8")
    (root / "a.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4 0.87\n", encoding="utf-8")
    p = Project.open(root)
    assert p.label_format == "yolo_obb"
    assert p.auto_imported == (1, 1)
    tokens = (root / "a.txt").read_text(encoding="utf-8").strip().split()
    assert len(tokens) == 9 and tokens[0] == "0"


def test_yolo_seg_polygon_fits_obb(tmp_path):
    root = tmp_path / "yseg"
    _make_img(root, "a.png")
    (root / "classes.txt").write_text("part\n", encoding="utf-8")
    # 6-vertex hexagon (1 + 12 = 13 tokens)
    (root / "a.txt").write_text(
        "0 0.3 0.2 0.5 0.2 0.6 0.5 0.5 0.8 0.3 0.8 0.2 0.5\n",
        encoding="utf-8",
    )
    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (1, 1)
    ann = p.get("a.png").annotations[0]
    assert ann.kind == OBB
    assert ann.cx == pytest.approx(80.0, abs=2.0)
    assert ann.cy == pytest.approx(50.0, abs=2.0)


def test_dota_variations_and_copied_rotalabel_sidecars(tmp_path):
    root = tmp_path / "dota_vars"
    _make_img(root, "a.png")
    _make_img(root, "b.png")
    _make_img(root, "c.png")
    # Comma-separated + BOM + comments + space in class name
    (root / "a.txt").write_text(
        "\ufeff# comment line\n"
        "// cpp comment\n"
        "30, 40, 70, 40, 70, 60, 30, 60, small car, 0\n"
        "10 10 40 10 40 30 10 30 big bus 0\n"
        "110 30 130 30 130 70 110 70 2 0\n",  # numeric class in DOTA
        encoding="utf-8",
    )
    # Copied RotaLabel DOTA sidecar without rotalabel_project/
    (root / "b.txt").write_text(
        "imagesource:rotalabel\ngsd:null\n20 20 60 20 60 50 20 50 truck 0\n",
        encoding="utf-8",
    )
    # Header-only checked negative
    (root / "c.txt").write_text("imagesource:rotalabel\ngsd:null\n", encoding="utf-8")

    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (3, 4)
    assert [p.class_names()[a.cls] for a in p.get("a.png").annotations] == ["small car", "big_bus", "class_2"]
    assert p.class_names()[p.get("b.png").annotations[0].cls] == "truck"
    assert p.get("c.png").annotations == []


def test_text_class_xyxy_corners_and_kitti(tmp_path):
    root = tmp_path / "misc_txt"
    _make_img(root, "a.png")
    _make_img(root, "b.png")
    (root / "a.txt").write_text(
        "cat 10 20 80 60\n"
        "10,20,80,60,dog\n"
        "bird 0.9 20 10 60 50\n"
        "pedestrian 0.0 0 -0.2 30 10 70 50 1.7 0.5 0.5 1 2 3 0\n",
        encoding="utf-8",
    )
    (root / "b.txt").write_text("100 20 140 20 140 60 100 60\n", encoding="utf-8")
    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (2, 5)
    anns = p.get("a.png").annotations
    assert [p.class_names()[a.cls] for a in anns] == ["cat", "dog", "bird", "pedestrian"]
    assert (anns[0].cx, anns[0].cy, anns[0].w, anns[0].h) == pytest.approx((45.0, 40.0, 70.0, 40.0))
    assert (anns[2].cx, anns[2].cy, anns[2].w, anns[2].h) == pytest.approx((40.0, 30.0, 40.0, 40.0))
    assert (anns[3].cx, anns[3].cy, anns[3].w, anns[3].h) == pytest.approx((50.0, 30.0, 40.0, 40.0))
    assert p.get("b.png").annotations[0].cls == 0


def test_labelme_json_formats(tmp_path):
    root = tmp_path / "labelme"
    _make_img(root, "a.png")
    _make_img(root, "b.png")
    _make_img(root, "c.png")
    # a.json: rectangle with reversed corners + rotation 4-point OBB + polygon
    (root / "a.json").write_text(json.dumps({
        "version": "5.0.1",
        "imagePath": "a.png",
        "imageWidth": W,
        "imageHeight": H,
        "shapes": [
            {"label": "box", "shape_type": "rectangle", "points": [[70, 60], [30, 40]]},
            {"label": "rot", "shape_type": "rotation", "points": [[130, 30], [130, 70], [110, 70], [110, 30]]},
            {"label": "poly", "shape_type": "polygon", "points": [[10, 10], [30, 10], [35, 30], [15, 35]]},
        ],
    }), encoding="utf-8")
    # b.json: empty shapes negative
    (root / "b.json").write_text(json.dumps({
        "version": "5.0.1",
        "imagePath": "b.png",
        "shapes": [],
    }), encoding="utf-8")
    # mismatched filename for c.png via imagePath
    (root / "custom_labelme_c.json").write_text(json.dumps({
        "imagePath": "subdir/c.png",
        "shapes": [{"label": "chip", "shape_type": "rectangle", "points": [[10, 10], [50, 40]]}],
    }), encoding="utf-8")

    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (3, 4)
    assert set(p.class_names()) == {"box", "rot", "poly", "chip"}
    a_anns = p.get("a.png").annotations
    assert [p.class_names()[a.cls] for a in a_anns] == ["box", "rot", "poly"]
    assert a_anns[0].kind == BBOX and (a_anns[0].cx, a_anns[0].cy, a_anns[0].w, a_anns[0].h) == pytest.approx((50, 50, 40, 20))
    assert a_anns[1].kind == OBB
    assert a_anns[2].kind == OBB
    assert p.get("b.png").annotations == []
    assert p.class_names()[p.get("c.png").annotations[0].cls] == "chip"
    assert (root / "a.txt").read_text(encoding="utf-8").startswith("imagesource:rotalabel")


def test_coco_and_coco_obb_dataset_json(tmp_path):
    root = tmp_path / "coco"
    _make_img(root, "img1.png")
    _make_img(root, "img2.png")
    _make_img(root, "neg.png")
    rot = Annotation(1, 120, 50, 40, 20, 30.0, OBB)
    corners = [round(float(v), 2) for xy in rot.corners() for v in xy]
    (root / "_annotations.coco.json").write_text(json.dumps({
        "categories": [
            {"id": 2, "name": "screw"},
            {"id": 1, "name": "nail"},
        ],
        "images": [
            {"id": 10, "file_name": "train/images/img1.png", "width": W, "height": H},
            {"id": 11, "file_name": "img2.png", "width": W, "height": H},
            {"id": 12, "file_name": "neg.png", "width": W, "height": H},
        ],
        "annotations": [
            {"id": 1, "image_id": 10, "category_id": 1, "bbox": [30, 40, 40, 20], "kind": "bbox"},
            {"id": 2, "image_id": 10, "category_id": 2, "rbox": [120, 50, 40, 20, 30], "kind": "obb"},
            {"id": 3, "image_id": 11, "category_id": 2, "segmentation": [corners], "bbox": [0, 0, 10, 10]},
        ],
    }), encoding="utf-8")

    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (3, 3)
    assert p.class_names() == ["nail", "screw"]  # sorted by category id: 1 then 2
    a1 = p.get("img1.png").annotations
    assert a1[0].cls == 0 and a1[0].kind == BBOX
    assert a1[1].cls == 1 and a1[1].kind == OBB and a1[1].angle == pytest.approx(30.0)
    a2 = p.get("img2.png").annotations[0]
    assert a2.cls == 1 and a2.kind == OBB
    assert p.get("neg.png").annotations == []


def test_rotalabel_createml_supervisely_labelstudio_via_generic_json(tmp_path):
    root = tmp_path / "all_jsons"
    _make_img(root, "native.png")
    _make_img(root, "svly.png")
    _make_img(root, "cml.png")
    _make_img(root, "ls.png")
    _make_img(root, "via.png")
    _make_img(root, "rf.png")

    # RotaLabel native JSON
    (root / "native.json").write_text(json.dumps({
        "width": W, "height": H,
        "annotations": [{"label": "bolt", "cx": 50, "cy": 50, "w": 40, "h": 20, "angle": 15, "kind": "obb"}],
    }), encoding="utf-8")

    # Supervisely JSON
    (root / "svly.json").write_text(json.dumps({
        "size": {"width": W, "height": H},
        "objects": [{"classTitle": "gear", "geometryType": "rectangle", "points": {"exterior": [[20, 10], [60, 50]]}}],
    }), encoding="utf-8")

    # Roboflow inference / generic normalized JSON
    (root / "rf.json").write_text(json.dumps({
        "predictions": [
            {"class": "chip", "x": 0.5, "y": 0.5, "width": 0.2, "height": 0.4, "confidence": 0.9},
        ],
    }), encoding="utf-8")

    # CreateML JSON
    (root / "createml.json").write_text(json.dumps([
        {"image": "cml.png", "annotations": [{"label": "pin", "coordinates": {"x": 80, "y": 40, "width": 30, "height": 20}}]},
    ]), encoding="utf-8")

    # Label Studio JSON (rotated rectangle around top-left corner + polygon)
    (root / "ls.json").write_text(json.dumps([
        {
            "data": {"image": "/data/local-files/?d=imgs/deadbeef-ls.png"},
            "annotations": [{
                "result": [
                    {
                        "type": "rectanglelabels",
                        "original_width": W,
                        "original_height": H,
                        "value": {"x": 10.0, "y": 20.0, "width": 20.0, "height": 20.0, "rotation": 90.0, "rectanglelabels": ["ls_rot"]},
                    },
                    {
                        "type": "polygonlabels",
                        "original_width": W,
                        "original_height": H,
                        "value": {"points": [[50, 10], [70, 10], [70, 40], [50, 40]], "polygonlabels": ["ls_poly"]},
                    },
                ],
            }],
        },
    ]), encoding="utf-8")

    # VIA JSON
    (root / "via.json").write_text(json.dumps({
        "via1": {
            "filename": "via.png",
            "regions": [
                {"shape_attributes": {"name": "rect", "x": 10, "y": 10, "width": 40, "height": 20},
                 "region_attributes": {"label": "via_box"}},
            ],
        },
    }), encoding="utf-8")

    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (6, 7)

    n_ann = p.get("native.png").annotations[0]
    assert n_ann.kind == OBB and n_ann.angle == pytest.approx(15.0)
    s_ann = p.get("svly.png").annotations[0]
    assert s_ann.kind == BBOX and (s_ann.cx, s_ann.cy, s_ann.w, s_ann.h) == pytest.approx((40, 30, 40, 40))
    rf_ann = p.get("rf.png").annotations[0]
    assert (rf_ann.cx, rf_ann.cy, rf_ann.w, rf_ann.h) == pytest.approx((100, 50, 40, 40))
    c_ann = p.get("cml.png").annotations[0]
    assert (c_ann.cx, c_ann.cy, c_ann.w, c_ann.h) == pytest.approx((80, 40, 30, 20))
    ls_anns = p.get("ls.png").annotations
    # top-left (20, 20), w=40, h=20 rotated 90 deg CW around top-left -> center (20 - 10, 20 + 20) = (10, 40)
    assert ls_anns[0].kind == OBB and (ls_anns[0].cx, ls_anns[0].cy) == pytest.approx((10.0, 40.0))
    assert ls_anns[1].kind == OBB
    v_ann = p.get("via.png").annotations[0]
    assert (v_ann.cx, v_ann.cy, v_ann.w, v_ann.h) == pytest.approx((30, 20, 40, 20))


def test_mixed_folder_dedup_and_unrelated_files_ignored(tmp_path):
    root = tmp_path / "mixed"
    _make_img(root, "a.png")
    _make_img(root, "b.png")
    # Both a.txt and a.json exist for a.png -> .txt wins without duplication
    (root / "a.txt").write_text("cat 10 10 50 50\n", encoding="utf-8")
    (root / "a.json").write_text(json.dumps({
        "shapes": [{"label": "other", "shape_type": "rectangle", "points": [[0, 0], [10, 10]]}],
    }), encoding="utf-8")
    # b.json is LabelMe
    (root / "b.json").write_text(json.dumps({
        "shapes": [{"label": "dog", "shape_type": "rectangle", "points": [[20, 20], [60, 60]]}],
    }), encoding="utf-8")
    # Unrelated JSON and prose TXT should be ignored
    (root / "config.json").write_text('{"foo": "bar"}', encoding="utf-8")

    p = Project.open(root)
    assert p.auto_imported == (2, 2)
    assert len(p.get("a.png").annotations) == 1
    assert p.class_names()[p.get("a.png").annotations[0].cls] == "cat"
    assert len(p.get("b.png").annotations) == 1
    assert p.class_names()[p.get("b.png").annotations[0].cls] == "dog"

    # Folder with ONLY unrelated JSON is NOT adopted
    only_unrelated = tmp_path / "only_unrelated"
    _make_img(only_unrelated, "x.png")
    (only_unrelated / "x.json").write_text('{"foo": "bar"}', encoding="utf-8")
    q = Project.open(only_unrelated)
    assert "label_format" not in q.settings
    assert q.auto_imported == (0, 0)


def test_previously_opened_empty_project_and_new_images_recovery(tmp_path):
    # Case 1: folder was previously opened when .json wasn't supported (project.json has default object, no label_format, 0 annotations)
    r1 = tmp_path / "recover"
    _make_img(r1, "a.png")
    (r1 / "rotalabel_project" / "annotations").mkdir(parents=True)
    (r1 / "rotalabel_project" / "project.json").write_text(
        json.dumps({"version": 1, "classes": [{"name": "object", "color": "#e6194b"}], "settings": {}}),
        encoding="utf-8",
    )
    (r1 / "a.json").write_text(json.dumps({
        "shapes": [{"label": "defect", "shape_type": "rectangle", "points": [[10, 10], [50, 50]]}],
    }), encoding="utf-8")
    p1 = Project.open(r1)
    assert p1.label_format == "dota"
    assert p1.auto_imported == (1, 1)
    assert p1.class_names() == ["defect"]

    # Case 2: existing annotated project receives a new image + .json without clobbering existing edits
    r2 = tmp_path / "incremental"
    _make_img(r2, "a.png")
    p2 = Project.open(r2)
    ia = p2.get("a.png")
    ia.width, ia.height = W, H
    ia.annotations = [Annotation(0, 50, 50, 20, 20, 0.0, BBOX)]
    p2.save_annotations("a.png")

    # Add b.png + b.json and reopen
    _make_img(r2, "b.png")
    (r2 / "b.json").write_text(json.dumps({
        "shapes": [{"label": "scratch", "shape_type": "rectangle", "points": [[20, 20], [80, 60]]}],
    }), encoding="utf-8")
    # Also modify a.txt manually on disk? Re-opening must NOT clobber a.png's saved annotations
    p2_reopen = Project.open(r2)
    assert p2_reopen.auto_imported == (1, 1)
    assert len(p2_reopen.get("a.png").annotations) == 1
    assert p2_reopen.get("a.png").annotations[0].cx == pytest.approx(50.0)
    assert len(p2_reopen.get("b.png").annotations) == 1
    assert p2_reopen.class_names() == ["object", "scratch"]


def test_manual_import_from_separate_json_folder(tmp_path):
    imgs = tmp_path / "imgs"
    lbls = tmp_path / "json_labels"
    _make_img(imgs, "a.png")
    _make_img(imgs, "b.png")
    lbls.mkdir()
    (lbls / "a.json").write_text(json.dumps({
        "shapes": [{"label": "screw", "shape_type": "rectangle", "points": [[10, 10], [40, 30]]}],
    }), encoding="utf-8")
    (lbls / "b.json").write_text(json.dumps({
        "annotations": [{"label": "nut", "bbox": [0.5, 0.5, 0.2, 0.2], "box_format": "cxcywh", "normalized": True}],
    }), encoding="utf-8")

    p = Project.open(imgs)
    upd, boxes = importers.import_labels(p, lbls, overwrite=True)
    assert (upd, boxes) == (2, 2)
    assert p.label_format == "dota"
    assert (lbls / "a.txt").read_text(encoding="utf-8").startswith("imagesource:rotalabel")
    assert not (imgs / "a.txt").exists()
    assert (p.get("b.png").annotations[0].cx, p.get("b.png").annotations[0].w) == pytest.approx((100.0, 40.0))


def test_json_inside_txt_and_image_map_json(tmp_path):
    root = tmp_path / "edge"
    _make_img(root, "a.png")
    _make_img(root, "b.png")
    (root / "a.txt").write_text(json.dumps({
        "shapes": [{"label": "json_in_txt", "shape_type": "rectangle", "points": [[10, 10], [50, 30]]}],
    }), encoding="utf-8")
    (root / "map.json").write_text(json.dumps({
        "b.png": [{"label": "mapped", "xyxy": [20, 20, 60, 80]}],
    }), encoding="utf-8")

    p = Project.open(root)
    assert p.label_format == "dota"
    assert p.auto_imported == (2, 2)
    assert p.class_names()[p.get("a.png").annotations[0].cls] == "json_in_txt"
    b_ann = p.get("b.png").annotations[0]
    assert p.class_names()[b_ann.cls] == "mapped"
    assert (b_ann.cx, b_ann.cy, b_ann.w, b_ann.h) == pytest.approx((40.0, 50.0, 40.0, 60.0))
