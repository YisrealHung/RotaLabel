use std::collections::HashSet;
use std::path::Path;

use image::RgbImage;
use serde_json::json;
use tempfile::TempDir;

use rotalabel::imageio;
use rotalabel::importers;
use rotalabel::model::{Annotation, BoxKind};
use rotalabel::project_io::Project;

const W: u32 = 200;
const H: u32 = 100;

fn make_img(folder: &Path, name: &str) {
    std::fs::create_dir_all(folder).unwrap();
    imageio::imwrite(&folder.join(name), &RgbImage::new(W, H), 95).unwrap();
}

fn approx(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps, "{a} != {b}");
}

#[test]
fn test_yolo_bbox_5tok_autoload_with_and_without_names() {
    let tmp = TempDir::new().unwrap();

    // With classes.txt (including UTF-8 BOM)
    let r1 = tmp.path().join("with_classes");
    make_img(&r1, "a.png");
    std::fs::write(r1.join("classes.txt"), "\u{feff}cat\ndog\n").unwrap();
    std::fs::write(r1.join("a.txt"), "1 0.5 0.5 0.2 0.4\n").unwrap();
    let p1 = Project::open(&r1).unwrap();
    assert_eq!(p1.label_format(), "dota");
    assert_eq!(p1.auto_imported, (1, 1));
    assert_eq!(p1.class_names(), vec!["cat", "dog"]);
    let ann = &p1.get("a.png").unwrap().annotations[0];
    assert_eq!(ann.kind, BoxKind::Bbox);
    assert_eq!(ann.cls, 1);
    approx(ann.cx, 100.0, 1e-4);
    approx(ann.cy, 50.0, 1e-4);
    approx(ann.w, 40.0, 1e-4);
    approx(ann.h, 40.0, 1e-4);
    assert!(std::fs::read_to_string(r1.join("a.txt"))
        .unwrap()
        .starts_with("imagesource:rotalabel"));

    // With data.yaml and without classes.txt
    let r2 = tmp.path().join("with_yaml");
    make_img(&r2, "b.png");
    std::fs::write(r2.join("data.yaml"), "names:\n  0: apple\n  1: pear\n").unwrap();
    std::fs::write(r2.join("b.txt"), "0 0.25 0.5 0.1 0.2\n").unwrap();
    let p2 = Project::open(&r2).unwrap();
    assert_eq!(p2.class_names(), vec!["apple", "pear"]);
    assert_eq!(p2.get("b.png").unwrap().annotations[0].cls, 0);

    // Without any names file
    let r3 = tmp.path().join("no_names");
    make_img(&r3, "c.png");
    std::fs::write(r3.join("c.txt"), "2 0.5 0.5 0.2 0.2\n").unwrap();
    let p3 = Project::open(&r3).unwrap();
    assert_eq!(p3.class_names(), vec!["class_0", "class_1", "class_2"]);
    assert_eq!(p3.get("c.png").unwrap().annotations[0].cls, 2);
}

#[test]
fn test_yolo_bbox_conf_and_6tok_obb_norm_and_pixel() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("six");
    make_img(&root, "a.png");
    std::fs::write(root.join("classes.txt"), "item\n").unwrap();
    std::fs::write(
        root.join("a.txt"),
        "0 0.5 0.5 0.2 0.4 0.95\n0 0.3 0.5 0.2 0.2 30.0\n0 120 60 40 20 -15.0\n",
    )
    .unwrap();
    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (1, 3));
    let anns = &p.get("a.png").unwrap().annotations;
    assert_eq!(anns[0].kind, BoxKind::Bbox);
    approx(anns[0].cx, 100.0, 1e-4);
    approx(anns[0].w, 40.0, 1e-4);
    assert_eq!(anns[1].kind, BoxKind::Obb);
    approx(anns[1].angle, 30.0, 1e-4);
    approx(anns[1].cx, 60.0, 1e-4);
    assert_eq!(anns[2].kind, BoxKind::Obb);
    approx(anns[2].angle, -15.0, 1e-4);
    approx(anns[2].cx, 120.0, 1e-4);
}

#[test]
fn test_yolo_obb_with_conf_stays_yolo_obb_and_rewrites_clean_9tok() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("yobb_conf");
    make_img(&root, "a.png");
    std::fs::write(root.join("classes.txt"), "nail\n").unwrap();
    std::fs::write(
        root.join("a.txt"),
        "0 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4 0.87\n",
    )
    .unwrap();
    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "yolo_obb");
    assert_eq!(p.auto_imported, (1, 1));
    let raw = std::fs::read_to_string(root.join("a.txt")).unwrap();
    let toks: Vec<&str> = raw.split_whitespace().collect();
    assert_eq!(toks.len(), 9);
    assert_eq!(toks[0], "0");
}

#[test]
fn test_yolo_seg_polygon_fits_obb() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("yseg");
    make_img(&root, "a.png");
    std::fs::write(root.join("classes.txt"), "part\n").unwrap();
    std::fs::write(
        root.join("a.txt"),
        "0 0.3 0.2 0.5 0.2 0.6 0.5 0.5 0.8 0.3 0.8 0.2 0.5\n",
    )
    .unwrap();
    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (1, 1));
    let ann = &p.get("a.png").unwrap().annotations[0];
    assert_eq!(ann.kind, BoxKind::Obb);
    approx(ann.cx, 80.0, 2.0);
    approx(ann.cy, 50.0, 2.0);
}

#[test]
fn test_dota_variations_and_copied_rotalabel_sidecars() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("dota_vars");
    make_img(&root, "a.png");
    make_img(&root, "b.png");
    make_img(&root, "c.png");
    std::fs::write(
        root.join("a.txt"),
        "\u{feff}# comment line\n// cpp comment\n30, 40, 70, 40, 70, 60, 30, 60, small car, 0\n10 10 40 10 40 30 10 30 big bus 0\n110 30 130 30 130 70 110 70 2 0\n",
    )
    .unwrap();
    std::fs::write(
        root.join("b.txt"),
        "imagesource:rotalabel\ngsd:null\n20 20 60 20 60 50 20 50 truck 0\n",
    )
    .unwrap();
    std::fs::write(root.join("c.txt"), "imagesource:rotalabel\ngsd:null\n").unwrap();

    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (3, 4));
    let names = p.class_names();
    let a_cls: Vec<&str> = p
        .get("a.png")
        .unwrap()
        .annotations
        .iter()
        .map(|a| names[a.cls].as_str())
        .collect();
    assert_eq!(a_cls, vec!["small car", "big_bus", "class_2"]);
    assert_eq!(
        names[p.get("b.png").unwrap().annotations[0].cls],
        "truck"
    );
    assert!(p.get("c.png").unwrap().annotations.is_empty());
}

#[test]
fn test_text_class_xyxy_corners_and_kitti() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("misc_txt");
    make_img(&root, "a.png");
    make_img(&root, "b.png");
    std::fs::write(
        root.join("a.txt"),
        "cat 10 20 80 60\n10,20,80,60,dog\nbird 0.9 20 10 60 50\npedestrian 0.0 0 -0.2 30 10 70 50 1.7 0.5 0.5 1 2 3 0\n",
    )
    .unwrap();
    std::fs::write(root.join("b.txt"), "100 20 140 20 140 60 100 60\n").unwrap();
    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (2, 5));
    let names = p.class_names();
    let anns = &p.get("a.png").unwrap().annotations;
    let got: Vec<&str> = anns.iter().map(|a| names[a.cls].as_str()).collect();
    assert_eq!(got, vec!["cat", "dog", "bird", "pedestrian"]);
    approx(anns[0].cx, 45.0, 1e-4);
    approx(anns[0].w, 70.0, 1e-4);
    approx(anns[2].cx, 40.0, 1e-4);
    approx(anns[3].cx, 50.0, 1e-4);
    assert_eq!(p.get("b.png").unwrap().annotations[0].cls, 0);
}

#[test]
fn test_labelme_json_formats() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("labelme");
    make_img(&root, "a.png");
    make_img(&root, "b.png");
    make_img(&root, "c.png");

    std::fs::write(
        root.join("a.json"),
        serde_json::to_string(&json!({
            "version": "5.0.1",
            "imagePath": "a.png",
            "imageWidth": W,
            "imageHeight": H,
            "shapes": [
                {"label": "box", "shape_type": "rectangle", "points": [[70, 60], [30, 40]]},
                {"label": "rot", "shape_type": "rotation", "points": [[130, 30], [130, 70], [110, 70], [110, 30]]},
                {"label": "poly", "shape_type": "polygon", "points": [[10, 10], [30, 10], [35, 30], [15, 35]]},
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("b.json"),
        serde_json::to_string(&json!({
            "version": "5.0.1",
            "imagePath": "b.png",
            "shapes": []
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("custom_labelme_c.json"),
        serde_json::to_string(&json!({
            "imagePath": "subdir/c.png",
            "shapes": [{"label": "chip", "shape_type": "rectangle", "points": [[10, 10], [50, 40]]}]
        }))
        .unwrap(),
    )
    .unwrap();

    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (3, 4));
    let names = p.class_names();
    let name_set: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
    assert_eq!(name_set, HashSet::from(["box", "rot", "poly", "chip"]));
    let a_anns = &p.get("a.png").unwrap().annotations;
    let a_cls: Vec<&str> = a_anns.iter().map(|a| names[a.cls].as_str()).collect();
    assert_eq!(a_cls, vec!["box", "rot", "poly"]);
    assert_eq!(a_anns[0].kind, BoxKind::Bbox);
    approx(a_anns[0].cx, 50.0, 1e-4);
    assert_eq!(a_anns[1].kind, BoxKind::Obb);
    assert_eq!(a_anns[2].kind, BoxKind::Obb);
    assert!(p.get("b.png").unwrap().annotations.is_empty());
    assert_eq!(names[p.get("c.png").unwrap().annotations[0].cls], "chip");
    assert!(std::fs::read_to_string(root.join("a.txt"))
        .unwrap()
        .starts_with("imagesource:rotalabel"));
}

#[test]
fn test_coco_and_coco_obb_dataset_json() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("coco");
    make_img(&root, "img1.png");
    make_img(&root, "img2.png");
    make_img(&root, "neg.png");
    let rot = Annotation::new(1, 120.0, 50.0, 40.0, 20.0, 30.0, BoxKind::Obb);
    let corners: Vec<f64> = rot
        .corners()
        .iter()
        .flat_map(|p| [(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0])
        .collect();

    std::fs::write(
        root.join("_annotations.coco.json"),
        serde_json::to_string(&json!({
            "categories": [
                {"id": 2, "name": "screw"},
                {"id": 1, "name": "nail"}
            ],
            "images": [
                {"id": 10, "file_name": "train/images/img1.png", "width": W, "height": H},
                {"id": 11, "file_name": "img2.png", "width": W, "height": H},
                {"id": 12, "file_name": "neg.png", "width": W, "height": H}
            ],
            "annotations": [
                {"id": 1, "image_id": 10, "category_id": 1, "bbox": [30, 40, 40, 20], "kind": "bbox"},
                {"id": 2, "image_id": 10, "category_id": 2, "rbox": [120, 50, 40, 20, 30], "kind": "obb"},
                {"id": 3, "image_id": 11, "category_id": 2, "segmentation": [corners], "bbox": [0, 0, 10, 10]}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (3, 3));
    assert_eq!(p.class_names(), vec!["nail", "screw"]);
    let a1 = &p.get("img1.png").unwrap().annotations;
    assert_eq!(a1[0].cls, 0);
    assert_eq!(a1[0].kind, BoxKind::Bbox);
    assert_eq!(a1[1].cls, 1);
    assert_eq!(a1[1].kind, BoxKind::Obb);
    approx(a1[1].angle, 30.0, 1e-4);
    let a2 = &p.get("img2.png").unwrap().annotations[0];
    assert_eq!(a2.cls, 1);
    assert_eq!(a2.kind, BoxKind::Obb);
    assert!(p.get("neg.png").unwrap().annotations.is_empty());
}

#[test]
fn test_rotalabel_createml_supervisely_labelstudio_via_generic_json() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("all_jsons");
    for n in ["native.png", "svly.png", "cml.png", "ls.png", "via.png", "rf.png"] {
        make_img(&root, n);
    }

    std::fs::write(
        root.join("native.json"),
        serde_json::to_string(&json!({
            "width": W, "height": H,
            "annotations": [{"label": "bolt", "cx": 50, "cy": 50, "w": 40, "h": 20, "angle": 15, "kind": "obb"}]
        }))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        root.join("svly.json"),
        serde_json::to_string(&json!({
            "size": {"width": W, "height": H},
            "objects": [{"classTitle": "gear", "geometryType": "rectangle", "points": {"exterior": [[20, 10], [60, 50]]}}]
        }))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        root.join("rf.json"),
        serde_json::to_string(&json!({
            "predictions": [{"class": "chip", "x": 0.5, "y": 0.5, "width": 0.2, "height": 0.4, "confidence": 0.9}]
        }))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        root.join("createml.json"),
        serde_json::to_string(&json!([
            {"image": "cml.png", "annotations": [{"label": "pin", "coordinates": {"x": 80, "y": 40, "width": 30, "height": 20}}]}
        ]))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        root.join("ls.json"),
        serde_json::to_string(&json!([{
            "data": {"image": "/data/local-files/?d=imgs/deadbeef-ls.png"},
            "annotations": [{
                "result": [
                    {
                        "type": "rectanglelabels",
                        "original_width": W,
                        "original_height": H,
                        "value": {"x": 10.0, "y": 20.0, "width": 20.0, "height": 20.0, "rotation": 90.0, "rectanglelabels": ["ls_rot"]}
                    },
                    {
                        "type": "polygonlabels",
                        "original_width": W,
                        "original_height": H,
                        "value": {"points": [[50, 10], [70, 10], [70, 40], [50, 40]], "polygonlabels": ["ls_poly"]}
                    }
                ]
            }]
        }]))
        .unwrap(),
    )
    .unwrap();

    std::fs::write(
        root.join("via.json"),
        serde_json::to_string(&json!({
            "via1": {
                "filename": "via.png",
                "regions": [{
                    "shape_attributes": {"name": "rect", "x": 10, "y": 10, "width": 40, "height": 20},
                    "region_attributes": {"label": "via_box"}
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (6, 7));

    let n_ann = &p.get("native.png").unwrap().annotations[0];
    assert_eq!(n_ann.kind, BoxKind::Obb);
    approx(n_ann.angle, 15.0, 1e-4);

    let s_ann = &p.get("svly.png").unwrap().annotations[0];
    assert_eq!(s_ann.kind, BoxKind::Bbox);
    approx(s_ann.cx, 40.0, 1e-4);

    let rf_ann = &p.get("rf.png").unwrap().annotations[0];
    approx(rf_ann.cx, 100.0, 1e-4);
    approx(rf_ann.h, 40.0, 1e-4);

    let c_ann = &p.get("cml.png").unwrap().annotations[0];
    approx(c_ann.cx, 80.0, 1e-4);

    let ls_anns = &p.get("ls.png").unwrap().annotations;
    assert_eq!(ls_anns[0].kind, BoxKind::Obb);
    approx(ls_anns[0].cx, 10.0, 1e-4);
    approx(ls_anns[0].cy, 40.0, 1e-4);
    assert_eq!(ls_anns[1].kind, BoxKind::Obb);

    let v_ann = &p.get("via.png").unwrap().annotations[0];
    approx(v_ann.cx, 30.0, 1e-4);
}

#[test]
fn test_mixed_folder_dedup_and_unrelated_files_ignored() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("mixed");
    make_img(&root, "a.png");
    make_img(&root, "b.png");
    std::fs::write(root.join("a.txt"), "cat 10 10 50 50\n").unwrap();
    std::fs::write(
        root.join("a.json"),
        serde_json::to_string(&json!({
            "shapes": [{"label": "other", "shape_type": "rectangle", "points": [[0, 0], [10, 10]]}]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("b.json"),
        serde_json::to_string(&json!({
            "shapes": [{"label": "dog", "shape_type": "rectangle", "points": [[20, 20], [60, 60]]}]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(root.join("config.json"), r#"{"foo": "bar"}"#).unwrap();

    let p = Project::open(&root).unwrap();
    assert_eq!(p.auto_imported, (2, 2));
    assert_eq!(p.get("a.png").unwrap().annotations.len(), 1);
    assert_eq!(
        p.class_names()[p.get("a.png").unwrap().annotations[0].cls],
        "cat"
    );
    assert_eq!(p.get("b.png").unwrap().annotations.len(), 1);
    assert_eq!(
        p.class_names()[p.get("b.png").unwrap().annotations[0].cls],
        "dog"
    );

    let only_unrelated = tmp.path().join("only_unrelated");
    make_img(&only_unrelated, "x.png");
    std::fs::write(only_unrelated.join("x.json"), r#"{"foo": "bar"}"#).unwrap();
    let q = Project::open(&only_unrelated).unwrap();
    assert!(!q.settings.contains_key("label_format"));
    assert_eq!(q.auto_imported, (0, 0));
}

#[test]
fn test_previously_opened_empty_project_and_new_images_recovery() {
    let tmp = TempDir::new().unwrap();

    // Case 1: folder previously opened without label_format and with 0 annotations
    let r1 = tmp.path().join("recover");
    make_img(&r1, "a.png");
    std::fs::create_dir_all(r1.join("rotalabel_project/annotations")).unwrap();
    std::fs::write(
        r1.join("rotalabel_project/project.json"),
        serde_json::to_string(&json!({
            "version": 1,
            "classes": [{"name": "object", "color": "#e6194b"}],
            "settings": {}
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        r1.join("a.json"),
        serde_json::to_string(&json!({
            "shapes": [{"label": "defect", "shape_type": "rectangle", "points": [[10, 10], [50, 50]]}]
        }))
        .unwrap(),
    )
    .unwrap();
    let p1 = Project::open(&r1).unwrap();
    assert_eq!(p1.label_format(), "dota");
    assert_eq!(p1.auto_imported, (1, 1));
    assert_eq!(p1.class_names(), vec!["defect"]);

    // Case 2: existing annotated project gets new image + .json without clobbering existing edits
    let r2 = tmp.path().join("incremental");
    make_img(&r2, "a.png");
    let mut p2 = Project::open(&r2).unwrap();
    {
        let ia = p2.get_mut("a.png");
        ia.width = W;
        ia.height = H;
        ia.annotations = vec![Annotation::new(0, 50.0, 50.0, 20.0, 20.0, 0.0, BoxKind::Bbox)];
    }
    p2.save_annotations("a.png", false);

    make_img(&r2, "b.png");
    std::fs::write(
        r2.join("b.json"),
        serde_json::to_string(&json!({
            "shapes": [{"label": "scratch", "shape_type": "rectangle", "points": [[20, 20], [80, 60]]}]
        }))
        .unwrap(),
    )
    .unwrap();
    let p2_reopen = Project::open(&r2).unwrap();
    assert_eq!(p2_reopen.auto_imported, (1, 1));
    assert_eq!(p2_reopen.get("a.png").unwrap().annotations.len(), 1);
    approx(p2_reopen.get("a.png").unwrap().annotations[0].cx, 50.0, 1e-4);
    assert_eq!(p2_reopen.get("b.png").unwrap().annotations.len(), 1);
    assert_eq!(p2_reopen.class_names(), vec!["object", "scratch"]);
}

#[test]
fn test_manual_import_from_separate_json_folder() {
    let tmp = TempDir::new().unwrap();
    let imgs = tmp.path().join("imgs");
    let lbls = tmp.path().join("json_labels");
    make_img(&imgs, "a.png");
    make_img(&imgs, "b.png");
    std::fs::create_dir_all(&lbls).unwrap();
    std::fs::write(
        lbls.join("a.json"),
        serde_json::to_string(&json!({
            "shapes": [{"label": "screw", "shape_type": "rectangle", "points": [[10, 10], [40, 30]]}]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        lbls.join("b.json"),
        serde_json::to_string(&json!({
            "annotations": [{"label": "nut", "bbox": [0.5, 0.5, 0.2, 0.2], "box_format": "cxcywh", "normalized": true}]
        }))
        .unwrap(),
    )
    .unwrap();

    let mut p = Project::open(&imgs).unwrap();
    let (upd, boxes) = importers::import_labels(&mut p, &lbls, true);
    assert_eq!((upd, boxes), (2, 2));
    assert_eq!(p.label_format(), "dota");
    assert!(std::fs::read_to_string(lbls.join("a.txt"))
        .unwrap()
        .starts_with("imagesource:rotalabel"));
    assert!(!imgs.join("a.txt").exists());
    approx(p.get("b.png").unwrap().annotations[0].cx, 100.0, 1e-4);
    approx(p.get("b.png").unwrap().annotations[0].w, 40.0, 1e-4);
}

#[test]
fn test_json_inside_txt_and_image_map_json() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("edge");
    make_img(&root, "a.png");
    make_img(&root, "b.png");
    std::fs::write(
        root.join("a.txt"),
        serde_json::to_string(&json!({
            "shapes": [{"label": "json_in_txt", "shape_type": "rectangle", "points": [[10, 10], [50, 30]]}]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("map.json"),
        serde_json::to_string(&json!({
            "b.png": [{"label": "mapped", "xyxy": [20, 20, 60, 80]}]
        }))
        .unwrap(),
    )
    .unwrap();

    let p = Project::open(&root).unwrap();
    assert_eq!(p.label_format(), "dota");
    assert_eq!(p.auto_imported, (2, 2));
    let names = p.class_names();
    assert_eq!(
        names[p.get("a.png").unwrap().annotations[0].cls],
        "json_in_txt"
    );
    let b_ann = &p.get("b.png").unwrap().annotations[0];
    assert_eq!(names[b_ann.cls], "mapped");
    approx(b_ann.cx, 40.0, 1e-4);
    approx(b_ann.cy, 50.0, 1e-4);
    approx(b_ann.w, 40.0, 1e-4);
    approx(b_ann.h, 60.0, 1e-4);
}
