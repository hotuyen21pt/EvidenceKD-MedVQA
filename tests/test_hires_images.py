"""Full-resolution DICOM PNGs: ``data/processed`` re-scaled to the attached images."""
from __future__ import annotations

import json
import os

import pytest

from evidencekd.data.vindr_processed import (ProcessedDataError, load_images, load_samples,
                                             read_resize_factors, rescale_processed,
                                             splits_from_images)

HEADER = ("image_id,original_height,original_width,target_height,target_width,"
          "resize_factor_h,resize_factor_w\n")


def _processed(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    rec = {"sample_id": "a_0", "image_id": "a", "image_path": "train_data/train/a.png",
           "split": "train", "in_val": False, "question": "Where is the Cardiomegaly?",
           "answer": "x", "reason": "y", "type": "Where", "difficulty": "Easy",
           "gt_finding": "Cardiomegaly", "gt_location": "<loc_0_0_1000_500>",
           "bbox_orig": [0.0, 0.0, 1000.0, 500.0], "bbox_resized": [0.0, 0.0, 112.0, 56.0],
           "bbox_norm": [0, 0, 499, 249], "loc_norm": "<loc_0_0_499_249>",
           "box_label_consistent": True, "repair_method": "same",
           "bbox_fixed_orig": [200.0, 400.0, 600.0, 800.0], "bbox_fixed_resized": [22.4, 44.8, 67.2, 89.6],
           "image_width": 2000, "image_height": 2000, "resized_width": 224, "resized_height": 224}
    for split in ("train", "val", "test"):
        with open(src / f"{split}.jsonl", "w", encoding="utf-8") as f:
            if split == "train":
                f.write(json.dumps(rec) + "\n")
    img = {"image_id": "a", "image_path": "train_data/train/a.png", "split": "train", "in_val": False,
           "width": 2000, "height": 2000, "resized_width": 224, "resized_height": 224,
           "labels_union": ["Cardiomegaly"], "labels_majority": ["Cardiomegaly"],
           "boxes_raw": [{"class_name": "Cardiomegaly", "rad_id": "R1",
                          "bbox_orig": [0.0, 0.0, 1000.0, 500.0], "bbox_resized": [0.0, 0.0, 112.0, 56.0],
                          "bbox_norm": [0, 0, 499, 249]}],
           "boxes_fused": [{"class_name": "Cardiomegaly", "bbox_orig": [0.0, 0.0, 1000.0, 500.0],
                            "bbox_resized": [0.0, 0.0, 112.0, 56.0], "bbox_norm": [0, 0, 499, 249],
                            "votes": 1}]}
    (src / "images.json").write_text(json.dumps({"a": img}), encoding="utf-8")
    (src / "build_summary.json").write_text("{}", encoding="utf-8")
    return src


def _factors(tmp_path, row="a,2000,2000,1024,1024,0.512,0.512\n"):
    p = tmp_path / "resize_factors.csv"
    p.write_text(HEADER + row, encoding="utf-8")
    return read_resize_factors(str(p))


def test_rescale_moves_every_resized_box_to_the_new_image_size(tmp_path):
    src = _processed(tmp_path)
    dst = tmp_path / "dst"
    out = rescale_processed(str(src), str(dst), _factors(tmp_path))
    assert out["n_images"] == 1 and out["resized"] == {"1024x1024": 1}
    s = load_samples(str(dst), "train")[0]
    assert (s.resized_width, s.resized_height) == (1024, 1024)
    assert s.fx == pytest.approx(0.512)
    r = json.loads(open(dst / "train.jsonl", encoding="utf-8").readline())
    assert r["bbox_resized"] == [0.0, 0.0, 512.0, 256.0]
    assert r["bbox_fixed_resized"] == [102.4, 204.8, 307.2, 409.6]
    # what the paper scores does not move: original pixels and norm1000
    assert r["bbox_orig"] == [0.0, 0.0, 1000.0, 500.0] and r["bbox_norm"] == [0, 0, 499, 249]
    rec = load_images(str(dst))["a"]
    assert (rec.resized_width, rec.resized_height) == (1024, 1024)
    img = json.load(open(dst / "images.json", encoding="utf-8"))["a"]
    assert img["boxes_raw"][0]["bbox_resized"] == [0.0, 0.0, 512.0, 256.0]
    assert img["boxes_fused"][0]["bbox_resized"] == [0.0, 0.0, 512.0, 256.0]


def test_rescale_keeps_the_split(tmp_path):
    src = _processed(tmp_path)
    dst = tmp_path / "dst"
    rescale_processed(str(src), str(dst), _factors(tmp_path))
    assert splits_from_images(load_images(str(dst))).manifest() == \
        splits_from_images(load_images(str(src))).manifest()
    assert os.path.isfile(dst / "build_summary.json")


def test_rescale_refuses_an_image_missing_from_the_new_set(tmp_path):
    src = _processed(tmp_path)
    with pytest.raises(ProcessedDataError, match="not in the attached images"):
        rescale_processed(str(src), str(tmp_path / "dst"), _factors(tmp_path, row="b,2000,2000,1024,1024,0.512,0.512\n"))


def test_rescale_refuses_a_different_original_size(tmp_path):
    src = _processed(tmp_path)
    with pytest.raises(ProcessedDataError, match="original size"):
        rescale_processed(str(src), str(tmp_path / "dst"), _factors(tmp_path, row="a,2000,1800,1024,922,0.512,0.512\n"))


def test_rescale_refuses_to_overwrite_its_source(tmp_path):
    src = _processed(tmp_path)
    with pytest.raises(ValueError):
        rescale_processed(str(src), str(src), _factors(tmp_path))


def test_every_notebook_uses_the_dicom_images_by_default_and_guards_resume():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, guard in (("kaggle_stage0_detector", "Checkpoint phiên trước"),
                        ("kaggle_stage0_predict", "Detector {CKPT}"),
                        ("kaggle_full_pipeline", "Output phiên trước")):
        nb = json.load(open(os.path.join(repo, "notebooks", name + ".ipynb"), encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "USE_DICOM = True" in src, name
        assert "rescale_processed(" in src and "find_dicom_set(" in src, name
        assert guard in src, name
    full = json.load(open(os.path.join(repo, "notebooks", "kaggle_full_pipeline.ipynb"), encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in full["cells"])
    assert "is_medgemma_15(" in src and "google/medgemma-4b-it" in src
