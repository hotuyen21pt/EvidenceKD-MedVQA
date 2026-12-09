"""Write the derived data every later stage reads (design §7.1, §10):

    derived/anatomy.json              per image: lungs/heart/thorax boxes (txrv or fallback)
    derived/regions_train.json        annotation regions (QA+Full) for the training images
    derived/regions_{val,test}.json   detector regions, from outputs/detections_{split}.json
    derived/regions_{split}_annotation.json   annotation regions for val/test (oracle analyses)
    derived/background.json           approved background sentences per finding
    derived/negatives.jsonl           synthetic "No" questions (train only)
    derived/labels_train.jsonl        QALabels per training sample

    python -m evidencekd.data.build_regions --config configs/decision.yaml [--no-anatomy]
        [--anatomy-weights-dir DIR] [--require-anatomy]

Images whose cached anatomy is a fallback are segmented again whenever the
segmenter is enabled: a fallback written by a session without torchxrayvision
must not survive into one that has it. ``--require-anatomy`` exits non-zero
when no image could be segmented, instead of silently running QA+Full on
whole-image anatomy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from evidencekd.data.anatomy import FALLBACK, anatomy_for, load_anatomy, load_anatomy_sources, segment_images
from evidencekd.data.negatives import NegativeSpec, negative_samples, normal_image_records, write_negatives
from evidencekd.data.qa_labels import labels_for, negative_labels
from evidencekd.data.regions import (region_score_threshold, regions_from_annotation, regions_from_detections,
                                     save_region_sets)
from evidencekd.data.vindr_processed import load_images, load_samples, splits_from_images
from evidencekd.eval.vindr_bridge import load_detections
from evidencekd.facts.build import build_background, save_background
from evidencekd.utils.config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/decision.yaml")
    ap.add_argument("--no-anatomy", action="store_true", help="skip torchxrayvision; fallback anatomy")
    ap.add_argument("--detections-dir", default=None, help="where detections_{split}.json live (default output_dir)")
    ap.add_argument("--anatomy-weights-dir", default=None,
                    help="folder holding pspnet_chestxray_best_model_4.pth (default ~/.torchxrayvision)")
    ap.add_argument("--require-anatomy", action="store_true",
                    help="fail when no image could be segmented (no silent whole-image fallback)")
    ap.add_argument("--region-score-threshold", type=float, default=None,
                    help="override data.region_score_threshold for the val/test detector regions")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    region_thr = args.region_score_threshold if args.region_score_threshold is not None else region_score_threshold(cfg)
    proc, ds, derived = cfg.paths.processed_dir, cfg.paths.dataset_dir, cfg.paths.derived_dir
    os.makedirs(derived, exist_ok=True)
    images = load_images(proc)
    splits = splits_from_images(images)

    # --- anatomy ---------------------------------------------------------
    apath = os.path.join(derived, "anatomy.json")
    if cfg.data.get("use_anatomy", True) and not args.no_anatomy:
        items = [(rec.image_id, os.path.join(ds, rec.image_path), rec.width, rec.height)
                 for rec in images.values()]
        sources = load_anatomy_sources(apath)
        # a cached fallback is "missing" too: it was written when the segmenter was absent
        missing = [it for it in items if sources.get(it[0], FALLBACK) == FALLBACK]
        if missing:
            print(f"[regions] segmenting anatomy: {len(missing)} of {len(items)} images have none or a fallback")
            segment_images(items, out_path=apath, weights_dir=args.anatomy_weights_dir)
    anat = load_anatomy(apath)
    sources = load_anatomy_sources(apath)
    n_seg = sum(1 for i in images if sources.get(i) not in (None, FALLBACK))
    print(f"[regions] anatomy: {n_seg} / {len(images)} images segmented, {len(images) - n_seg} whole-image fallback")
    if args.require_anatomy and n_seg == 0:
        print("[regions] --require-anatomy: no image was segmented (torchxrayvision or its PSPNet weights "
              "missing) -> refusing to build QA+Full on whole-image anatomy", file=sys.stderr)
        return 2

    # --- regions -----------------------------------------------------------
    max_regions = int(cfg.data.max_regions)
    for split in ("train", "val", "test"):
        ids = splits.of(split)
        ann = [regions_from_annotation(images[i], anatomy=anatomy_for(anat, i, images[i].width, images[i].height),
                                       max_regions=max_regions) for i in ids]
        suffix = "" if split == "train" else "_annotation"
        save_region_sets(ann, os.path.join(derived, f"regions_{split}{suffix}.json"))
        if split != "train":
            dpath = os.path.join(args.detections_dir or cfg.paths.output_dir, f"detections_{split}.json")
            if os.path.isfile(dpath):
                dets = load_detections(dpath)
                det_sets = [regions_from_detections(i, images[i].width, images[i].height, dets.get(i, ()),
                                                    anatomy=anatomy_for(anat, i, images[i].width, images[i].height),
                                                    max_regions=max_regions,
                                                    score_threshold=region_thr)
                            for i in ids]
                save_region_sets(det_sets, os.path.join(derived, f"regions_{split}.json"))
                n_empty = sum(1 for s in det_sets if not s.finding_regions)
                n_reg = sum(len(s.finding_regions) for s in det_sets)
                print(f"[regions] {split}: detector regions (score >= {region_thr}) for {len(det_sets)} images, "
                      f"{n_reg / max(len(det_sets), 1):.1f} per image ({n_empty} without any box)")
            else:
                print(f"[regions] {split}: {dpath} missing — run the stage-0 predict first; "
                      f"only the annotation regions were written")
        print(f"[regions] {split}: annotation regions for {len(ann)} images")

    # --- background, negatives, labels ---------------------------------------
    train = load_samples(proc, "train")
    save_background(build_background(train), os.path.join(derived, "background.json"))

    negs = []
    if cfg.data.get("negatives", True) and cfg.data.mode == "qa_full":
        normals = normal_image_records(ds, exclude=set(images))
        spec = NegativeSpec(per_positive_ratio=float(cfg.data.get("negatives_ratio", 0.5)), seed=int(cfg.train.seed))
        negs = negative_samples(train, images, normals, spec)
        info = write_negatives(negs, os.path.join(derived, "negatives.jsonl"))
        print(f"[regions] negatives: {info['n_negatives']} ({len(normals)} normal images available)")

    # Negatives on the TUNE images (val minus test) only, so pipeline --tune can
    # choose the Yes/No threshold: the release has no negative question, and
    # tuning on positives alone always lands on "say yes". Test is never touched.
    if cfg.data.get("negatives", True):
        import dataclasses
        tune_ids = set(splits.tune)
        tune_pos = [s for s in load_samples(proc, "val") if s.image_id in tune_ids]
        tneg = [dataclasses.replace(s, split="val") for s in negative_samples(
            tune_pos, images, [], NegativeSpec(per_positive_ratio=1.0, on_normal_images=False, seed=int(cfg.train.seed)))]
        info = write_negatives(tneg, os.path.join(derived, "negatives_tune.jsonl"))
        print(f"[regions] tune negatives (Yes/No threshold only): {info['n_negatives']} on {len(tune_ids)} tune images")

    from evidencekd.data.regions import load_region_sets
    rs_train = load_region_sets(os.path.join(derived, "regions_train.json"))

    # Offline augmentation (spec 2026-12-09 §5.1): train only, qa_full only, off by default.
    from evidencekd.data import augment as aug
    aug_spec = aug.spec_from_config(cfg)
    aug_path = os.path.join(derived, "augment_train.jsonl")
    augmented: list = []
    if aug_spec.any and cfg.data.mode == "qa_full":
        augmented = aug.augment(train, images, aug_spec)
        counts = aug.write_augmented(augmented, aug_path)
        counts["original"] = len(train)
        os.makedirs(cfg.paths.reports_dir, exist_ok=True)
        with open(os.path.join(cfg.paths.reports_dir, "augment_summary.json"), "w", encoding="utf-8") as f:
            json.dump(counts, f, indent=2)
        print(f"[regions] augmentation: {counts}")
    elif os.path.isfile(aug_path):
        os.remove(aug_path)              # a stale file from an earlier run must not leak into training

    with open(os.path.join(derived, "labels_train.jsonl"), "w", encoding="utf-8") as f:
        n_with_target = 0
        for s in train:
            rec = images[s.image_id]
            lab = labels_for(s, rec, rs_train[s.image_id], anatomy=anatomy_for(anat, s.image_id, rec.width, rec.height),
                             mode=cfg.data.mode, iou_threshold=float(cfg.data.region_iou_threshold))
            n_with_target += bool(lab.target_regions)
            f.write(json.dumps(lab.as_dict()) + "\n")
        for s in negs:
            lab = negative_labels(s.sample_id, s.type, s.gt_finding, images.get(s.image_id))
            f.write(json.dumps(lab.as_dict()) + "\n")
        for lab in aug.augment_labels(augmented, images, rs_train, anat, mode=cfg.data.mode,
                                      iou_threshold=float(cfg.data.region_iou_threshold)):
            f.write(json.dumps(lab.as_dict()) + "\n")
    print(f"[regions] labels: {len(train)} positives ({n_with_target} with a target region) + {len(negs)} negatives"
          f" + {len(augmented)} augmented")
    return 0


if __name__ == "__main__":
    sys.exit(main())
