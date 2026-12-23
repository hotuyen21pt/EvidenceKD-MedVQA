"""Readers for the dataset built by ``vindr_cxr_vqa.build_dataset``.

The sibling repository ``VinDR-CXR-VQA`` joins the HuggingFace QA release with
the local VinDr-CXR images, repairs the 60 % of boxes that were paired with the
wrong pathology, and writes one JSON object per QA pair into
``data/processed/{train,val,test}.jsonl`` plus a per-image index
``images.json``. This module reads those files and nothing else; it does not
re-derive any of it.

Coordinate convention (design §5.1): every box exposed here is in **original
DICOM pixel space**, the same space as ``data.vqa_schema.LocBox`` and
``data.boxes.Box``. The 224x224 PNG space is reached through ``fx``/``fy``.

Pure Python: no torch, no numpy, no pandas.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterator, Sequence

import hashlib

from evidencekd.data.boxes import Box, FusedBox
from evidencekd.data.splits import LeakageError
from evidencekd.labels import VQA_CLASSES, finding_in_text

SPLIT_FILES = ("train", "val", "test")


class ProcessedDataError(RuntimeError):
    """The processed directory is missing or does not look like VinDr output."""


@dataclass(frozen=True)
class VQASample:
    """One QA pair of the release, with the repaired supervision box."""

    sample_id: str
    image_id: str
    image_path: str          # relative to the VinDr dataset dir, forward slashes
    split: str
    question: str
    answer: str
    reason: str
    type: str
    difficulty: str
    gt_finding: str
    bbox_orig: tuple[float, float, float, float] | None        # as published
    bbox_fixed_orig: tuple[float, float, float, float] | None  # re-joined to gt_finding
    repair_method: str
    box_label_consistent: bool
    image_width: int
    image_height: int
    resized_width: int
    resized_height: int

    @property
    def fx(self) -> float:
        return self.resized_width / max(self.image_width, 1)

    @property
    def fy(self) -> float:
        return self.resized_height / max(self.image_height, 1)

    @property
    def gt_box(self) -> Box | None:
        """The supervision box (design §5.1: ``gt_location_fixed``)."""
        if self.bbox_fixed_orig is None:
            return None
        x0, y0, x1, y1 = self.bbox_fixed_orig
        return Box(x0, y0, x1, y1, class_name=self.gt_finding)

    @property
    def question_finding(self) -> str | None:
        """The class the question names, if it names one."""
        return finding_in_text(self.question)


@dataclass(frozen=True)
class ImageRecord:
    """One image of the release, with every radiologist box."""

    image_id: str
    image_path: str
    split: str               # "train" | "val" | "test" (test images are also in_val)
    in_val: bool
    width: int
    height: int
    resized_width: int
    resized_height: int
    labels_majority: tuple[str, ...]
    labels_union: tuple[str, ...]
    boxes_raw: tuple[Box, ...]
    boxes_fused: tuple[FusedBox, ...]

    @property
    def fx(self) -> float:
        return self.resized_width / max(self.width, 1)

    @property
    def fy(self) -> float:
        return self.resized_height / max(self.height, 1)

    def fused_of(self, class_name: str) -> tuple[FusedBox, ...]:
        return tuple(f for f in self.boxes_fused if f.box.class_name == class_name)

    @property
    def vqa_classes_present(self) -> tuple[str, ...]:
        """Classes with at least one raw box, restricted to the 14 VQA classes."""
        seen = {b.class_name for b in self.boxes_raw}
        return tuple(c for c in VQA_CLASSES if c in seen)


# ---------------------------------------------------------------------------
def _tuple4(v) -> tuple[float, float, float, float] | None:
    if not v:
        return None
    if len(v) != 4:
        raise ProcessedDataError(f"box with {len(v)} coordinates: {v!r}")
    return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


def _sample_from_dict(d: dict) -> VQASample:
    try:
        return VQASample(
            sample_id=d["sample_id"],
            image_id=d["image_id"],
            image_path=d["image_path"],
            split=d["split"],
            question=d["question"],
            answer=d["answer"],
            reason=d.get("reason", ""),
            type=d["type"],
            difficulty=d.get("difficulty", ""),
            gt_finding=d["gt_finding"],
            bbox_orig=_tuple4(d.get("bbox_orig")),
            bbox_fixed_orig=_tuple4(d.get("bbox_fixed_orig")),
            repair_method=d.get("repair_method", "published"),
            box_label_consistent=bool(d.get("box_label_consistent", True)),
            image_width=int(d["image_width"]),
            image_height=int(d["image_height"]),
            resized_width=int(d["resized_width"]),
            resized_height=int(d["resized_height"]),
        )
    except KeyError as e:
        raise ProcessedDataError(f"record {d.get('sample_id')!r} lacks {e}") from None


def iter_samples(processed_dir: str, split: str) -> Iterator[VQASample]:
    if split not in SPLIT_FILES:
        raise ValueError(f"split must be one of {SPLIT_FILES}, got {split!r}")
    path = os.path.join(processed_dir, f"{split}.jsonl")
    if not os.path.isfile(path):
        raise ProcessedDataError(
            f"{path} not found — build it with "
            "`python scripts/build_data.py` (design §5.2)")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield _sample_from_dict(json.loads(line))


def load_samples(processed_dir: str, split: str) -> list[VQASample]:
    return list(iter_samples(processed_dir, split))


def _image_from_dict(d: dict) -> ImageRecord:
    raw = tuple(
        Box(*map(float, b["bbox_orig"]), class_name=b["class_name"],
            rad_id=b.get("rad_id"))
        for b in d.get("boxes_raw", []))
    fused = tuple(
        FusedBox(box=Box(*map(float, b["bbox_orig"]), class_name=b["class_name"]),
                 n_raters=int(b.get("votes", 1)))
        for b in d.get("boxes_fused", []))
    return ImageRecord(
        image_id=d["image_id"],
        image_path=d["image_path"],
        split=d["split"],
        in_val=bool(d.get("in_val", d["split"] != "train")),
        width=int(d["width"]), height=int(d["height"]),
        resized_width=int(d["resized_width"]),
        resized_height=int(d["resized_height"]),
        labels_majority=tuple(d.get("labels_majority", [])),
        labels_union=tuple(d.get("labels_union", [])),
        boxes_raw=raw, boxes_fused=fused,
    )


def load_images(processed_dir: str) -> dict[str, ImageRecord]:
    """``images.json`` -> image_id -> :class:`ImageRecord`."""
    path = os.path.join(processed_dir, "images.json")
    if not os.path.isfile(path):
        raise ProcessedDataError(f"{path} not found")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    records = data.values() if isinstance(data, dict) else data
    out = {}
    for d in records:
        rec = _image_from_dict(d)
        out[rec.image_id] = rec
    return out


@dataclass(frozen=True)
class ProcessedSplits:
    """The image-level split exactly as VinDr-CXR-VQA defines it.

    Table 3 of the paper: 3,735 train / 659 validation images, and a 300-image
    **test subset of validation** (3,735 + 659 is the whole release, so test
    cannot be a third partition). ``held_out`` is therefore ``val`` — every
    image that must never enter detector pre-training, teacher tuning or KD
    target generation. ``tune`` is ``val`` minus ``test``: the 359 images on
    which thresholds are chosen before test is opened (spec §8).
    """

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def of(self, name: str) -> tuple[str, ...]:
        if name == "tune":
            return self.tune
        if name not in ("train", "val", "test"):
            raise KeyError(name)
        return getattr(self, name)

    @property
    def held_out(self) -> frozenset[str]:
        return frozenset(self.val)

    @property
    def tune(self) -> tuple[str, ...]:
        t = set(self.test)
        return tuple(i for i in self.val if i not in t)

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test),
                "tune": len(self.tune)}

    def as_dict(self) -> dict[str, list[str]]:
        return {"train": list(self.train), "val": list(self.val), "test": list(self.test)}

    def manifest(self) -> dict[str, object]:
        blob = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {"sizes": self.sizes, "sha256": hashlib.sha256(blob).hexdigest(),
                "test_subset_of_val": True}

    def assert_held_out(self, used_image_ids, *, stage: str) -> None:
        bad = sorted(set(used_image_ids) & self.held_out)
        if bad:
            raise LeakageError(
                f"{stage}: {len(bad)} held-out (val/test) image(s) would be used, "
                f"e.g. {bad[:5]}")


def splits_from_images(images: dict[str, ImageRecord]) -> ProcessedSplits:
    """Read the split VinDr's ``build_dataset`` recorded in ``images.json``.

    train = ``split == "train"``; val = ``in_val`` (659); test = ``split ==
    "test"`` (300, a subset of val). Raises ``LeakageError`` if train and val
    overlap or if a test image is not in val — neither can happen for a file
    written by ``vindr_cxr_vqa.build_dataset`` with its default settings.
    """
    train, val, test = [], [], []
    for rec in images.values():
        if rec.split == "train" and not rec.in_val:
            train.append(rec.image_id)
        elif rec.in_val:
            val.append(rec.image_id)
            if rec.split == "test":
                test.append(rec.image_id)
        else:
            raise ProcessedDataError(f"unclassifiable record {rec.image_id}: "
                                     f"split={rec.split!r} in_val={rec.in_val}")
    s = ProcessedSplits(tuple(sorted(train)), tuple(sorted(val)), tuple(sorted(test)))
    if set(s.train) & set(s.val):
        raise LeakageError("train and val share images")
    if not set(s.test) <= set(s.val):
        raise LeakageError("test is not a subset of val — was the data built with --disjoint-test?")
    return s


def samples_by_image(samples: Sequence[VQASample]) -> dict[str, list[VQASample]]:
    out: dict[str, list[VQASample]] = {}
    for s in samples:
        out.setdefault(s.image_id, []).append(s)
    return out


def build_summary(processed_dir: str) -> dict:
    path = os.path.join(processed_dir, "build_summary.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Full-resolution images (the DICOM PNGs of VinDR-CXR-VQA's kaggle_dicom_subset)
# ---------------------------------------------------------------------------
def read_resize_factors(path: str) -> dict[str, tuple[int, int, int, int]]:
    """``resize_factors.csv`` next to a set of PNGs:
    image_id -> (original width, original height, png width, png height)."""
    import csv

    out: dict[str, tuple[int, int, int, int]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["image_id"]] = (int(row["original_width"]), int(row["original_height"]),
                                    int(row["target_width"]), int(row["target_height"]))
    return out


def _rescaled(d: dict, fx: float, fy: float) -> dict:
    """Every ``*_resized`` box recomputed from its ``*_orig`` sibling."""
    out = dict(d)
    for k, v in d.items():
        if not k.endswith("_resized"):
            continue
        src = d.get(k[: -len("_resized")] + "_orig")
        if src is None or v is None:
            continue
        x0, y0, x1, y1 = src
        out[k] = [round(x0 * fx, 2), round(y0 * fy, 2), round(x1 * fx, 2), round(y1 * fy, 2)]
    return out


def rescale_processed(src_dir: str, dst_dir: str,
                      factors: dict[str, tuple[int, int, int, int]]) -> dict:
    """Copy ``data/processed`` to ``dst_dir`` for another set of PNGs.

    ``data/processed`` is built against the 224 px bundle, so its
    ``resized_width``/``resized_height`` (hence ``fx``/``fy``) and every
    ``*_resized`` box describe 224 px images. For the full-resolution PNGs the
    sibling repository converts from the DICOMs, those are rewritten from the
    new ``resize_factors.csv``; everything else -- questions, the split,
    original-pixel and norm1000 boxes -- is copied unchanged, so the split stays
    byte-identical to VinDR-CXR-VQA's. Raises :class:`ProcessedDataError` when
    an image is missing from ``factors`` or its original size differs.
    """
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        raise ValueError("rescale_processed would overwrite its source")
    path = os.path.join(src_dir, "images.json")
    if not os.path.isfile(path):
        raise ProcessedDataError(f"{path} not found")
    with open(path, encoding="utf-8") as f:
        images = json.load(f)

    scale: dict[str, tuple[float, float, int, int]] = {}
    missing, wrong = [], []
    for iid, rec in images.items():
        f = factors.get(iid)
        if f is None:
            missing.append(iid)
            continue
        w, h, rw, rh = f
        if (w, h) != (int(rec["width"]), int(rec["height"])):
            wrong.append(f"{iid}: {rec['width']}x{rec['height']} vs {w}x{h}")
            continue
        scale[iid] = (rw / max(w, 1), rh / max(h, 1), rw, rh)
    if missing:
        raise ProcessedDataError(f"{len(missing)} of {len(images)} images are not in the attached "
                                 f"images (e.g. {missing[0]}); was the set made with N_IMAGES set?")
    if wrong:
        raise ProcessedDataError(f"{len(wrong)} images have another original size than "
                                 f"data/processed, e.g. {wrong[0]}")

    os.makedirs(dst_dir, exist_ok=True)
    out_images = {}
    sizes: dict[str, int] = {}
    for iid, rec in images.items():
        fx, fy, rw, rh = scale[iid]
        r = _rescaled(rec, fx, fy)
        r["resized_width"], r["resized_height"] = rw, rh
        for key in ("boxes_raw", "boxes_fused"):
            if key in r:
                r[key] = [_rescaled(b, fx, fy) for b in r[key]]
        out_images[iid] = r
        sizes[f"{rw}x{rh}"] = sizes.get(f"{rw}x{rh}", 0) + 1
    with open(os.path.join(dst_dir, "images.json"), "w", encoding="utf-8") as f:
        json.dump(out_images, f)

    n_samples = 0
    for split in SPLIT_FILES:
        src = os.path.join(src_dir, f"{split}.jsonl")
        if not os.path.isfile(src):
            continue
        with open(src, encoding="utf-8") as fin, \
                open(os.path.join(dst_dir, f"{split}.jsonl"), "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                d = json.loads(line)
                fx, fy, rw, rh = scale[d["image_id"]]
                d = _rescaled(d, fx, fy)
                d["resized_width"], d["resized_height"] = rw, rh
                fout.write(json.dumps(d) + "\n")
                n_samples += 1
    for name in os.listdir(src_dir):
        p = os.path.join(src_dir, name)
        if os.path.isfile(p) and name not in ("images.json",) and not name.endswith(".jsonl"):
            with open(p, "rb") as fin, open(os.path.join(dst_dir, name), "wb") as fout:
                fout.write(fin.read())
    top = sorted(sizes.items(), key=lambda kv: -kv[1])
    return {"n_images": len(out_images), "n_samples": n_samples,
            "resized": dict(top[:5])}
