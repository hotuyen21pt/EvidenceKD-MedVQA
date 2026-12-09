"""Offline question augmentation — spec 2026-12-09 §5.1 (T1, T2, T3, T5).

Every generated record is a :class:`VQASample` on a **training** image whose
``sample_id`` is ``f"{orig}#{tech}{k}"`` and whose ``repair_method`` is
``"aug_<tech>"``, so it is always counted and never silently mixed in:

* **T1 paraphrase** (``para``) — the same question asked with another template
  of the ``train`` family and a synonym of the disease name. Labels = the
  original's. The ``heldout`` family is never used for training: it builds
  the paraphrase trust test (spec §6.1), so a test that asserts the two
  families share no string guards the evaluation.
* **T2 question type** (``qtype``) — the same finding on the same image asked
  as another type (Where / Is_there / Yes_No / Which / How_many). Labels are
  recomputed by :func:`labels_for` (side/count from the fused boxes).
* **T3 disease swap** (``swap``) — a Where / Which / Is_there / Yes_No question
  about a class with **no** fused box on the image → answer No, no region.
* **T5 image mismatch** (``mismatch``) — the original question kept, the image
  replaced by a training image without the class → answer No.
  ``reason = "pair_of:<orig sample_id>"`` links the contrastive pair (C3).

Every technique is capped at ``max_ratio`` × the number of original samples.
Deterministic: same input and seed → the same list. Pure Python.
"""
from __future__ import annotations

import dataclasses
import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from evidencekd.data.negatives import NEGATIVE_ANSWER
from evidencekd.data.qa_labels import QALabels, labels_for, negative_labels
from evidencekd.data.vindr_processed import ImageRecord, VQASample
from evidencekd.facts.geometry import A_LUNG_LEFT, A_LUNG_RIGHT
from evidencekd.labels import VQA_CLASSES, finding_in_text

TECHS = ("para", "qtype", "swap", "mismatch")

#: ``PARAPHRASES[family][qtype]`` — two disjoint families. Every template, with
#: any noun of ``NOUN_SYNONYMS``, must name exactly that class through
#: ``finding_in_text`` (avoid words such as "mild"/"child" that contain "ild",
#: or "massive" that contains "mass").
PARAPHRASES: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "Where": ("Where is the {finding} located?",
                  "Where can the {finding} be seen?",
                  "In which region is the {finding}?",
                  "Locate the {finding} in this chest X-ray.",
                  "Point to the area showing {finding}."),
        "Is_there": ("Is there any {finding}?",
                     "Is {finding} visible on this X-ray?",
                     "Do you see {finding} in this image?",
                     "Is there evidence of {finding} here?"),
        "Yes_No": ("Does the patient have {finding}?",
                   "Is {finding} present?",
                   "Does this chest X-ray contain {finding}?",
                   "Is this image positive for {finding}?"),
        "Which": ("Which side is the {finding} on?",
                  "On which side is the {finding}?",
                  "Which lung shows the {finding}?",
                  "Is the {finding} on the left, the right or both sides?"),
        "How_many": ("How many {finding} regions are there?",
                     "How many areas of {finding} can be seen?",
                     "Count the {finding} regions in this X-ray.",
                     "What is the number of {finding} sites?"),
    },
    "heldout": {
        "Where": ("Show where the {finding} appears.",
                  "What part of the chest contains the {finding}?",
                  "Can you localize the {finding}?",
                  "Where on this radiograph is the {finding}?",
                  "Mark the location of the {finding}."),
        "Is_there": ("Can any {finding} be identified?",
                     "Is {finding} detectable in this radiograph?",
                     "Would you report {finding} on this film?",
                     "Is there a sign of {finding} on this scan?"),
        "Yes_No": ("Is the image consistent with {finding}?",
                   "Does this radiograph demonstrate {finding}?",
                   "Should {finding} be reported for this patient?",
                   "Are features of {finding} seen here?"),
        "Which": ("Which hemithorax contains the {finding}?",
                  "What side of the chest has the {finding}?",
                  "Which side of the image shows the {finding}?",
                  "Is the {finding} left-sided, right-sided or bilateral?"),
        "How_many": ("How many separate {finding} areas are visible?",
                     "How many distinct {finding} foci appear?",
                     "Give the count of {finding} areas.",
                     "How many locations show {finding}?"),
    },
}

#: Noun forms that can fill ``{finding}`` (class name + noun synonyms of
#: ``VQA_SYNONYMS``; adjectives such as "fibrotic" are left out).
NOUN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Cardiomegaly": ("Cardiomegaly", "enlarged heart", "cardiac enlargement"),
    "Pulmonary fibrosis": ("Pulmonary fibrosis", "fibrosis"),
    "Lung Opacity": ("Lung Opacity", "pulmonary opacity", "opacity"),
    "Pleural effusion": ("Pleural effusion", "effusion"),
    "Aortic enlargement": ("Aortic enlargement", "enlarged aorta", "widened aorta"),
    "Calcification": ("Calcification",),
    "Other lesion": ("Other lesion",),
    "Pleural thickening": ("Pleural thickening", "thickened pleura"),
    "Infiltration": ("Infiltration", "infiltrate"),
    "Pneumothorax": ("Pneumothorax",),
    "Nodule/Mass": ("Nodule/Mass", "nodule", "mass"),
    "ILD": ("ILD", "interstitial lung disease"),
    "Consolidation": ("Consolidation",),
    "Atelectasis": ("Atelectasis", "collapse"),
}

SWAP_TYPES = ("Where", "Which", "Is_there", "Yes_No")
QTYPE_TARGETS = ("Where", "Is_there", "Yes_No", "Which", "How_many")


def _default_ratio() -> dict[str, float]:
    return {"para": 2.0, "qtype": 1.0, "swap": 1.0, "mismatch": 0.5}


@dataclass(frozen=True)
class AugmentSpec:
    paraphrase: int = 0          # paraphrases per sample; 0 = off
    qtype: bool = False
    swap: bool = False
    mismatch: bool = False
    max_ratio: dict[str, float] = field(default_factory=_default_ratio)
    seed: int = 42

    @property
    def any(self) -> bool:
        return bool(self.paraphrase or self.qtype or self.swap or self.mismatch)


def spec_from_config(cfg) -> AugmentSpec:
    """``AugmentSpec`` from the ``augment:`` block of a config (absent → all off)."""
    a = cfg.get("augment") or {}
    seed = int((cfg.get("train") or {}).get("seed", 42))

    def blk(name: str) -> dict:
        return a.get(name) or {}

    ratio = _default_ratio()
    for name, tech in (("paraphrase", "para"), ("qtype", "qtype"), ("swap", "swap"), ("mismatch", "mismatch")):
        if "max_ratio" in blk(name):
            ratio[tech] = float(blk(name)["max_ratio"])
    para = int(blk("paraphrase").get("per_sample", 2)) if blk("paraphrase").get("enabled", False) else 0
    return AugmentSpec(paraphrase=para, qtype=bool(blk("qtype").get("enabled", False)),
                       swap=bool(blk("swap").get("enabled", False)),
                       mismatch=bool(blk("mismatch").get("enabled", False)), max_ratio=ratio, seed=seed)


# --------------------------------------------------------------------- helpers
def _asked_class(sample: VQASample) -> str | None:
    """The class the question names, when it is the sample's own finding."""
    cls = finding_in_text(sample.question)
    return cls if cls is not None and cls == sample.gt_finding else None


def _present(rec: ImageRecord) -> set[str]:
    return {f.box.class_name for f in rec.boxes_fused}


def _derived(sample: VQASample, tech: str, k: int, **changes) -> VQASample:
    return dataclasses.replace(sample, sample_id=f"{sample.sample_id}#{tech}{k}",
                               repair_method=f"aug_{tech}", split="train", **changes)


# --------------------------------------------------------------------- T1
def paraphrase(sample: VQASample, k: int, rng: random.Random, family: str = "train") -> list[VQASample]:
    """``k`` rewordings of a question that names its own finding; ``[]`` otherwise."""
    cls = _asked_class(sample)
    templates = PARAPHRASES[family].get(sample.type)
    if cls is None or not templates or k <= 0:
        return []
    out: list[VQASample] = []
    for t in rng.sample(templates, len(templates)):
        if len(out) == k:
            break
        q = t.format(finding=rng.choice(NOUN_SYNONYMS[cls]))
        if q == sample.question:
            continue
        out.append(_derived(sample, "para", len(out), question=q))
    return out


# --------------------------------------------------------------------- T2
def change_qtype(sample: VQASample, rec: ImageRecord) -> list[VQASample]:
    """The same finding asked as every other type whose label can be derived."""
    cls = sample.gt_finding
    if cls not in NOUN_SYNONYMS:
        return []
    has_boxes = cls in _present(rec)
    out: list[VQASample] = []
    for qt in QTYPE_TARGETS:
        if qt == sample.type:
            continue
        if qt == "Where" and sample.bbox_fixed_orig is None:
            continue                       # no supervision box -> no target region
        if qt in ("Which", "How_many") and not has_boxes:
            continue                       # side / count come from the fused boxes
        q = PARAPHRASES["train"][qt][0].format(finding=cls)
        out.append(_derived(sample, "qtype", len(out), question=q, type=qt))
    return out


# --------------------------------------------------------------------- T3
def swap_disease(sample: VQASample, rec: ImageRecord, rng: random.Random) -> list[VQASample]:
    """One question of the same type about a class absent from the image."""
    if sample.type not in SWAP_TYPES:
        return []
    absent = [c for c in VQA_CLASSES if c not in _present(rec) and c != sample.gt_finding]
    if not absent:
        return []
    cls = rng.choice(absent)
    t = rng.choice(PARAPHRASES["train"][sample.type])
    q = t.format(finding=rng.choice(NOUN_SYNONYMS[cls]))
    return [_derived(sample, "swap", 0, question=q, answer=NEGATIVE_ANSWER.format(finding=cls), reason="",
                     gt_finding=cls, bbox_orig=None, bbox_fixed_orig=None, box_label_consistent=True)]


# --------------------------------------------------------------------- T5
def images_without(images: Mapping[str, ImageRecord], split: str | None = "train") -> dict[str, list[ImageRecord]]:
    """``{class: [images of split with no fused box of class]}``, sorted by id."""
    recs = sorted((r for r in images.values() if split is None or r.split == split), key=lambda r: r.image_id)
    return {c: [r for r in recs if c not in _present(r)] for c in VQA_CLASSES}


def mismatch_image(sample: VQASample, pools: Mapping[str, Sequence[ImageRecord]],
                   rng: random.Random) -> VQASample | None:
    """The same question on another image without the asked class."""
    cls = _asked_class(sample)
    if cls is None:
        return None
    pool = [r for r in pools.get(cls, ()) if r.image_id != sample.image_id]
    if not pool:
        return None
    j = rng.choice(pool)
    return _derived(sample, "mismatch", 0, image_id=j.image_id, image_path=j.image_path,
                    answer=NEGATIVE_ANSWER.format(finding=cls), reason=f"pair_of:{sample.sample_id}",
                    bbox_orig=None, bbox_fixed_orig=None, box_label_consistent=True,
                    image_width=j.width, image_height=j.height,
                    resized_width=j.resized_width, resized_height=j.resized_height)


# --------------------------------------------------------------------- driver
def _cap(items: list[VQASample], limit: int, rng: random.Random) -> list[VQASample]:
    if len(items) <= limit:
        return items
    keep = sorted(rng.sample(range(len(items)), max(limit, 0)))
    return [items[i] for i in keep]


def augment(train: Sequence[VQASample], images: Mapping[str, ImageRecord], spec: AugmentSpec) -> list[VQASample]:
    """All enabled techniques over the released training samples, capped per technique."""
    if not spec.any:
        return []
    rng = random.Random(spec.seed)
    originals = [s for s in train if s.gt_finding in NOUN_SYNONYMS and s.image_id in images
                 and not s.repair_method.startswith(("aug_", "synthetic"))]
    n = len(originals)
    by_tech: dict[str, list[VQASample]] = {t: [] for t in TECHS}
    pools = images_without(images) if spec.mismatch else {}
    for s in originals:
        rec = images[s.image_id]
        if spec.paraphrase:
            by_tech["para"] += paraphrase(s, spec.paraphrase, rng)
        if spec.qtype:
            by_tech["qtype"] += change_qtype(s, rec)
        if spec.swap:
            by_tech["swap"] += swap_disease(s, rec, rng)
        if spec.mismatch:
            m = mismatch_image(s, pools, rng)
            if m is not None:
                by_tech["mismatch"].append(m)
    out: list[VQASample] = []
    for t in TECHS:
        out += _cap(by_tech[t], int(spec.max_ratio.get(t, 1.0) * n), rng)
    return out


def augment_labels(samples: Sequence[VQASample], images: Mapping[str, ImageRecord], region_sets: Mapping,
                   anatomy: Mapping, *, mode: str, iou_threshold: float) -> list[QALabels]:
    """Positives (para, qtype) via ``labels_for``; swap / mismatch via ``negative_labels``."""
    from evidencekd.data.anatomy import anatomy_for
    out = []
    for s in samples:
        rec = images[s.image_id]
        if s.repair_method in ("aug_swap", "aug_mismatch"):
            out.append(negative_labels(s.sample_id, s.type, s.gt_finding, rec))
        else:
            out.append(labels_for(s, rec, region_sets[s.image_id],
                                  anatomy=anatomy_for(anatomy, s.image_id, rec.width, rec.height),
                                  mode=mode, iou_threshold=iou_threshold))
    return out


def summary(samples: Sequence[VQASample], n_original: int | None = None) -> dict:
    counts = {t: sum(s.repair_method == f"aug_{t}" for s in samples) for t in TECHS}
    if n_original is not None:
        counts["original"] = n_original
    return counts


def write_augmented(samples: Sequence[VQASample], path: str) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            d = s.__dict__.copy()
            d["source"] = s.repair_method
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return summary(samples)


def load_augmented(path: str) -> list[VQASample]:
    """Samples written by :func:`write_augmented`; ``[]`` when the file is absent."""
    from evidencekd.data.vindr_processed import _sample_from_dict
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [_sample_from_dict(json.loads(line)) for line in f if line.strip()]


# --------------------------------------------------------------------- T4 flip (on the fly, DecisionDataset)
#: side label ids over ``qa_labels.SIDES = ("left", "right", "bilateral")``
FLIP_SIDE: dict[int, int] = {0: 1, 1: 0, 2: 2}
FLIP_ANATOMY: dict[str, str] = {A_LUNG_LEFT: A_LUNG_RIGHT, A_LUNG_RIGHT: A_LUNG_LEFT}
_LR = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def flip_box(box: tuple[float, float, float, float], width: float) -> tuple[float, float, float, float]:
    """Horizontal mirror of ``(x0, y0, x1, y1)`` in an image ``width`` wide."""
    x0, y0, x1, y1 = box
    return (width - x1, y0, width - x0, y1)


def flip_question(text: str) -> str:
    """Swap the whole words left/right, keeping their case ("bright" is untouched)."""
    def swap(m: re.Match) -> str:
        w = m.group(0)
        new = "right" if w.lower() == "left" else "left"
        if w.isupper():
            return new.upper()
        return new.capitalize() if w[0].isupper() else new
    return _LR.sub(swap, text)


# --------------------------------------------------------------------- consistency pairs (C1-C3)
_SIBLING_TAGS = ("aug_para", "aug_qtype")


def _base_id(sample_id: str) -> str:
    return sample_id.split("#", 1)[0]


def pair_kind(a: VQASample, b: VQASample) -> str:
    """``"mismatch"`` (C3), ``"qtype"`` (C2) or ``"para"`` (C1) for two linked samples."""
    tags = {a.repair_method, b.repair_method}
    if "aug_mismatch" in tags:
        return "mismatch"
    if "aug_qtype" in tags:
        return "qtype"
    return "para"


def pair_index(samples: Sequence[VQASample]) -> dict[str, list[int]]:
    """``{sample_id: [indices of linked samples]}``.

    Original, paraphrases and question-type variants of one released pair are
    mutual siblings (same image, same finding). A mismatch is linked to its
    original only. Swaps and synthetic negatives have no partner.
    """
    groups: dict[str, list[int]] = {}
    pos = {s.sample_id: i for i, s in enumerate(samples)}
    for i, s in enumerate(samples):
        if s.repair_method in _SIBLING_TAGS or not s.repair_method.startswith(("aug_", "synthetic")):
            groups.setdefault(_base_id(s.sample_id), []).append(i)
    out: dict[str, list[int]] = {s.sample_id: [] for s in samples}
    for members in groups.values():
        for i in members:
            out[samples[i].sample_id] = [j for j in members if j != i]
    for i, s in enumerate(samples):
        if s.repair_method == "aug_mismatch" and s.reason.startswith("pair_of:"):
            j = pos.get(s.reason[len("pair_of:"):])
            if j is not None:
                out[s.sample_id] = [j]
                out[samples[j].sample_id].append(i)
    return out
