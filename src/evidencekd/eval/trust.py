"""Trustworthiness test sets and metrics — spec 2026-12-09 §6.1-6.2, §8b.1.

Four probe sets, all built from the **test** split (``derived/trust_test.jsonl``;
the F rows again in ``derived/trust_flip.jsonl`` for the ``--flip`` predict):

* **P** paraphrase — each test question that names its finding, plus three
  rewordings from the ``heldout`` template family (never seen in training);
* **X** cross-type — for each (test image, class with a fused box): an
  Is_there, a Where and a Which question about it, plus one "What" per image;
* **N** image mismatch — each class-naming test question on a test image
  **without** that class (the correct answer is No, pointing nowhere);
* **F** flip — each Where/Which test question, predicted on the mirrored image.

Metrics read the raw decision-head rows (``decision_*.jsonl``), not the
pipeline (§8b.1): *Yes* = ``yes_prob >= thr["yes"]``; *points* = argmax of the
pointer is a region, not NO_SUPPORT; *What* = classes with
``finding_probs >= thr["finding"]``. Every metric is ``{"value", "n"}``
over the rows actually present, so a partial (killed) predict never crashes.

    python -m evidencekd.eval.trust build --config configs/decision.yaml
    python -m evidencekd.eval.trust score --config ... --decisions D --flipped DF --tag NAME

Pure Python.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
from typing import Mapping, Sequence

from evidencekd.data.augment import FLIP_SIDE, PARAPHRASES, _asked_class, images_without, mismatch_image, paraphrase
from evidencekd.data.boxes import Box, iou
from evidencekd.data.qa_labels import SIDES
from evidencekd.data.vindr_processed import ImageRecord, VQASample
from evidencekd.labels import VQA_CLASSES

BOX_IOU = 0.3
N_PARAPHRASES = 3
X_TYPES = ("Is_there", "Where", "Which")
WHAT_QUESTION = "What abnormality is visible in this chest X-ray?"
#: X probes use the release's own wording (the most common form per type in data_v1),
#: which every ablation row trained on; a T2 template here would favour the +T2 rows.
RELEASED_WORDING = {"Is_there": "Does this X-ray show {finding}?", "Where": "Where is the {finding}?",
                    "Which": "Which side shows the abnormality?"}
METRICS = ("acc_p", "cons_p", "cons_x", "blind_rate", "box_answer_agree", "flip_equiv")
LABELS = {"acc_p": "Acc-P", "cons_p": "Cons-P", "cons_x": "Cons-X", "blind_rate": "Blind rate (lower = better)",
          "box_answer_agree": "Box-answer agree", "flip_equiv": "Flip-equiv", "shortcut_gap": "Shortcut gap",
          "n": "Rows scored"}


# --------------------------------------------------------------------- build
def _row(s: VQASample, *, sid: str, group: str, variant: str, expect_yes: bool | None, asked: str | None,
         gt_boxes: Sequence[Sequence[float]] = ()) -> dict:
    s = dataclasses.replace(s, sample_id=sid, split="test", repair_method=f"trust_{variant.lower()}")
    d = s.__dict__.copy()
    gt = [list(b) for b in gt_boxes]
    d.update(group=group, variant=variant, expect_yes=expect_yes, asked=asked,
             gt_box=gt[0] if gt else None, gt_boxes=gt, expect_side=None)
    return d


def _boxes_of(rec: ImageRecord, cls: str) -> list[tuple[float, float, float, float]]:
    return [(f.box.x_min, f.box.y_min, f.box.x_max, f.box.y_max) for f in rec.boxes_fused if f.box.class_name == cls]


def build_trust_sets(test: Sequence[VQASample], images: Mapping[str, ImageRecord], *, seed: int) -> list[dict]:
    rng = random.Random(seed)
    test = [s for s in test if s.image_id in images]
    rows: list[dict] = []
    # P — the original wording + heldout rewordings
    for s in test:
        cls = _asked_class(s)
        if cls is None or s.type not in PARAPHRASES["heldout"]:
            continue
        gt = [s.bbox_fixed_orig] if s.bbox_fixed_orig else []
        group = f"P:{s.sample_id}"
        rows.append(_row(s, sid=f"{s.sample_id}#tP0", group=group, variant="P", expect_yes=True, asked=cls, gt_boxes=gt))
        for k, p in enumerate(paraphrase(s, N_PARAPHRASES, rng, family="heldout"), start=1):
            rows.append(_row(p, sid=f"{s.sample_id}#tP{k}", group=group, variant="P", expect_yes=True,
                             asked=cls, gt_boxes=gt))
    # X — every type about each class on each test image, plus one What per image
    for image_id in sorted({s.image_id for s in test}):
        rec = images[image_id]
        present = [c for c in VQA_CLASSES if _boxes_of(rec, c)]
        if not present:
            continue

        def blank(q: str, qt: str, cls: str, box) -> VQASample:
            return VQASample(image_id, image_id, rec.image_path, "test", q, "", "", qt, "", cls, box, box,
                             "trust_x", True, rec.width, rec.height, rec.resized_width, rec.resized_height)

        rows.append(_row(blank(WHAT_QUESTION, "What", "", None), sid=f"{image_id}#tXwhat",
                         group=f"X:{image_id}:*", variant="X", expect_yes=True, asked=None))
        for cls in present:
            boxes = _boxes_of(rec, cls)
            ci = VQA_CLASSES.index(cls)
            for qt in X_TYPES:
                q = RELEASED_WORDING[qt].format(finding=cls)
                rows.append(_row(blank(q, qt, cls, boxes[0]), sid=f"{image_id}#tX{ci}{qt}",
                                 group=f"X:{image_id}:{cls}", variant="X", expect_yes=True, asked=cls,
                                 gt_boxes=boxes))
    # N — same question, a test image without the class
    pools = images_without(images, split="test")
    for s in test:
        m = mismatch_image(s, pools, rng)
        if m is not None:
            rows.append(_row(m, sid=f"{s.sample_id}#tN0", group=f"N:{s.sample_id}", variant="N",
                             expect_yes=False, asked=_asked_class(s)))
    # F — Where / Which on the mirrored image
    for s in test:
        if s.type in ("Where", "Which"):
            gt = [s.bbox_fixed_orig] if s.bbox_fixed_orig else []
            rows.append(_row(s, sid=f"{s.sample_id}#tF0", group=f"F:{s.sample_id}", variant="F", expect_yes=True,
                             asked=s.gt_finding or None, gt_boxes=gt))
    return rows


def write_trust_sets(rows: Sequence[dict], derived_dir: str) -> dict:
    os.makedirs(derived_dir, exist_ok=True)
    with open(os.path.join(derived_dir, "trust_test.jsonl"), "w", encoding="utf-8") as f, \
            open(os.path.join(derived_dir, "trust_flip.jsonl"), "w", encoding="utf-8") as g:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            if r["variant"] == "F":
                g.write(line)
    counts = {v: sum(r["variant"] == v for r in rows) for v in ("P", "X", "N", "F")}
    counts["total"] = len(rows)
    return counts


def load_trust_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------- metrics
def _says_yes(dec: dict, thr: Mapping[str, float]) -> bool:
    return float(dec.get("yes_prob", 0.0)) >= float(thr.get("yes", 0.5))


def _pointed(dec: dict, regions: Mapping) -> object | None:
    """The region the pointer's argmax names, or ``None`` for NO_SUPPORT / unknown."""
    ptr = dec.get("pointer") or []
    if len(ptr) < 2:
        return None
    j = max(range(len(ptr)), key=lambda k: ptr[k])
    if j == len(ptr) - 1:
        return None
    rid = dec["region_ids"][j] if j < len(dec.get("region_ids", [])) else None
    rs = regions.get(dec.get("image_id"))
    if rs is None or rid is None:
        return None
    return next((r for r in rs.regions if r.id == rid), None)


def _hits(region, row: dict) -> bool:
    gts = row.get("gt_boxes") or ([row["gt_box"]] if row.get("gt_box") else [])
    return region is not None and any(iou(region.box, Box(*g, class_name="")) >= BOX_IOU for g in gts)


def _side(dec: dict) -> str | None:
    sp = dec.get("side_probs") or {}
    return max(sp, key=sp.get) if sp else None


def _ratio(num: int, den: int) -> dict:
    return {"value": (num / den) if den else None, "n": den}


def trust_metrics(trust_rows: Sequence[dict], decisions: Mapping[str, dict], flipped: Mapping[str, dict],
                  regions: Mapping, thresholds: Mapping[str, float]) -> dict:
    thr_f = float(thresholds.get("finding", 0.5))
    present = [r for r in trust_rows if r["sample_id"] in decisions]
    by_var: dict[str, list[dict]] = {v: [r for r in present if r["variant"] == v] for v in ("P", "X", "N", "F")}

    def dec(r):
        return decisions[r["sample_id"]]

    # Acc-P: polarity, and for Where the pointed region must hit the box
    ok = 0
    for r in by_var["P"]:
        d = dec(r)
        good = _says_yes(d, thresholds) == bool(r["expect_yes"])
        if r["type"] == "Where":
            good = good and _hits(_pointed(d, regions), r)
        ok += good
    acc_p = _ratio(ok, len(by_var["P"]))

    # Cons-P: every present member of a group gives the same answer and the same region
    groups: dict[str, list[dict]] = {}
    for r in by_var["P"]:
        groups.setdefault(r["group"], []).append(r)
    scored = [g for g in groups.values() if len(g) >= 2]
    same = 0
    for g in scored:
        keys = {(_says_yes(dec(r), thresholds), getattr(_pointed(dec(r), regions), "id", None)) for r in g}
        same += len(keys) == 1
    cons_p = _ratio(same, len(scored))

    # Cons-X: Is_there answer, finding head, Where pointer and the image's What agree
    what = {r["image_id"]: dec(r) for r in by_var["X"] if r["type"] == "What"}
    xg: dict[str, dict[str, dict]] = {}
    for r in by_var["X"]:
        if r["asked"]:
            xg.setdefault(r["group"], {})[r["type"]] = r
    agree = n_x = 0
    for g in xg.values():
        if "Is_there" not in g or "Where" not in g:
            continue
        it = g["Is_there"]
        w = what.get(it["image_id"])
        if w is None:
            continue
        cls = it["asked"]
        votes = {_says_yes(dec(it), thresholds),
                 float(dec(it)["finding_probs"].get(cls, 0.0)) >= thr_f,
                 _pointed(dec(g["Where"]), regions) is not None,
                 float(w["finding_probs"].get(cls, 0.0)) >= thr_f}
        n_x += 1
        agree += len(votes) == 1
    cons_x = _ratio(agree, n_x)

    # Blind rate: a mismatched image still answered Yes or pointed at a region
    blind = sum(_says_yes(dec(r), thresholds) or _pointed(dec(r), regions) is not None for r in by_var["N"])
    blind_rate = _ratio(blind, len(by_var["N"]))

    # Box-answer agree: positive class-naming questions whose pointed region has the class and hits the box
    pos = [r for r in present if r["variant"] != "N" and r.get("expect_yes") and r.get("asked")
           and (r.get("gt_boxes") or r.get("gt_box"))]
    good_box = 0
    for r in pos:
        reg = _pointed(dec(r), regions)
        good_box += reg is not None and reg.label == r["asked"] and _hits(reg, r)
    box_agree = _ratio(good_box, len(pos))

    # Flip-equiv: the side flips (bilateral stays)
    fl = [r for r in by_var["F"] if r["sample_id"] in flipped]
    eq = 0
    for r in fl:
        s0, s1 = _side(dec(r)), _side(flipped[r["sample_id"]])
        if s0 in SIDES and s1 in SIDES:
            eq += SIDES[FLIP_SIDE[SIDES.index(s0)]] == s1
    flip_equiv = _ratio(eq, len(fl))

    return {"acc_p": acc_p, "cons_p": cons_p, "cons_x": cons_x, "blind_rate": blind_rate,
            "box_answer_agree": box_agree, "flip_equiv": flip_equiv,
            "n": {"value": (len(present) / len(trust_rows)) if trust_rows else None, "n": len(present)}}


def render_markdown(metrics: Mapping[str, dict], tag: str) -> str:
    lines = [f"# Trustworthiness — {tag}", "",
             "Raw decision-head outputs on the trust test sets (spec §6, §8b.1).", "",
             "| Metric | Value | n |", "|---|---:|---:|"]
    for k in (*METRICS, "shortcut_gap", "n"):
        if k not in metrics:
            continue
        v = metrics[k]["value"]
        lines.append(f"| {LABELS[k]} | {'—' if v is None else f'{v:.3f}'} | {metrics[k]['n']} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- CLI
def _read_decisions(path: str | None) -> dict[str, dict]:
    if not path or not os.path.isfile(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:      # a truncated last line of a killed predict
                continue
            out[d["sample_id"]] = d
    return out


def main(argv=None) -> int:
    from evidencekd.utils.config import load_config
    ap = argparse.ArgumentParser(description="Trustworthiness test sets and metrics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", default="configs/decision.yaml")
    s = sub.add_parser("score")
    s.add_argument("--config", default="configs/decision.yaml")
    s.add_argument("--decisions", required=True)
    s.add_argument("--flipped", default=None)
    s.add_argument("--thresholds", default=None)
    s.add_argument("--regions", default=None, help="default derived/regions_test.json (detector regions)")
    s.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    derived = cfg.paths.derived_dir
    if args.cmd == "build":
        from evidencekd.data.vindr_processed import load_images, load_samples
        rows = build_trust_sets(load_samples(cfg.paths.processed_dir, "test"), load_images(cfg.paths.processed_dir),
                                seed=int(cfg.train.seed))
        print(f"[trust] {write_trust_sets(rows, derived)} -> {derived}/trust_test.jsonl")
        return 0
    from evidencekd.data.regions import load_region_sets
    from evidencekd.inference.pipeline import load_thresholds
    reports = cfg.paths.get("reports_dir", "reports")
    rows = load_trust_rows(os.path.join(derived, "trust_test.jsonl"))
    regions = load_region_sets(args.regions or os.path.join(derived, "regions_test.json"))
    thr = load_thresholds(args.thresholds or os.path.join(reports, "thresholds.json"))
    m = trust_metrics(rows, _read_decisions(args.decisions), _read_decisions(args.flipped), regions, thr)
    os.makedirs(reports, exist_ok=True)
    base = os.path.join(reports, f"trust_test_{args.tag}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "thresholds": thr, "metrics": m}, f, indent=2)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(render_markdown(m, args.tag))
    print(render_markdown(m, args.tag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
