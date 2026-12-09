"""Trustworthiness test sets and metrics (spec 2026-12-09 §6.1-6.2, plan Task 4)."""
from __future__ import annotations

import dataclasses

import pytest

from evidencekd.data.boxes import Box, FusedBox
from evidencekd.data.regions import regions_from_annotation
from evidencekd.data.vindr_processed import ImageRecord, VQASample

THR = {"yes": 0.5, "finding": 0.5}


def _rec(image_id, boxes):
    fused = tuple(FusedBox(Box(*xyxy, class_name=c), 2) for c, xyxy in boxes)
    return ImageRecord(image_id, f"{image_id}.png", "test", True, 1000, 1000, 224, 224, (), (),
                       tuple(f.box for f in fused), fused)


def _sample(sid, image_id, finding, qtype, q, box):
    return VQASample(sid, image_id, f"{image_id}.png", "test", q, f"Yes, {finding}.", "", qtype, "Easy", finding,
                     box, box, "same_class", True, 1000, 1000, 224, 224)


PE, CM = "Pleural effusion", "Cardiomegaly"
PE_BOX, CM_BOX = (100, 100, 300, 300), (400, 500, 700, 800)


@pytest.fixture
def world():
    images = {"a": _rec("a", [(PE, PE_BOX), (CM, CM_BOX)]), "b": _rec("b", [(CM, CM_BOX)])}
    test = [_sample("a_0", "a", PE, "Where", "Where is the Pleural effusion?", PE_BOX),
            _sample("a_1", "a", PE, "Is_there", "Is there Pleural effusion?", PE_BOX),
            _sample("a_2", "a", CM, "Which", "Which side shows the abnormality?", CM_BOX),
            _sample("b_0", "b", CM, "Yes_No", "Is there Cardiomegaly?", CM_BOX)]
    regions = {i: regions_from_annotation(r, anatomy=None, max_regions=8) for i, r in images.items()}
    return test, images, regions


def _oracle(rows, regions, *, flip=False):
    """Decisions that do exactly what each row expects."""
    from evidencekd.data.boxes import iou
    from evidencekd.labels import VQA_CLASSES
    out = {}
    for r in rows:
        rs = regions[r["image_id"]]
        fr = list(rs.finding_regions)
        present = {f.box.class_name for f in fr}
        ptr = [0.0] * len(fr) + [1.0]
        if r["expect_yes"] and r["asked"]:
            gts = r.get("gt_boxes") or ([r["gt_box"]] if r["gt_box"] else [])
            for j, reg in enumerate(fr):
                if reg.label == r["asked"] and any(iou(reg.box, Box(*g, class_name="")) >= 0.3 for g in gts):
                    ptr = [0.0] * (len(fr) + 1); ptr[j] = 1.0
                    break
        if r["asked"]:
            fp = {c: (1.0 if (c == r["asked"] and r["expect_yes"]) else 0.0) for c in VQA_CLASSES}
        else:
            fp = {c: (1.0 if c in present else 0.0) for c in VQA_CLASSES}
        side = {"left": 0.1, "right": 0.8, "bilateral": 0.1}
        if flip:
            side = {"left": 0.8, "right": 0.1, "bilateral": 0.1}
        out[r["sample_id"]] = {"sample_id": r["sample_id"], "image_id": r["image_id"],
                               "region_ids": [x.id for x in fr], "yes_prob": 1.0 if r["expect_yes"] else 0.0,
                               "finding_probs": fp, "side_probs": side, "pointer": ptr}
    return out


def test_trust_families_heldout_only(world):
    from evidencekd.data.augment import NOUN_SYNONYMS, PARAPHRASES
    from evidencekd.eval.trust import build_trust_sets
    test, images, _ = world
    rows = build_trust_sets(test, images, seed=0)
    para = [r for r in rows if r["variant"] == "P" and not r["sample_id"].endswith("#tP0")]
    assert para, "paraphrase rows expected"
    for r in para:
        held = {t.format(finding=n) for t in PARAPHRASES["heldout"][r["type"]] for n in NOUN_SYNONYMS[r["asked"]]}
        train = {t.format(finding=n) for t in PARAPHRASES["train"][r["type"]] for n in NOUN_SYNONYMS[r["asked"]]}
        assert r["question"] in held and r["question"] not in train
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert {r["variant"] for r in rows} == {"P", "X", "N", "F"}
    assert all(r["split"] == "test" for r in rows)
    n_rows = [r for r in rows if r["variant"] == "N"]
    assert n_rows and all(not r["expect_yes"] and r["image_id"] == "b" and r["asked"] == PE for r in n_rows)


def test_oracle_decisions_score_perfect(world):
    from evidencekd.eval.trust import build_trust_sets, trust_metrics
    test, images, regions = world
    rows = build_trust_sets(test, images, seed=0)
    flip_rows = [r for r in rows if r["variant"] == "F"]
    m = trust_metrics(rows, _oracle(rows, regions), _oracle(flip_rows, regions, flip=True), regions, THR)
    for k in ("acc_p", "cons_p", "cons_x", "box_answer_agree", "flip_equiv"):
        assert m[k]["value"] == 1.0 and m[k]["n"] > 0, k
    assert m["blind_rate"]["value"] == 0.0 and m["blind_rate"]["n"] > 0
    assert m["n"]["value"] == 1.0 and m["n"]["n"] == len(rows)


def test_blind_rate_counts_yes_on_mismatch(world):
    from evidencekd.eval.trust import build_trust_sets, trust_metrics
    test, images, regions = world
    rows = build_trust_sets(test, images, seed=0)
    dec = _oracle(rows, regions)
    for r in rows:
        if r["variant"] == "N":
            dec[r["sample_id"]]["yes_prob"] = 0.9
    assert trust_metrics(rows, dec, {}, regions, THR)["blind_rate"]["value"] == 1.0


def test_missing_rows_reduce_n_not_crash(world):
    from evidencekd.eval.trust import build_trust_sets, trust_metrics
    test, images, regions = world
    rows = build_trust_sets(test, images, seed=0)
    full = trust_metrics(rows, _oracle(rows, regions), {}, regions, THR)
    dec = {k: v for i, (k, v) in enumerate(_oracle(rows, regions).items()) if i % 2 == 0}
    m = trust_metrics(rows, dec, {}, regions, THR)
    assert m["n"]["n"] == len(dec) and m["n"]["value"] == pytest.approx(len(dec) / len(rows))
    assert m["acc_p"]["n"] < full["acc_p"]["n"]
    assert m["flip_equiv"] == {"value": None, "n": 0}
    empty = trust_metrics(rows, {}, {}, regions, THR)
    assert all(v["value"] is None for k, v in empty.items() if k != "n")


def test_write_and_render(world, tmp_path):
    from evidencekd.eval.trust import build_trust_sets, render_markdown, write_trust_sets
    test, images, regions = world
    rows = build_trust_sets(test, images, seed=0)
    info = write_trust_sets(rows, str(tmp_path))
    assert info["P"] > 0 and (tmp_path / "trust_test.jsonl").exists() and (tmp_path / "trust_flip.jsonl").exists()
    flip_lines = (tmp_path / "trust_flip.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(flip_lines) == info["F"]
    from evidencekd.eval.trust import trust_metrics
    md = render_markdown(trust_metrics(rows, _oracle(rows, regions), {}, regions, THR), "oracle")
    assert "Blind rate" in md and "oracle" in md


def test_x_probe_uses_the_released_wording(world):
    """Review fix: X rows must not reuse a T2 training template (that would favour +T2)."""
    from evidencekd.data.augment import PARAPHRASES
    from evidencekd.eval.trust import RELEASED_WORDING, build_trust_sets
    test, images, _ = world
    rows = [r for r in build_trust_sets(test, images, seed=0) if r["variant"] == "X" and r["asked"]]
    assert rows
    train_strings = {t.format(finding=r["asked"]) for r in rows for ts in PARAPHRASES["train"].values() for t in ts}
    for r in rows:
        assert r["question"] == RELEASED_WORDING[r["type"]].format(finding=r["asked"])
        assert r["question"] not in train_strings
    assert RELEASED_WORDING["Is_there"] == "Does this X-ray show {finding}?"
    assert RELEASED_WORDING["Where"] == "Where is the {finding}?"
