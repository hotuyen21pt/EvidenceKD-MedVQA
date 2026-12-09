"""Offline question augmentation (spec 2026-12-09 §5.1, plan Task 1-2)."""
from __future__ import annotations

import random

from evidencekd.data.boxes import Box, FusedBox
from evidencekd.data.vindr_processed import ImageRecord, VQASample
from evidencekd.labels import VQA_CLASSES, finding_in_text


def _rec(image_id="img", classes=("Cardiomegaly", "Pleural effusion")):
    fused = tuple(FusedBox(Box(100 + 50 * i, 100, 300 + 50 * i, 300, class_name=c), 2) for i, c in enumerate(classes))
    raw = tuple(f.box for f in fused)
    return ImageRecord(image_id, f"{image_id}.png", "train", False, 1000, 1000, 224, 224, (), (), raw, fused)


def _sample(sid="img_0", image_id="img", finding="Pleural effusion", qtype="Where", q=None):
    q = q or {"Where": f"Where is the {finding}?", "Is_there": f"Is there {finding}?",
              "Yes_No": f"Is there {finding}?", "Which": "Which side shows the abnormality?",
              "What": "What abnormality is visible?"}[qtype]
    return VQASample(sid, image_id, f"{image_id}.png", "train", q, f"Yes, {finding} <loc_1_2_3_4>.", "",
                     qtype, "Easy", finding, (150, 100, 350, 300), (150, 100, 350, 300), "same_class",
                     True, 1000, 1000, 224, 224)


# --------------------------------------------------------------------- T1
def test_template_families_are_disjoint():
    from evidencekd.data.augment import PARAPHRASES
    train = {t for ts in PARAPHRASES["train"].values() for t in ts}
    held = {t for ts in PARAPHRASES["heldout"].values() for t in ts}
    assert train and held and not (train & held)
    for fam in ("train", "heldout"):
        for qt in ("Where", "Is_there", "Yes_No", "Which"):
            assert len(PARAPHRASES[fam][qt]) >= 4, (fam, qt)


def test_paraphrase_keeps_the_class():
    from evidencekd.data.augment import NOUN_SYNONYMS, PARAPHRASES
    for fam in PARAPHRASES.values():
        for qt, templates in fam.items():
            for t in templates:
                for cls in VQA_CLASSES:
                    for noun in NOUN_SYNONYMS[cls]:
                        q = t.format(finding=noun)
                        assert finding_in_text(q) == cls, (q, cls)


def test_paraphrase_ids_and_tag():
    from evidencekd.data.augment import paraphrase
    s = _sample()
    out = paraphrase(s, 2, random.Random(0))
    assert [p.sample_id for p in out] == ["img_0#para0", "img_0#para1"]
    for p in out:
        assert p.repair_method == "aug_para"
        assert (p.answer, p.gt_finding, p.bbox_fixed_orig, p.type) == (s.answer, s.gt_finding, s.bbox_fixed_orig, s.type)
        assert p.question != s.question


def test_paraphrase_skips_questions_that_name_no_class():
    from evidencekd.data.augment import paraphrase
    assert paraphrase(_sample(qtype="What"), 2, random.Random(0)) == []


# --------------------------------------------------------------------- T2
def test_change_qtype_asks_the_same_finding_another_way():
    from evidencekd.data.augment import change_qtype
    out = change_qtype(_sample(qtype="Where"), _rec())
    types = {s.type for s in out}
    assert "Where" not in types and {"Is_there", "Yes_No", "Which"} <= types
    for s in out:
        assert s.gt_finding == "Pleural effusion" and s.repair_method == "aug_qtype"
        if s.type != "Which":
            assert finding_in_text(s.question) == "Pleural effusion"


# --------------------------------------------------------------------- T3
def test_swap_disease_picks_an_absent_class():
    from evidencekd.data.augment import swap_disease
    rec = _rec()
    out = swap_disease(_sample(), rec, random.Random(1))
    assert out
    for s in out:
        assert s.gt_finding not in ("Cardiomegaly", "Pleural effusion")
        assert finding_in_text(s.question) == s.gt_finding
        assert s.bbox_fixed_orig is None and s.repair_method == "aug_swap"


# --------------------------------------------------------------------- T5
def test_mismatch_never_uses_an_image_with_the_class():
    from evidencekd.data.augment import images_without, mismatch_image
    images = {"img": _rec("img"), "has": _rec("has", ("Pleural effusion",)), "no": _rec("no", ("Cardiomegaly",))}
    pools = images_without(images)
    for seed in range(20):
        m = mismatch_image(_sample(), pools, random.Random(seed))
        assert m is not None and m.image_id == "no"
        assert m.reason == "pair_of:img_0" and m.repair_method == "aug_mismatch"
        assert m.question == _sample().question and m.bbox_fixed_orig is None


# --------------------------------------------------------------------- driver
def _spec(**kw):
    from evidencekd.data.augment import AugmentSpec
    return AugmentSpec(**kw)


def test_all_off_returns_nothing():
    from evidencekd.data.augment import augment
    assert augment([_sample()], {"img": _rec()}, _spec()) == []


def test_augment_is_deterministic_and_capped():
    from evidencekd.data.augment import augment
    train = [_sample(f"img_{i}") for i in range(10)]
    images = {"img": _rec(), "no": _rec("no", ("Cardiomegaly",))}
    spec = _spec(paraphrase=5, qtype=True, swap=True, mismatch=True, seed=3)
    a, b = augment(train, images, spec), augment(train, images, spec)
    assert [s.__dict__ for s in a] == [s.__dict__ for s in b]
    count = lambda tag: sum(s.repair_method == f"aug_{tag}" for s in a)
    assert 0 < count("para") <= 2.0 * len(train)
    assert 0 < count("mismatch") <= 0.5 * len(train)
    assert count("qtype") <= 1.0 * len(train) and count("swap") <= 1.0 * len(train)


def test_augment_labels_positive_and_negative():
    from evidencekd.data.augment import augment_labels, change_qtype, swap_disease
    from evidencekd.data.regions import regions_from_annotation
    rec = _rec()
    rs = {"img": regions_from_annotation(rec, anatomy=None, max_regions=8)}
    pos = change_qtype(_sample(), rec)[0]
    neg = swap_disease(_sample(), rec, random.Random(0))[0]
    labs = {l.sample_id: l for l in augment_labels([pos, neg], {"img": rec}, rs, {}, mode="qa_full", iou_threshold=0.5)}
    assert labs[pos.sample_id].yes_no == 1 and not labs[pos.sample_id].is_negative
    assert labs[neg.sample_id].yes_no == 0 and labs[neg.sample_id].target_regions == ()


def test_write_and_load_roundtrip(tmp_path):
    from evidencekd.data.augment import load_augmented, swap_disease, write_augmented
    s = swap_disease(_sample(), _rec(), random.Random(0))
    p = tmp_path / "aug.jsonl"
    info = write_augmented(s, str(p))
    assert info["swap"] == len(s)
    assert [x.__dict__ for x in load_augmented(str(p))] == [x.__dict__ for x in s]


def test_shipped_config_leaves_augmentation_off():
    import os
    from evidencekd.data.augment import spec_from_config
    from evidencekd.utils.config import Config, load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = spec_from_config(load_config(os.path.join(root, "configs", "decision.yaml")))
    assert not spec.any and spec.max_ratio == {"para": 2.0, "qtype": 1.0, "swap": 1.0, "mismatch": 0.5}
    on = spec_from_config(Config({"train": {"seed": 7}, "augment": {"paraphrase": {"enabled": True, "per_sample": 3},
                                                                    "mismatch": {"enabled": True, "max_ratio": 0.2}}}))
    assert (on.paraphrase, on.mismatch, on.qtype, on.seed, on.max_ratio["mismatch"]) == (3, True, False, 7, 0.2)


# --------------------------------------------------------------------- T4 flip + pairs (Task 2)
def test_flip_box_roundtrip():
    from evidencekd.data.augment import flip_box
    assert flip_box((10, 0, 30, 5), 100) == (70, 0, 90, 5)
    assert flip_box(flip_box((12.5, 3, 40, 9), 256), 256) == (12.5, 3, 40, 9)


def test_flip_question_swaps_words():
    from evidencekd.data.augment import flip_question
    assert flip_question("Left lung, right side") == "Right lung, left side"
    assert flip_question("Is the bright spot on the LEFT?") == "Is the bright spot on the RIGHT?"
    assert flip_question("Where is the Pleural effusion?") == "Where is the Pleural effusion?"


def test_flip_side_keeps_bilateral():
    from evidencekd.data.augment import FLIP_ANATOMY, FLIP_SIDE
    from evidencekd.data.qa_labels import SIDES
    from evidencekd.facts.geometry import A_LUNG_LEFT, A_LUNG_RIGHT
    assert {SIDES[k]: SIDES[v] for k, v in FLIP_SIDE.items()} == {"left": "right", "right": "left", "bilateral": "bilateral"}
    assert FLIP_ANATOMY == {A_LUNG_LEFT: A_LUNG_RIGHT, A_LUNG_RIGHT: A_LUNG_LEFT}


def test_pair_index_links_siblings():
    from evidencekd.data.augment import change_qtype, mismatch_image, images_without, pair_index, pair_kind, paraphrase, swap_disease
    images = {"img": _rec(), "no": _rec("no", ("Cardiomegaly",))}
    s = _sample()
    para = paraphrase(s, 2, random.Random(0))
    qt = change_qtype(s, images["img"])[:1]
    mm = mismatch_image(s, images_without(images), random.Random(0))
    sw = swap_disease(s, images["img"], random.Random(0))
    samples = [s, *para, *qt, mm, *sw, _sample("other_0")]
    idx = pair_index(samples)
    ids = [x.sample_id for x in samples]
    assert sorted(ids[j] for j in idx["img_0"]) == sorted([p.sample_id for p in para] + [qt[0].sample_id, mm.sample_id])
    assert sorted(ids[j] for j in idx[para[0].sample_id]) == sorted(["img_0", para[1].sample_id, qt[0].sample_id])
    assert [ids[j] for j in idx[mm.sample_id]] == ["img_0"]
    assert idx[sw[0].sample_id] == [] and idx["other_0"] == []
    assert pair_kind(s, para[0]) == "para" and pair_kind(para[0], qt[0]) == "qtype" and pair_kind(mm, s) == "mismatch"
