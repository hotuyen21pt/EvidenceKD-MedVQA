"""DecisionDataset flip / pairs (plan 2026-12-09 Task 2). Needs torch: Kaggle SMOKE only on this machine."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from evidencekd.data.boxes import Box  # noqa: E402
from evidencekd.data.qa_labels import QALabels, SIDE_TO_ID  # noqa: E402
from evidencekd.data.regions import KIND_ANATOMY, KIND_FINDING, Region, RegionSet  # noqa: E402
from evidencekd.facts.geometry import A_LUNG_LEFT, A_LUNG_RIGHT  # noqa: E402
from evidencekd.models.text_encoder import SimpleTokenizer  # noqa: E402
from test_augment import _sample  # noqa: E402


def _setup(tmp_path):
    import numpy as np
    from evidencekd.models.decision_branch import DecisionDataset
    arr = (np.arange(16 * 32 * 3) % 251).astype("uint8").reshape(16, 32, 3)
    Image.fromarray(arr).save(tmp_path / "img.png")
    regs = (Region("R01", KIND_FINDING, "Pleural effusion", Box(0, 0, 8, 8, class_name="Pleural effusion")),
            Region("A3", KIND_ANATOMY, A_LUNG_LEFT, Box(16, 0, 32, 16, class_name=A_LUNG_LEFT)))
    rs = {"img": RegionSet("img", 32, 16, "annotation", regs)}
    s = _sample(q="Is the Pleural effusion on the left side?", qtype="Which")
    s = s.__class__(**{**s.__dict__, "image_width": 32, "image_height": 16})
    lab = QALabels(s.sample_id, 4, 1, tuple([0] * 14), SIDE_TO_ID["left"], 1, ("R01",), 3)
    tok = SimpleTokenizer.build([s.question, "right"])
    return DecisionDataset, [s], {s.sample_id: lab}, rs, str(tmp_path), tok


def test_flip_item(tmp_path):
    DS, samples, labels, rs, root, tok = _setup(tmp_path)
    plain = DS(samples, labels, rs, root, tok)[0]
    flipped = DS(samples, labels, rs, root, tok, flip_p=1.0)[0]
    assert torch.equal(flipped["image"], torch.flip(plain["image"], [2]))
    assert flipped["side"] == SIDE_TO_ID["right"] and plain["side"] == SIDE_TO_ID["left"]
    assert flipped["question"] == "Is the Pleural effusion on the right side?"
    assert flipped["boxes"][0].tolist() == [24.0, 0.0, 32.0, 8.0]
    assert flipped["classes"][1] != plain["classes"][1]          # lung left <-> right
    assert plain["pair"] is None


def test_pairs_collate(tmp_path):
    from evidencekd.data.augment import paraphrase
    import random
    from evidencekd.models.decision_branch import collate
    DS, samples, labels, rs, root, tok = _setup(tmp_path)
    para = paraphrase(samples[0], 1, random.Random(0))
    labels[para[0].sample_id] = labels[samples[0].sample_id]
    ds = DS(samples + para, labels, rs, root, tok, pair_p=1.0)
    item = ds[0]
    assert item["pair"] is not None and item["pair"]["kind"] == "para"
    b = collate([item, DS(samples, labels, rs, root, tok)[0]])
    assert b["pair_mask"].tolist() == [True, False] and b["pair_kind"][0] == "para"
    assert b["pair_q_ids"].shape[0] == 2
