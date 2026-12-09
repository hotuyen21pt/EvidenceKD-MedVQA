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


# --------------------------------------------------------------------- Task 3: losses
def test_js_zero_for_equal():
    from evidencekd.kd.consistency import js_divergence
    x = torch.randn(4, 5)
    assert float(js_divergence(x, x)) < 1e-6
    assert float(js_divergence(x, -x)) > 0.01
    assert float(js_divergence(x, -x, mask=torch.zeros(4, dtype=torch.bool))) == 0.0


def test_cross_consistency_zero_when_consistent():
    from evidencekd.kd.consistency import cross_consistency
    big = 20.0
    yes = torch.tensor([[-big, big]])                       # P(yes) = 1
    f = torch.tensor([big])                                 # sigma(f) = 1
    ptr = torch.tensor([[big, -big, -big]])                 # all mass on region 0 (class 3), null = 0
    cls = torch.tensor([[3, 5]])
    assert float(cross_consistency(yes, f, ptr, cls, torch.tensor([3]))) < 1e-4
    assert float(cross_consistency(yes, f, ptr, cls, torch.tensor([5]))) > 0.9   # mass on another class


def test_image_margin_zero_when_separated():
    from evidencekd.kd.consistency import image_margin
    pos, neg = torch.tensor([[0.0, 3.0]]), torch.tensor([[0.0, -3.0]])
    assert float(image_margin(pos, neg, margin=2.0)) == 0.0
    assert float(image_margin(neg, pos, margin=2.0)) == pytest.approx(8.0)


def test_attention_kl_zero_on_target():
    from evidencekd.kd.consistency import attention_target_kl
    attn = torch.tensor([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    target = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    mask = torch.ones(2, 3, dtype=torch.bool)
    assert float(attention_target_kl(attn, target, mask)) < 1e-5
    assert float(attention_target_kl(torch.tensor([[0.9, 0.05, 0.05]]), target[:1], mask[:1])) > 0.1


def _tiny_cfg(**loss):
    from evidencekd.utils.config import Config
    base = {"rel": 1, "align": 1, "answer": 1, "pointer": 1, "kd_r": 1, "faith": 1}
    lo = {f"lambda_{k}": v for k, v in base.items()}
    lo.update(align_tau=0.07, kd_r_tau=1.0, **loss)
    return Config({"model": {"d": 32, "heads": 2, "dropout": 0.0, "roi_output": 3, "expand_ratio": 1.5,
                             "fusion_layers": 1, "evidence_layers": 1},
                   "text_encoder": {"kind": "simple"}, "loss": lo, "consistency": {"margin": 2.0}})


def _batch(tmp_path):
    from evidencekd.models.decision_branch import collate
    DS, samples, labels, rs, root, tok = _setup(tmp_path)
    return collate([DS(samples, labels, rs, root, tok)[0]]), tok


def test_forward_reuses_tokens(tmp_path):
    from evidencekd.models.decision_branch import build_model
    batch, tok = _batch(tmp_path)
    model = build_model(_tiny_cfg(), vocab_size=len(tok), detector_ckpt=None).eval()
    with torch.no_grad():
        out = model(batch)
        again = model(batch, tokens=out["tokens"])
    assert out["attn_q2r"].shape[:2] == (1, batch["q_ids"].shape[1])
    for k in ("yn_logits", "ptr_logits", "finding_logits"):
        assert torch.allclose(out[k], again[k], atol=1e-5), k


def test_losses_off_by_default(tmp_path):
    from evidencekd.models.decision_branch import build_model, compute_losses
    batch, tok = _batch(tmp_path)
    model = build_model(_tiny_cfg(), vocab_size=len(tok), detector_ckpt=None).train()
    losses = compute_losses(model, model(batch), batch, _tiny_cfg(), stage=1)
    assert not {"cons_para", "cons_cross", "cons_image", "attn"} & set(losses)
    on = _tiny_cfg(lambda_cons_cross=1.0, lambda_attn=1.0)
    losses = compute_losses(model, model(batch), batch, on, stage=1)
    assert {"cons_cross", "attn"} <= set(losses) and torch.isfinite(losses["total"])


def test_pair_losses_para_and_mismatch(tmp_path):
    import random
    from evidencekd.data.augment import mismatch_image, paraphrase
    from evidencekd.models.decision_branch import build_model, collate, compute_losses
    from test_augment import _rec
    DS, samples, labels, rs, root, tok = _setup(tmp_path)
    Image.open(tmp_path / "img.png").save(tmp_path / "no.png")
    rs["no"] = rs["img"].__class__("no", 32, 16, "annotation", rs["img"].regions)
    s = samples[0]
    para = paraphrase(s, 1, random.Random(0))[0]
    mm = mismatch_image(s, {"Pleural effusion": [_rec("no", ("Cardiomegaly",))]}, random.Random(0))
    mm = mm.__class__(**{**mm.__dict__, "image_width": 32, "image_height": 16})
    base = labels[s.sample_id]
    labels[para.sample_id] = base.__class__(**{**base.__dict__, "sample_id": para.sample_id})
    labels[mm.sample_id] = base.__class__(**{**base.__dict__, "sample_id": mm.sample_id, "yes_no": 0,
                                            "target_regions": (), "is_negative": True})
    ds = DS([s, para, mm], labels, rs, root, tok, pair_p=1.0)
    torch.manual_seed(0)
    batch = collate([ds[1], ds[2]])            # para -> its siblings; mismatch -> the original
    assert batch["pair_kind"][1] == "mismatch" and batch["pair_mask"].all()
    cfg = _tiny_cfg(lambda_cons_para=1.0, lambda_cons_image=1.0)
    model = build_model(cfg, vocab_size=len(tok), detector_ckpt=None).train()
    losses = compute_losses(model, model(batch), batch, cfg, stage=1)
    assert {"cons_image"} <= set(losses) and torch.isfinite(losses["total"])
    losses["total"].backward()


# --------------------------------------------------------------------- Task 4: predict probes
def test_predict_trust_probes(tmp_path):
    import json
    from evidencekd.data.regions import save_region_sets
    from evidencekd.models.decision_branch import build_model, predict
    from evidencekd.utils.config import Config
    DS, samples, labels, rs, root, tok = _setup(tmp_path)
    cfg = _tiny_cfg()
    cfg["paths"] = {"derived_dir": str(tmp_path), "dataset_dir": root, "processed_dir": str(tmp_path),
                    "detector_checkpoint": ""}
    cfg["data"] = {"max_question_tokens": 16}
    cfg["train"] = {"num_workers": 0}
    cfg = Config(cfg)
    model = build_model(cfg, vocab_size=len(tok), detector_ckpt=None)
    torch.save({"model": model.state_dict(), "vocab": tok.vocab}, tmp_path / "ckpt.pt")
    save_region_sets(rs.values(), str(tmp_path / "regions_test.json"))
    trust = tmp_path / "trust.jsonl"
    trust.write_text(json.dumps({**samples[0].__dict__, "sample_id": "img_0#tF0", "variant": "F"}) + "\n", encoding="utf-8")
    rows = {}
    for name, kw in {"plain": {}, "flip": {"flip": True}, "noemb": {"no_class_emb": True},
                     "attn": {"dump_attention": True}}.items():
        out = predict(cfg, checkpoint=str(tmp_path / "ckpt.pt"), split="test", out_path=str(tmp_path / f"{name}.jsonl"),
                      batch_size=1, samples_path=str(trust), **kw)
        rows[name] = json.loads(open(out, encoding="utf-8").readline())
    assert rows["plain"]["sample_id"] == "img_0#tF0" and "probe" not in rows["plain"]
    assert rows["flip"]["probe"]["flip"] and rows["noemb"]["probe"]["no_class_emb"]
    assert rows["noemb"]["finding_probs"] != rows["plain"]["finding_probs"]
    assert len(rows["attn"]["attn"][0]) == rows["attn"]["region_ids"].__len__()
