"""KD-R cache with both signals: generation, gate and sensitivity (no GPU, fake teacher)."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from evidencekd.data.boxes import Box  # noqa: E402
from evidencekd.data.regions import Region, RegionSet  # noqa: E402
from evidencekd.teacher import kd_r_targets as K  # noqa: E402
from evidencekd.utils.config import Config  # noqa: E402

LESION = Box(20, 20, 40, 40, "Nodule/Mass")
BIG = Box(55, 10, 95, 90, "Pleural thickening")


def _cfg(tmp_path, control_k=2):
    return Config({
        "paths": {"dataset_dir": str(tmp_path / "ds"), "processed_dir": str(tmp_path / "p"),
                  "derived_dir": str(tmp_path / "d"), "cache_dir": str(tmp_path / "cache"),
                  "reports_dir": str(tmp_path / "reports")},
        "model": {"name": "fake"},
        "kd_r": {"mask_method": "constant_fill", "fill_value": 0, "blur_sigma": 8.0, "max_regions": 8,
                 "tau": 1.0, "r_null": 0.0, "delta": 0.5, "batch_images": 4, "control_k": control_k}})


class FakeTeacher:
    """log p falls by 3 x (share of the lesion hidden) + 2 x (share of the image that is black)."""
    adapter = "fake-adapter"

    def __init__(self, cfg, adapter=None):
        pass

    def answer_logprob(self, ims, question, answer):
        out = []
        for im in ims:
            px = im.load()
            black = sum(1 for x in range(im.width) for y in range(im.height) if px[x, y][0] == 0)
            lesion = sum(1 for x in range(20, 40) for y in range(20, 40) if px[x, y][0] == 0) / 400
            out.append(-0.3 - 3.0 * lesion - 2.0 * black / (im.width * im.height))
        return out

    def generate(self, ims, qs):
        return ["Nodule/Mass is seen."] * len(ims)


@pytest.fixture
def fake_world(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    (tmp_path / "ds").mkdir()
    Image.new("RGB", (100, 100), (128, 128, 128)).save(tmp_path / "ds" / "img1.png")
    s = SimpleNamespace(sample_id="img1_0", image_id="img1", image_path="img1.png", question="Where is the Nodule/Mass?",
                        answer="Nodule/Mass is seen <loc_1_1_2_2>.", gt_finding="Nodule/Mass")
    rs = RegionSet("img1", 100, 100, "annotation", (
        Region("R01", "finding", "Nodule/Mass", LESION), Region("R02", "finding", "Pleural thickening", BIG),
        Region("A_thorax", "anatomy", "A_thorax", Box(5, 5, 95, 95, "A_thorax"))))
    monkeypatch.setattr(K, "select_samples", lambda cfg, shard, n_shards: [s])
    monkeypatch.setattr(K, "load_images", lambda d: {})
    monkeypatch.setattr(K, "splits_from_images", lambda im: SimpleNamespace(assert_held_out=lambda ids, stage: None))
    monkeypatch.setattr(K, "load_region_sets", lambda p: {"img1": rs})
    import evidencekd.teacher.medgemma as M
    monkeypatch.setattr(M, "MedGemmaTeacher", FakeTeacher)
    return tmp_path


def _rows(path):
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f]
    return lines[0], lines[1:]


def test_generate_writes_both_signals_and_the_controls(fake_world):
    cfg = _cfg(fake_world, control_k=2)
    head, rows = _rows(K.generate_shard(cfg, shard=0, n_shards=1))
    assert head["control_k"] == 2
    (d,) = rows
    assert len(d["logp_control"]) == 2 and all(len(c) == 2 for c in d["logp_control"])
    assert len(d["control_overlap"]) == 2
    assert len(d["pi_t"]) == len(d["pi_t_matched"]) == 3
    # the big unrelated region only "matters" because its mask is big: the control cancels it
    assert d["relevance"][1] > 0.5
    assert d["relevance_matched"][1] == pytest.approx(0.0, abs=1e-6)
    assert d["relevance_matched"][0] > 2.5


def test_generate_without_controls_keeps_the_old_row(fake_world):
    head, rows = _rows(K.generate_shard(_cfg(fake_world, control_k=0), shard=0, n_shards=1))
    assert head["control_k"] == 0
    assert "pi_t_matched" not in rows[0] and "logp_control" not in rows[0]


def _write_cache(tmp_path, rows):
    d = tmp_path / "cache" / "kd_r"
    d.mkdir(parents=True)
    with open(d / "shard-0000.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"header": True}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return d / "shard-0000.jsonl"


ROW = {"sample_id": "a", "image_id": "i", "region_ids": ["R01", "R02"], "logp_original": -0.2,
       "logp_masked": [-1.2, -0.9], "logp_control": [[-0.5], [-0.8]], "control_drop": [0.3, 0.6],
       "pi_t": [0.4, 0.35, 0.25], "pi_t_matched": [0.7, 0.1, 0.2], "teacher_correct": True}


def test_gate_weights_each_signal_on_its_own_mass(tmp_path, monkeypatch):
    path = _write_cache(tmp_path, [ROW])
    monkeypatch.setattr(K, "load_labels", lambda p: {"a": SimpleNamespace(target_regions=("R01",))})
    stats = K.gate_shards(_cfg(tmp_path), temperature=1.0)
    _, (d,) = _rows(path)
    assert d["mass"] == pytest.approx(0.4) and d["weight"] == 0.0 and d["gate_reason"] == "mass_below_delta"
    assert d["mass_matched"] == pytest.approx(0.7) and d["weight_matched"] > 0 and d["gate_reason_matched"] == "pass"
    assert stats["passed"] == 0 and stats["matched"]["passed"] == 1


def test_sensitivity_reports_both_signals_and_the_mask_artifact(tmp_path, monkeypatch):
    _write_cache(tmp_path, [ROW])
    monkeypatch.setattr(K, "load_labels", lambda p: {"a": SimpleNamespace(target_regions=("R01",))})
    out = K.teacher_sensitivity(_cfg(tmp_path))
    assert out["mean_drop_target"] == pytest.approx(1.0)                 # -0.2 - (-1.2)
    assert out["control_drop_target"] == pytest.approx(0.3)
    assert out["matched"]["mean_drop_target"] == pytest.approx(0.7)
    assert os.path.isfile(tmp_path / "reports" / "kd_r_sensitivity.json")


def test_sensitivity_cli_exit_code_follows_the_chosen_signal(tmp_path, monkeypatch):
    _write_cache(tmp_path, [ROW])
    monkeypatch.setattr(K, "load_labels", lambda p: {"a": SimpleNamespace(target_regions=("R01",))})
    monkeypatch.setattr(K, "load_config", lambda p: _cfg(tmp_path))
    rc_o = K.main(["--sensitivity"])
    rc_m = K.main(["--sensitivity", "--signal", "matched"])
    out = json.load(open(tmp_path / "reports" / "kd_r_sensitivity.json"))
    assert rc_o == (0 if out["sensitive"] else 1)
    assert rc_m == (0 if out["matched"]["sensitive"] else 1)


def test_stage2_loads_the_signal_named_in_the_config(tmp_path):
    from evidencekd.models.decision_branch import load_kd_r_cache
    row = {**ROW, "weight": 0.0, "weight_matched": 0.8}
    old = {**ROW, "sample_id": "b", "weight": 0.5}
    old.pop("pi_t_matched")
    _write_cache(tmp_path, [row, old])
    d = str(tmp_path / "cache" / "kd_r")
    occ = load_kd_r_cache(d)
    assert set(occ) == {"a", "b"} and occ["a"]["pi_t"] == ROW["pi_t"] and occ["a"]["weight"] == 0.0
    m = load_kd_r_cache(d, signal="matched")
    assert set(m) == {"a"}                                   # a row without the matched signal is not used
    assert m["a"]["pi_t"] == ROW["pi_t_matched"] and m["a"]["weight"] == 0.8
    with pytest.raises(ValueError):
        load_kd_r_cache(d, signal="nope")
