"""Region cap keeps every detected class; Yes/No threshold tuned against tune negatives."""
import json
import os

from evidencekd.data.boxes import Box
from evidencekd.data.regions import regions_from_detections
from evidencekd.eval.detection import Detection


def _d(cls, x, s):
    return Detection(Box(x, 0, x + 50, 50, class_name=cls), s)


def test_cap_keeps_best_box_of_each_class():
    # 9 well-separated Cardiomegaly boxes outscore the only Atelectasis box
    dets = [_d("Cardiomegaly", 100 * i, 0.9 - 0.01 * i) for i in range(9)] + [_d("Atelectasis", 2000, 0.15)]
    rs = regions_from_detections("img", 3000, 100, dets, anatomy=None, max_regions=8, score_threshold=0.1)
    labels = [r.label for r in rs.finding_regions]
    assert len(labels) == 8 and "Atelectasis" in labels
    scores = [r.score for r in rs.finding_regions]
    assert scores == sorted(scores, reverse=True)          # ids still follow score order


def test_cap_unchanged_when_room():
    dets = [_d("Cardiomegaly", 0, 0.9), _d("Atelectasis", 200, 0.5)]
    rs = regions_from_detections("img", 1000, 100, dets, anatomy=None, max_regions=8, score_threshold=0.1)
    assert [r.label for r in rs.finding_regions] == ["Cardiomegaly", "Atelectasis"]


def test_tune_yes_threshold(tmp_path, monkeypatch):
    from evidencekd.inference import pipeline
    from evidencekd.utils.config import Config

    class S:
        def __init__(self, sid, t="Is_there", f="Cardiomegaly"):
            self.sample_id, self.image_id, self.type, self.gt_finding = sid, "img", t, f
            self.question = f"Is there {f}?"
    pos = [S(f"p{i}") for i in range(4)]
    neg = [S(f"img_neg_{i}") for i in range(4)]
    monkeypatch.setattr(pipeline, "load_samples", lambda *a, **k: pos)
    import evidencekd.models.decision_branch as db
    monkeypatch.setattr(db, "load_negatives", lambda p: neg)
    dpath = tmp_path / "decision_val.jsonl"
    rows = [{"sample_id": s.sample_id, "finding_probs": {"Cardiomegaly": 0.9}, "yes_prob": 0.4} for s in pos] + \
           [{"sample_id": s.sample_id, "finding_probs": {"Cardiomegaly": 0.9}, "yes_prob": 0.2} for s in neg]
    dpath.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cfg = Config({"paths": {"derived_dir": str(tmp_path), "processed_dir": str(tmp_path)}})
    r = pipeline.tune_yes_threshold(cfg, str(dpath), {"img"}, finding_threshold=0.5)
    # positives sit at 0.4, negatives at 0.2: the default 0.5 would answer every positive "no"
    assert r["yes_tuned"] and 0.2 < r["yes"] <= 0.4 and r["yes_f1_tune"] == 1.0


def test_tune_yes_without_negatives_keeps_default(tmp_path, monkeypatch):
    from evidencekd.inference import pipeline
    from evidencekd.utils.config import Config
    import evidencekd.models.decision_branch as db
    monkeypatch.setattr(db, "load_negatives", lambda p: [])
    cfg = Config({"paths": {"derived_dir": str(tmp_path), "processed_dir": str(tmp_path)}})
    r = pipeline.tune_yes_threshold(cfg, os.devnull, {"img"}, finding_threshold=0.5)
    assert r["yes_tuned"] is False and "yes" not in r
