"""Ablation runner (spec 2026-12-09 §6.3, plan Task 5)."""
from __future__ import annotations

import json
import os


def test_variants_cover_spec():
    from evidencekd.eval.ablation import REQUIRES, TECHNIQUES, VARIANTS, merge, variant_overrides
    techs = ("T1", "T2", "T3", "T4", "T5", "C1", "C2", "C3", "AT1", "AT2")
    names = ["base", *[f"+{t}" for t in techs], "full", "full-aug", "full-cons", "full-attn"]
    assert list(VARIANTS) == names and len(names) == 15
    assert VARIANTS["base"] == set()
    for t in techs:
        assert VARIANTS[f"+{t}"] == {t, *REQUIRES.get(t, ())}
    assert VARIANTS["full"] == set(techs)
    assert VARIANTS["full-aug"] == set(techs) - {"T1", "T2", "T3", "T4", "T5"}
    assert VARIANTS["full-cons"] == set(techs) - {"C1", "C2", "C3"}
    assert VARIANTS["full-attn"] == set(techs) - {"AT1", "AT2"}
    assert variant_overrides("base") == {}
    ov = variant_overrides("+C1")
    assert ov["augment"]["paraphrase"]["enabled"] and ov["loss"]["lambda_cons_para"] == 0.5
    assert ov["consistency"]["pair_p"] == 0.5
    assert variant_overrides("+AT2") == {"model": {"class_emb_drop": 0.5}}
    assert variant_overrides("+AT1") == {"loss": {"lambda_attn": 0.2}}
    assert merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_overrides_make_spec_and_config_on():
    from evidencekd.data.augment import spec_from_config
    from evidencekd.eval.ablation import merge, variant_overrides
    from evidencekd.utils.config import Config
    cfg = Config(merge({"train": {"seed": 1}}, variant_overrides("full")))
    spec = spec_from_config(cfg)
    assert spec.paraphrase == 2 and spec.qtype and spec.swap and spec.mismatch
    assert cfg["augment"]["flip"]["enabled"] and cfg["model"]["class_emb_drop"] == 0.5
    assert {k: cfg["loss"][k] for k in ("lambda_cons_para", "lambda_cons_cross", "lambda_cons_image", "lambda_attn")} == \
        {"lambda_cons_para": 0.5, "lambda_cons_cross": 0.5, "lambda_cons_image": 0.5, "lambda_attn": 0.2}


def test_steps_skip_finished(tmp_path):
    from evidencekd.eval.ablation import STEPS, mark_done, steps_for
    out, rep = str(tmp_path / "out"), str(tmp_path / "rep")
    assert steps_for("+T1", out, rep) == list(STEPS)
    for s in ("augment", "train", "predict_val"):
        mark_done(out, s)
    assert steps_for("+T1", out, rep) == list(STEPS[3:])
    os.makedirs(rep, exist_ok=True)
    with open(os.path.join(rep, "+T1.json"), "w") as f:
        json.dump({"variant": "+T1"}, f)
    assert steps_for("+T1", out, rep) == []


def test_table_renders_blank_for_missing_metrics(tmp_path):
    from evidencekd.eval.ablation import table
    rep = tmp_path / "reports"
    (rep / "ablation").mkdir(parents=True)
    (rep / "ablation" / "base.json").write_text(json.dumps({
        "variant": "base", "steps": 100,
        "vindr": {"t4_f1": 0.5, "yes_no_f1": None, "grounded_accuracy": 0.25},
        "trust": {"acc_p": {"value": 0.9, "n": 10}, "blind_rate": {"value": None, "n": 0}}}), encoding="utf-8")
    (rep / "eval_preds_test_b7.json").write_text(json.dumps(
        {"vqa": {"f1": 0.4, "binary": {"f1": 0.6}}, "grounding": {"grounded_accuracy": 0.1}}), encoding="utf-8")
    md = table(str(rep))
    assert (rep / "ablation_table.md").read_text(encoding="utf-8") == md
    base = next(line for line in md.splitlines() if line.startswith("| base"))
    cells = [c.strip() for c in base.strip("|").split("|")]
    # Columns 1-2 are T4 per image (hybrid, asked), absent from this report.
    assert cells[1:6] == ["–", "–", "0.500", "–", "0.250"] and cells[6] == "0.900" and cells[8] == "–"
    assert any(line.startswith("| B7") for line in md.splitlines())
    assert "full" not in [c.split("|")[1].strip() for c in md.splitlines() if c.startswith("| ")]


def _base_config(tmp_path):
    from evidencekd.utils.config import Config, dump_config
    d = tmp_path / "derived"; d.mkdir()
    (d / "labels_train.jsonl").write_text('{"sample_id": "a_0"}\n{"sample_id": "a_0#para0"}\n', encoding="utf-8")
    (d / "trust_test.jsonl").write_text("", encoding="utf-8")
    (d / "trust_flip.jsonl").write_text("", encoding="utf-8")
    (d / "regions_test.json").write_text("{}", encoding="utf-8")
    cfg = Config({"paths": {"derived_dir": str(d), "output_dir": str(tmp_path / "outputs"),
                            "reports_dir": str(tmp_path / "reports"), "processed_dir": str(tmp_path / "proc")},
                  "data": {"mode": "qa_full", "region_iou_threshold": 0.5}, "train": {"seed": 1, "batch_size": 4}})
    path = str(tmp_path / "cfg.yaml")
    dump_config(cfg, path)
    return path


class _FakeCLI:
    """Stands in for the subprocess CLIs: writes what each would write."""
    def __init__(self, stop_at=None):
        self.calls, self.stop_at = [], stop_at

    def __call__(self, cmd, timeout=None):
        import subprocess
        module, args = cmd[2], cmd[3:]
        self.calls.append((module, args[0] if args else ""))
        if self.stop_at and self.stop_at[0] == module and self.stop_at[1] in args:
            raise subprocess.TimeoutExpired(cmd, timeout or 0)
        opt = lambda k: args[args.index(k) + 1]
        if module.endswith("decision_branch") and args[0] == "train":
            open(os.path.join(opt("--output-dir"), f"decision_stage{opt('--stage')}.pt"), "w").close()
        elif module.endswith("decision_branch"):
            open(opt("--out"), "w").close()
        elif module.endswith("pipeline") and "--tune" in args:
            os.makedirs(os.path.dirname(opt("--thresholds")), exist_ok=True)
            with open(opt("--thresholds"), "w") as f:
                json.dump({"yes": 0.5, "finding": 0.5}, f)
        elif module.endswith("vindr_tables"):
            pred = opt("--pred")
            with open(os.path.join(os.path.dirname(pred), "eval_" + os.path.basename(pred).replace(".jsonl", ".json")), "w") as f:
                json.dump({"vqa": {"f1": 0.7, "binary": {"f1": 0.8}}, "vqa_lesion": {"f1": 0.6}, "grounding": {"grounded_accuracy": 0.3}}, f)
        return type("R", (), {"returncode": 0})()


def test_run_resumes_after_deadline_and_writes_report(tmp_path, monkeypatch):
    import subprocess
    from evidencekd.eval import ablation
    cfg = _base_config(tmp_path)
    fake = _FakeCLI(stop_at=("evidencekd.inference.pipeline", "--tag"))          # the test-split pipeline
    monkeypatch.setattr(subprocess, "run", fake)
    assert ablation.run(cfg, "base", steps=10) == 124
    out = tmp_path / "outputs" / "ablation" / "base"
    assert ablation.steps_for("base", str(out), str(tmp_path / "reports" / "ablation"))[0] == "pipeline"
    assert (out / "derived" / "labels_train.jsonl").read_text(encoding="utf-8") == '{"sample_id": "a_0"}\n'
    fake2 = _FakeCLI()
    monkeypatch.setattr(subprocess, "run", fake2)
    assert ablation.run(cfg, "base", steps=10) == 0
    assert ("evidencekd.models.decision_branch", "train") not in fake2.calls
    rep = json.loads((tmp_path / "reports" / "ablation" / "base.json").read_text(encoding="utf-8"))
    assert rep["vindr"] == {"t4_lesion_f1": 0.6, "t4_hybrid_f1": None, "t4_f1": 0.7, "yes_no_f1": 0.8,
                            "grounded_accuracy": 0.3} and rep["steps"] == 10
    assert ablation.run(cfg, "base", steps=10) == 0                              # report exists: no call
    assert ablation.run(cfg, "full+KD-R", steps=10) == 1                         # 'full' not trained yet


def test_trust_preset_matches_full_variant():
    from evidencekd.eval.ablation import merge, variant_overrides
    from evidencekd.utils.config import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = load_config(os.path.join(root, "configs", "decision.yaml")).to_dict()
    preset = load_config(os.path.join(root, "configs", "decision_trust.yaml")).to_dict()
    assert preset == merge(base, variant_overrides("full"))


def test_smoke_limit_scales_the_default_steps_and_prunes_checkpoints(tmp_path, monkeypatch):
    """Review fix: --limit without --steps must not train thousands of steps on 64 questions."""
    import subprocess
    from evidencekd.eval import ablation
    from evidencekd.utils.config import load_config
    cfg = _base_config(tmp_path)
    seen = []
    fake = _FakeCLI(stop_at=("evidencekd.models.decision_branch", "--split"))   # stop after train
    def spy(cmd, timeout=None):
        seen.append(cmd)
        return fake(cmd, timeout)
    monkeypatch.setattr(subprocess, "run", spy)
    assert ablation.run(cfg, "base", steps=None, limit=64) == 124
    train = next(c for c in seen if "train" in c)
    assert train[train.index("--max-steps") + 1] == str(ablation.default_steps(64, 4))
    vcfg = load_config(str(tmp_path / "outputs" / "ablation" / "base" / "config.yaml"))
    assert int(vcfg["train"]["keep_checkpoints"]) == 1 and int(vcfg["train"]["ckpt_every_steps"]) > 0


def test_t4_hybrid_is_precision_vs_boxed_and_recall_vs_asked():
    from evidencekd.eval.vindr_tables import render, t4_hybrid
    vi = {"tp": 652, "fp": 1974, "fn": 7, "f1": 0.397,
          "boxed_gt": {"tp": 1189, "fp": 1437, "fn": 1102}}
    h = t4_hybrid({"vqa_image": vi})
    assert (h["precision"], h["recall"], h["f1"]) == (0.4528, 0.9894, 0.6213)
    assert t4_hybrid({"vqa_hybrid": {"f1": 0.5}}) == {"f1": 0.5}
    assert t4_hybrid({"vqa_image": {"tp": 1, "fp": 0, "fn": 0}}) == {}
    res = {"vqa_image": vi, "detection": {"precision": 0.1, "recall": 0.1, "miou_tp": 0.5},
           "localization": {"iou_ge_0.5_pct": 10.0, "iou_ge_0.3_pct": 20.0}}
    row = render({"B": res}, with_paper=False).splitlines()[-1]
    # No vqa_lesion in this JSON: the headline is blank, the reference is not.
    assert row.startswith("| B | – | – | – | 0.621 |")


def test_t4_headline_is_per_question_against_the_asked_lesion():
    from evidencekd.eval.vindr_tables import render, t4_main
    res = {"vqa_lesion": {"precision": 0.451, "recall": 0.736, "f1": 0.560},
           "vqa_hybrid": {"precision": 0.576, "recall": 0.989, "f1": 0.728},
           "detection": {"precision": 0.271, "recall": 0.132, "miou_tp": 0.492},
           "localization": {"iou_ge_0.5_pct": 23.8, "iou_ge_0.3_pct": 46.6}}
    assert t4_main(res)["f1"] == 0.560 and t4_main({}) == {}
    row = render({"MedGemma ft": res}, with_paper=False).splitlines()[-1]
    assert row.startswith("| MedGemma ft | 0.560 | 0.451 | 0.736 | 0.728 |")


def test_kd_r_rows_form_a_two_by_two_of_base_full_and_occlusion_matched(tmp_path, monkeypatch):
    import subprocess
    from evidencekd.eval import ablation
    from evidencekd.eval.ablation import EXTRA, kd_r_signal, merge, variant_overrides
    assert EXTRA == {"base+KD-R": "base", "base+KD-Rm": "base", "full+KD-R": "full", "full+KD-Rm": "full"}
    assert [kd_r_signal(n) for n in EXTRA] == ["occlusion", "matched", "occlusion", "matched"]
    assert kd_r_signal("full") is None
    assert variant_overrides("base+KD-R") == {"kd_r": {"signal": "occlusion"}}
    assert variant_overrides("full+KD-Rm") == merge(variant_overrides("full"), {"kd_r": {"signal": "matched"}})
    # a matched row continues its base's stage-1 model and reports which KD-R it used
    cfg = _base_config(tmp_path)
    monkeypatch.setattr(subprocess, "run", _FakeCLI())
    assert ablation.run(cfg, "base", steps=10) == 0
    (tmp_path / "outputs" / "ablation" / "base" / "vocab.json").write_text("{}", encoding="utf-8")  # real training writes it
    assert ablation.run(cfg, "base+KD-Rm", steps=10) == 0
    rep = json.loads((tmp_path / "reports" / "ablation" / "base+KD-Rm.json").read_text(encoding="utf-8"))
    assert rep["stage"] == 2 and rep["techniques"] == ["KD-R (matched)"]
    from evidencekd.utils.config import load_config
    vcfg = load_config(str(tmp_path / "outputs" / "ablation" / "base+KD-Rm" / "config.yaml"))
    assert vcfg["kd_r"]["signal"] == "matched"
