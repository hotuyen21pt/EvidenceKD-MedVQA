"""Ablation runner — spec 2026-12-09 §6.3, §8b.3, §8b.6.

One call trains and scores ONE variant, step by step, so the notebook's
session clock can stop it and a later session resume it:

    python -m evidencekd.eval.ablation run --config configs/decision.yaml --variant +T1 \
        --steps 3000 [--limit 64] [--deadline <unix time>]
    python -m evidencekd.eval.ablation table

Variants: ``base`` (everything off), ``+X`` for each technique alone (C1 needs
the T1 paraphrases and C3 the T5 mismatches, so those rows include them),
``full`` and ``full`` minus each group. Every row trains stage 1 only, for the
same number of optimiser steps and the same seed, and tunes its own thresholds.

Per variant: ``outputs/ablation/<name>/`` (derived files, checkpoint,
decisions), ``reports/ablation/<name>/`` (thresholds, preds, VinDr eval, trust)
and finally ``reports/ablation/<name>.json``. A finished step leaves a marker
in ``outputs/ablation/<name>/.done/``; a variant with its report is skipped.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time

from evidencekd.eval.vindr_tables import t4_hybrid, t4_main

TECHNIQUES: dict[str, dict] = {
    "T1": {"augment": {"paraphrase": {"enabled": True, "per_sample": 2}}},
    "T2": {"augment": {"qtype": {"enabled": True}}},
    "T3": {"augment": {"swap": {"enabled": True}}},
    "T4": {"augment": {"flip": {"enabled": True, "p": 0.5}}},
    "T5": {"augment": {"mismatch": {"enabled": True}}},
    "C1": {"consistency": {"pair_p": 0.5}, "loss": {"lambda_cons_para": 0.5}},
    "C2": {"loss": {"lambda_cons_cross": 0.5}},
    "C3": {"consistency": {"pair_p": 0.5}, "loss": {"lambda_cons_image": 0.5}},
    "AT1": {"loss": {"lambda_attn": 0.2}},
    "AT2": {"model": {"class_emb_drop": 0.5}},
}
#: a consistency loss has nothing to compare without the samples that form its pairs
REQUIRES: dict[str, tuple[str, ...]] = {"C1": ("T1",), "C3": ("T5",)}
GROUPS = {"aug": {"T1", "T2", "T3", "T4", "T5"}, "cons": {"C1", "C2", "C3"}, "attn": {"AT1", "AT2"}}
_ALL = set(TECHNIQUES)
VARIANTS: dict[str, set[str]] = {
    "base": set(),
    **{f"+{t}": {t, *REQUIRES.get(t, ())} for t in TECHNIQUES},
    "full": set(_ALL),
    "full-aug": _ALL - GROUPS["aug"],
    "full-cons": _ALL - GROUPS["cons"],
    "full-attn": _ALL - GROUPS["attn"],
}
#: extra rows run after their base variant (spec §8b.5): name -> the variant whose stage-1 checkpoint they continue.
#: A 2x2 of KD-R signals: alone (on base) and combined with every trust technique (on full), each with the
#: plain occlusion target and the matched-control one ("Rm"; README "Che vùng có đối chứng").
EXTRA = {"base+KD-R": "base", "base+KD-Rm": "base", "full+KD-R": "full", "full+KD-Rm": "full"}


def kd_r_signal(name: str) -> str | None:
    """The KD-R target a row trains on: ``occlusion``, ``matched``, or ``None`` for a stage-1 row."""
    if name not in EXTRA:
        return None
    return "matched" if name.endswith("KD-Rm") else "occlusion"
STEPS = ("augment", "train", "predict_val", "tune", "predict_test", "pipeline", "vindr",
         "predict_trust", "predict_trust_flip", "predict_trust_noclass", "trust")
TAG = "abl"
CKPT_EVERY_STEPS = 250


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def variant_overrides(name: str) -> dict:
    ov: dict = {}
    for t in sorted(VARIANTS[EXTRA.get(name, name)]):
        ov = merge(ov, TECHNIQUES[t])
    if kd_r_signal(name):
        ov = merge(ov, {"kd_r": {"signal": kd_r_signal(name)}})
    return ov


# --------------------------------------------------------------------- step planner
def _done_dir(out_dir: str) -> str:
    return os.path.join(out_dir, ".done")


def mark_done(out_dir: str, step: str) -> None:
    os.makedirs(_done_dir(out_dir), exist_ok=True)
    with open(os.path.join(_done_dir(out_dir), step), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))


def steps_for(variant: str, out_dir: str, reports_dir: str) -> list[str]:
    """Steps still to run, in order; ``[]`` once ``reports_dir/<variant>.json`` exists."""
    if os.path.isfile(os.path.join(reports_dir, f"{variant}.json")):
        return []
    return [s for s in STEPS if not os.path.isfile(os.path.join(_done_dir(out_dir), s))]


def default_steps(n_questions: int, batch_size: int, epochs: int = 3) -> int:
    """Spec §8b.3: ``ABLATION_STEPS`` = optimiser steps of 3 epochs over the un-augmented set."""
    return max(1, epochs * (n_questions // max(batch_size, 1)))


# --------------------------------------------------------------------- one variant
class _Deadline(Exception):
    pass


def _link_tree(src: str, dst: str, skip: set[str]) -> None:
    """Every file of the base derived dir into the variant's, without copying when possible."""
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if name in skip or not os.path.isfile(s) or os.path.lexists(d):
            continue
        try:
            os.symlink(os.path.abspath(s), d)
        except (OSError, NotImplementedError):
            shutil.copy2(s, d)


def _augment(cfg, base_derived: str, vderived: str, vreports: str) -> dict:
    from evidencekd.data import augment as aug
    from evidencekd.data.anatomy import load_anatomy
    from evidencekd.data.regions import load_region_sets
    from evidencekd.data.vindr_processed import load_images, load_samples

    _link_tree(base_derived, vderived, skip={"labels_train.jsonl", "augment_train.jsonl"})
    with open(os.path.join(base_derived, "labels_train.jsonl"), encoding="utf-8") as f:
        base_labels = [line for line in f if line.strip() and "#" not in json.loads(line)["sample_id"]]
    spec = aug.spec_from_config(cfg)
    samples = []
    if spec.any:
        images = load_images(cfg.paths.processed_dir)
        train = load_samples(cfg.paths.processed_dir, "train")
        samples = aug.augment(train, images, spec)
        aug.write_augmented(samples, os.path.join(vderived, "augment_train.jsonl"))
        labs = aug.augment_labels(samples, images, load_region_sets(os.path.join(base_derived, "regions_train.json")),
                                  load_anatomy(os.path.join(base_derived, "anatomy.json")),
                                  mode=cfg.data.mode, iou_threshold=float(cfg.data.region_iou_threshold))
        base_labels += [json.dumps(l.as_dict()) + "\n" for l in labs]
        n_orig = len(train)
    else:
        n_orig = None
    with open(os.path.join(vderived, "labels_train.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(base_labels)
    summary = aug.summary(samples, n_orig)
    os.makedirs(vreports, exist_ok=True)
    with open(os.path.join(vreports, "augment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _metric(d: dict | None, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d if isinstance(d, (int, float)) else None


def _vindr_summary(eval_path: str) -> dict:
    if not os.path.isfile(eval_path):
        return {"t4_lesion_f1": None, "t4_hybrid_f1": None, "t4_f1": None, "yes_no_f1": None,
                "grounded_accuracy": None}
    with open(eval_path, encoding="utf-8") as f:
        r = json.load(f)
    return {"t4_lesion_f1": t4_main(r).get("f1"), "t4_hybrid_f1": t4_hybrid(r).get("f1"),
            "t4_f1": _metric(r, "vqa", "f1"),
            "yes_no_f1": _metric(r, "vqa", "binary", "f1"),
            "grounded_accuracy": _metric(r, "grounding", "grounded_accuracy")}


def _trust(cfg, base_derived: str, out_dir: str, vreports: str, thresholds_path: str) -> dict:
    from evidencekd.data.regions import load_region_sets
    from evidencekd.eval import trust as T
    from evidencekd.inference.pipeline import load_thresholds

    rows = T.load_trust_rows(os.path.join(base_derived, "trust_test.jsonl"))
    regions = load_region_sets(os.path.join(base_derived, "regions_test.json"))
    thr = load_thresholds(thresholds_path)
    dec = T._read_decisions(os.path.join(out_dir, "decision_trust.jsonl"))
    m = T.trust_metrics(rows, dec, T._read_decisions(os.path.join(out_dir, "decision_trust_flip.jsonl")), regions, thr)
    nc = T.trust_metrics(rows, T._read_decisions(os.path.join(out_dir, "decision_trust_noclass.jsonl")), {}, regions, thr)
    a, b = m["acc_p"]["value"], nc["acc_p"]["value"]
    m["shortcut_gap"] = {"value": (b - a) if a is not None and b is not None else None, "n": nc["acc_p"]["n"]}
    os.makedirs(vreports, exist_ok=True)
    with open(os.path.join(vreports, f"trust_test_{TAG}.json"), "w", encoding="utf-8") as f:
        json.dump({"thresholds": thr, "metrics": m}, f, indent=2)
    with open(os.path.join(vreports, f"trust_test_{TAG}.md"), "w", encoding="utf-8") as f:
        f.write(T.render_markdown(m, TAG))
    return m


def run(config: str, variant: str, *, steps: int | None, limit: int | None = None,
        deadline: float | None = None, root_out: str | None = None, root_reports: str | None = None) -> int:
    """0 when the variant's report is written, 124 when the deadline stopped it, else the failing rc."""
    from evidencekd.utils.config import Config, dump_config, load_config

    base = load_config(config)
    out_dir = os.path.join(root_out or base.paths.output_dir, "ablation", variant)
    reports = os.path.join(root_reports or base.paths.get("reports_dir", "reports"), "ablation")
    vreports = os.path.join(reports, variant)
    vderived = os.path.join(out_dir, "derived")
    base_derived = base.paths.derived_dir
    todo = steps_for(variant, out_dir, reports)
    if not todo:
        print(f"[ablation] {variant}: report exists, skipped")
        return 0
    if steps is None and limit:
        steps = default_steps(limit, int(base.train.batch_size))      # SMOKE: 3 epochs of the limited set
    if steps is None:
        from evidencekd.data.vindr_processed import load_samples
        n = len(load_samples(base.paths.processed_dir, "train"))
        neg = os.path.join(base_derived, "negatives.jsonl")
        if os.path.isfile(neg):
            with open(neg, encoding="utf-8") as f:
                n += sum(1 for _ in f)
        steps = default_steps(n, int(base.train.batch_size))
    # a row can be killed mid-epoch by the session clock: checkpoint by steps, keep only the newest
    over = merge(variant_overrides(variant),
                 {"paths": {"derived_dir": vderived, "output_dir": out_dir, "reports_dir": vreports},
                  "train": {"ckpt_every_steps": CKPT_EVERY_STEPS, "keep_checkpoints": 1}})
    cfg = Config(merge(base.to_dict(), over))
    os.makedirs(out_dir, exist_ok=True)
    vcfg = os.path.join(out_dir, "config.yaml")
    dump_config(cfg, vcfg)
    if not os.path.isfile(os.path.join(base_derived, "trust_test.jsonl")):
        from evidencekd.eval import trust as T
        from evidencekd.data.vindr_processed import load_images, load_samples
        T.write_trust_sets(T.build_trust_sets(load_samples(base.paths.processed_dir, "test"),
                                              load_images(base.paths.processed_dir), seed=int(base.train.seed)),
                           base_derived)
    stage = 2 if variant in EXTRA else 1
    ckpt = os.path.join(out_dir, f"decision_stage{stage}.pt")
    init: list[str] = []
    if stage == 2:
        # continue the base variant's stage-1 model with KD-R on (spec §8b.5); same vocab, always
        parent = os.path.join(root_out or base.paths.output_dir, "ablation", EXTRA[variant])
        if not os.path.isfile(os.path.join(parent, "decision_stage1.pt")):
            print(f"[ablation] {variant}: run '{EXTRA[variant]}' first (no stage-1 checkpoint)", file=sys.stderr)
            return 1
        if not os.path.isfile(os.path.join(out_dir, "vocab.json")):
            shutil.copy2(os.path.join(parent, "vocab.json"), os.path.join(out_dir, "vocab.json"))
        init = ["--init", os.path.join(parent, "decision_stage1.pt")]
    thr = os.path.join(vreports, "thresholds.json")
    preds = os.path.join(vreports, f"preds_test_{TAG}.jsonl")
    lim = ["--limit", str(limit)] if limit else []

    def cli(module: str, *args: str) -> None:
        left = None if deadline is None else deadline - time.time()
        if left is not None and left < 60:
            raise _Deadline()
        cmd = [sys.executable, "-m", module, *args]
        print("[ablation] $", " ".join(cmd), flush=True)
        try:
            rc = subprocess.run(cmd, timeout=left).returncode
        except subprocess.TimeoutExpired:
            raise _Deadline()
        if rc != 0:
            raise RuntimeError(f"{module} exited {rc}")

    def predict(split: str, out: str, *extra: str) -> None:
        tmp = out + ".part"
        cli("evidencekd.models.decision_branch", "predict", "--config", vcfg, "--checkpoint", ckpt,
            "--split", split, "--out", tmp, *extra)
        os.replace(tmp, out)

    actions = {
        "augment": lambda: print(f"[ablation] {variant} augmentation: {_augment(cfg, base_derived, vderived, vreports)}"),
        "train": lambda: cli("evidencekd.models.decision_branch", "train", "--config", vcfg, "--stage", str(stage),
                             "--output-dir", out_dir, *init, "--resume", "auto", "--max-steps", str(steps), *lim),
        "predict_val": lambda: predict("val", os.path.join(out_dir, "decision_val.jsonl")),
        "tune": lambda: cli("evidencekd.inference.pipeline", "--config", vcfg, "--tune",
                            "--decision", os.path.join(out_dir, "decision_val.jsonl"), "--thresholds", thr),
        "predict_test": lambda: predict("test", os.path.join(out_dir, "decision_test.jsonl")),
        "pipeline": lambda: cli("evidencekd.inference.pipeline", "--config", vcfg, "--split", "test",
                                "--generator", "template", "--decision", os.path.join(out_dir, "decision_test.jsonl"),
                                "--thresholds", thr, "--tag", TAG),
        "vindr": lambda: cli("evidencekd.eval.vindr_tables", "--config", vcfg, "--pred", preds, "--split", "test"),
        "predict_trust": lambda: predict("test", os.path.join(out_dir, "decision_trust.jsonl"),
                                         "--samples", os.path.join(base_derived, "trust_test.jsonl")),
        "predict_trust_flip": lambda: predict("test", os.path.join(out_dir, "decision_trust_flip.jsonl"),
                                              "--samples", os.path.join(base_derived, "trust_flip.jsonl"), "--flip"),
        "predict_trust_noclass": lambda: predict("test", os.path.join(out_dir, "decision_trust_noclass.jsonl"),
                                                 "--samples", os.path.join(base_derived, "trust_test.jsonl"),
                                                 "--no-class-emb"),
        "trust": lambda: _trust(cfg, base_derived, out_dir, vreports, thr),
    }
    try:
        for step in todo:
            print(f"[ablation] {variant}: {step}", flush=True)
            actions[step]()
            mark_done(out_dir, step)
    except _Deadline:
        print(f"[ablation] {variant}: session deadline reached; resume later from the next step")
        return 124
    except RuntimeError as e:
        print(f"[ablation] {variant}: {e}", file=sys.stderr)
        return 1
    summary_path = os.path.join(vreports, "augment_summary.json")
    with open(os.path.join(vreports, f"trust_test_{TAG}.json"), encoding="utf-8") as f:
        trust = json.load(f)["metrics"]
    report = {"variant": variant, "techniques": sorted(VARIANTS[EXTRA.get(variant, variant)])
              + ([{"occlusion": "KD-R", "matched": "KD-R (matched)"}[kd_r_signal(variant)]] if stage == 2 else []),
              "overrides": variant_overrides(variant), "stage": stage, "steps": steps, "limit": limit, "seed": int(base.train.seed),
              "augment": json.load(open(summary_path, encoding="utf-8")) if os.path.isfile(summary_path) else None,
              "vindr": _vindr_summary(os.path.join(vreports, f"eval_preds_test_{TAG}.json")), "trust": trust}
    with open(os.path.join(reports, f"{variant}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[ablation] {variant}: report -> {os.path.join(reports, variant + '.json')}")
    return 0


# --------------------------------------------------------------------- table
COLUMNS = (("Bảng 4 F1 (theo câu, chính)", ("vindr", "t4_lesion_f1")),
           ("Bảng 4 F1 (lai, tham khảo)", ("vindr", "t4_hybrid_f1")), ("VQA F1/câu", ("vindr", "t4_f1")), ("Yes/No F1", ("vindr", "yes_no_f1")),
           ("Đúng + box", ("vindr", "grounded_accuracy")), ("Acc-P", ("trust", "acc_p", "value")),
           ("Cons-P", ("trust", "cons_p", "value")), ("Cons-X", ("trust", "cons_x", "value")),
           ("Blind ↓", ("trust", "blind_rate", "value")), ("Box–ans", ("trust", "box_answer_agree", "value")),
           ("Flip", ("trust", "flip_equiv", "value")), ("Shortcut gap", ("trust", "shortcut_gap", "value")))

BASELINE_ROWS = (("B7", "eval_preds_test_b7.json"), ("MedGemma base", "eval_preds_test_pretrained.json"),
                 ("MedGemma ft", "eval_preds_test_b4.json"))


def _cell(v) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) else "–"


def table(reports_dir: str) -> str:
    rows: list[tuple[str, dict]] = []
    for name in (*VARIANTS, *EXTRA):
        p = os.path.join(reports_dir, "ablation", f"{name}.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                rows.append((name, json.load(f)))
    for name, fname in BASELINE_ROWS:
        p = os.path.join(reports_dir, fname)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                rows.append((name, {"vindr": _vindr_summary(p)}))
    steps = sorted({r.get("steps") for _, r in rows if r.get("steps")})
    lines = ["# Ablation — trustworthy consistency (spec 2026-12-09 §6.3)", "",
             f"Stage 1, same seed, {', '.join(map(str, steps)) or '?'} optimiser steps per row; thresholds re-tuned per row. "
             "Trust metrics on raw decision-head outputs (§8b.1); Shortcut gap = Acc-P with class embeddings hidden − Acc-P.",
             "", "| Variant | " + " | ".join(c for c, _ in COLUMNS) + " |",
             "|---|" + "---:|" * len(COLUMNS)]
    for name, r in rows:
        lines.append(f"| {name} | " + " | ".join(_cell(_metric(r, *path)) for _, path in COLUMNS) + " |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(reports_dir, "ablation_table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Trustworthy-consistency ablation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default="configs/decision.yaml")
    r.add_argument("--variant", required=True, choices=[*VARIANTS, *EXTRA])
    r.add_argument("--steps", type=int, default=None, help="optimiser steps (default: 3 epochs of the base set)")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--deadline", type=float, default=None, help="unix time to stop before (session clock)")
    t = sub.add_parser("table")
    t.add_argument("--config", default="configs/decision.yaml")
    l = sub.add_parser("list")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        print("\n".join(VARIANTS))
        return 0
    if args.cmd == "run":
        return run(args.config, args.variant, steps=args.steps, limit=args.limit, deadline=args.deadline)
    from evidencekd.utils.config import load_config
    print(table(load_config(args.config).paths.get("reports_dir", "reports")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
