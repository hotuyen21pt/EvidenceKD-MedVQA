"""KD-R target generation (spec §4.4, design §7.4) — sharded, resumable.

For every training question: ``log p_T(a*|I,Q)`` on the original image and on
the image with each candidate finding region hidden; relevance
``r_i = max(0, drop)``; ``π^T = softmax([r_1..r_M, r_∅]/τ)``; the teacher's free
answer (correctness for the gate); the raw confidence ``exp(mean logp)``; the
mass on the target region. The gate weight itself is computed at training
time from these fields (``--calibrate`` fits the temperature on the tune
split), so the cache never has to be regenerated to change ``δ``.

    python -m evidencekd.teacher.kd_r_targets --config configs/teacher.yaml --shard 0 --n-shards 30
    python -m evidencekd.teacher.kd_r_targets --config configs/teacher.yaml --gate   # -> weights into the shards

Cache: ``cache/kd_r/shard-XXXX.jsonl``; a line per sample; a sample already
present in its shard is skipped on resume. Key fields (configs/kd_r.yaml) are
recorded in the shard header line.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

from evidencekd.data.regions import load_region_sets
from evidencekd.data.vindr_processed import load_images, load_samples, splits_from_images
from evidencekd.facts.geometry import A_THORAX
from evidencekd.kd.kd_r import (control_boxes, expected_calibration_error, fit_temperature, gate_weight,
                                kd_r_signals, scaled_confidence, target_mass)
from evidencekd.models.decision_branch import load_labels
from evidencekd.teacher.prompts import canonical_answer, teacher_named_finding
from evidencekd.utils.config import load_config


def shard_path(cache_dir: str, shard: int) -> str:
    return os.path.join(cache_dir, f"shard-{shard:04d}.jsonl")


def _existing_ids(path: str) -> set[str]:
    if not os.path.isfile(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "sample_id" in d:
                out.add(d["sample_id"])
    return out


def select_samples(cfg, *, shard: int, n_shards: int):
    samples = load_samples(cfg.paths.processed_dir, "train")
    frac = float(cfg.kd_r.get("subset_fraction", 1.0))
    if frac < 1.0:
        images = sorted({s.image_id for s in samples})
        random.Random(42).shuffle(images)
        keep = set(images[: int(round(len(images) * frac))])
        samples = [s for s in samples if s.image_id in keep]
    samples.sort(key=lambda s: s.sample_id)
    return samples[shard::n_shards]


def _is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def logprob_in_batches(teacher, ims, question: str, answer: str, bs: int) -> tuple[list[float], int]:
    """``answer_logprob`` over ``ims`` in chunks of ``bs``, halving ``bs`` on CUDA OOM.

    Each 896 px image is 4,096 vision tokens; with eager attention SigLIP holds a
    (16, 4096, 4096) fp32 score matrix per image per layer, about 1 GB. Nine
    images in one forward (the old default) ran a 22 GB GPU out of memory inside
    the vision tower. Returns the log-probs and the batch size that worked, so
    the caller keeps the smaller size for the remaining samples.
    """
    bs = max(1, int(bs))
    while True:
        try:
            out: list[float] = []
            for i in range(0, len(ims), bs):
                out += teacher.answer_logprob(ims[i:i + bs], question, answer)
            return out, bs
        except Exception as exc:  # torch.OutOfMemoryError, or RuntimeError on older torch
            if not _is_oom(exc) or bs == 1:
                raise
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            bs = max(1, bs // 2)
            print(f"[kd_r] CUDA out of memory -> batch_images {bs}")


def generate_shard(cfg, *, shard: int, n_shards: int, limit: int | None = None, adapter: str | None = None) -> str:
    from PIL import Image

    from evidencekd.teacher.medgemma import MedGemmaTeacher, mask_region

    cache_dir = os.path.join(cfg.paths.cache_dir, "kd_r")
    os.makedirs(cache_dir, exist_ok=True)
    path = shard_path(cache_dir, shard)
    done = _existing_ids(path)
    samples = select_samples(cfg, shard=shard, n_shards=n_shards)
    if limit:
        samples = samples[:limit]
    todo = [s for s in samples if s.sample_id not in done]
    print(f"[kd_r] shard {shard}/{n_shards}: {len(samples)} samples, {len(done)} done, {len(todo)} to do")
    if not todo:
        return path

    images = load_images(cfg.paths.processed_dir)
    splits = splits_from_images(images)
    splits.assert_held_out((s.image_id for s in todo), stage="kd_r_targets")
    region_sets = load_region_sets(os.path.join(cfg.paths.derived_dir, "regions_train.json"))
    teacher = MedGemmaTeacher(cfg, adapter=adapter)
    header = {"header": True, "teacher_model_id": cfg.model.name, "adapter": teacher.adapter,
              "prompt_version": "vindr_prompts.build_messages/norm1000", "mask_method": cfg.kd_r.mask_method,
              "tau": float(cfg.kd_r.tau), "r_null": float(cfg.kd_r.r_null), "a_star": "answer without <loc>",
              "control_k": int(cfg.kd_r.get("control_k", 0))}
    if not done:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")

    max_regions = int(cfg.kd_r.max_regions)
    bs = int(cfg.kd_r.get("batch_images", 3))
    k_ctrl = int(cfg.kd_r.get("control_k", 0))
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for k, s in enumerate(todo):
            rs = region_sets[s.image_id]
            regs = list(rs.finding_regions)[:max_regions]
            img = Image.open(os.path.join(cfg.paths.dataset_dir, s.image_path)).convert("RGB")
            fx, fy = img.width / max(rs.width, 1), img.height / max(rs.height, 1)
            a_star = canonical_answer(s.answer)

            def hide(box):
                return mask_region(img, box, fx, fy, method=cfg.kd_r.mask_method, fill=int(cfg.kd_r.get("fill_value", 0)),
                                   blur_sigma=float(cfg.kd_r.get("blur_sigma", 8.0)))

            # matched controls: same size as each region, in the thorax, off every lesion of the image
            thorax = next((r.box for r in rs.anatomy_regions if r.id == A_THORAX), None)
            lesions = [r.box for r in rs.finding_regions]
            ctrl = [control_boxes(r.box, avoid=lesions, area=thorax, width=rs.width, height=rs.height, k=k_ctrl,
                                  seed=f"{s.sample_id}:{r.id}") for r in regs] if k_ctrl else []
            ims = [img] + [hide(r.box) for r in regs] + [hide(b) for cs in ctrl for b, _ in cs]
            logps, bs = logprob_in_batches(teacher, ims, s.question, a_star, bs)
            m = len(regs)
            logp0, masked, flat = logps[0], logps[1:1 + m], logps[1 + m:]
            logp_control = [flat[i * k_ctrl:(i + 1) * k_ctrl] for i in range(m)] if k_ctrl else None
            sig = kd_r_signals(logp0, masked, logp_control, r_null=float(cfg.kd_r.r_null), tau=float(cfg.kd_r.tau))
            gen = teacher.generate([img], [s.question])[0]
            row = {"sample_id": s.sample_id, "image_id": s.image_id, "region_ids": [r.id for r in regs],
                   "a_star": a_star, "logp_original": logp0, "logp_masked": masked, **sig,
                   "teacher_answer": gen,
                   "teacher_correct": teacher_named_finding(gen, s.gt_finding),
                   "confidence_raw": float(math.exp(logp0)) if math.isfinite(logp0) else 0.0}
            if k_ctrl:
                row["logp_control"] = logp_control
                row["control_overlap"] = [round(sum(ov for _, ov in cs) / len(cs), 4) for cs in ctrl]
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if (k + 1) % 20 == 0:
                el = time.time() - t0
                print(f"[kd_r] {k + 1}/{len(todo)}  {el / (k + 1):.1f} s/sample  eta {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min")
    return path


# ---------------------------------------------------------------------------
def gate_shards(cfg, *, delta: float | None = None, temperature: float | None = None,
                use_correctness: bool = True, use_mass: bool = True, use_confidence: bool = True,
                random_gate: bool = False, seed: int = 0) -> dict:
    """Fill ``weight`` on every cached sample from its stored fields (spec §4.4 gate).

    Confidence is temperature-scaled: ``c = exp(logp0 / T)``. With
    ``temperature=None`` the spec's calibrated confidence is used: ``T`` is
    fitted (``kd.kd_r.fit_temperature``) on the cached samples themselves,
    against whether the teacher's free answer named the right finding. These
    are TRAINING images — the teacher was fine-tuned on them, so the fit
    corrects the confidence scale on the data the gate is applied to, not a
    held-out estimate; the ECE before/after is recorded so that is visible.
    Pass a number to fix ``T`` (``1.0`` = raw, uncalibrated). Table E ablation
    rows map to the ``use_*`` flags and ``random_gate`` (same retention,
    random subset).
    """
    cache_dir = os.path.join(cfg.paths.cache_dir, "kd_r")
    labels = load_labels(os.path.join(cfg.paths.derived_dir, "labels_train.jsonl"))
    delta = float(cfg.kd_r.delta if delta is None else delta)
    rows, paths = [], []
    for name in sorted(os.listdir(cache_dir)):
        if name.endswith(".jsonl"):
            paths.append(os.path.join(cache_dir, name))
    calib: dict = {}
    if temperature is None:
        lps, ys = [], []
        for p in paths:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    if not d.get("header"):
                        lps.append(float(d["logp_original"])); ys.append(bool(d["teacher_correct"]))
        T = fit_temperature(lps, ys)
        calib = {"confidence_source": "temperature_scaled", "calibration_n": len(lps),
                 "ece_raw": round(expected_calibration_error([scaled_confidence(x, 1.0) for x in lps], ys), 4),
                 "ece_calibrated": round(expected_calibration_error([scaled_confidence(x, T) for x in lps], ys), 4),
                 "teacher_accuracy": round(sum(ys) / max(len(ys), 1), 4)}
    else:
        T = float(temperature)
        calib = {"confidence_source": "raw" if T == 1.0 else "fixed_temperature"}
    stats = {"n": 0, "passed": 0, "teacher_wrong": 0, "mass_below_delta": 0, "zero_confidence": 0,
             "delta": delta, "temperature": T, **calib, "mean_null_mass": 0.0, "mean_offtarget_mass": 0.0}
    matched = {"n": 0, "passed": 0, "teacher_wrong": 0, "mass_below_delta": 0, "zero_confidence": 0,
               "mean_null_mass": 0.0, "mean_offtarget_mass": 0.0}
    for p in paths:
        new_lines = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("header"):
                    new_lines.append(d); continue
                lab = labels.get(d["sample_id"])
                tgt = [i for i, rid in enumerate(d["region_ids"]) if lab and rid in lab.target_regions]
                conf = scaled_confidence(float(d["logp_original"]), T)
                d["confidence"] = conf
                # each signal is gated on its own target mass (suffix "" = occlusion, "_matched")
                for suffix, st in (("", stats), ("_matched", matched)):
                    if "pi_t" + suffix not in d:
                        continue
                    pi = d["pi_t" + suffix]
                    mass = target_mass(pi, tgt) if tgt else 0.0
                    g = gate_weight(teacher_correct=bool(d["teacher_correct"]), mass=mass, confidence=conf, delta=delta,
                                    use_correctness=use_correctness, use_mass=use_mass, use_confidence=use_confidence)
                    d["mass" + suffix] = mass; d["weight" + suffix] = g.weight; d["gate_reason" + suffix] = g.reason
                    st["n"] += 1
                    st["passed"] += g.passed
                    if g.reason in st:
                        st[g.reason] += 1
                    st["mean_null_mass"] += pi[-1]
                    st["mean_offtarget_mass"] += (1.0 - pi[-1] - mass)
                new_lines.append(d); rows.append(d)
        if random_gate:
            rng = random.Random(seed)
            cand = [d for d in new_lines if not d.get("header")]
            for suffix, st in (("", stats), ("_matched", matched)):
                pool = [d for d in cand if "pi_t" + suffix in d]
                rng.shuffle(pool)
                chosen = {d["sample_id"] for d in pool[:st["passed"]]}
                for d in pool:
                    d["weight" + suffix] = 1.0 if d["sample_id"] in chosen else 0.0
                    d["gate_reason" + suffix] = "random"
        with open(p, "w", encoding="utf-8") as f:
            for d in new_lines:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    for st in (stats, matched):
        if st["n"]:
            st["mean_null_mass"] /= st["n"]; st["mean_offtarget_mass"] /= st["n"]
            st["retention"] = st["passed"] / st["n"]
    if matched["n"]:
        stats["matched"] = matched
    print(json.dumps(stats, indent=1))
    os.makedirs(cfg.paths.get("reports_dir", "reports"), exist_ok=True)
    with open(os.path.join(cfg.paths.get("reports_dir", "reports"), "kd_r_gate.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def _sensitivity_block(drops: list[float], null: list[float], off: list[float]) -> dict:
    n = len(drops)
    if n == 0:
        return {"n": 0, "sensitive": False}
    mean = sum(drops) / n
    rng = random.Random(0)
    boots = sorted(sum(drops[rng.randrange(n)] for _ in range(n)) / n for _ in range(500))
    return {"n": n, "mean_drop_target": mean, "ci95": [boots[12], boots[487]],
            "share_positive_drop": sum(x > 0 for x in drops) / n,
            "mean_null_mass": sum(null) / n, "mean_offtarget_mass": sum(off) / n,
            "sensitive": boots[12] > 0 and (sum(off) / n) > 0.05}


def teacher_sensitivity(cfg) -> dict:
    """Spec §8 entry check ("Trước KD-R"): is the teacher sensitive to masking
    the target region, and is there mass off-target? From the cache.

    Top-level keys are the plain occlusion signal (unchanged). When the cache
    has matched controls, ``matched`` holds the same check on the matched
    signal (drop minus the control's drop), and ``control_drop_target`` is the
    mean drop from masking only a same-size control -- the mask artifact
    itself, reported next to ``mean_drop_target``. Written to
    ``reports/kd_r_sensitivity.json``.
    """
    cache_dir = os.path.join(cfg.paths.cache_dir, "kd_r")
    labels = load_labels(os.path.join(cfg.paths.derived_dir, "labels_train.jsonl"))
    occ = ([], [], []); mat = ([], [], []); ctrl = []
    for name in sorted(os.listdir(cache_dir)):
        if not name.endswith(".jsonl"):
            continue
        with open(os.path.join(cache_dir, name), encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("header"):
                    continue
                lab = labels.get(d["sample_id"])
                tgt = [i for i, rid in enumerate(d["region_ids"]) if lab and rid in lab.target_regions]
                if not tgt or not math.isfinite(d["logp_original"]):
                    continue
                drop = {i: d["logp_original"] - d["logp_masked"][i] for i in tgt}
                m = target_mass(d["pi_t"], tgt)
                occ[0].append(max(drop.values())); occ[1].append(d["pi_t"][-1]); occ[2].append(1.0 - d["pi_t"][-1] - m)
                cd = d.get("control_drop")
                if "pi_t_matched" in d and cd:
                    pairs = [(drop[i] - cd[i], cd[i]) for i in tgt if cd[i] is not None and math.isfinite(drop[i])]
                    if pairs:
                        best = max(pairs)
                        mm = target_mass(d["pi_t_matched"], tgt)
                        mat[0].append(best[0]); mat[1].append(d["pi_t_matched"][-1])
                        mat[2].append(1.0 - d["pi_t_matched"][-1] - mm)
                        ctrl.append(best[1])
    out = _sensitivity_block(*occ)
    if mat[0]:
        out["control_drop_target"] = sum(ctrl) / len(ctrl)
        out["matched"] = _sensitivity_block(*mat)
    print(json.dumps(out, indent=1))
    rep = cfg.paths.get("reports_dir", "reports")
    os.makedirs(rep, exist_ok=True)
    with open(os.path.join(rep, "kd_r_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/teacher.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--no-correctness", action="store_true")
    ap.add_argument("--no-mass", action="store_true")
    ap.add_argument("--no-confidence", action="store_true")
    ap.add_argument("--random-gate", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--signal", choices=("occlusion", "matched"), default="occlusion",
                    help="with --sensitivity: which signal decides the exit code")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.gate:
        gate_shards(cfg, delta=args.delta, temperature=args.temperature, use_correctness=not args.no_correctness,
                    use_mass=not args.no_mass, use_confidence=not args.no_confidence, random_gate=args.random_gate)
        return 0
    if args.sensitivity:
        out = teacher_sensitivity(cfg)
        block = out if args.signal == "occlusion" else out.get("matched", {})
        return 0 if block.get("sensitive", False) else 1
    generate_shard(cfg, shard=args.shard, n_shards=args.n_shards, limit=args.limit, adapter=args.adapter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
