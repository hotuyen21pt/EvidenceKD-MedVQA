"""Score any bridge prediction file with VinDr-CXR-VQA's own scorer (Tables 4-6).

    python -m evidencekd.eval.vindr_tables --config configs/decision.yaml \
        --pred reports/preds_test_template.jsonl --split test [--paper]

Runs ``python -m vindr_cxr_vqa.evaluate`` as a subprocess on a generated
config that points at this repository's data, writes ``eval_<pred>.json``
next to the prediction file and prints the three tables beside the paper's
Pretrained / Fine-tuned rows. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from evidencekd.utils.config import load_config


def write_vindr_config(cfg, out_dir: str) -> str:
    path = os.path.join(out_dir, "vindr_eval.yaml")
    lines = ["paths:", f"  dataset_dir: {cfg.paths.dataset_dir}", f"  processed_dir: {cfg.paths.processed_dir}",
             f"  output_dir: {os.path.abspath(out_dir).replace(os.sep, '/')}", "  vqa_json: data/raw/data_v1.json",
             "data:", "  box_source: fixed", "  loc_format: norm1000",
             "eval:", "  iou_threshold: 0.3", "  good_localization_iou: 0.5", "  acceptable_localization_iou: 0.3",
             "  match: any", "  max_new_tokens: 256"]
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def evaluate(cfg, *, pred_path: str, split: str, out_path: str | None = None, match: str = "any",
             gt_source: str = "raw", python: str = sys.executable) -> dict | None:
    out_dir = os.path.dirname(os.path.abspath(pred_path))
    vcfg = write_vindr_config(cfg, out_dir)
    out_path = out_path or os.path.join(out_dir, "eval_" + os.path.basename(pred_path).replace(".jsonl", ".json"))
    base_split = "val" if split == "tune" else split
    cmd = [python, "-m", "vindr_cxr_vqa.evaluate", "--config", vcfg, "--pred", pred_path, "--split", base_split,
           "--pred-space", "norm1000", "--match", match, "--gt-source", gt_source, "--out", out_path]
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout[-6000:])
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-4000:]); return None
    with open(out_path, encoding="utf-8") as f:
        return json.load(f)


def _num(x, fmt=".3f") -> str:
    return format(x, fmt) if isinstance(x, (int, float)) else "–"


def t4_main(result: dict) -> dict:
    """Table 4 headline (``vqa_lesion``): per question, naming the asked
    lesion is a TP, missing it a FN, naming any other pathology a FP, so P and
    R share one set of counts. The protocol of the baseline repo
    (VinDR-CXR-VQA docs/PROTOCOL.md). ``{}`` for an eval JSON scored before
    it existed -- re-score it."""
    return result.get("vqa_lesion") or {}


def t4_hybrid(result: dict) -> dict:
    """Table 4, reference only: precision against every boxed lesion, recall
    against the asked one -- two frames, but the reading that reproduces the
    paper's numbers (F1 0.621 vs 0.624 for the MedGemma fine-tune on val). Taken from the scorer's
    ``vqa_hybrid`` or derived from ``vqa_image`` + its ``boxed_gt``, so eval
    JSONs written before the hybrid existed score too. ``{}`` when neither."""
    if result.get("vqa_hybrid"):
        return result["vqa_hybrid"]
    vi = result.get("vqa_image") or {}
    vb = vi.get("boxed_gt") or {}
    if "tp" not in vi or "tp" not in vb:
        return {}
    p = vb["tp"] / (vb["tp"] + vb["fp"]) if vb["tp"] + vb["fp"] else 0.0
    r = vi["tp"] / (vi["tp"] + vi["fn"]) if vi["tp"] + vi["fn"] else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def table_rows(result: dict, name: str) -> str:
    """One row. T4 F1/P/R are the headline (``t4_main``: per question, P and
    R against the asked lesion); ``T4 F1 lai`` is the mixed-frame reference
    (``t4_hybrid``); ``Acc/q`` is the scorer's per-question VQA accuracy
    (``vqa``), which the paper does not report. The paper's rows, the
    MedGemma baseline and EvidenceKD share every column."""
    m, h = t4_main(result), t4_hybrid(result)
    v, d, l = result.get("vqa") or {}, result["detection"], result["localization"]
    g = result.get("grounding") or {}
    return (f"| {name} | {_num(m.get('f1'))} | {_num(m.get('precision'))} | {_num(m.get('recall'))} | "
            f"{_num(h.get('f1'))} | "
            f"{_num(v.get('accuracy') if 'n_questions' in v else None)} | "
            f"{_num((v.get('binary') or {}).get('f1'))} | {d['precision']:.3f} | {d['recall']:.3f} | "
            f"{d['miou_tp']:.3f} | {l['iou_ge_0.5_pct']:.1f} | {l['iou_ge_0.3_pct']:.1f} | "
            f"{_num(g.get('hit_rate'))} | {_num(g.get('grounded_accuracy'))} |")


def render(results: dict[str, dict], *, with_paper: bool = True) -> str:
    """T4 F1/P/R: per question against the asked lesion (blank for an eval
    JSON written before the scorer had ``vqa_lesion`` -- re-score it). The
    paper's rows carry its printed numbers, whose counting it does not state.
    ``Acc/q`` and ``Yes/No F1`` are per question; they and the two grounding
    columns are blank for the paper, which does not report them."""
    lines = ["| System | T4 F1 | T4 P | T4 R | T4 F1 lai | T4 Acc/q | T4 Yes/No F1 | T5 P | T5 R | T5 mIoU(TP) | T6 IoU≥.5 % | T6 IoU≥.3 % "
             "| Box hit/q | Đúng + box |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if with_paper:
        try:
            from vindr_cxr_vqa.results import PAPER
            for n in ("Pretrained", "Fine-tuned"):
                # The paper prints one P/R/F1; it fills the headline and the
                # mixed-frame reference, never the per-question columns.
                lines.append(table_rows({"vqa_lesion": PAPER["vqa"][n], "vqa_hybrid": PAPER["vqa"][n],
                                         "detection": PAPER["detection"][n],
                                         "localization": PAPER["localization"][n]},
                                        f"Paper {n} (val-659)"))
        except ImportError:
            pass
    for name, res in results.items():
        if res:
            lines.append(table_rows(res, name))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/decision.yaml")
    ap.add_argument("--pred", required=True, nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--match", default="any", choices=["any", "greedy"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    results = {}
    for p in args.pred:
        results[os.path.basename(p).replace(".jsonl", "") + f" ({args.split})"] = evaluate(cfg, pred_path=p, split=args.split, match=args.match)
    print("\n" + render(results))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
