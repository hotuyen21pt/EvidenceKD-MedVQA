"""Render docs/PIPELINE.pdf — the whole EvidenceKD-MedVQA pipeline, step by step, with figures.

Every stage in run order: what it does, why, its input and output (files and
record fields), the command and the switches. One released question is
followed through all of it, and every data-side figure is computed from this
repository's own modules on the real record — the regions, the labels, the
augmented questions, the flip, the trust test rows, the ablation grid.

Network outputs (teacher log-probs, head probabilities) do not exist yet: no
training run has finished. Where a figure needs one, the value comes from the
``DEMO`` block and the figure says "minh hoạ".

Needs ``data/processed`` and the VinDr PNGs at ``../VinDR-CXR-VQA/dataset``
(same as make_pipeline_pdf.py). Printed by headless Chrome/Edge.

    python scripts/make_pipeline_full_pdf.py [--out docs/PIPELINE.pdf] [--keep-html]
"""
from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_pipeline_pdf as mp  # noqa: E402  (also puts src/ and ../VinDR-CXR-VQA on sys.path)
from make_pipeline_pdf import e, find_browser, img64, softmax, vn  # noqa: E402

#: The training question this document follows.
SID = "02957c14fee52ac6d0617e6d86275a25_0"

#: Network outputs for the figures that need one. Not measured — no run has finished.
DEMO = {
    # teacher-forced log p(a*) on the original image and with each region blacked out
    "teacher_logp": {"orig": -0.35, "R01": -0.95, "R02": -1.62, "R03": -0.55, "R04": -0.41},
    # the same, with a same-size CONTROL box blacked out instead (matched-control KD-R)
    "control_logp": {"R01": -0.85, "R02": -0.45, "R03": -0.50, "R04": -0.38},
    "tau": 1.0,
    "yes": 0.91, "finding": 0.88, "pointer": [0.07, 0.71, 0.09, 0.05, 0.08],   # R01..R04, NO_SUPPORT
}

C = {"data": "#475569", "student": "#0b6bcb", "teacher": "#7c3aed", "explain": "#047857",
     "eval": "#b45309", "trust": "#be123c", "ink": "#1f2933", "mute": "#64748b", "rule": "#cbd5e1",
     "gt": "#ea580c", "ok": "#047857", "bad": "#b91c1c", "aux": "#7c3aed", "anat": "#64748b"}


# ------------------------------------------------------------------- collect
def collect() -> dict:
    from evidencekd.data import augment as A
    from evidencekd.data.anatomy import fallback_anatomy, load_anatomy, load_anatomy_sources
    from evidencekd.data.qa_labels import SIDES, labels_for
    from evidencekd.data.regions import regions_from_annotation, target_region_ids
    from evidencekd.data.vindr_processed import load_images, load_samples
    from evidencekd.eval import ablation
    from evidencekd.eval.trust import build_trust_sets
    from evidencekd.eval.vindr_bridge import loc_token
    from evidencekd.labels import VQA_CLASSES

    pd_dir = os.path.join(REPO, "data", "processed")
    images = load_images(pd_dir)
    train = load_samples(pd_dir, "train")
    s = next(x for x in train if x.sample_id == SID)
    rec = images[s.image_id]

    apath = os.path.join(REPO, "derived", "anatomy.json")
    src = load_anatomy_sources(apath).get(rec.image_id, "fallback") if os.path.isfile(apath) else "fallback"
    anat = load_anatomy(apath).get(rec.image_id) if src != "fallback" else None
    if anat is None:
        anat, src = fallback_anatomy(rec.width, rec.height), "fallback"
    regions = regions_from_annotation(rec, anatomy=anat)
    labels = labels_for(s, rec, regions, anatomy=anat)

    rng = random.Random(0)
    aug = {
        "T1": A.paraphrase(s, 2, rng),
        "T2": A.change_qtype(s, rec),
        "T3": A.swap_disease(s, rec, rng),
        "T5": [A.mismatch_image(s, A.images_without(images), rng)],
    }
    other = images[aug["T5"][0].image_id]

    # a test image for the trust sets: its own rows, built by eval/trust.py
    test = load_samples(pd_dir, "test")
    rows = build_trust_sets(test, images, seed=0)
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    p_group = next(g for g, rs in by_group.items() if g.startswith("P:") and len(rs) == 4
                   and rs[0]["type"] == "Where")
    base = p_group[2:]
    tsample = next(x for x in test if x.sample_id == base)
    trec = images[tsample.image_id]
    x_groups = {g: rs for g, rs in by_group.items() if g.startswith(f"X:{trec.image_id}:")}
    n_row = by_group.get(f"N:{base}", [None])[0]
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["variant"]] = counts.get(r["variant"], 0) + 1

    return {"s": s, "rec": rec, "regions": regions, "labels": labels, "anat_src": src,
            "targets": target_region_ids(regions, s.gt_box), "aug": aug, "other": other,
            "flip_q": A.flip_question, "flip_box": A.flip_box, "sides": SIDES, "classes": VQA_CLASSES,
            "loc": loc_token, "images": images, "n_train": len(train),
            "trust": {"p": by_group[p_group], "x": x_groups, "n": n_row, "tsample": tsample, "trec": trec,
                      "counts": counts, "n_test": len(test)},
            "abl": ablation}


# --------------------------------------------------------------- figures
def xr(image_id, ow, oh, boxes, *, size=210, flip=False, title=None, caption=None):
    """The real PNG (the local 224 px copy) with boxes in ORIGINAL pixels drawn on it (x and y scale apart)."""
    sx, sy = size / ow, size / oh
    tf = f' transform="translate({size + 2},0) scale(-1,1)"' if flip else ""
    p = [f'<svg viewBox="0 0 {size + 2} {size + 2}" width="{size + 2}" height="{size + 2}">',
         f'<g{tf}><image x="1" y="1" width="{size}" height="{size}" href="data:image/png;base64,{img64(image_id)}"/></g>']
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        if flip:
            x1, x2 = ow - x2, ow - x1
        x1, x2, y1, y2 = x1 * sx + 1, x2 * sx + 1, y1 * sy + 1, y2 * sy + 1
        if b.get("mask"):
            p.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}" fill="#000"/>')
            continue
        dash = f' stroke-dasharray="{b["dash"]}"' if b.get("dash") else ""
        p.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{max(x2 - x1, 1.5):.1f}" height="{max(y2 - y1, 1.5):.1f}" '
                 f'fill="none" stroke="{b["color"]}" stroke-width="{b.get("w", 1.6)}"{dash}/>')
        if b.get("tag"):
            tw = len(b["tag"]) * 4.6 + 6
            ty = y2 + 11 if b.get("below") or y1 <= 14 else y1 - 2
            p.append(f'<rect x="{x1:.1f}" y="{ty - 8:.1f}" width="{tw:.1f}" height="10" rx="2" fill="{b["color"]}"/>'
                     f'<text x="{x1 + 3:.1f}" y="{ty - 0.6:.1f}" font-size="7.2" fill="#fff" font-weight="700">'
                     f'{e(b["tag"])}</text>')
    p.append(f'<rect x="1" y="1" width="{size}" height="{size}" fill="none" stroke="{C["rule"]}"/></svg>')
    head = f'<div class="ph">{title}</div>' if title else ""
    cap = f'<div class="cap">{caption}</div>' if caption else ""
    return f'<div class="fig">{head}{"".join(p)}{cap}</div>'


def xyxy(b):
    return (b.x_min, b.y_min, b.x_max, b.y_max)


def hbars(values, labels, *, colors=None, width=300, vmax=None, fmt=lambda v: vn(v, 2)):
    vmax = vmax or max(values) or 1.0
    lw, bw, rh = 70, width - 70 - 40, 15
    h = rh * len(values) + 4
    p = [f'<svg viewBox="0 0 {width} {h}" width="{width}" height="{h}">']
    for i, (v, lb) in enumerate(zip(values, labels)):
        y = i * rh + 2
        col = (colors or [C["student"]] * len(values))[i]
        p.append(f'<text x="{lw - 5}" y="{y + 9}" font-size="8" text-anchor="end" font-family="Consolas,monospace">{e(lb)}</text>'
                 f'<rect x="{lw}" y="{y + 2}" width="{bw}" height="10" fill="#eef2f7"/>'
                 f'<rect x="{lw}" y="{y + 2}" width="{max(v / vmax * bw, 0.8):.1f}" height="10" fill="{col}"/>'
                 f'<text x="{lw + bw + 4}" y="{y + 9}" font-size="8" fill="{C["mute"]}" font-family="Consolas,monospace">{fmt(v)}</text>')
    p.append("</svg>")
    return "".join(p)


def chip(text, color):
    return f'<span class="chip" style="border-color:{color};color:{color}">{text}</span>'


def overview_svg() -> str:
    """Every step as one row: what goes in (left), the step, what comes out (right)."""
    rows = [
        ("1", "Dữ liệu VinDr", "data", "VinDR-CXR-VQA: jsonl, images.json, PNG 1024", "data/processed/{train,val,test}.jsonl"),
        ("2", "GĐ0 · Detector", "student", "PNG + CSV hộp bác sĩ, COCO weights", "detector.pt · detections_{val,test}.json"),
        ("3", "Vùng · nhãn · tăng cường", "data", "processed, detections, anatomy weights", "derived/regions_*, labels_train, augment_train"),
        ("4", "Self-test oracle", "data", "đáp án mẫu + regions_*_annotation", "P = 1,0 · IoU≥0,5 ≈ 100 % (kiểm tra)"),
        ("5", "GĐ1 · Decision branch", "student", "ảnh PNG, vùng, câu hỏi, labels_train", "decision_stage1.pt · decision_*.jsonl · thresholds"),
        ("6", "Teacher MedGemma", "teacher", "MedGemma 4B + adapter, vùng + vùng đối chứng", "cache/kd_r (pi_t, pi_t_matched) · kd_c"),
        ("7", "GĐ2 · KD-R + faithfulness", "student", "decision_stage1.pt + cache/kd_r", "stage2 che thường + có đối chứng"),
        ("8", "GĐ3 · Verifier · Generator", "explain", "cache/kd_c, flan-T5", "verifier.pt · generator_s/final"),
        ("9", "Baseline MedGemma", "eval", "MedGemma (± adapter), split test", "preds của pretrained và B4"),
        ("10", "Suy luận + chấm", "eval", "decision_*.jsonl, regions_*, generator", "pipeline_*.jsonl · preds_*.jsonl · Bảng"),
        ("11", "Trustworthy", "trust", "split test, checkpoint của từng dòng", "ablation 15 + 4 dòng KD-R"),
        ("12", "Phục vụ một ảnh", "explain", "ảnh tải lên + câu hỏi", "JSON: answer, box, evidence"),
    ]
    W, rh = 700, 33
    H = rh * len(rows) + 26
    p = [f'<svg viewBox="0 0 {W} {H}" width="100%">',
         f'<text x="120" y="12" font-size="8.5" fill="{C["mute"]}" text-anchor="middle" font-weight="700">ĐẦU VÀO</text>',
         f'<text x="350" y="12" font-size="8.5" fill="{C["mute"]}" text-anchor="middle" font-weight="700">BƯỚC</text>',
         f'<text x="580" y="12" font-size="8.5" fill="{C["mute"]}" text-anchor="middle" font-weight="700">ĐẦU RA</text>']
    for i, (n, name, lane, inp, out) in enumerate(rows):
        y = 20 + i * rh
        col = C[lane]
        if i:
            p.append(f'<line x1="350" y1="{y - 6}" x2="350" y2="{y + 2}" stroke="{C["rule"]}" stroke-width="1.5"/>')
        p.append(f'<rect x="4" y="{y + 2}" width="232" height="24" rx="4" fill="#f8fafc" stroke="{C["rule"]}"/>'
                 f'<text x="120" y="{y + 17.5}" font-size="7.6" text-anchor="middle" fill="{C["ink"]}">{e(inp)}</text>'
                 f'<path d="M238 {y + 14} L262 {y + 14}" stroke="{C["mute"]}" stroke-width="1.2" marker-end="url(#ar)"/>'
                 f'<rect x="266" y="{y + 2}" width="168" height="24" rx="5" fill="{col}"/>'
                 f'<text x="279" y="{y + 18}" font-size="9" fill="#fff" font-weight="700">{n}. {e(name)}</text>'
                 f'<path d="M436 {y + 14} L460 {y + 14}" stroke="{C["mute"]}" stroke-width="1.2" marker-end="url(#ar)"/>'
                 f'<rect x="464" y="{y + 2}" width="232" height="24" rx="4" fill="#fff" stroke="{col}"/>'
                 f'<text x="580" y="{y + 17.5}" font-size="7.4" text-anchor="middle" fill="{C["ink"]}" '
                 f'font-family="Consolas,monospace">{e(out)}</text>')
    p.append('<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">'
             f'<path d="M0 0 L8 4 L0 8z" fill="{C["mute"]}"/></marker></defs></svg>')
    return "".join(p)


def arch_svg() -> str:
    """The decision branch, block by block, with the shape of what flows between blocks."""
    W, H = 700, 300
    p = [f'<svg viewBox="0 0 {W} {H}" width="100%">',
         '<defs><marker id="a2" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M0 0 L8 4 L0 8z" fill="{C["mute"]}"/></marker></defs>']

    def box(x, y, w, h, title, sub, col, light=False):
        fill = "#fff" if light else col
        tc = col if light else "#fff"
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{col}" stroke-width="1.4"/>'
                 f'<text x="{x + w / 2}" y="{y + 15}" font-size="9" text-anchor="middle" fill="{tc}" font-weight="700">{e(title)}</text>')
        for k, line in enumerate(sub.split("|")):
            p.append(f'<text x="{x + w / 2}" y="{y + 27 + k * 10}" font-size="7.4" text-anchor="middle" fill="{tc}">{e(line)}</text>')

    def arrow(x1, y1, x2, y2, label=""):
        p.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{C["mute"]}" stroke-width="1.2" fill="none" marker-end="url(#a2)"/>')
        if label:
            p.append(f'<text x="{(x1 + x2) / 2 + 3}" y="{(y1 + y2) / 2 - 3}" font-size="7" fill="{C["mute"]}" '
                     f'font-family="Consolas,monospace">{e(label)}</text>')

    S = C["student"]
    box(6, 20, 110, 44, "Ảnh X-quang", "PNG gốc → 512 trong model", C["data"], True)
    box(6, 84, 110, 44, "Hộp vùng", "R01..R08 + A_* (pixel gốc)", C["data"], True)
    box(6, 206, 110, 44, "Câu hỏi", "≤ 32 token", C["data"], True)
    box(150, 20, 120, 56, "Backbone detector", "FPN, đóng băng|(từ GĐ0)", S)
    box(150, 90, 120, 70, "Token vùng", "RoIAlign 7×7: hộp + hộp ×1,5|+ loại vùng + nhãn bệnh|+ toạ độ → 256", S)
    box(150, 200, 120, 56, "Text encoder", "simple (2 lớp) hoặc|CXR-BERT → 256", S)
    box(305, 110, 120, 70, "Fusion", "2 lớp cross-attention|vùng ↔ câu hỏi|(AT1 đọc attention ở đây)", S)
    box(455, 110, 110, 70, "Evidence encoder", "2 lớp Transformer|trên [vùng; câu hỏi]", S)
    arrow(116, 42, 150, 46)
    arrow(210, 76, 210, 90)
    arrow(116, 106, 150, 118)
    arrow(116, 228, 150, 228)
    arrow(270, 125, 305, 140, "(1+M)×256")
    arrow(270, 228, 305, 165, "L×256")
    arrow(425, 145, 455, 145)
    heads = [("relevance ρ̂", "Mf"), ("loại câu hỏi", "6"), ("bệnh (đa nhãn)", "14"), ("Yes/No", "2"),
             ("bên", "3"), ("số lượng", "5"), ("pointer π", "Mf+1")]
    for k, (hname, size) in enumerate(heads):
        y = 22 + k * 37
        p.append(f'<rect x="596" y="{y}" width="100" height="28" rx="4" fill="#eff6ff" stroke="{S}"/>'
                 f'<text x="646" y="{y + 12}" font-size="8" text-anchor="middle" fill="{S}" font-weight="700">{e(hname)}</text>'
                 f'<text x="646" y="{y + 23}" font-size="7.2" text-anchor="middle" fill="{C["mute"]}">ra: {e(size)}</text>')
        p.append(f'<path d="M565 145 L596 {y + 14}" stroke="{C["rule"]}" stroke-width="1"/>')
    p.append(f'<text x="6" y="290" font-size="7.4" fill="{C["mute"]}">1+M token vùng = 1 token toàn ảnh + M vùng (Mf ≤ 8 vùng bệnh + ≤ 4 vùng giải phẫu); '
             f'L = số token câu hỏi; 256 = kích thước token (model.d). Bệnh đọc từ token toàn ảnh; pointer có thêm ô NO_SUPPORT.</text>')
    p.append("</svg>")
    return "".join(p)


def trust_loss_svg() -> str:
    """C1, C2, C3, AT1, AT2 as five small pictures of what each one compares."""
    W, H = 700, 150
    p = [f'<svg viewBox="0 0 {W} {H}" width="100%">']
    cols = [("C1", "q và q′ cùng nghĩa, cùng ảnh", "π(q) ≈ π(q′)|P_yes(q) ≈ P_yes(q′)"),
            ("C2", "một câu hỏi về bệnh X", "P(yes) ≈ σ(f_X) ≈ 1 − π∅|π trên vùng bệnh khác → 0"),
            ("C3", "cùng q, ảnh I có X, ảnh J không", "logit_yes(I) − logit_yes(J)|≥ m = 2"),
            ("AT1", "attention câu hỏi → vùng", "dồn vào vùng đích G|(KL với phân bố đều trên G)"),
            ("AT2", "khi train, nhãn vùng → trống", "student phải đọc|đặc trưng ảnh của vùng")]
    w = 132
    for k, (tag, top, bot) in enumerate(cols):
        x = 6 + k * (w + 6)
        p.append(f'<rect x="{x}" y="4" width="{w}" height="140" rx="6" fill="#fff1f2" stroke="{C["trust"]}"/>'
                 f'<rect x="{x}" y="4" width="{w}" height="22" rx="6" fill="{C["trust"]}"/>'
                 f'<text x="{x + w / 2}" y="19" font-size="10" fill="#fff" text-anchor="middle" font-weight="700">{tag}</text>'
                 f'<text x="{x + w / 2}" y="44" font-size="7.6" fill="{C["ink"]}" text-anchor="middle">{e(top)}</text>')
        # tiny pictogram
        cx = x + w / 2
        if tag == "C1":
            p.append(f'<rect x="{cx - 40}" y="56" width="30" height="30" fill="#334155"/><rect x="{cx + 10}" y="56" width="30" height="30" fill="#334155"/>'
                     f'<text x="{cx - 25}" y="96" font-size="7" text-anchor="middle">q</text><text x="{cx + 25}" y="96" font-size="7" text-anchor="middle">q′</text>'
                     f'<text x="{cx}" y="75" font-size="12" text-anchor="middle" fill="{C["trust"]}">=</text>')
        elif tag == "C2":
            for j, lab in enumerate(("yes", "f_X", "π")):
                p.append(f'<rect x="{cx - 36 + j * 26}" y="{86 - 26}" width="18" height="26" fill="{C["student"]}" opacity=".8"/>'
                         f'<text x="{cx - 27 + j * 26}" y="96" font-size="6.8" text-anchor="middle">{lab}</text>')
        elif tag == "C3":
            p.append(f'<rect x="{cx - 40}" y="56" width="30" height="30" fill="#334155"/><rect x="{cx - 33}" y="64" width="12" height="10" fill="none" stroke="{C["gt"]}" stroke-width="1.5"/>'
                     f'<rect x="{cx + 10}" y="56" width="30" height="30" fill="#334155"/>'
                     f'<text x="{cx - 25}" y="96" font-size="7" text-anchor="middle">I: Yes</text><text x="{cx + 25}" y="96" font-size="7" text-anchor="middle">J: No</text>')
        elif tag == "AT1":
            for j, a in enumerate((0.1, 0.7, 0.1, 0.1)):
                p.append(f'<rect x="{cx - 36 + j * 19}" y="{86 - a * 32}" width="14" height="{a * 32}" fill="{C["gt"] if j == 1 else C["mute"]}"/>')
            p.append(f'<text x="{cx}" y="96" font-size="6.8" text-anchor="middle">R01 R02 R03 R04</text>')
        else:
            p.append(f'<rect x="{cx - 30}" y="58" width="60" height="26" rx="3" fill="#fff" stroke="{C["mute"]}"/>'
                     f'<text x="{cx}" y="70" font-size="7" text-anchor="middle" text-decoration="line-through">Pleural thick.</text>'
                     f'<text x="{cx}" y="80" font-size="7" text-anchor="middle" fill="{C["trust"]}">[PAD]</text>')
        for j, line in enumerate(bot.split("|")):
            p.append(f'<text x="{cx}" y="{116 + j * 11}" font-size="7.6" fill="{C["ink"]}" text-anchor="middle" '
                     f'font-family="Consolas,monospace">{e(line)}</text>')
    p.append("</svg>")
    return "".join(p)


def gate_svg(rates) -> str:
    """The KD-R gate as three filters a sample passes through."""
    W, H = 700, 82
    p = [f'<svg viewBox="0 0 {W} {H}" width="100%">',
         '<defs><marker id="a3" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M0 0 L8 4 L0 8z" fill="{C["mute"]}"/></marker></defs>']
    steps = [("mẫu KD-R", "cache/kd_r", C["data"]),
             ("teacher đúng?", "1[đúng]", C["teacher"]),
             ("đủ khối lượng trên vùng đích?", "1[m ≥ δ = 0,5]", C["teacher"]),
             ("nhân độ tin cậy đã hiệu chỉnh", "× c = exp(log p / T)", C["teacher"]),
             ("trọng số w của mẫu", "w ∈ [0, 1]", C["student"])]
    w = 124
    for k, (t, sub, col) in enumerate(steps):
        x = 4 + k * (w + 20)
        p.append(f'<rect x="{x}" y="10" width="{w}" height="50" rx="6" fill="{col}"/>'
                 f'<text x="{x + w / 2}" y="30" font-size="8.2" text-anchor="middle" fill="#fff" font-weight="700">{e(t)}</text>'
                 f'<text x="{x + w / 2}" y="46" font-size="8" text-anchor="middle" fill="#fff" font-family="Consolas,monospace">{e(sub)}</text>')
        if k:
            p.append(f'<path d="M{x - 18} 35 L{x - 2} 35" stroke="{C["mute"]}" stroke-width="1.3" marker-end="url(#a3)"/>')
    p.append(f'<text x="4" y="76" font-size="7.6" fill="{C["mute"]}">Mẫu bị loại ở bước 2 hoặc 3 có w = 0: không học từ mẫu đó. '
             f'Các dòng Bảng E bỏ từng bước (--no-correctness, --no-mass, --no-confidence) hoặc chọn ngẫu nhiên cùng tỉ lệ giữ lại.</text></svg>')
    return "".join(p)


# ------------------------------------------------------------------- layout
CSS = """
@page { size: A4; margin: 13mm 13mm 15mm 13mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", "Noto Sans", Arial, sans-serif; color: #1f2933; font-size: 9.8pt; line-height: 1.48; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 4px; }
h2 { font-size: 13.5pt; color: #0b4f9c; border-bottom: 2px solid #0b6bcb; padding-bottom: 3px; margin: 18px 0 8px; break-after: avoid; }
h3 { font-size: 11pt; margin: 0 0 4px; }
h4 { font-size: 9.8pt; margin: 9px 0 3px; color: #334155; break-after: avoid; }
p { margin: 3px 0 6px; }
code, .mono { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.4pt; }
code { background: #eef2f7; padding: 0 3px; border-radius: 3px; }
pre { font-family: Consolas, monospace; font-size: 7.8pt; background: #0f172a; color: #e2e8f0; padding: 7px 9px; border-radius: 5px;
      white-space: pre-wrap; word-break: break-all; margin: 4px 0 8px; break-inside: avoid; }
.kicker { color: #0b6bcb; font-weight: 700; letter-spacing: .12em; font-size: 8.5pt; text-transform: uppercase; }
.lead { color: #475569; font-size: 10.3pt; }
.note { background: #fff7ed; border-left: 4px solid #ea580c; padding: 6px 10px; margin: 8px 0; break-inside: avoid; }
.info { background: #eff6ff; border-left: 4px solid #0b6bcb; padding: 6px 10px; margin: 8px 0; break-inside: avoid; }
.demo { display: inline-block; font-size: 7.4pt; font-weight: 700; color: #b45309; border: 1px solid #b45309; border-radius: 3px; padding: 0 4px; margin-left: 4px; }
table { border-collapse: collapse; width: 100%; margin: 5px 0 9px; font-size: 8.6pt; }
th { background: #0b6bcb; color: #fff; text-align: left; padding: 3px 6px; font-weight: 600; }
td { border-bottom: 1px solid #dbe3ec; padding: 3px 6px; vertical-align: top; }
tr { break-inside: avoid; }
td.c { text-align: center; }
ul { margin: 2px 0 6px 17px; padding: 0; } li { margin: 1px 0; }
.step { border-top: 5px solid; padding-top: 6px; margin-top: 16px; }
.step-h { display: flex; align-items: baseline; gap: 8px; }
.badge { color: #fff; font-weight: 700; border-radius: 4px; padding: 1px 7px; font-size: 9pt; }
.io { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 6px 0; break-inside: avoid; }
.io > div { border: 1px solid #dbe3ec; border-radius: 6px; padding: 5px 8px; }
.io .in { background: #f8fafc; } .io .out { background: #f0fdf4; border-color: #bbf7d0; }
.io b.t { display: block; font-size: 8pt; letter-spacing: .08em; color: #64748b; text-transform: uppercase; margin-bottom: 2px; }
.io ul { margin-left: 14px; font-size: 8.8pt; }
.figs { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-start; margin: 6px 0; break-inside: avoid; }
.fig { break-inside: avoid; }
.ph { font-size: 8.2pt; font-weight: 700; color: #334155; margin-bottom: 2px; }
.cap { font-size: 7.8pt; color: #64748b; max-width: 214px; margin-top: 2px; line-height: 1.35; }
.qa { border: 1px solid #dbe3ec; border-radius: 6px; padding: 4px 8px; font-size: 8.6pt; break-inside: avoid; }
.qa .tag { font-weight: 700; color: #be123c; margin-right: 5px; }
.chip { display: inline-block; border: 1px solid; border-radius: 10px; padding: 0 7px; font-size: 7.8pt; margin: 1px 2px; }
.pb { break-before: page; }
.cmd { font-size: 8.6pt; margin: 3px 0; }
.foot { color: #64748b; font-size: 8.2pt; margin-top: 12px; }
"""


def io_block(inputs, outputs):
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"  # noqa: E731
    return (f'<div class="io"><div class="in"><b class="t">Đầu vào</b>{li(inputs)}</div>'
            f'<div class="out"><b class="t">Đầu ra</b>{li(outputs)}</div></div>')


def step_head(no, lane, title, what):
    col = C[lane]
    return (f'<div class="step" style="border-top-color:{col}"><div class="step-h">'
            f'<span class="badge" style="background:{col}">Bước {no}</span><h3>{title}</h3></div>'
            f'<p><b>Làm gì:</b> {what}</p>')


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td{cls}>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


# ------------------------------------------------------------------- body
def explain(d) -> dict:
    """Facts, answer, claims and the bridge string for the followed question, from the repo's code."""
    from evidencekd.claims.parser import parse_claims, render_claims
    from evidencekd.data.anatomy import fallback_anatomy
    from evidencekd.facts.build import build_facts, serialize_facts
    from evidencekd.inference.templates import locked_answer_text, template_claims_full
    from evidencekd.models.generator_s import build_input
    from evidencekd.models.verifier_rules import verify_all

    rs, rec, s = d["regions"], d["rec"], d["s"]
    ft = build_facts(rs, fallback_anatomy(rec.width, rec.height),
                     present_classes=[r.label for r in rs.finding_regions],
                     whole_image_scores={"Pneumothorax": 0.02}, absence_threshold=0.3)
    ids = [r.id for r in rs.regions]
    side = d["sides"][d["labels"].side] if d["labels"].side >= 0 else None
    answer = locked_answer_text("Where", finding=s.gt_finding, present=True, side=side)
    claims = verify_all(template_claims_full(ft), ft, ids)
    wrong = verify_all(parse_claims(
        "<obs facts=F5> The finding is on the left side. [R02] [R03] [R04] [A_thorax] </obs> "
        "<obs facts=F6> There are 2 lesions. [R02] [R03] [R04] </obs> "
        "<obs facts=F5> Pleural thickening is in the upper zone. [R02] [R03] [R04] [A_thorax] </obs>"), ft, ids)
    keep = [c for c in claims if c.is_observation and set(c.evidence_ids) & set(d["targets"])][:3]
    box = rs.by_id(d["targets"][0]).box
    bridge = f"{answer} {d['loc'](box, rec.width, rec.height)}. Reasoning: " + " ".join(c.text for c in keep)
    return {"facts": serialize_facts(ft), "answer": answer, "claims": claims, "wrong": wrong,
            "gen_in": build_input(s.question, answer, serialize_facts(ft), ids),
            "rendered": render_claims(keep), "bridge": bridge}


def vnint(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def build_body(d) -> str:
    s, rec, rs, lab = d["s"], d["rec"], d["regions"], d["labels"]
    x = explain(d)
    fr = list(rs.finding_regions)
    tgt = d["targets"]
    colors = {"Pleural thickening": C["gt"], "Aortic enlargement": C["aux"]}
    region_boxes = [{"xyxy": xyxy(r.box), "color": C["ok"] if r.id in tgt else colors.get(r.label, C["mute"]),
                     "tag": r.id, "w": 2.2 if r.id in tgt else 1.4, "below": r.id not in tgt and r.kind == "finding"
                     and any(abs(r.box.y_min - t.box.y_min) < 120 for t in fr if t.id in tgt)} for r in fr]
    tgt_only = [b for b in region_boxes if b["tag"] in tgt]
    out: list[str] = []
    A = out.append

    # ---------------------------------------------------------------- intro
    A(f"""
<div class="kicker">EvidenceKD-MedVQA · Pipeline chi tiết</div>
<h1>Từng bước làm gì, nhận gì, trả ra gì</h1>
<p class="lead">Tài liệu đi theo đúng thứ tự chạy của notebook <code>kaggle_full_pipeline.ipynb</code>. Mỗi bước có:
<b>làm gì</b>, <b>vì sao cần</b>, <b>đầu vào / đầu ra</b> (file và trường dữ liệu, lấy từ code), lệnh chạy, và <b>hình minh hoạ</b>.
Một câu hỏi thật của bộ dữ liệu được theo suốt tài liệu.</p>
<div class="note"><b>Chưa có kết quả train nào.</b> Mọi hình về dữ liệu (hộp, vùng, nhãn, câu tăng cường, dữ kiện, mệnh đề, bộ test)
được tính bằng chính code của repo trên bản ghi thật. Những con số cần mô hình đã train (xác suất, log-prob của teacher)
chưa có, nên được đánh dấu <span class="demo">MINH HOẠ</span>. Ảnh trong hình là bản PNG 224 px có trên máy; trên Kaggle
notebook mặc định dùng PNG cạnh dài 1024 px dựng từ DICOM (<code>USE_DICOM = True</code>), đúng ảnh baseline VinDr train và chấm.</div>

<h2>1. Bài toán trong một hình</h2>
<div class="figs">
{xr(rec.image_id, rec.width, rec.height, tgt_only, size=200, title="Đầu vào: ảnh + câu hỏi", caption=f"<i>“{e(s.question)}”</i>")}
<div style="flex:1;min-width:300px">
<p><b>Bài toán.</b> Cho một ảnh X-quang ngực và một câu hỏi. Hệ thống phải làm ba việc:</p>
<ul><li><b>Trả lời</b>: <code>{e(x['answer'])}</code></li>
<li><b>Khoanh vùng</b>: hộp xanh trên ảnh (vùng <code>{tgt[0]}</code>)</li>
<li><b>Giải thích</b>: các mệnh đề, mỗi mệnh đề trích mã vùng làm bằng chứng và được kiểm tra đúng/sai.</li></ul>
<p><b>Ý tưởng.</b> MedGemma 4B (teacher) chỉ dùng lúc train để dạy một mô hình nhỏ (student). Lúc dùng thật chỉ chạy student:
<b>decision branch</b> chốt đáp án và chỉ vùng; <b>generator</b> chỉ giải thích đáp án đã chốt; <b>verifier</b> kiểm tra từng câu giải thích.</p>
<p><b>Ba đóng góp:</b> C1 chưng cất có chọn lọc (KD-R, KD-C) · C2 giải thích khoá theo đáp án, bắt buộc trích vùng ·
Trustworthy: câu hỏi, ảnh, hộp và đáp án phải khớp nhau.</p>
</div></div>

<h2>2. Toàn cảnh: đầu vào → bước → đầu ra</h2>
{overview_svg()}
<p>{chip('dữ liệu', C['data'])}{chip('student — chạy cả lúc dùng thật', C['student'])}{chip('teacher — chỉ lúc train', C['teacher'])}
{chip('giải thích', C['explain'])}{chip('đánh giá', C['eval'])}{chip('trustworthy', C['trust'])}</p>
""")
    A(table(["Từ", "Nghĩa"], [
        ["Vùng <code>R01..R08</code>", "Hộp bệnh ứng viên của một ảnh (tối đa 8). Lúc train là hộp bác sĩ đã gộp; lúc test là hộp detector."],
        ["Vùng <code>A_*</code>", "Vùng giải phẫu <code>A_thorax, A_heart, A_lung_left, A_lung_right</code>, dùng để suy ra bên, tầng, mức lan rộng."],
        ["Pointer π", "Phân bố xác suất trên các vùng bệnh, cộng ô cuối <code>NO_SUPPORT</code> (không vùng nào là bằng chứng)."],
        ["Dữ kiện (fact)", "Một điều đo được từ hộp: có bệnh, bên, số lượng, đi kèm, vắng mặt… Mỗi dữ kiện ghi vùng làm chứng."],
        ["Mệnh đề (claim)", "<code>&lt;obs facts=F4&gt; câu [R02] &lt;/obs&gt;</code>. Verifier gán supported / contradicted / insufficient."],
        ["Split", "Đúng split của VinDr: train 3.735 ảnh, val 659, test 300 (nằm trong val). Ngưỡng chỉ chọn trên <b>tune</b> = val trừ test (359 ảnh)."],
    ]))

    # ---------------------------------------------------------------- step 1
    pub = {"xyxy": s.bbox_orig, "color": C["bad"], "dash": "4 2", "tag": "công bố", "w": 1.8, "below": True}
    fix = {"xyxy": s.bbox_fixed_orig, "color": C["ok"], "tag": "đã sửa", "w": 1.8}
    A('<h2>3. Từng bước</h2>')
    A(step_head(1, "data", "Dữ liệu vào", "đọc bộ VinDr-CXR-VQA đã dựng sẵn (không dựng lại) thành hai loại bản ghi: "
                "<code>VQASample</code> (một câu hỏi) và <code>ImageRecord</code> (một ảnh)."))
    A(f"""<p><b>Vì sao:</b> <code>data/processed/</code> giống từng byte với repo VinDr (test kiểm bằng sha256), nên Bảng 4–6 chấm đúng trên
tập ảnh paper VinDr đã chấm. Hộp luôn lưu ở <b>pixel ảnh gốc</b>; đổi sang kích thước PNG bằng <code>fx = png_width / width</code>.</p>
<div class="figs">{xr(rec.image_id, rec.width, rec.height, [pub, fix], title="Hai hộp của cùng một câu hỏi",
    caption=f"Hộp công bố (đỏ) thật ra là hộp của <i>Aortic enlargement</i>: <code>box_label_consistent = {s.box_label_consistent}</code>. "
            "Khoảng 60% câu hỏi bị lỗi này. Repo chỉ dùng hộp đã sửa (xanh) để giám sát.")}
<div style="flex:1;min-width:320px"><div class="ph">Bản ghi <code>VQASample</code> (rút gọn, dữ liệu thật)</div>
<pre>sample_id        {e(s.sample_id)}
image_id         {e(s.image_id)}
size             {rec.width}×{rec.height} px gốc → PNG cạnh dài 1024 (hoặc 224)
type             {e(s.type)}
question         {e(s.question)}
answer           {e(s.answer[:100])}…
gt_finding       {e(s.gt_finding)}
bbox_orig        {[round(v) for v in s.bbox_orig]}   ← công bố
bbox_fixed_orig  {[round(v) for v in s.bbox_fixed_orig]}   ← đã sửa</pre>
<div class="ph">Bản ghi <code>ImageRecord</code></div>
<pre>boxes_raw    {len(rec.boxes_raw)} hộp của từng bác sĩ (class_name, rad_id)
boxes_fused  {len(rec.boxes_fused)} hộp đồng thuận, gộp ở IoU 0,3, kèm n_raters
split, in_val, labels_majority, labels_union</pre></div></div>""")
    A(io_block(["<code>../VinDR-CXR-VQA/data/processed/{train,val,test}.jsonl</code>", "<code>images.json</code> (hộp từng bác sĩ + hộp gộp)",
                "PNG 1024 px dựng từ DICOM (<code>USE_DICOM = True</code>) hoặc PNG 224 px trong <code>../VinDR-CXR-VQA/dataset</code>"],
               ["<code>data/processed/</code> (bản sao giống từng byte)", "<code>reports/split_manifest.json</code> (hash của split)",
                f"Trong bộ nhớ: {vnint(d['n_train'])} câu train; val 659 ảnh; test 300 ảnh"]))
    A('<p class="cmd">Lệnh: <code>python scripts/build_data.py</code> · Module: <code>data/vindr_processed.py</code></p></div>')

    # ---------------------------------------------------------------- step 2
    raw = [{"xyxy": xyxy(b), "color": colors.get(b.class_name, C["mute"]), "w": 1.0, "dash": "2 2"} for b in rec.boxes_raw]
    fused = [{"xyxy": xyxy(f.box), "color": colors.get(f.box.class_name, C["mute"]), "w": 1.8,
              "tag": f"{f.n_raters} BS", "below": k % 2 == 0} for k, f in enumerate(rec.boxes_fused)]
    A(step_head(2, "student", "Giai đoạn 0 — Detector", "train Faster R-CNN R50-FPN (khởi tạo COCO) tìm hộp của 14 bệnh. "
                "Lúc test, hộp detector là <b>vùng ứng viên</b> cho mọi bước sau."))
    A(f"""<p><b>Vì sao:</b> lúc dùng thật không có hộp bác sĩ; student phải trả lời trên vùng tự tìm. Riêng detector cũng là baseline
<b>B7</b>: lấy hộp điểm cao nhất theo tên bệnh trong câu hỏi rồi chấm Bảng 4–6. Ảnh PNG được đưa về 512 px và chuẩn hoá
ImageNet <i>bên trong</i> mô hình. Ảnh val/test bị loại khỏi tập train (có assert). Detector không bao giờ lật ảnh.</p>
<div class="figs">{xr(rec.image_id, rec.width, rec.height, raw, title="Hộp từng bác sĩ (nét đứt)")}
{xr(rec.image_id, rec.width, rec.height, fused, title="Hộp gộp = nhãn detector học", caption="Gộp ở IoU 0,3; nhãn trên hộp là số bác sĩ (BS) cùng khoanh.")}
<div style="flex:1;min-width:220px"><div class="ph"><code>outputs/detections_test.json</code> (định dạng)</div>
<pre>{{"split": "test", "checkpoint": "…",
 "score_threshold": 0.05, "n_images": 300,
 "latency_s_per_image": …,
 "detections": {{"&lt;image_id&gt;": [
   {{"class_name": "Pleural thickening",
     "score": …,
     "bbox_224": [x0,y0,x1,y1],
     "bbox_orig": [x0,y0,x1,y1]}}, …]}}}}</pre></div></div>""")
    A(io_block(["PNG + CSV hộp bác sĩ của VinDr (chỉ ảnh train)", "<code>weights/fasterrcnn_resnet50_fpn_coco-*.pth</code>",
                "<code>configs/detector.yaml</code>"],
               ["<code>outputs/detector/detector.pt</code>, <code>checkpoint-{epoch}.pt</code>, <code>train_log.jsonl</code>",
                "<code>outputs/detections_{val,test}.json</code>: class_name, score, bbox_224 (toạ độ PNG, tên giữ từ bản cũ), bbox_orig",
                "<code>reports/stage0_{split}_b7.json</code>: mAP, Grounding@IoU, bảng VinDr của B7"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.models.detector train --config configs/detector.yaml --resume auto</code> → '
      '<code>… predict --split test</code> → <code>python -m evidencekd.eval.stage0</code></p></div>')

    # ---------------------------------------------------------------- step 3
    T = d["aug"]
    o = d["other"]
    lab_txt = (f'{{"question_type": {lab.question_type},   (Where)\n "yes_no": {lab.yes_no},\n "findings": {list(lab.findings)},\n'
               f' "side": {lab.side},   ({d["sides"][lab.side]})\n "count": {lab.count},\n "target_regions": {list(lab.target_regions)},\n'
               f' "asked_class": {lab.asked_class},   (Pleural thickening)\n "is_negative": {str(lab.is_negative).lower()}}}')
    A(step_head(3, "data", "Vùng, giải phẫu, nhãn, mẫu âm và tăng cường dữ liệu",
                "<code>data/build_regions.py</code> dựng mọi file trong <code>derived/</code> mà các bước sau cần."))
    A(f"""<p><b>Vì sao:</b> mọi bước sau nói chuyện bằng <b>cùng một bộ mã vùng</b>. Pointer chọn <code>R02</code>, mệnh đề trích <code>[R02]</code>,
KD-R che <code>R02</code>: đều là cùng một hộp. Mã vùng được chốt một lần ở đây.</p>
<h4>3a. Vùng và nhãn của câu hỏi đang theo (tính thật)</h4>
<div class="figs">{xr(rec.image_id, rec.width, rec.height, region_boxes, title="regions_train.json của ảnh này",
    caption=f"Xếp theo số bác sĩ rồi diện tích. Vùng đích (xanh) = vùng cùng lớp có IoU ≥ 0,5 với hộp đã sửa: <b>{', '.join(tgt)}</b>.")}
<div style="flex:1;min-width:300px">""" + table(["Mã", "kind", "label", "n_raters"],
        [[f"<b>{r.id}</b>" if r.id in tgt else r.id, r.kind, r.label, r.n_raters] for r in rs.regions]) + f"""
<p style="font-size:8.3pt">Máy này chưa chạy phân vùng giải phẫu nên chỉ có <code>A_thorax</code> (cả ảnh). Trên Kaggle, PSPNet của
torchxrayvision thêm <code>A_heart, A_lung_left, A_lung_right</code>.</p></div>
<div style="min-width:250px"><div class="ph">Dòng <code>labels_train.jsonl</code> (từ <code>labels_for</code>)</div><pre>{e(lab_txt)}</pre>
<p style="font-size:8.3pt">Bên và số lượng tính <b>hình học</b> từ 3 hộp Pleural thickening, không đọc từ chữ trong câu trả lời.</p></div></div>
<h4>3b. Mẫu âm</h4>
<p>Câu <i>“Is there X in this chest X-ray?”</i> với đáp án <b>No</b> trên ảnh train không có X (và ảnh “No finding” của VinDr).
Không có mẫu âm thì head Yes/No gần như chỉ thấy đáp án Yes. File: <code>negatives.jsonl</code> (train), <code>negatives_tune.jsonl</code> (tune).</p>
<h4>3c. Tăng cường dữ liệu (trustworthy, mặc định tắt) — sinh thật từ câu đang theo</h4>""")
    cards = [
        ("T1 · viết lại", "Nhãn giữ nguyên:<br>" + "<br>".join(f"{e(p.question)} <code>#{e(p.sample_id.split('#')[1])}</code>" for p in T["T1"])),
        ("T2 · đổi loại câu", "Nhãn tính lại từ hộp:<br>" + "<br>".join(f"<b>{p.type}</b>: {e(p.question)}" for p in T["T2"])),
        ("T3 · đổi sang bệnh không có", "→ No, pointer → NO_SUPPORT:<br>" + "<br>".join(f"{e(p.question)}<br><i>{e(p.answer)}</i>" for p in T["T3"])),
        ("T5 · ghép ảnh sai", f"Giữ câu hỏi, đổi sang ảnh train không có bệnh này → No:<br>{e(T['T5'][0].question)} trên ảnh "
                              f"<code>{o.image_id[:8]}…</code><br><code>reason = pair_of:…</code> (nối với câu gốc để làm cặp cho C3)"),
    ]
    A('<div class="figs" style="gap:6px">' + "".join(
        f'<div class="qa" style="width:49%"><span class="tag">{t}</span><br>{b}</div>' for t, b in cards) + "</div>")
    A(f"""<div class="figs">{xr(rec.image_id, rec.width, rec.height, region_boxes, size=150, title="Ảnh gốc")}
{xr(rec.image_id, rec.width, rec.height, region_boxes, size=150, flip=True, title="T4: lật ngang")}
{xr(o.image_id, o.width, o.height, [], size=150, title="T5: ảnh ghép sai", caption="Ảnh train không có Pleural thickening.")}
<div style="flex:1;min-width:190px;font-size:8.5pt"><p><b>T4</b> làm lúc nạp dữ liệu trong <code>DecisionDataset</code>, xác suất
<code>augment.flip.p = 0.5</code>, chỉ khi train: lật ảnh và hộp (<code>x′ = W − x</code>), đổi <code>A_lung_left ↔ A_lung_right</code>,
đổi nhãn bên left ↔ right (bilateral giữ nguyên), đổi chữ trong câu hỏi:<br>“Is the opacity in the left lung?” →
<code>{e(d['flip_q']('Is the opacity in the left lung?'))}</code></p>
<p>Mỗi kỹ thuật có trần <code>max_ratio</code> (T1 2,0 · T2 1,0 · T3 1,0 · T5 0,5 lần số câu gốc). Họ mẫu câu <i>heldout</i> để dành cho bộ test.</p></div></div>""")
    A(io_block(["<code>data/processed/*</code>, PNG", "<code>outputs/detections_{val,test}.json</code> (vùng lúc test)",
                "Trọng số PSPNet torchxrayvision (có thể không có)", "khối <code>augment:</code> trong <code>configs/decision.yaml</code>"],
               ["<code>derived/anatomy.json</code>: thorax, heart, lung_left, lung_right, source",
                "<code>derived/regions_train.json</code>, <code>regions_{val,test}.json</code> (detector), <code>regions_*_annotation.json</code>: "
                "id, kind, label, score, n_raters, bbox_orig",
                "<code>derived/labels_train.jsonl</code>: question_type, yes_no, findings[14], side, count, target_regions, asked_class, is_negative",
                "<code>derived/negatives*.jsonl</code>, <code>background.json</code>",
                "<code>derived/augment_train.jsonl</code> + <code>reports/augment_summary.json</code> (khi bật)"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.data.build_regions --config configs/decision.yaml</code></p></div>')

    # ---------------------------------------------------------------- step 4
    A(step_head(4, "data", "Self-test oracle", "giả lập đầu ra “hoàn hảo” của decision branch từ đáp án mẫu, chạy cả chuỗi suy luận, "
                "rồi chấm bằng máy chấm của VinDr."))
    A("""<p><b>Vì sao:</b> nếu kết quả không gần tuyệt đối thì lỗi nằm ở cầu nối sang máy chấm, không phải ở mô hình. Biết điều này trước khi tốn giờ GPU.
Đã chạy trên máy local: precision 1,0; 99,85% ảnh IoU ≥ 0,5; Grounding@0,5 = 0,967.</p>""")
    A(io_block(["<code>derived/regions_{split}_annotation.json</code>, <code>anatomy.json</code>"],
               ["<code>outputs/decision_{split}_oracle.jsonl</code> (cùng định dạng bước 5; pointer đặt 0,95 lên vùng đích)",
                "Bảng VinDr của dòng oracle trong <code>reports/</code>"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.inference.oracle_decisions</code> → <code>inference.pipeline --generator template</code> → '
      '<code>eval.vindr_tables</code></p></div>')

    # ---------------------------------------------------------------- step 5
    ptr = DEMO["pointer"]
    A(step_head(5, "student", "Giai đoạn 1 — Decision branch", "mô hình nhỏ đọc ảnh, các vùng và câu hỏi, rồi ra mọi quyết định: "
                "loại câu hỏi, bệnh, Yes/No, bên, số lượng, và vùng làm bằng chứng (pointer)."))
    A(f"""<p><b>Vì sao:</b> đáp án do nhánh này chốt (Answer Lock). Generator ở bước 8 chỉ được giải thích, không được đổi đáp án.</p>
{arch_svg()}
<div class="figs"><div style="flex:1;min-width:300px"><div class="ph">Đầu ra cho câu đang theo <span class="demo">MINH HOẠ</span></div>
{hbars(ptr, [r.id for r in fr] + ["NO_SUPPORT"], colors=[C["ok"] if r.id in tgt else C["mute"] for r in fr] + [C["bad"]])}
<p style="font-size:8.3pt;margin:2px 0">pointer π dồn vào R02 · P(yes) = {vn(DEMO['yes'], 2)} · P(Pleural thickening) = {vn(DEMO['finding'], 2)} · bên: bilateral</p></div>
<div style="flex:1;min-width:300px"><div class="ph">Một dòng <code>decision_test.jsonl</code> (định dạng)</div>
<pre>{{"sample_id": …, "image_id": …,
 "region_ids": ["R01", "R02", …],
 "question_type": "Where", "qtype_probs": [6],
 "finding_probs": {{"Pleural thickening": …, …14 lớp}},
 "yes_prob": …, "side_probs": {{left, right, bilateral}},
 "count_probs": [5], "relevance": [Mf], "pointer": [Mf+1]}}</pre></div></div>
<h4>Loss giai đoạn 1</h4>
<p><code>rel</code> (vùng nào liên quan) · <code>align</code> (InfoNCE câu hỏi ↔ vùng) · <code>qtype</code> · <code>finding</code> · <code>yes_no</code> ·
<code>side</code> · <code>count</code> · <code>pointer</code> (−log tổng π trên vùng đích; câu âm → NO_SUPPORT).</p>
<h4>Trustworthy khi train (mỗi cái có hệ số λ riêng, mặc định 0 = tắt)</h4>
{trust_loss_svg()}
<p>C1 và C3 cần <b>cặp câu</b>: với xác suất <code>consistency.pair_p</code>, mỗi mẫu kèm một mẫu “bạn” cùng câu gốc. Bạn là bản T1/T2
(<code>pair_kind</code> = para/qtype, cùng ảnh, dùng lại token vùng) hoặc bản T5 (mismatch, ảnh khác, chạy đầy đủ).
<code>predict --dump-attention</code> xuất ma trận attention để vẽ hình; <code>--flip</code> và <code>--no-class-emb</code> dùng cho bộ test trust.</p>""")
    A(io_block(["Ảnh PNG (3×H×W, giá trị 0–1; cạnh dài 1024 khi USE_DICOM)", "<code>regions_train.json</code> (lúc test: <code>regions_{split}.json</code>)",
                "<code>labels_train.jsonl</code>, <code>negatives.jsonl</code>, <code>augment_train.jsonl</code>",
                "<code>outputs/detector/detector.pt</code> (backbone, đóng băng)", "<code>configs/decision.yaml</code> hoặc <code>decision_trust.yaml</code>"],
               ["<code>outputs/decision/decision_stage1.pt</code>, <code>checkpoint-s1-{epoch}.pt</code>, <code>vocab.json</code>, <code>train_log_stage1.jsonl</code>",
                "<code>outputs/decision_{val,test}.jsonl</code>", "<code>reports/thresholds.json</code>: finding, yes, absence (chọn trên tune)"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.models.decision_branch train --config configs/decision.yaml --stage 1 --resume auto</code> → '
      '<code>… predict --split val|test</code> → <code>python -m evidencekd.inference.pipeline --tune</code></p></div>')

    # ---------------------------------------------------------------- step 6
    lp = DEMO["teacher_logp"]
    rel = [max(0.0, lp["orig"] - lp[r.id]) for r in fr]
    pit = softmax(rel + [0.0], DEMO["tau"])
    masked = "".join(xr(rec.image_id, rec.width, rec.height, [{"xyxy": xyxy(r.box), "mask": True}], size=104,
                        title=f"che {r.id}", caption=f"log p {vn(lp[r.id], 2)} · sụt {vn(rel[k], 2)}")
                     for k, r in enumerate(fr))
    from evidencekd.kd.kd_r import control_boxes, kd_r_signals
    thorax = next((r.box for r in rs.anatomy_regions if r.id == "A_thorax"), None)
    ctrl = {r.id: control_boxes(r.box, avoid=[q.box for q in fr], area=thorax, width=rec.width, height=rec.height, k=2,
                                seed=f"{s.sample_id}:{r.id}") for r in fr}
    sig = kd_r_signals(lp["orig"], [lp[r.id] for r in fr], [[DEMO["control_logp"][r.id]] for r in fr],
                       r_null=0.0, tau=DEMO["tau"])
    big = max(fr, key=lambda r: r.box.area)
    t0 = rs.by_id(tgt[0])
    ctrl_fig = "".join([
        xr(rec.image_id, rec.width, rec.height,
           [{"xyxy": xyxy(r.box), "color": C["ok"] if r.id in tgt else C["teacher"], "tag": r.id, "w": 1.8} for r in fr]
           + [{"xyxy": xyxy(b), "color": C["ok"] if r.id in tgt else C["teacher"], "dash": "3 2", "w": 1.2}
              for r in fr for b, _ in ctrl[r.id]],
           size=150, title="Vùng (liền) và vùng đối chứng (đứt)",
           caption="Tính thật bằng <code>control_boxes</code>: cùng cỡ, trong lồng ngực, không chồng hộp bệnh nào."),
        xr(rec.image_id, rec.width, rec.height, [{"xyxy": xyxy(t0.box), "mask": True}], size=104, title=f"che {t0.id}",
           caption=f"sụt {vn(lp['orig'] - lp[t0.id], 2)}"),
        xr(rec.image_id, rec.width, rec.height, [{"xyxy": xyxy(ctrl[t0.id][0][0]), "mask": True}], size=104,
           title=f"che đối chứng {t0.id}", caption=f"sụt {vn(lp['orig'] - DEMO['control_logp'][t0.id], 2)}"),
        xr(rec.image_id, rec.width, rec.height, [{"xyxy": xyxy(big.box), "mask": True}], size=104, title=f"che {big.id} (to nhất)",
           caption=f"sụt {vn(lp['orig'] - lp[big.id], 2)}"),
        xr(rec.image_id, rec.width, rec.height, [{"xyxy": xyxy(ctrl[big.id][0][0]), "mask": True}], size=104,
           title=f"che đối chứng {big.id}", caption=f"sụt {vn(lp['orig'] - DEMO['control_logp'][big.id], 2)}")])
    A(step_head(6, "teacher", "Teacher MedGemma — tạo KD-R và KD-C",
                "MedGemma 4B-it (base của adapter VinDr; notebook từ chối bản 1.5) + adapter LoRA của VinDr (nạp qua chính code suy luận của VinDr) tạo hai loại “bài giảng” cho student. "
                "Chạy theo shard, có ngân sách thời gian, phiên sau chạy tiếp."))
    A(f"""<h4>6a. KD-R: che từng vùng, xem teacher mất tự tin bao nhiêu <span class="demo">SỐ MINH HOẠ</span></h4>
<p>Với mỗi câu train, tính log-xác suất teacher gán cho đáp án đúng <code>a*</code> trên ảnh gốc và trên ảnh <b>tô đen từng vùng</b>.
Độ sụt r<sub>i</sub> = max(0, log p<sub>gốc</sub> − log p<sub>che i</sub>). Sụt âm bị cắt về 0. Rồi π<sup>T</sup> = softmax([r, r<sub>∅</sub>]/τ),
với ô null r<sub>∅</sub> = 0. Teacher cũng sinh câu trả lời tự do để biết nó trả lời đúng hay sai.</p>
<div class="figs">{xr(rec.image_id, rec.width, rec.height, [], size=104, title="ảnh gốc", caption=f"log p {vn(lp['orig'], 2)}")}{masked}</div>
<div class="figs"><div><div class="ph">π<sup>T</sup>: phân bố teacher</div>
{hbars(pit, [r.id for r in fr] + ["r∅"], colors=[C["teacher"]] * len(fr) + [C["mute"]])}</div>
<div style="flex:1;min-width:260px;font-size:8.5pt"><p>Che <code>R02</code> (vùng đích) làm teacher mất tự tin nhiều nhất, nên π<sup>T</sup> dồn vào R02.
Phần đặt lên R03 (cũng là Pleural thickening nhưng không phải vùng đích) là <b>tri thức thêm</b> mà KD-R truyền cho student.</p>
<p>Mặc định chạy trên nửa số ảnh train (<code>KD_R_SUBSET = 0.5</code>), tối đa 8 vùng mỗi câu.</p></div></div>
<h4>6b. KD-R che có đối chứng: trừ phần sụt do chính ô đen <span class="demo">SỐ MINH HOẠ</span></h4>
<p><b>Vấn đề:</b> MedGemma chưa từng thấy X-quang có ô đen, nên có thể kém tự tin chỉ vì ảnh có ô lạ, dù vùng bị che chẳng chứa gì.
Phần sụt này lớn dần theo kích thước vùng. <b>Cách sửa:</b> với mỗi vùng i, che thêm K = <code>kd_r.control_k</code> (mặc định 2) vùng đối chứng
cùng cỡ ở chỗ không có bệnh, rồi lấy r<sub>i</sub> = max(0, sụt<sub>i</sub> − trung bình sụt đối chứng). Hai lần che cùng chịu nhiễu “ảnh có ô lạ”,
nên trừ đi thì nhiễu triệt tiêu. Teacher chạy <b>một lần</b>, cache giữ cả hai tín hiệu: <code>pi_t</code> (che thường) và <code>pi_t_matched</code>.</p>
<div class="figs">{ctrl_fig}</div>
<div class="figs"><div><div class="ph">π<sup>T</sup> che thường</div>
{hbars(sig["pi_t"], [r.id for r in fr] + ["r∅"], colors=[C["teacher"]] * len(fr) + [C["mute"]], width=260, vmax=1.0)}</div>
<div><div class="ph">π<sup>T</sup> che có đối chứng</div>
{hbars(sig["pi_t_matched"], [r.id for r in fr] + ["r∅"], colors=[C["teacher"]] * len(fr) + [C["mute"]], width=260, vmax=1.0)}</div>
<div style="flex:1;min-width:200px;font-size:8.4pt"><p>Vùng đối chứng được chọn ngẫu nhiên nhưng cố định theo <code>sample_id:region_id</code>,
nên chạy lại vẫn ra đúng vùng đó. Không tìm được chỗ trống thì lấy chỗ chồng ít nhất và ghi tỉ lệ chồng vào <code>control_overlap</code>.</p>
<p>Chi phí: số lần chạy teacher ở KD-R tăng khoảng (1 + K) lần. <code>KD_R_CONTROL_K = 0</code> trên Kaggle để tắt.</p></div></div>
<p>Trong ví dụ, che vùng to {big.id} làm teacher sụt {vn(lp['orig'] - lp[big.id], 2)}, nhưng che một ô <b>cùng cỡ ở chỗ không có bệnh</b>
cũng sụt {vn(lp['orig'] - DEMO['control_logp'][big.id], 2)}: phần lớn độ sụt là do ô đen. Che thường cho {big.id}
{vn(sig['pi_t'][fr.index(big)], 2)} khối lượng, che có đối chứng chỉ còn {vn(sig['pi_t_matched'][fr.index(big)], 2)}.
<b>Cần lưu ý:</b> trừ đối chứng làm mọi r<sub>i</sub> nhỏ lại, nên phân bố phẳng hơn, gần ô null hơn. Khối lượng trên vùng đích có thể giảm,
và ít mẫu qua cổng m ≥ δ hơn. Bảng 2×2 ở bước 11 sẽ đo xem tổng thể có tốt hơn không.</p>
<h4>6c. KD-C: lời giải thích của teacher, lọc từng mệnh đề</h4>
<p>Teacher nhận câu hỏi, đáp án mẫu và bảng dữ kiện, sinh 3 đoạn giải thích. Repo tách thành mệnh đề theo ngữ pháp
<code>&lt;obs facts=…&gt; … [Rxx] &lt;/obs&gt;</code>; verifier luật chỉ giữ mệnh đề <i>supported</i>. Bảng dữ kiện của câu đang theo (tính thật):</p>
<pre>{e(x['facts'])}</pre>""")
    A(io_block(["MedGemma 4B-it (Kaggle Models, <code>google/medgemma-4b-it</code>) + adapter VinDr", "câu train, <code>derived/regions_train.json</code>",
                "<code>configs/teacher.yaml</code>"],
               ["<code>cache/kd_r/shard-XXXX.jsonl</code>: sample_id, region_ids, a_star, logp_original, logp_masked[n], relevance[n], pi_t[n+1], "
                "teacher_answer, teacher_correct, confidence_raw; khi có đối chứng thêm logp_control[n][K], control_drop[n], "
                "relevance_matched[n], pi_t_matched[n+1], control_overlap[n]",
                "<code>cache/kd_c/shard-XXXX.jsonl</code>: question, answer, facts, region_ids, raw_rationales[3], kept, n_kept_observations",
                "<code>cache/kd_c/report-XXXX.json</code>: tỉ lệ giữ, lý do bỏ"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.teacher.kd_r_targets --config configs/teacher.yaml --shard i --n-shards N</code>, '
      'tương tự cho <code>kd_c_targets</code> · Công tắc: <code>RUN_TEACHER</code>, <code>TEACHER_BUDGET_MIN</code>, <code>KD_R_SUBSET</code>, '
      '<code>KD_R_CONTROL_K</code></p></div>')

    # ---------------------------------------------------------------- step 7
    A(step_head(7, "student", "Giai đoạn 2 — KD-R và faithfulness", "train tiếp decision branch từ checkpoint giai đoạn 1, "
                "thêm hai loss: học theo π<sup>T</sup> của teacher (chỉ trên mẫu qua cổng) và faithfulness."))
    A(f"""<h4>7a. Cổng chọn mẫu</h4>{gate_svg(None)}
<p>Nhiệt độ T được fit trên cache để độ tin cậy của teacher được hiệu chỉnh; ECE trước/sau ghi vào <code>reports/kd_r_gate.json</code>.
Cổng tính <b>riêng cho từng tín hiệu</b>, vì khối lượng trên vùng đích khác nhau: che thường ghi <code>mass, weight, gate_reason</code>,
che có đối chứng ghi <code>mass_matched, weight_matched, gate_reason_matched</code>.</p>
<h4>7b. Kiểm tra độ nhạy (điều kiện để dùng KD-R), cho từng tín hiệu</h4>
<p>Teacher phải thật sự phản ứng khi che vùng đích (khoảng tin cậy 95% của độ sụt &gt; 0) <b>và</b> đặt hơn 5% khối lượng ra ngoài vùng đích.
Tín hiệu nào không đạt thì bị bỏ. <code>reports/kd_r_sensitivity.json</code> còn ghi <code>control_drop_target</code>: mức sụt khi <b>chỉ che vùng
đối chứng</b>, tức là đo thẳng phần nhiễu do ô che. Đặt cạnh <code>mean_drop_target</code>, con số này cho thấy nhiễu chiếm bao nhiêu.</p>
<h4>7c. Hai loss mới</h4>
<ul><li><b>KD-R</b>: KL(π<sup>T</sup> ‖ π<sup>student</sup>), nhân trọng số cổng w. Chỉ áp lên mẫu có <code>region_ids</code> trong cache khớp với vùng của mẫu.</li>
<li><b>Faithfulness</b>: che <i>token</i> của từng vùng trong evidence encoder, đo logit của bệnh được hỏi sụt bao nhiêu → π<sup>cf</sup>;
kéo pointer về π<sup>cf</sup>. Ý nghĩa: vùng pointer chỉ phải là vùng mô hình thật sự dựa vào.</li></ul>
<p>Giai đoạn 2 chọn tín hiệu bằng <code>kd_r.signal: occlusion | matched</code>. Notebook chạy <b>cả hai</b> khi cả hai qua kiểm tra:
hệ thống chính dùng che thường (<code>outputs/decision/</code>), bản che có đối chứng ở <code>outputs/decision_kdrm/</code> (tag <code>kdrm</code>).
Song song chạy dòng đối chứng <b>“Không KD”</b>: cùng lịch, cùng faithfulness, chỉ bỏ KD-R. Ba dòng này cùng vào Bảng E và Bảng 4–6.</p>""")
    A(io_block(["<code>decision_stage1.pt</code>, <code>vocab.json</code> (dùng lại, không dựng lại)", "<code>cache/kd_r/*.jsonl</code>"],
               ["<code>cache/kd_r</code>: mỗi dòng thêm confidence, mass, weight, gate_reason (+ *_matched)",
                "<code>reports/kd_r_sensitivity.json</code>: n, mean_drop_target, ci95, sensitive, control_drop_target, matched{…}",
                "<code>reports/kd_r_gate.json</code>: n, passed, teacher_wrong, mass_below_delta, temperature, ece_raw, ece_calibrated, retention",
                "<code>outputs/decision/decision_stage2.pt</code>, <code>decision_{val,test}.jsonl</code>, <code>thresholds.json</code>",
                "<code>outputs/decision_kdrm/</code> + <code>decision_*_kdrm.jsonl</code> (che có đối chứng)",
                "<code>outputs/decision_nokd/</code> + <code>decision_*_nokd.jsonl</code> (Không KD)"]))
    A('<p class="cmd">Lệnh: <code>kd_r_targets --gate</code> → <code>kd_r_targets --sensitivity</code> [--signal matched] (mã thoát 1 = không nhạy) → '
      '<code>decision_branch train --stage 2 --init decision_stage1.pt</code></p></div>')

    # ---------------------------------------------------------------- step 8
    def status(c):
        col = C["ok"] if c.status == "supported" else C["bad"]
        return f'<b style="color:{col}">{e(c.status)}</b>'
    rows8 = [[f"<code>{e(', '.join(c.fact_ids))}</code>", e(c.text), f"<code>{e(' '.join(c.evidence_ids))}</code>", status(c)]
             for c in [c for c in x["claims"] if c.is_observation][3:6] + x["wrong"]]
    A(step_head(8, "explain", "Giai đoạn 3 — Verifier và Generator", "train bộ kiểm tra mệnh đề (verifier) và mô hình sinh lời giải thích (generator)."))
    A(f"""<ul><li><b>Verifier luật</b> (<code>verifier_rules.py</code>): supported khi mọi thuộc tính câu nêu ra khớp dữ kiện được trích; contradicted khi mâu thuẫn;
insufficient khi nêu điều không dữ kiện nào phủ. Dùng để <b>lọc</b> KD-C.</li>
<li><b>Verifier học</b> (<code>verifier.py</code>): phân loại 3 trạng thái trên chuỗi <code>claim: … [SEP] cited: … [SEP] facts: …</code>,
train với mẫu âm tổng hợp (đổi bệnh, đảo bên, đổi số). Dùng để <b>chấm</b>, để bộ lọc không tự chấm chính mình.</li>
<li><b>Generator S</b>: flan-T5-base. Lúc giải mã chỉ được viết mã vùng hợp lệ, và không được đóng <code>&lt;/obs&gt;</code> khi chưa trích vùng.</li>
<li><b>Generator L</b>: MedGemma + LoRA mới (không dùng adapter của teacher), cùng input + ảnh. Đây là mốc trần Proposed-L.</li></ul>
<div class="ph">Input của generator S cho câu đang theo (chuỗi thật, từ <code>build_input</code>)</div><pre>{e(x['gen_in'])}</pre>
<div class="ph">Mệnh đề và trạng thái do verifier luật gán (chạy thật; ba dòng cuối là câu cố ý viết sai)</div>""")
    A(table(["facts", "Mệnh đề", "trích", "verifier"], rows8))
    A(io_block(["<code>cache/kd_c/*.jsonl</code> (mệnh đề đã lọc)", "Thư mục flan-T5-base (offline)", "<code>configs/generator.yaml</code>"],
               ["<code>outputs/verifier/verifier.pt</code>, <code>vocab.json</code>", "<code>outputs/generator_s/final/</code> (+ <code>meta.json</code>)",
                "<code>outputs/generator_l/</code> (adapter LoRA, khi chạy L)"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.models.verifier train</code> · <code>python -m evidencekd.models.generator_s train --targets kd_c</code>. '
      'Thiếu KD-C hoặc flan-T5 thì bỏ qua; generator mẫu câu (B9) luôn có sẵn.</p></div>')

    # ---------------------------------------------------------------- step 9
    A(step_head(9, "eval", "Baseline MedGemma", "chạy MedGemma <b>pretrained</b> và <b>B4</b> (MedGemma + adapter VinDr) trên chính split test này."))
    A("<p><b>Vì sao:</b> mọi dòng của bảng phải chấm trên cùng tập ảnh, không chép số từ paper.</p>")
    A(io_block(["MedGemma (± adapter), <code>configs/teacher.yaml</code>", "split test"],
               ["<code>reports/preds_test_{pretrained,b4}.jsonl</code>: sample_id, question, prediction (câu trả lời thô), gt_finding, gt_location"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.eval.medgemma_baseline --split test --tag b4</code> · Công tắc: <code>RUN_BASELINES</code></p></div>')

    # ---------------------------------------------------------------- step 10
    ans_box = [{"xyxy": xyxy(rs.by_id(tgt[0]).box), "color": C["ok"], "tag": "hộp trả lời", "w": 2.2}]
    A(step_head(10, "eval", "Suy luận và chấm", "chạy student trên từng câu val/test (vùng lấy từ detector), rồi chấm mọi bảng."))
    flow10 = ["Quyết định: loại câu, bệnh được hỏi, có/không theo ngưỡng đã tune.", "Dựng bảng dữ kiện từ vùng + giải phẫu + head.",
              "Khoá đáp án (Answer Lock).", "Chọn vùng bằng chứng theo pointer (hoặc NO_SUPPORT).",
              "Generator sinh mệnh đề → bắt buộc trích vùng → verifier gán trạng thái.", "Cầu nối: dựng chuỗi cho máy chấm VinDr."]
    A(f"""<div class="figs">{xr(rec.image_id, rec.width, rec.height, ans_box, size=190, title="Đầu ra trên ảnh")}
<div style="flex:1;min-width:320px"><ol style="margin:2px 0 6px 18px;font-size:8.7pt">{''.join(f'<li>{t}</li>' for t in flow10)}</ol>
<div class="ph">Chuỗi gửi máy chấm VinDr (dựng thật từ dữ kiện của câu đang theo)</div><pre>{e(x['bridge'])}</pre>
<p style="font-size:8.3pt">Không có vùng phù hợp thì <b>không phát &lt;loc&gt;</b>, không bao giờ bịa hộp. Các generator: B8 (mẫu câu đơn giản),
B9 (mẫu câu đầy đủ), S, L.</p></div></div>""")
    A(table(["Bảng", "Đo gì", "Module"], [
        ["4–6 (VinDr)", "Đúng như paper VinDr chấm, thêm cột đúng + hộp theo từng câu", "<code>eval/vindr_tables.py</code>"],
        ["A", "Yes/No F1, macro-F1 bệnh, độ chính xác bên, MAE số lượng", "<code>eval/tables_spec.py</code>"],
        ["B", "Grounding@0,5, mIoU, đúng đáp án và đúng hộp", "<code>eval/tables_spec.py</code>"],
        ["C", "Supported-claim precision, citation P/R, độ phủ, tỉ lệ mâu thuẫn, độ gọn", "<code>eval/tables_spec.py</code>"],
        ["E", "Ablation chưng cất: KD-R che thường / che có đối chứng / không chọn lọc / chỉ c / chỉ m / cổng ngẫu nhiên / Không KD", "notebook mục 6"],
        ["F", "ECE, latency; che vùng được trích có đổi đáp án nhiều hơn 4 đối chứng không", "<code>eval/faithfulness.py</code>"],
    ]))
    A(io_block(["<code>outputs/decision_{split}.jsonl</code>, <code>derived/regions_{split}.json</code>, <code>anatomy.json</code>, <code>background.json</code>",
                "<code>reports/thresholds.json</code>", "generator (B8/B9/S/L), verifier"],
               ["<code>outputs/pipeline_{split}_{gen}.jsonl</code>: answer, finding, scores, regions, facts, pointer{region_ids, null_probability, status}, "
                "claims[{type, text, fact_ids, evidence_ids, status}], answer_box, bridge, latency_s",
                "<code>reports/preds_{split}_{gen}.jsonl</code> → <code>eval_*.json</code> (Bảng 4–6)",
                "<code>reports/spec_*.json</code> (Bảng A–C, F), <code>reports/faithfulness_{split}.json</code>"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.inference.pipeline --split test --generator s</code> → '
      '<code>eval.vindr_tables</code>, <code>eval.tables_spec</code>, <code>eval.faithfulness</code></p></div>')

    # ---------------------------------------------------------------- step 11
    tr = d["trust"]
    ts, trec = tr["tsample"], tr["trec"]
    n_row = tr["n"]
    nimg = d["images"][n_row["image_id"]] if n_row else None
    tbox = [{"xyxy": ts.bbox_fixed_orig, "color": C["ok"], "w": 2}] if ts.bbox_fixed_orig else []
    xq = [r["question"] for rows_ in list(tr["x"].values())[:2] for r in rows_]
    cnt = tr["counts"]
    A(step_head(11, "trust", "Trustworthy — bộ test P/X/N/F và bảng ablation",
                "đo xem câu hỏi, ảnh, hộp và đáp án của student có khớp nhau không, và mỗi kỹ thuật trustworthy giúp được bao nhiêu."))
    A(f"""<p><b>Vì sao:</b> các bảng cũ chấm từng câu riêng lẻ, nên không thấy lỗi kiểu “hỏi Is there thì Yes, hỏi Where lại chỉ vùng bệnh khác”,
hay “vẫn trả lời Yes dù ảnh không có bệnh”. Bộ test dựng từ split test thành file riêng, không đụng vào test gốc
(trên dữ liệu hiện có: P {vnint(cnt.get('P', 0))} · X {vnint(cnt.get('X', 0))} · N {vnint(cnt.get('N', 0))} · F {vnint(cnt.get('F', 0))} dòng).</p>
<h4>Ví dụ thật từ split test</h4>
<div class="figs">{xr(trec.image_id, trec.width, trec.height, tbox, size=140, title="Ảnh test (P, X)")}
{xr(trec.image_id, trec.width, trec.height, tbox, size=140, flip=True, title="F: cùng ảnh, lật")}
{xr(nimg.image_id, nimg.width, nimg.height, [], size=140, title="N: ảnh không có bệnh") if nimg else ""}
<div style="flex:1;min-width:200px;font-size:8.4pt">
<p><b>P</b> (câu gốc + 3 câu viết lại bằng mẫu <i>heldout</i>):<br>{'<br>'.join(e(r['question']) for r in tr['p'])}</p>
<p><b>X</b> (mỗi bệnh có trên ảnh hỏi 3 kiểu, thêm 1 câu What):<br>{'<br>'.join(e(q) for q in xq)}<br>…</p>
<p><b>N</b>: <i>{e(ts.question)}</i> trên ảnh không có {e(ts.gt_finding)}, nên phải trả lời No.</p></div></div>""")
    A(table(["Chỉ số", "Đo gì", "Tốt khi"], [
        ["Acc-P", "Độ chính xác trên P (Where còn phải chỉ đúng vùng, IoU ≥ 0,3)", "cao"],
        ["Cons-P", "% nhóm P mà mọi câu cùng đáp án, cùng vùng", "cao"],
        ["Cons-X", "% cặp (ảnh, bệnh) mà Is_there, đầu ra bệnh, pointer của Where và câu What đồng ý", "cao"],
        ["Blind rate", "% câu N vẫn trả lời Yes hoặc vẫn chỉ vào một vùng", "thấp"],
        ["Box–answer agree", "% câu dương mà vùng được chỉ đúng nhãn bệnh và IoU ≥ 0,3", "cao"],
        ["Flip-equiv", "% câu F mà bên trả lời đổi đúng chiều khi lật", "cao"],
        ["Shortcut gap", "Acc-P khi che nhãn vùng lúc test (<code>--no-class-emb</code>) trừ Acc-P thường", "gần 0"],
    ]))
    A("<p>Chỉ số tính trên <b>đầu ra thô</b> của decision branch (<code>decision_trust*.jsonl</code>), không qua pipeline, vì pipeline lọc hộp theo "
      "tên bệnh trong câu hỏi và sẽ làm các chỉ số đẹp một cách máy móc.</p>")
    ab = d["abl"]
    techs = list(ab.TECHNIQUES)
    grid = [[f"<b>{v}</b>"] + [("●" if t in on else "") for t in techs] for v, on in ab.VARIANTS.items()]
    A("<h4>Bảng ablation: 15 dòng giai đoạn 1 (lấy thẳng từ <code>eval/ablation.py</code>)</h4>")
    A(table(["Dòng"] + techs, grid, cls=' class="c"'))
    kd = {n: (ab.EXTRA[n], ab.kd_r_signal(n)) for n in ab.EXTRA}
    cell = lambda base, sig: next(f"<b>{n}</b>" for n, v in kd.items() if v == (base, sig))
    A("<h4>Thêm 4 dòng KD-R: bảng 2×2 (giai đoạn 2, tiếp từ checkpoint của dòng gốc)</h4>")
    A(table(["", "Che thường (occlusion)", "Che có đối chứng (matched)"], [
        ["<b>Tách riêng</b>: tiếp từ <i>base</i>, chỉ đổi tín hiệu KD-R", cell("base", "occlusion"), cell("base", "matched")],
        ["<b>Kết hợp</b>: tiếp từ <i>full</i>, đủ T1–T5, C1–C3, AT1–AT2", cell("full", "occlusion"), cell("full", "matched")],
    ]))
    A("<p>So cột phải với cột trái trả lời câu hỏi: <b>che có đối chứng có làm tốt hơn không</b>, khi đứng riêng và khi kết hợp. "
      "Notebook chỉ chạy dòng của tín hiệu đã qua kiểm tra độ nhạy.</p>")
    A(f"""<p>Mọi dòng train giai đoạn 1, cùng seed, <b>cùng số bước tối ưu</b>, mỗi dòng tự tune ngưỡng. +C1 kèm T1 và +C3 kèm T5 vì cần cặp câu;
ở full-aug, C1 và C3 vẫn bật nhưng không có cặp nên không tác dụng. Mỗi dòng chạy {len(ab.STEPS)} bước: <code>{' → '.join(ab.STEPS)}</code>.
Mỗi bước xong để lại file đánh dấu; gần hết giờ phiên thì dừng (mã 124), phiên sau chạy tiếp.</p>""")
    A(io_block(["split test + <code>images.json</code>", "checkpoint của từng dòng; <code>regions_test.json</code>; <code>thresholds.json</code> của dòng đó"],
               ["<code>derived/trust_test.jsonl</code>, <code>trust_flip.jsonl</code>: group, variant, expect_yes, asked, gt_boxes",
                "<code>reports/trust_test_&lt;tag&gt;.json</code>: acc_p, cons_p, cons_x, blind_rate, box_answer_agree, flip_equiv (mỗi cái {value, n})",
                "<code>reports/ablation/&lt;dòng&gt;.json</code>, <code>reports/ablation_table.md</code>"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.eval.trust build|score</code> · <code>python -m evidencekd.eval.ablation run --variant full</code> · '
      '<code>… ablation table</code> · Công tắc: <code>RUN_ABLATION</code>, <code>ABLATION_STEPS</code>, <code>ABLATION_VARIANTS</code></p></div>')

    # ---------------------------------------------------------------- step 12
    A(step_head(12, "explain", "Phục vụ một ảnh", "<code>serve.py</code> nhận ảnh + câu hỏi qua HTTP, chạy detector → vùng → decision → pipeline, rồi trả JSON."))
    A("<p>Cùng giao diện với server của VinDr nên UI React của VinDr dùng được ngay. <code>--mock</code> chạy không cần torch.</p>")
    A(io_block(["<code>POST /api/predict</code> với <code>{sample_id}</code> hoặc <code>{image_b64, width, height, question}</code>",
                "checkpoint detector, decision, generator S, verifier, thresholds"],
               ["JSON: answer, prediction (chuỗi cầu nối), pred_boxes, gt_boxes, best_iou, latency_s",
                "<code>evidence</code>: regions, facts, pointer, claims, scores, warnings"]))
    A('<p class="cmd">Lệnh: <code>python -m evidencekd.serve --detector … --decision … --port 8000</code></p></div>')

    # ---------------------------------------------------------------- kaggle
    A('<h2 class="pb">4. Chạy trên Kaggle</h2>')
    A("""<p><b>Chuẩn bị trên máy local</b> (không cần torch): <code>python scripts/build_data.py</code>, <code>python scripts/fetch_weights.py</code>,
<code>python scripts/make_kaggle_bundle.py --part code</code> (và <code>images</code>, <code>weights</code>, <code>anatomy</code> nếu chưa có),
<code>python scripts/make_notebooks.py</code>.</p>
<p><b>Trên Kaggle:</b> import <code>notebooks/kaggle_full_pipeline.ipynb</code>; Add Input gồm zip code, ảnh, trọng số COCO, anatomy, MedGemma, adapter,
flan-T5 (và <code>evidencekd-full.zip</code> của phiên trước nếu chạy tiếp); chọn GPU; Run all. Kaggle chạy offline.</p>""")
    A(table(["Mục notebook", "Bước", "Làm gì"], [
        ["0–1", "—", "Setup, config cho mọi giai đoạn, khôi phục output phiên trước"], ["2", "2", "Detector, dòng B7"],
        ["3", "3, 4", "Vùng, giải phẫu, mẫu âm, nhãn, tăng cường; self-test oracle"], ["4", "5", "Decision branch GĐ1, dự đoán, chọn ngưỡng"],
        ["5", "6", "Teacher: KD-R (che thường + có đối chứng), KD-C"], ["6", "7", "Cổng và kiểm tra độ nhạy cho từng tín hiệu; GĐ2 che thường, che có đối chứng, Không KD"],
        ["7", "8", "Verifier học, generator S"], ["8", "9", "Baseline MedGemma pretrained, B4"],
        ["9", "10", "Suy luận Proposed-S, chấm mọi bảng"], ["10", "11", "Bộ test trust, ablation 15 dòng + 4 dòng KD-R"],
        ["11", "—", "Lưu <code>evidencekd-full.zip</code> để phiên sau chạy tiếp"],
    ]))
    A(table(["Biến", "Mặc định", "Ý nghĩa"], [
        ["<code>SESSION_LIMIT_MIN</code>", "690", "Dừng ở 11 giờ 30 để ô lưu luôn chạy được"],
        ["<code>SMOKE</code>", "None", "Ví dụ 64: chạy thử cả chuỗi trên vài mẫu"],
        ["<code>USE_DICOM</code>", "True", "Ảnh PNG 1024 px từ DICOM, đúng ảnh baseline VinDr; False = bộ 224 px cũ"],
        ["<code>RUN_TEACHER</code> / <code>KD_R_SUBSET</code> / <code>TEACHER_BUDGET_MIN</code>", "True / 0.5 / 420", "Teacher và ngân sách của nó"],
        ["<code>KD_R_CONTROL_K</code>", "2", "Số vùng đối chứng mỗi vùng; 0 = chỉ che thường"],
        ["<code>RUN_BASELINES</code> / <code>RUN_NO_KD_CONTROL</code>", "True / True", "Baseline MedGemma, dòng Không KD"],
        ["<code>RUN_ABLATION</code> / <code>ABLATION_STEPS</code> / <code>ABLATION_VARIANTS</code>", "True / None / None",
         "Ablation 15 dòng + 4 dòng KD-R; None = số bước của 3 epoch trên tập gốc, mọi dòng"],
    ]))
    A("""<div class="info"><b>Lần đầu:</b> đặt <code>SMOKE = 64</code>, <code>RUN_ABLATION = True</code>, <code>ABLATION_VARIANTS = ["base", "full"]</code>
để kiểm tra cả chuỗi chạy thông, rồi mới chạy đầy đủ.</div>""")

    A("<h2>5. Những quyết định không được đảo lại</h2>")
    A(table(["Quyết định", "Vì sao"], [
        ["Phân bố KD-R có ô null r<sub>∅</sub>", "Khi không vùng nào quan trọng, chia thường sẽ chia cho 0; ô null cũng là chỗ của NO_SUPPORT."],
        ["Độ sụt âm bị cắt về 0", "Vùng che đi làm teacher tự tin hơn không phải bằng chứng cho đáp án."],
        ["Annotation chỉ dùng ở cổng KD-R", "Mục tiêu vẫn là cả phân bố của teacher; phần ngoài vùng đích chính là tri thức cần truyền."],
        ["<i>Insufficient</i> không bao giờ thành <i>supported</i>", "“Không biết” không phải “có”."],
        ["Vắng mặt cần cả không có hộp <b>và</b> điểm toàn ảnh thấp", "Không có hộp chỉ nghĩa là chưa ai khoanh."],
        ["Bên trái ảnh là phổi phải bệnh nhân", "Hình học thì đảo bên, đọc bên từ chữ thì không; hai chỗ tách riêng có chủ ý."],
        ["Detector không lật ảnh; T4 lật thì đổi nhãn bên theo", "Lật mà không đổi nhãn sẽ đảo mọi dữ kiện trái/phải."],
        ["Split theo ảnh, đúng split VinDr; ngưỡng chỉ chọn trên tune", "Chia theo câu sẽ rò rỉ; chọn ngưỡng trên test làm số đẹp giả."],
        ["Không bịa hộp khi detector im lặng", "Hộp bịa che lỗi định vị thành một hộp sai."],
        ["Tăng cường chỉ trên train; mẫu câu đo khác mẫu câu train", "Đo bằng câu đã thấy khi train thì số đẹp giả."],
    ]))
    A("""<h2>6. Tài liệu liên quan</h2><ul>
<li><code>docs/MATH.pdf</code>: mọi công thức code tính, kèm <code>file:line</code> (trustworthy ở §6.10, che có đối chứng ở §7.9).</li>
<li><code>docs/FLOW.pdf</code> / <code>FLOW.drawio</code>: sơ đồ một trang: chia split, tăng cường, train, chọn ngưỡng, đánh giá.</li>
<li><code>docs/PIPELINE_EXAMPLE.pdf</code>: một câu hỏi khác đi hết pipeline, có số minh hoạ chi tiết hơn.</li>
<li><code>docs/RELATED_WORK.pdf</code>: so sánh với các bài gần đây, lỗ hổng nghiên cứu.</li>
<li><code>docs/superpowers/specs/2026-12-09-trustworthy-consistency-design.md</code>: thiết kế phần trustworthy.</li></ul>
<p class="foot">Dựng lại: <code>python scripts/make_pipeline_full_pdf.py</code>. Hình dữ liệu tính bằng code của repo trên bản ghi thật;
số có nhãn MINH HOẠ là giả định, chưa đo.</p>""")
    return "".join(out)


def build_html() -> str:
    d = collect()
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>EvidenceKD-MedVQA — Pipeline chi tiết</title>'
            f"<style>{CSS}</style></head><body>{build_body(d)}</body></html>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "PIPELINE.pdf"))
    ap.add_argument("--keep-html", action="store_true")
    args = ap.parse_args(argv)
    html_path = os.path.splitext(args.out)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(build_html())
    url = "file:///" + os.path.abspath(html_path).replace(os.sep, "/")
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=20000",
                    f"--print-to-pdf={os.path.abspath(args.out)}", url], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not args.keep_html:
        os.remove(html_path)
    print(f"[pdf] wrote {args.out} ({os.path.getsize(args.out) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
