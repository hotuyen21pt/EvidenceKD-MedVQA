"""Draw the data flow of the repo: split, train augmentation, training, tuning, evaluation.

One layout, two outputs:
  docs/FLOW.drawio  open and edit in draw.io (app or app.diagrams.net)
  docs/FLOW.pdf     same picture, printed by headless Chrome/Edge

Colours say which split a box touches: green = TRAIN, yellow = TUNE (val minus
test), red = TEST, purple = teacher. Numbers come from the README/spec and the
trust build on the real test split (P 2468, X 3366, N 617, F 392).

    python scripts/make_flow_diagram.py [--out-dir docs] [--keep-html]
"""
from __future__ import annotations

import argparse
import html
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from make_pipeline_pdf import find_browser  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1800, 1060

STYLE = {  # fill, stroke
    "neutral": ("#dae8fc", "#6c8ebf"),
    "train": ("#d5e8d4", "#82b366"),
    "tune": ("#fff2cc", "#d6b656"),
    "test": ("#f8cecc", "#b85450"),
    "teacher": ("#e1d5e7", "#9673a6"),
    "note": ("#f5f5f5", "#666666"),
    "val": ("#eef4fb", "#6c8ebf"),
    "group": ("none", "#82b366"),
    "lane": ("#ffffff", "#333333"),
}

# (id, x, y, w, h, html text, style, extra) ; extra: "top" = label at top, "dash" = dashed border
LANES = [
    ("L1", 20, 20, 310, 1020, "1. Dữ liệu và chia split"),
    ("L2", 340, 20, 330, 1020, "2. Tăng cường dữ liệu (chỉ TRAIN)"),
    ("L3", 680, 20, 400, 1020, "3. Train (chỉ TRAIN)"),
    ("L4", 1090, 20, 260, 1020, "4. Chọn ngưỡng (TUNE)"),
    ("L5", 1360, 20, 420, 1020, "5. Đánh giá (TEST)"),
]

NODES = [
    # 1. data and split
    ("a0", 40, 80, 270, 70, "<b>VinDr-CXR-VQA</b><br>PNG 1024 px từ DICOM + câu hỏi + đáp án + box bác sĩ", "neutral", ""),
    ("a1", 40, 175, 270, 70, "<b>Chuẩn hoá dữ liệu</b><br>data/processed · split_manifest.json (hash của split)", "neutral", ""),
    ("a_train", 40, 280, 270, 90, "<b>TRAIN · 3.735 ảnh</b><br>train mọi model, tăng cường, chạy teacher", "train", ""),
    ("a_val", 40, 400, 270, 320, "<b>VAL · 659 ảnh</b>", "val", "top"),
    ("a_tune", 60, 450, 230, 100, "<b>TUNE = VAL ∖ TEST</b><br>359 ảnh<br>chỉ dùng để chọn ngưỡng", "tune", ""),
    ("a_test", 60, 580, 230, 120, "<b>TEST · 300 ảnh</b><br>(nằm trong VAL)<br>chỉ dùng để báo cáo kết quả", "test", ""),
    ("a_note", 40, 750, 270, 130,
     "<b>Quy tắc chống rò rỉ</b><br>• tăng cường chỉ làm trên train<br>• teacher chỉ chạy ảnh train "
     "(assert_held_out)<br>• ngưỡng không chọn trên test<br>• bộ trust là file riêng, không sửa test.jsonl", "note", ""),
    ("legend", 40, 900, 270, 120, "", "note", "legend"),
    # 2. augmentation
    ("b_head", 355, 80, 300, 60, "Mẫu mới có id <i>gốc#kỹthuậtk</i>, repair_method = aug_…<br>cùng seed → cùng kết quả", "note", ""),
    ("b_grp", 350, 150, 310, 500, "", "group", "dash"),
    ("t1", 360, 160, 290, 80, "<b>T1 · Diễn đạt lại câu hỏi</b><br>mẫu câu họ <i>train</i> (họ <i>heldout</i> để dành cho test)<br>tối đa 2,0 × số câu gốc", "train", ""),
    ("t2", 360, 255, 290, 80, "<b>T2 · Hỏi cùng bệnh bằng loại câu khác</b><br>Where / Is_there / Yes_No / Which / How_many<br>nhãn tính lại · ≤ 1,0 ×", "train", ""),
    ("t3", 360, 350, 290, 80, "<b>T3 · Hỏi về bệnh không có trên ảnh</b><br>đáp án No · pointer → NO_SUPPORT<br>≤ 1,0 ×", "train", ""),
    ("t5", 360, 445, 290, 80, "<b>T5 · Ghép câu với ảnh train không có bệnh</b><br>đáp án No · cặp đối chứng cho C3<br>≤ 0,5 ×", "train", ""),
    ("t4", 360, 540, 290, 85, "<b>T4 · Lật ảnh ngang lúc nạp batch</b><br>p = 0,5, chỉ khi train<br>trái ↔ phải, box lật theo", "train", ""),
    ("b_out", 355, 665, 300, 100, "<b>Đầu ra</b><br>derived/augment_train.jsonl<br>derived/labels_train.jsonl (nối thêm)<br>reports/augment_summary.json", "train", ""),
    ("b_vocab", 355, 785, 300, 60, "Vocab câu hỏi dựng <b>sau</b> khi đã thêm câu tăng cường", "train", ""),
    ("b_pair", 355, 870, 300, 90, "<b>Ghép cặp khi train</b> (pair_p)<br>T1/T2: cùng ảnh → C1, C2<br>T5: khác ảnh → C3", "train", ""),
    # 3. training
    ("c0", 700, 80, 350, 80, "<b>Giai đoạn 0 · Detector Faster R-CNN</b><br>train trên box train → detector.pt<br>(cũng là baseline B7)", "train", ""),
    ("c_reg", 700, 185, 350, 95, "<b>Dựng vùng</b> (build_regions)<br>train: box bác sĩ đã gộp → regions_train.json<br>val/test: box detector → regions_{split}.json<br>+ vùng giải phẫu A_* (phổi, tim)", "train", ""),
    ("c1", 700, 305, 350, 110, "<b>Giai đoạn 1 · Nhánh quyết định (student)</b><br>ảnh PNG + câu hỏi + vùng<br>→ yes/no, finding, side, count, pointer<br>+ C1–C3, AT1, AT2 khi bật · decision_stage1.pt", "train", ""),
    ("c_t", 700, 440, 350, 95, "<b>Teacher MedGemma 4B-it + adapter VinDr</b><br>KD-R: che từng vùng → π<sup>T</sup>; che thêm K=2 vùng đối chứng<br>cùng cỡ → π<sup>T</sup><sub>matched</sub> · KD-C: câu khẳng định", "teacher", ""),
    ("c_g", 700, 560, 350, 80, "<b>Cổng + kiểm tra độ nhạy, riêng từng tín hiệu</b><br>w = 1[teacher đúng] · 1[margin ≥ 0,5] · c (c hiệu chỉnh)<br>+ đo sụt khi chỉ che vùng đối chứng", "teacher", ""),
    ("c2", 700, 665, 350, 95, "<b>Giai đoạn 2 · Student + KD-R</b><br>loss gốc + w · KL(π<sup>T</sup> ‖ π<sup>S</sup>) + faithfulness<br>3 bản: che thường · che có đối chứng (kdrm) · Không KD", "train", ""),
    ("c3", 700, 785, 350, 90, "<b>Giai đoạn 3 · Verifier + Generator</b><br>verifier (luật + học) kiểm tra câu khẳng định<br>generator S (flan-T5) viết lời giải thích", "train", ""),
    # 4. tuning
    ("d1", 1110, 305, 220, 90, "<b>Dự đoán trên VAL</b><br>decision_val.jsonl", "tune", ""),
    ("d2", 1110, 425, 220, 110, "<b>pipeline --tune</b><br>chỉ trên 359 ảnh TUNE<br>chọn ngưỡng yes và pointer", "tune", ""),
    ("d3", 1110, 565, 220, 90, "<b>Ngưỡng đã chọn</b><br>mỗi dòng ablation tự tune lại", "tune", ""),
    # 5. evaluation
    ("e1", 1380, 80, 380, 100, "<b>Pipeline suy luận trên TEST</b><br>detector → vùng → nhánh quyết định (ngưỡng đã tune)<br>→ verifier → generator → pipeline_test.jsonl", "test", ""),
    ("e2", 1380, 205, 380, 75, "<b>Bảng 4–6 VinDr</b> (chấm từng câu)<br>F1 · Yes/No F1 · đúng + box", "test", ""),
    ("e3", 1380, 300, 380, 75, "<b>Bảng A–C, F</b><br>so sánh cấu hình · faithfulness (bỏ vùng được trích, đáp án có đổi?)", "test", ""),
    ("e_b", 1380, 395, 380, 70, "<b>Baseline</b><br>B7 (detector) · MedGemma pretrained · B4 (MedGemma fine-tune)", "test", ""),
    ("e4", 1380, 490, 380, 115, "<b>Bộ trust</b> (trust build, dựng từ TEST)<br>P · diễn đạt lại bằng mẫu câu heldout · 2.468<br>X · hỏi chéo loại về cùng bệnh · 3.366<br>N · ghép ảnh sai · 617 &nbsp;·&nbsp; F · lật ảnh · 392", "test", ""),
    ("e5", 1380, 630, 380, 110, "<b>Chỉ số trust</b><br>Acc-P · Cons-P · Cons-X<br>Blind rate (càng thấp càng tốt) · Box–answer agree<br>Flip-equiv · Shortcut gap (che nhãn vùng lúc test)", "test", ""),
    ("e6", 1380, 765, 380, 110, "<b>Ablation</b> · 15 dòng + 4 dòng KD-R (2×2)<br>{base, full} × {che thường, che có đối chứng}<br>mỗi dòng: train → tune → test → chấm → ablation_table.md", "test", ""),
]

# (src, dst, kind, label, waypoints) ; kind: "down" (bottom→top) or "right" (right→left)
EDGES = [
    ("a0", "a1", "down", "", None),
    ("a1", "a_train", "down", "", None),
    ("a_train", "a_val", "down", "", None),
    ("a_train", "b_grp", "right", "", None),
    ("b_grp", "b_out", "down", "", None),
    ("b_out", "b_vocab", "down", "", None),
    ("b_vocab", "b_pair", "down", "", None),
    ("b_out", "c1", "right", "", None),
    ("b_pair", "c2", "right", "C1–C3", None),
    ("c0", "c_reg", "down", "", None),
    ("c_reg", "c1", "down", "", None),
    ("c_t", "c_g", "down", "", None),
    ("c_g", "c2", "down", "", None),
    ("c1", "c2", "side", "khởi tạo", [(1065, 400), (1065, 712)]),
    ("c2", "c3", "down", "", None),
    ("c1", "d1", "right", "", None),
    ("d1", "d2", "down", "", None),
    ("d2", "d3", "down", "", None),
    ("d3", "e1", "side", "", [(1345, 610), (1345, 130)]),
    ("e1", "e2", "down", "", None),
    ("e2", "e3", "down", "", None),
    ("e4", "e5", "down", "", None),
    ("e5", "e6", "down", "", None),
]

LEGEND = [("train", "dùng TRAIN"), ("tune", "dùng TUNE (val ∖ test)"), ("test", "dùng TEST"), ("teacher", "teacher MedGemma")]


def node(nid):
    return next(n for n in NODES if n[0] == nid)


def legend_html() -> str:
    rows = "".join(f'<div style="display:flex;align-items:center;margin:3px 0"><span style="display:inline-block;width:22px;'
                   f'height:14px;background:{STYLE[k][0]};border:1px solid {STYLE[k][1]};margin-right:8px"></span>{t}</div>'
                   for k, t in LEGEND)
    return f"<b>Màu</b>{rows}"


def edge_points(src, dst, kind, wps):
    _, sx, sy, sw, sh, *_ = node(src)
    _, tx, ty, tw, th, *_ = node(dst)
    if kind == "down":
        x = sx + sw / 2 if abs((sx + sw / 2) - (tx + tw / 2)) > 1 else sx + sw / 2
        return [(sx + sw / 2, sy + sh), (x, (sy + sh + ty) / 2), (tx + tw / 2, (sy + sh + ty) / 2), (tx + tw / 2, ty)]
    if kind == "right":
        a, b = (sx + sw, sy + sh / 2), (tx, ty + th / 2)
        mx = (a[0] + b[0]) / 2
        return [a, (mx, a[1]), (mx, b[1]), b]
    a = (sx + sw, wps[0][1])
    end_x = tx + tw if wps[-1][0] > tx + tw else tx
    return [a, *wps, (end_x, wps[-1][1])]


# ---------------- draw.io ----------------
def drawio() -> str:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    esc = lambda s: html.escape(s, quote=True)  # noqa: E731
    for lid, x, y, w, h, title in LANES:
        cells.append(f'<mxCell id="{lid}" value="{esc("<b>" + title + "</b>")}" style="swimlane;html=1;startSize=36;'
                     f'fontSize=15;fillColor=#f0f0f0;strokeColor=#333333;swimlaneFillColor=#ffffff;" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for nid, x, y, w, h, text, st, extra in NODES:
        fill, stroke = STYLE[st]
        text = legend_html() if extra == "legend" else text
        style = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;fontSize=12;fillColor={fill};strokeColor={stroke};"
                 + ("verticalAlign=top;" if extra in ("top", "legend") else "")
                 + ("align=left;spacingLeft=10;" if extra == "legend" or nid == "a_note" else "")
                 + ("dashed=1;fillColor=none;" if extra == "dash" else ""))
        cells.append(f'<mxCell id="{nid}" value="{esc(text)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    cells.append('<mxCell id="grp_lbl" value="chỉ áp lên câu/ảnh TRAIN" style="text;html=1;fontSize=11;fontColor=#82b366;'
                 'fontStyle=2;" vertex="1" parent="1"><mxGeometry x="495" y="628" width="160" height="20" as="geometry"/></mxCell>')
    for i, (s, t, kind, label, wps) in enumerate(EDGES):
        pts = edge_points(s, t, kind, wps)
        if kind == "down":
            ports = "exitX=0.5;exitY=1;entryX=0.5;entryY=0;"
        elif kind == "right":
            ports = "exitX=1;exitY=0.5;entryX=0;entryY=0.5;"
        else:
            ports = ""
        arr = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in (wps or []))
        cells.append(f'<mxCell id="e{i}" value="{esc(label)}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;'
                     f'endArrow=block;endFill=1;strokeColor=#444444;fontSize=11;{ports}" edge="1" parent="1" '
                     f'source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">'
                     + (f'<Array as="points">{arr}</Array>' if arr else "") + '</mxGeometry></mxCell>')
        del pts
    return ('<mxfile host="evidencekd"><diagram name="EvidenceKD flow" id="flow">'
            f'<mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="10" page="1" pageWidth="{W}" pageHeight="{H}">'
            f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>\n')


# ---------------- PDF (SVG in HTML) ----------------
def svg() -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<defs><marker id="ar" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">'
           '<path d="M0,0 L10,4 L0,8 z" fill="#444"/></marker></defs>']
    for _, x, y, w, h, title in LANES:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fff" stroke="#333"/>'
                   f'<rect x="{x}" y="{y}" width="{w}" height="36" fill="#f0f0f0" stroke="#333"/>'
                   f'<text x="{x + w / 2}" y="{y + 24}" text-anchor="middle" font-weight="bold" font-size="15">{html.escape(title)}</text>')
    for nid, x, y, w, h, text, st, extra in NODES:
        fill, stroke = STYLE[st]
        dash = ' stroke-dasharray="6 4"' if extra == "dash" else ""
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"{dash}/>')
        if extra == "dash":
            continue
        body = legend_html() if extra == "legend" else text
        align = "left" if extra == "legend" or nid == "a_note" else "center"
        valign = "flex-start" if extra in ("top", "legend") else "center"
        out.append(f'<foreignObject x="{x + 6}" y="{y + 4}" width="{w - 12}" height="{h - 8}"><div xmlns="http://www.w3.org/1999/xhtml" '
                   f'style="height:100%;display:flex;flex-direction:column;justify-content:{valign};text-align:{align};'
                   f'font-size:12px;line-height:1.35"><div>{body}</div></div></foreignObject>')
    out.append('<text x="652" y="644" text-anchor="end" font-size="11" font-style="italic" fill="#82b366">chỉ áp lên câu/ảnh TRAIN</text>')
    for s, t, kind, label, wps in EDGES:
        pts = edge_points(s, t, kind, wps)
        d = "M" + " L".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        out.append(f'<path d="{d}" fill="none" stroke="#444" stroke-width="1.4" marker-end="url(#ar)"/>')
        if label:
            (x1, y1), (x2, y2) = pts[1], pts[2]
            out.append(f'<text x="{(x1 + x2) / 2 + 4}" y="{(y1 + y2) / 2 - 4}" font-size="11" fill="#444">{html.escape(label)}</text>')
    out.append("</svg>")
    return "".join(out)


def build_html() -> str:
    return (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><style>@page{{size:{W}px {H}px;margin:0}}'
            'html,body{margin:0;overflow:hidden;height:1060px}svg{display:block}body{font-family:"Segoe UI",Arial,sans-serif}</style></head>'
            f"<body>{svg()}</body></html>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=os.path.join(REPO, "docs"))
    ap.add_argument("--keep-html", action="store_true")
    args = ap.parse_args(argv)
    dio = os.path.join(args.out_dir, "FLOW.drawio")
    with open(dio, "w", encoding="utf-8") as f:
        f.write(drawio())
    pdf = os.path.abspath(os.path.join(args.out_dir, "FLOW.pdf"))
    html_path = os.path.splitext(pdf)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(build_html())
    url = "file:///" + html_path.replace(os.sep, "/")
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={pdf}", url], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not args.keep_html:
        os.remove(html_path)
    print(f"[flow] wrote {dio} and {pdf} ({os.path.getsize(pdf) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
