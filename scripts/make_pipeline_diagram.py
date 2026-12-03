"""Render docs/PIPELINE_DIAGRAM.pdf — the whole pipeline as 16:9 presentation slides.

The companion of PIPELINE_VISUAL.pdf: that document follows one question
through every number; this one is the picture to present — what runs, in which
lane (data, student, teacher, explanation), what is train-only, and where the
two contributions (KD-R, KD-C) enter. No data is read: every label here is a
module, a file or a formula of this repository.

    python scripts/make_pipeline_diagram.py [--out docs/PIPELINE_DIAGRAM.pdf] [--keep-html]

Printed by headless Chrome/Edge like make_pipeline_pdf.py.
"""
from __future__ import annotations

import argparse
import html
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from make_pipeline_pdf import find_browser  # noqa: E402

C = {
    "data": "#475569", "student": "#0b6bcb", "teacher": "#7c3aed", "explain": "#047857",
    "label": "#ea580c", "ink": "#1f2933", "mute": "#64748b", "rule": "#cbd5e1",
}
TINT = {
    "#475569": "#f1f5f9", "#0b6bcb": "#eaf3fd", "#7c3aed": "#f3effe", "#047857": "#e9f7f1",
    "#ea580c": "#fff3eb", "#1f2933": "#f8fafc",
}


def e(s) -> str:
    return html.escape(str(s), quote=False)


# ------------------------------------------------------------------ svg kit
def markers() -> str:
    out = ["<defs>"]
    for name, col in C.items():
        out.append(f'<marker id="a-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                   f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
    out.append("</defs>")
    return "".join(out)


def node(x, y, w, h, title, lines, kind, *, mono=False, title_size=15, badge=None, line_size=13.0, step=17.5) -> str:
    col = C[kind]
    p = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{TINT[col]}" stroke="{col}" stroke-width="1.6"/>',
         f'<text x="{x + 12}" y="{y + 10 + title_size}" font-size="{title_size}" font-weight="700" fill="{col}">{e(title)}</text>']
    if badge:
        bw = len(badge) * 6.6 + 12
        p.append(f'<rect x="{x + w - bw - 8}" y="{y + 9}" width="{bw}" height="17" rx="8.5" fill="{col}"/>'
                 f'<text x="{x + w - bw / 2 - 8}" y="{y + 21.5}" font-size="10.5" font-weight="700" fill="#fff" '
                 f'text-anchor="middle">{e(badge)}</text>')
    fam = ' font-family="Cascadia Mono, Consolas, monospace"' if mono else ""
    for i, ln in enumerate(lines):
        p.append(f'<text x="{x + 12}" y="{y + 22 + title_size + step + i * step}" font-size="{line_size - (0.8 if mono else 0)}" fill="#334155"{fam}>{e(ln)}</text>')
    return "".join(p)


def arrow(pts, kind, *, dash=False, label=None, at=None, anchor="start", lcol=None) -> str:
    col = C[kind]
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    da = ' stroke-dasharray="6 4"' if dash else ""
    s = f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.8"{da} marker-end="url(#a-{kind})"/>'
    if label:
        lx, ly = at
        s += (f'<text x="{lx}" y="{ly}" font-size="11.5" font-weight="600" fill="{lcol or col}" '
              f'text-anchor="{anchor}" paint-order="stroke" stroke="#fff" stroke-width="4">{e(label)}</text>')
    return s


def lane(y0, y1, text, kind, fill) -> str:
    return (f'<rect x="0" y="{y0}" width="1600" height="{y1 - y0}" rx="12" fill="{fill}"/>'
            f'<text x="14" y="{y0 + 16}" font-size="11.5" font-weight="800" letter-spacing="1.2" fill="{C[kind]}">{e(text)}</text>')


# ------------------------------------------------------------------ slide 2: the whole pipeline
COLS = [20 + i * 262 for i in range(6)]
W = 230


def cx(i):
    return COLS[i] + W / 2


def overview_svg() -> str:
    p = [f'<svg viewBox="0 0 1600 822" width="1240" height="637" font-family="Segoe UI, Noto Sans, sans-serif">', markers()]
    # lanes
    p.append(lane(0, 170, "① DỮ LIỆU & TIỀN XỬ LÝ — chạy một lần", "data", "#f8fafc"))
    p.append(lane(184, 452, "② NHÁNH QUYẾT ĐỊNH (STUDENT) — train + suy luận", "student", "#f5f9fe"))
    p.append(lane(466, 628, "③ TEACHER MEDGEMMA — offline, chỉ lúc train", "teacher", "#faf8ff"))
    p.append(lane(646, 822, "④ GIẢI THÍCH CÓ TRÍCH DẪN — train + suy luận", "explain", "#f5fbf8"))

    # ① data
    y, h = 30, 124
    p.append(node(COLS[0], y, W, h, "VinDr-CXR-VQA", ["4.394 ảnh · ~17,6k câu hỏi", "3 bác sĩ vẽ hộp mỗi ảnh", "chia theo ảnh: 3.735 train", "/ 659 val (test 300 ⊂ val)"], "data"))
    p.append(node(COLS[1], y, W, h, "Gộp hộp bác sĩ", ["cùng lớp, IoU ≥ 0,3 → gộp", "IoU < 0,3 → vùng riêng", "xếp: số bác sĩ ↓, diện tích ↓", "→ R01 … R08"], "data"))
    p.append(node(COLS[2], y, W, h, "Giải phẫu (đóng băng)", ["PSPNet · torchxrayvision", "phổi trái, phổi phải, tim", "A_thorax = hộp bao chung", "A_heart · A_lung_left/right"], "data"))
    p.append(node(COLS[3], y, W, h, "Mẫu âm tổng hợp", ["câu hỏi “No” trên ảnh", "không có lớp được hỏi", "negatives.jsonl"], "data"))
    p.append(node(COLS[4], y, W, h, "Nhãn hình học", ["bên, số lượng tính từ HỘP", "(không parse câu trả lời)", "G = vùng cùng lớp có", "IoU ≥ 0,5 với hộp giám sát"], "data"))
    p.append(node(COLS[5], y, W, h, "Self-test oracle", ["thay head bằng annotation,", "chạy hết pipeline + scorer", "F1 0,997 · IoU≥0,5: 99,85 %", "→ cầu nối đúng"], "data", badge="KIỂM TRA"))
    for i in range(5):
        p.append(arrow([(COLS[i] + W, y + h / 2), (COLS[i + 1] - 2, y + h / 2)], "data"))

    # ② student
    y2, h2 = 214, 222
    p.append(node(COLS[0], y2, W, h2, "Detector — GĐ 0", ["Faster R-CNN", "ResNet-50 + FPN", "init COCO, train trên", "15k ảnh VinDr-CXR", "(loại toàn bộ val/test)", "", "lúc suy luận: hộp", "detector thay hộp bác sĩ"], "student", badge="GĐ 0"))
    p.append(node(COLS[1], y2, W, h2, "Mã hoá vùng", ["backbone FPN (đóng băng)", "ROIAlign 7×7 trên hộp", "và hộp mở rộng ×1,5", "+ embedding loại, lớp,", "toạ độ → token [256]", "", "token: IMG, R01…R08,", "A_thorax, A_heart, A_lung"], "student"))
    p.append(node(COLS[2], y2, W, h2, "Fusion câu hỏi ↔ vùng", ["text encoder câu hỏi", "(≤ 32 token, d = 256)", "cross-attention 2 chiều", "× 2 lớp, 8 head", "", "câu hỏi chọn vùng", "nó quan tâm"], "student"))
    p.append(node(COLS[3], y2, W, h2, "Evidence encoder", ["2 Transformer block", "trên token vùng", "+ token câu hỏi", "", "→ biểu diễn vùng h_i"], "student"))
    p.append(node(COLS[4], y2, W, h2, "Các head", ["loại câu hỏi · Yes/No", "finding 14 lớp · bên · đếm", "relevance ρ̂ (sigmoid/vùng)", "pointer π^S + NO_SUPPORT", "", "GĐ 1: L_rel + L_align + L_ans", "GĐ 2: + L_pointer", "       + λ·KD-R + λ·faith"], "student", badge="GĐ 1–2"))
    p.append(node(COLS[5], y2, W, h2, "Đáp án khoá", ["decide(): đáp án, finding,", "điểm số do head sinh", "", "ANSWER LOCK:", "generator không sửa được", "", "hộp <loc> = vùng pointer", "đầu tiên cùng lớp"], "student"))
    for i in range(5):
        p.append(arrow([(COLS[i] + W, y2 + 60), (COLS[i + 1] - 2, y2 + 60)], "student"))

    # ① → ②
    p.append(arrow([(cx(0), y + h), (cx(0), y2 - 2)], "data", label="ảnh + câu hỏi", at=(cx(0) + 6, 182)))
    p.append(arrow([(cx(1), y + h), (cx(1), y2 - 2)], "data", label="vùng R (train)", at=(cx(1) - 8, 182), anchor="end"))
    p.append(arrow([(cx(2), y + h), (cx(2), 176), (COLS[1] + W - 40, 176), (COLS[1] + W - 40, y2 - 2)], "data"))
    p.append(arrow([(cx(4), y + h), (cx(4), y2 - 2)], "label", dash=True, label="nhãn + G (chỉ train)", at=(cx(4) + 6, 182)))
    # faithfulness self-loop note
    p.append(f'<text x="{COLS[4] + 12}" y="{y2 + h2 - 10}" font-size="10.5" fill="{C["student"]}" font-style="italic">'
             f'faith: bỏ token vùng → π^cf của chính student</text>')

    # ③ teacher
    y3, h3 = 498, 112
    p.append(node(COLS[0], y3, W, h3, "MedGemma 1.5-4B-it", ["+ LoRA VinDr, đóng băng", "chạy offline, chia shard", "→ ghi cache ra đĩa"], "teacher"))
    p.append(node(COLS[1], y3, W, h3, "KD-C: rationale", ["teacher nhận bảng fact", "(từ annotation) + đáp án", "→ 3 rationale / câu"], "teacher"))
    p.append(node(COLS[2], y3, W, h3, "Lọc mức mệnh đề", ["khớp fact · trích đúng vùng", "· verifier: supported", "→ giữ từng mệnh đề đạt"], "teacher", badge="C1"))
    p.append(node(COLS[3], y3, W, h3, "KD-R: che từng vùng", ["r_i = max(0, log p − log p\\i)", "π^T = softmax([r, r∅] / τ_T)"], "teacher", mono=False))
    p.append(node(COLS[4], y3, W, h3, "Cổng KD-R", ["w = 1[đúng]·1[m ≥ δ]·c", "c = exp(log p / T), T fit", "+ kiểm tra độ nhạy (§8)"], "teacher", badge="C1"))
    p.append(node(COLS[5], y3, W, h3, "Cache trên đĩa", ["cache/kd_r · cache/kd_c", "train không nạp MedGemma", "suy luận KHÔNG gọi VLM"], "teacher"))
    p.append(arrow([(COLS[0] + W, y3 + 56), (COLS[1] - 2, y3 + 56)], "teacher"))
    p.append(arrow([(COLS[1] + W, y3 + 56), (COLS[2] - 2, y3 + 56)], "teacher"))
    p.append(arrow([(cx(0), y3), (cx(0), 489), (cx(3), 489), (cx(3), y3 - 2)], "teacher"))
    p.append(arrow([(COLS[3] + W, y3 + 56), (COLS[4] - 2, y3 + 56)], "teacher"))
    p.append(arrow([(COLS[4] + W, y3 + 56), (COLS[5] - 2, y3 + 56)], "teacher"))
    # ③ → ② KD-R into the pointer
    p.append(arrow([(cx(4), y3), (cx(4), y2 + h2 + 2)], "teacher", dash=True, label="π^T, w → L_KD-R (GĐ 2)", at=(cx(4) + 6, 461)))

    # ④ explanation
    y4, h4 = 676, 136
    p.append(node(COLS[0], y4, W, h4, "Bảng dữ kiện", ["hình học, không qua LLM", "presence · side · zone", "count · extent · absence", "co-occurrence · CTR (PA)", "nguồn: vùng ① + giải phẫu ①"], "explain"))
    p.append(node(COLS[1], y4, W, h4, "Chọn dữ kiện", ["fact của finding được hỏi", "+ fact của vùng pointer", "→ F_sel, mỗi fact kèm", "mã vùng dẫn chứng"], "explain"))
    p.append(node(COLS[2], y4, W, h4, "Generator S", ["flan-T5-base, học KD-C", "giải mã ràng buộc:", "<obs facts=F7> … [R01]", "chỉ trích vùng của fact"], "explain", badge="C2"))
    p.append(node(COLS[3], y4, W, h4, "Verifier", ["supported / contradicted", "/ insufficient", "mẫu âm: đổi finding,", "đổi bên, tráo vùng, che"], "explain", badge="C2"))
    ow = COLS[5] + W - COLS[4]
    p.append(node(COLS[4], y4, ow, h4, "Kết quả nộp scorer", ["“Pulmonary fibrosis is seen bilaterally.", " <loc_820_626_916_651>.", " Reasoning: Pulmonary fibrosis is present. …”", "→ Bảng 4–6 (VinDr) · Bảng A–F (spec)"], "explain", mono=True))
    for i in range(4):
        p.append(arrow([(COLS[i] + W, y4 + 60), (COLS[i + 1] - 2, y4 + 60)], "explain"))
    # ② → ④ bus: locked answer + pointer regions + present findings
    p.append(arrow([(COLS[5] + W, y2 + 150), (1588, y2 + 150), (1588, 637), (cx(1), 637), (cx(1), y4 - 2)], "student",
                   label="đáp án khoá + vùng pointer + finding có mặt", at=(1060, 633), anchor="middle"))
    # ③ → ④ KD-C targets
    p.append(arrow([(cx(2), y3 + h3), (cx(2), y4 - 2)], "teacher", dash=True, label="mệnh đề đạt → L_KD-C (GĐ 3)",
                   at=(cx(2) + 6, 659)))
    p.append("</svg>")
    return "".join(p)


# ------------------------------------------------------------------ slide 4: inference only
def inference_svg() -> str:
    p = [f'<svg viewBox="0 0 1600 330" width="1240" height="256" font-family="Segoe UI, Noto Sans, sans-serif">', markers()]
    steps = [
        ("Ảnh + câu hỏi", ["PNG 224 px", "câu hỏi tiếng Anh"], "data"),
        ("Detector", ["hộp 14 lớp", "score ≥ 0,3, NMS"], "student"),
        ("Vùng + giải phẫu", ["R01…R08 (detector)", "+ A_thorax, tim, phổi"], "student"),
        ("Nhánh quyết định", ["head → đáp án khoá", "ngưỡng: thresholds.json"], "student"),
        ("Fact + pointer", ["bảng fact hình học", "chọn vùng bằng chứng"], "explain"),
        ("Generator S", ["mệnh đề <obs>", "trích mã vùng"], "explain"),
        ("Verifier", ["giữ mệnh đề", "supported"], "explain"),
    ]
    w, gap, y, hh = 196, 34, 20, 150
    for i, (t, ls, k) in enumerate(steps):
        x = 10 + i * (w + gap)
        p.append(node(x, y, w, hh, t, ls, k, title_size=19, line_size=16.5, step=23))
        if i:
            p.append(arrow([(x - gap, y + hh / 2), (x - 2, y + hh / 2)], k))
    p.append(f'<rect x="10" y="200" width="1586" height="112" rx="10" fill="#f8fafc" stroke="{C["ink"]}" stroke-width="1.2"/>')
    p.append(f'<text x="28" y="240" font-size="19" font-family="Cascadia Mono, Consolas, monospace" fill="{C["ink"]}">'
             f'"Pulmonary fibrosis is seen bilaterally. &lt;loc_820_626_916_651&gt;. Reasoning: Pulmonary fibrosis is present. The finding is bilateral. …"</text>')
    p.append(f'<text x="28" y="282" font-size="15.5" fill="{C["mute"]}">chuỗi nộp: đáp án do nhánh quyết định sinh (khoá) · hộp &lt;loc&gt; norm1000 từ vùng pointer · '
             f'lời giải thích chỉ gồm mệnh đề có fact và mã vùng — không có hộp thì không phát &lt;loc&gt;, không bịa</text>')
    p.append("</svg>")
    return "".join(p)


# ------------------------------------------------------------------ slides
def slides() -> list[str]:
    s = []
    s.append(f"""
<section class="slide title">
  <div class="kicker">EvidenceKD-MedThink v4.1 · VinDr-CXR-VQA</div>
  <h1>Chưng cất bằng chứng chọn lọc<br>cho hỏi đáp X-quang ngực có giải thích</h1>
  <p class="claim">Một student nhỏ <strong>không gọi VLM khi suy luận</strong> vẫn trả lời, định vị và giải thích
  bằng những mệnh đề <strong>có trích mã vùng và được kiểm chứng</strong>.</p>
  <div class="cards3">
    <div class="card c-teacher"><div class="ch">C1 · Chưng cất chọn lọc</div>
      <p><b>KD-R</b> — che từng vùng, đo teacher mất tự tin → phân phối vùng bằng chứng, qua cổng lọc.</p>
      <p><b>KD-C</b> — rationale của teacher lọc ở <em>mức mệnh đề</em>.</p></div>
    <div class="card c-explain"><div class="ch">C2 · Giải thích có ràng buộc</div>
      <p><b>Answer Lock</b> — đáp án do nhánh quyết định sinh, generator không sửa.</p>
      <p>Mỗi mệnh đề <b>bắt buộc trích vùng</b>, qua <b>verifier</b>; faithfulness đo bằng can thiệp lên vùng.</p></div>
    <div class="card c-student"><div class="ch">Ba câu hỏi nghiên cứu</div>
      <p>RQ1 · Tách quyết định khỏi diễn giải có giảm mệnh đề không được hỗ trợ?</p>
      <p>RQ2 · KD chọn lọc có hơn KD thường / ngẫu nhiên?</p>
      <p>RQ3 · Student S giữ được bao nhiêu so với L, rẻ hơn bao nhiêu?</p></div>
  </div>
</section>""")

    s.append(f"""
<section class="slide">
  <div class="head"><h2>Toàn bộ pipeline</h2>
    <div class="legend">
      <span><i style="background:{C['data']}"></i>dữ liệu</span>
      <span><i style="background:{C['student']}"></i>student</span>
      <span><i style="background:{C['teacher']}"></i>teacher (offline)</span>
      <span><i style="background:{C['explain']}"></i>giải thích</span>
      <span><i class="dash" style="border-color:{C['teacher']}"></i>chỉ lúc train</span>
    </div></div>
  {overview_svg()}
</section>""")

    stages = [
        ("GĐ 0", "student", "Detector", "Faster R-CNN ResNet-50+FPN trên 15k ảnh VinDr-CXR (loại val/test)", "L_det", "detector.pt · detections_{val,test}.json"),
        ("Dẫn xuất", "data", "Vùng · giải phẫu · nhãn", "gộp hộp, PSPNet, nhãn hình học, mẫu âm; self-test oracle", "—", "derived/regions_*.json · anatomy.json · labels_train.jsonl"),
        ("GĐ 1", "student", "Nhánh quyết định", "fusion, evidence encoder, answer heads, relevance", "L_rel + L_align + λ_a·L_answer", "decision_stage1.pt · thresholds.json (tune = val∖test)"),
        ("Teacher", "teacher", "MedGemma offline", "KD-R: che vùng → π^T; cổng w (c hiệu chỉnh, kiểm tra §8). KD-C: rationale → lọc mệnh đề", "— (đóng băng)", "cache/kd_r · cache/kd_c · kd_r_gate.json"),
        ("GĐ 2", "student", "Pointer + KD-R", "init từ GĐ 1; thêm pointer, KD-R, faithfulness. Đối chứng Không KD: cùng lịch, λ_KD-R = 0", "+ λ_p·L_pointer + λ_k·L_KD-R + λ_f·KL(π^cf‖π^S)", "decision_stage2.pt · decision_nokd/"),
        ("GĐ 3", "explain", "Verifier + generator S", "nhánh quyết định đóng băng; verifier từ cache KD-C; flan-T5 học mệnh đề đạt", "L_verify · L_KD-C", "verifier.pt · generator_s/final"),
    ]
    cards = "".join(
        f'<div class="stage" style="--c:{C[k]};--t:{TINT[C[k]]}"><div class="tag">{e(t)}</div><div class="sh">{e(n)}</div>'
        f'<div class="lbl">Học</div><p>{e(what)}</p><div class="lbl">Loss</div><p class="mono">{e(loss)}</p>'
        f'<div class="lbl">Ra</div><p class="mono small">{e(out)}</p></div>'
        for t, k, n, what, loss, out in stages)
    s.append(f"""
<section class="slide">
  <div class="head"><h2>Huấn luyện theo giai đoạn</h2>
    <div class="sub">đúng thứ tự cell của <span class="mono">notebooks/kaggle_full_pipeline.ipynb</span> · mỗi giai đoạn tự bỏ qua khi output đã có</div></div>
  <div class="stages">{cards}</div>
  <div class="note">Annotation chỉ dùng lúc train: hộp bác sĩ → vùng, nhãn G (IoU ≥ 0,5) cho relevance/pointer/alignment, và cổng KD-R.
  Ngưỡng chọn trên <span class="mono">tune</span> = val ∖ test (359 ảnh); test không bao giờ dùng để chọn gì.</div>
</section>""")

    s.append(f"""
<section class="slide">
  <div class="head"><h2>Suy luận — không gọi VLM</h2>
    <div class="sub">Proposed-S: mã hoá → detector + giải phẫu → đáp án → bảng dữ kiện → pointer → generator → verifier</div></div>
  {inference_svg()}
  <div class="cards2">
    <div class="card c-data"><div class="ch">Chấm theo VinDr (Bảng 4–6)</div>
      <p>4 · theo ảnh, 14 lớp: câu trả lời nêu lớp nào · 5 · hộp vs hộp thô, IoU ≥ 0,3 · 6 · ảnh có IoU tốt nhất ≥ 0,5</p></div>
    <div class="card c-student"><div class="ch">Chấm theo spec (Bảng A–F)</div>
      <p>A VQA · B Grounding@0,5, <b>answer &amp; grounding</b> · C supported-claim precision, citation P/R ·
      E ablation chưng cất · F faithfulness: che vùng được trích có đổi đáp án hơn bốn đối chứng?</p></div>
  </div>
  <div class="note">So sánh cùng split: B4 (MedGemma + adapter VinDr, sinh một lượt) và MedGemma pretrained chạy trên chính split này;
  B7 = chọn hộp theo tên finding trong câu hỏi, không điều kiện hoá câu hỏi.</div>
</section>""")

    s.append(f"""
<section class="slide">
  <div class="head"><h2>Hai đóng góp chưng cất và cách kiểm chứng</h2></div>
  <div class="cards2 tall">
    <div class="card c-teacher"><div class="ch">KD-R — relevance phản thực trên vùng</div>
      <ol>
        <li>Teacher thấy ảnh + câu hỏi; tô đen <b>từng vùng</b> R01…R08 trên PNG 224 px.</li>
        <li><span class="mono">r_i = max(0, log p_T(a*|I) − log p_T(a*|I\\i))</span> — vùng làm teacher mất tự tin nhiều nhất mang bằng chứng.</li>
        <li><span class="mono">π^T = softmax([r_1..r_M, r∅] / τ_T)</span> — r∅, τ_T phải báo cáo kèm mọi kết quả.</li>
        <li>Cổng <span class="mono">w = 1[teacher đúng] · 1[m ≥ δ] · c</span>; <span class="mono">c = exp(log p / T)</span>, T fit trên cache (ECE trước/sau).</li>
        <li><span class="mono">L_KD-R = Σ w·KL(π^T ‖ π^S) / Σ w</span> kéo pointer của student. Khối lượng trên vùng <em>không phải đích</em> là tri thức được truyền.</li>
      </ol></div>
    <div class="card c-teacher"><div class="ch">KD-C — rationale lọc ở mức mệnh đề</div>
      <ol>
        <li>Teacher nhận bảng fact (từ annotation) + đáp án khoá, viết 3 rationale.</li>
        <li>Mỗi mệnh đề quan sát phải: <b>khớp một fact</b> · <b>trích đúng vùng của fact</b> · <b>verifier = supported</b>.</li>
        <li>Ba chế độ, cùng student và lịch: <span class="mono">none</span> (không lọc) · <span class="mono">sample</span> (một mệnh đề hỏng bỏ cả rationale) · <span class="mono">claim</span> (đề xuất).</li>
        <li><span class="mono">L_KD-C = −Σ_c∈pass Σ_t log p_S(y_c,t | …)</span> cho generator S.</li>
      </ol></div>
  </div>
  <div class="cards3">
    <div class="card c-label"><div class="ch">Điểm dừng §8 — trước KD-R</div>
      <p>Che vùng đích phải làm teacher sụt tin (CI95 &gt; 0) và khối lượng ngoài đích khác 0. Không đạt → bỏ KD-R, C1 chỉ còn KD-C.</p></div>
    <div class="card c-label"><div class="ch">Đối chứng Bảng E</div>
      <p><b>Không KD</b> cùng lịch GĐ 2 (λ_KD-R = 0) · KD-R không chọn lọc · chọn ngẫu nhiên cùng tỉ lệ · chỉ theo c · chỉ theo m.</p></div>
    <div class="card c-label"><div class="ch">Thành công nghĩa là</div>
      <p>KD-R chọn lọc vượt mọi dòng đối chứng về answer &amp; grounding; S giữ phần lớn supported-claim precision của L với latency thấp hơn nhiều.</p></div>
  </div>
</section>""")
    return s


CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Segoe UI","Noto Sans",system-ui,sans-serif; color: #1f2933;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; background: #fff; }
.slide { width: 1280px; height: 720px; padding: 26px 20px 18px; position: relative; overflow: hidden;
         break-after: page; display: flex; flex-direction: column; gap: 14px; }
.slide:last-child { break-after: auto; }
.head { display: flex; align-items: baseline; justify-content: space-between; gap: 20px;
        border-bottom: 3px solid #0b6bcb; padding: 0 8px 6px; }
h2 { margin: 0; font-size: 26px; color: #0b6bcb; letter-spacing: -.3px; }
.sub { color: #64748b; font-size: 14px; }
.legend { display: flex; gap: 16px; font-size: 13px; color: #475569; }
.legend i { display: inline-block; width: 14px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.legend i.dash { background: none; border-top: 2.5px dashed; height: 0; width: 18px; border-radius: 0; vertical-align: 3px; }
.mono { font-family: "Cascadia Mono", Consolas, monospace; font-size: .92em; }
.small { font-size: 12px !important; }
.title { justify-content: center; padding: 60px 70px; background: linear-gradient(135deg, #f5f9fe 0%, #ffffff 55%, #faf8ff 100%); }
.title .kicker { font-size: 15px; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; color: #0b6bcb; }
.title h1 { font-size: 44px; line-height: 1.18; margin: 10px 0 14px; letter-spacing: -.8px; }
.title .claim { font-size: 21px; color: #334155; max-width: 1000px; margin: 0 0 26px; line-height: 1.45; }
.cards3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.cards2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.card { border-radius: 12px; padding: 14px 18px; border: 1.6px solid var(--c); background: var(--t); font-size: 17px; line-height: 1.5; }
.card p { margin: 6px 0; }
.card ol { margin: 6px 0 0; padding-left: 20px; }
.card li { margin: 5px 0; }
.ch { font-weight: 800; color: var(--c); font-size: 19px; margin-bottom: 6px; }
.c-teacher { --c: #7c3aed; --t: #f3effe; } .c-explain { --c: #047857; --t: #e9f7f1; }
.c-student { --c: #0b6bcb; --t: #eaf3fd; } .c-data { --c: #475569; --t: #f1f5f9; }
.c-label { --c: #ea580c; --t: #fff3eb; }
.tall .card { font-size: 16.5px; }
.title .card { font-size: 15px; } .title .ch { font-size: 17px; }
.stages { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; flex: 1; }
.stage { border-top: 6px solid var(--c); background: var(--t); border-radius: 10px; padding: 14px 14px; font-size: 16px; line-height: 1.45; }
.stage .tag { display: inline-block; background: var(--c); color: #fff; font-weight: 800; font-size: 12px; padding: 2px 9px; border-radius: 10px; }
.stage .sh { font-weight: 800; font-size: 20px; color: var(--c); margin: 6px 0 6px; }
.stage .lbl { font-size: 12px; font-weight: 800; letter-spacing: 1px; text-transform: uppercase; color: #64748b; margin-top: 8px; }
.stage p { margin: 3px 0; } .stage p.mono { font-size: 14px; } .stage p.small { font-size: 13px !important; }
.note { background: #f1f5f9; border-left: 4px solid #94a3b8; padding: 10px 14px; font-size: 15.5px; color: #475569; border-radius: 4px; }
svg { display: block; margin: 0 auto; }
"""


def build_html() -> str:
    return ('<!doctype html><html lang="vi"><head><meta charset="utf-8">'
            '<title>EvidenceKD-MedVQA — sơ đồ pipeline</title>'
            f'<style>{CSS}</style></head><body>{"".join(slides())}</body></html>')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "PIPELINE_DIAGRAM.pdf"))
    ap.add_argument("--keep-html", action="store_true")
    args = ap.parse_args()
    doc = build_html()
    html_path = os.path.splitext(args.out)[0] + ".html"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(html_path, "w", encoding="utf-8").write(doc)
    browser = find_browser()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={args.out}", "file:///" + html_path.replace("\\", "/")],
                   check=False, capture_output=True)
    if not args.keep_html and os.path.exists(html_path):
        os.remove(html_path)
    if not os.path.exists(args.out):
        raise SystemExit(f"[diagram] {browser} produced no file")
    print(f"[diagram] wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
