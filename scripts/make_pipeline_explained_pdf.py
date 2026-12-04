"""Render docs/PIPELINE_EXPLAINED.pdf — PIPELINE_VISUAL rewritten to be understood.

Same question, same data, same illustrative network outputs as
``make_pipeline_pdf.py`` (it is imported, nothing is re-typed by hand), but the
prose follows a plain-language contract: every component is introduced as
what it is / what it is for / how it works / an example / why it is needed;
every term is explained the first time it appears; every formula is said in
words before it is written; measured values and illustrative values are kept
apart; and where the original document and the current code disagree, the
disagreement is stated instead of silently picking one.

    python scripts/make_pipeline_explained_pdf.py [--no-xray] [--keep-html]
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_pipeline_pdf as m  # noqa: E402

e, vn, I, PAL = m.e, m.vn, m.ILLUSTRATIVE, m.PAL


def card(title: str, rows: list[tuple[str, str]]) -> str:
    """One component, in the fixed order of the explanation contract."""
    body = "".join(f'<div class="q"><span class="qk">{e(k)}</span><div class="qv">{v}</div></div>' for k, v in rows)
    return f'<div class="card"><div class="card-h">{title}</div>{body}</div>'


def build_body(d) -> str:
    rec, s, regions = d["rec"], d["sample"], d["regions"]
    iid, fr = rec.image_id, d["finding_regions"]
    r01, gt = d["r01"], s.gt_box

    # --- the same illustrative arithmetic as PIPELINE_VISUAL -----------------
    rel = [m.sigmoid(x) for x in I["relevance_logits"]]
    pl = I["pointer_logits"] + [I["pointer_null"]]
    pi_s = m.softmax(pl)
    lp = I["teacher_logp"]
    r_vec = [max(0.0, lp["orig"] - lp[f"R0{i}"]) for i in (1, 2, 3, 4)] + [0.0]
    pi_t1, pi_t2 = m.softmax(r_vec, 1.0), m.softmax(r_vec, 0.2)
    T = I["conf_temperature"]
    conf_raw, conf = math.exp(lp["orig"]), math.exp(lp["orig"] / T)
    kl = sum(p * math.log(p / q) for p, q in zip(pi_t2, pi_s))
    full = I["faith_logit_full"]
    drops = [max(0.0, math.log(m.sigmoid(full)) - math.log(m.sigmoid(I["faith_logit_drop"][f"R0{i}"])))
             for i in (1, 2, 3, 4)] + [0.0]
    pi_cf = m.softmax(drops)
    kl_f = sum(p * math.log(p / q) for p, q in zip(pi_cf, pi_s))
    rids = [r.id for r in fr] + ["∅"]
    real_anat = d["anat_source"] != "fallback"
    L = d["labels"]
    col4 = [PAL["fused"]] + [PAL["accent"]] * 3 + [PAL["mute"]]

    raw_boxes = [{"box": b, "color": m.CLASS_COLOR.get(b.class_name, PAL["mute"]),
                  "label": f"{b.class_name} · {b.rad_id}", "width": 1.3} for b in rec.boxes_raw]
    fused_boxes = [{"box": r.box, "color": PAL["fused"] if r.id == "R01" else m.CLASS_COLOR.get(r.label, PAL["mute"]),
                    "tag": r.id, "label": f"{r.id} · {r.label} · {r.n_raters} bác sĩ",
                    "width": 1.7 if r.id == "R01" else 1.3} for r in fr]
    target_boxes = [{"box": r01.box, "color": PAL["fused"], "tag": "R01", "label": "R01 — vùng gộp", "width": 2.0},
                    {"box": gt, "color": PAL["gt"], "dash": "4 2", "label": "hộp của câu hỏi", "width": 1.8}]
    raw_rows = "".join(f'<tr><td>{e(b.class_name)}</td><td class="mono">{e(b.rad_id)}</td>'
                       f'<td class="mono num">({vn(b.x_min, 0)}, {vn(b.y_min, 0)}, {vn(b.x_max, 0)}, {vn(b.y_max, 0)})</td></tr>'
                       for b in rec.boxes_raw)
    fused_rows = "".join(f'<tr{" class=ok" if r.id in d["targets"] else ""}><td class="mono">{r.id}</td><td>{e(r.label)}</td>'
                         f'<td class="num">{r.n_raters}</td><td class="mono num">({vn(r.box.x_min, 0)}, {vn(r.box.y_min, 0)}, '
                         f'{vn(r.box.x_max, 0)}, {vn(r.box.y_max, 0)})</td></tr>' for r in fr)
    attr_vi = {"presence": "có mặt", "side": "bên", "count": "số lượng", "co_occurrence": "đi kèm",
               "absence": "vắng mặt", "zone": "vùng phổi", "extent": "mức lan", "ctr": "CTR"}
    facts_rows = "".join(f'<tr><td class="mono">{f.id}</td><td>{e(f.attr)} <span class="mute">({attr_vi.get(f.attr, "")})</span></td>'
                         f'<td>{e(d["fact_text"](f))}</td><td class="mono">{e(", ".join(f.evidence_ids))}</td></tr>'
                         for f in d["facts"].facts)
    cx01 = (r01.box.x_min + r01.box.x_max) / 2
    cx04 = (fr[3].box.x_min + fr[3].box.x_max) / 2

    return f"""
<div class="title-block">
  <div class="kicker">EvidenceKD-MedVQA · bản giải thích của PIPELINE_VISUAL</div>
  <h1>Pipeline giải thích bằng ngôn ngữ đơn giản</h1>
  <p class="sub">Một câu hỏi thật đi qua từng bước. Mỗi thành phần được giải thích theo thứ tự:
  nó là gì, dùng để làm gì, hoạt động ra sao, ví dụ, và vì sao cần.</p>
  <table class="meta">
    <tr><td>Câu hỏi theo dõi</td><td><strong>{e(s.question)}</strong> · loại <span class="mono">{e(s.type)}</span></td></tr>
    <tr><td>Bản ghi</td><td class="mono">{e(m.SID)} · tập {e(d["split"])} · ảnh gốc {vn(rec.width)} × {vn(rec.height)} px</td></tr>
    <tr><td>Nguồn</td><td>docs/PIPELINE_VISUAL.pdf và code trong <span class="mono">src/evidencekd/</span></td></tr>
  </table>
</div>

<div class="why"><strong>Hai loại số trong tài liệu.</strong>
<b>Số thật</b>: hộp bác sĩ, kết quả gộp, IoU, nhãn, bảng dữ kiện, toạ độ. Chúng do code của repo tính ra khi dựng file này.
<b>Số minh hoạ</b>: mọi đầu ra của mạng nơ-ron (logit, xác suất, log-prob của teacher). Chúng đúng công thức nhưng
<em>không phải kết quả đo</em>, vì tài liệu gốc được viết trước khi có lần huấn luyện hoàn chỉnh.
Khối nào dùng số minh hoạ đều có nhãn <span class="mark">MINH HOẠ</span>.</div>

<h2>1. Hệ thống làm gì</h2>
<p><b>Đầu vào</b> là một ảnh X-quang ngực và một câu hỏi, ví dụ “{e(s.question)}”.
<b>Đầu ra</b> gồm ba thứ: câu trả lời, một hộp chỉ vị trí tổn thương trên ảnh, và một lời giải thích ngắn.</p>
<p>Hệ thống tách hai việc cho hai bộ phận khác nhau. <b>Nhánh quyết định</b> (decision branch) đưa ra câu trả lời và chọn vùng làm bằng chứng.
<b>Generator</b> chỉ viết lời giải thích cho câu trả lời đã có. Generator không được sửa câu trả lời; cơ chế chặn việc này gọi là
<b>Answer Lock</b>. Mỗi câu giải thích phải trích một mã vùng có thật trên ảnh, và một <b>verifier</b> (bộ kiểm tra) chấm từng câu.
Nhờ vậy lời giải thích không thể nói điều không có bằng chứng.</p>

<h2>2. Toàn bộ luồng xử lý</h2>
<table class="tbl">
<tr><th>#</th><th>Bước</th><th>Đầu vào</th><th>Xử lý</th><th>Đầu ra</th></tr>
<tr><td>1</td><td>Dữ liệu</td><td>Ảnh, câu hỏi, hộp bác sĩ</td><td>Đọc bộ VinDr-CXR-VQA đã dựng</td><td class="mono">data/processed/*.jsonl</td></tr>
<tr><td>2</td><td>Detector (GĐ 0)</td><td>Ảnh</td><td>Học tìm hộp 14 loại bệnh</td><td class="mono">detector.pt, detections_*.json</td></tr>
<tr><td>3</td><td>Dữ liệu dẫn xuất</td><td>Hộp bác sĩ, ảnh</td><td>Gộp hộp thành vùng, tìm giải phẫu, tính nhãn</td><td class="mono">derived/regions_*.json, labels_train.jsonl</td></tr>
<tr><td>4</td><td>Self-test oracle</td><td>Đáp án đúng</td><td>Cho đáp án đúng chạy qua cả chuỗi để kiểm tra phần chấm điểm</td><td>Điểm gần tuyệt đối</td></tr>
<tr><td>5</td><td>Nhánh quyết định GĐ 1</td><td>Ảnh, câu hỏi, vùng, nhãn</td><td>Học trả lời và chỉ vùng</td><td class="mono">decision_stage1.pt, thresholds.json</td></tr>
<tr><td>6</td><td>Teacher MedGemma</td><td>Ảnh train, câu hỏi, vùng</td><td>Che từng vùng (KD-R), viết lời giải thích (KD-C)</td><td class="mono">cache/kd_r, cache/kd_c</td></tr>
<tr><td>7</td><td>Nhánh quyết định GĐ 2</td><td>Mô hình GĐ 1 + cache KD-R</td><td>Học thêm từ teacher</td><td class="mono">decision_stage2.pt</td></tr>
<tr><td>8</td><td>Verifier, generator</td><td>Cache KD-C</td><td>Học kiểm tra và viết lời giải thích</td><td class="mono">verifier.pt, generator_s/final</td></tr>
<tr><td>9</td><td>Suy luận và chấm</td><td>Ảnh test, câu hỏi</td><td>Chạy toàn bộ, chấm điểm</td><td>Các bảng kết quả</td></tr>
</table>
<p class="note">Thứ tự này là thứ tự các cell trong <span class="mono">notebooks/kaggle_full_pipeline.ipynb</span>.
Các mục dưới đây đi theo đúng câu hỏi ví dụ qua từng bước.</p>

<h2>3. Bước 1 — Ảnh và hộp của các bác sĩ</h2>
{card("Hộp bác sĩ (bounding box)", [
 ("Là gì", "Một hình chữ nhật trên ảnh, ghi bằng 4 số (x_min, y_min, x_max, y_max). Bác sĩ vẽ nó quanh một tổn thương và gắn tên bệnh."),
 ("Dùng để", "Cho biết tổn thương nằm ở đâu. Đây là nguồn “đáp án” cho việc định vị."),
 ("Hoạt động", "Mỗi ảnh trong VinDr-CXR được <b>ba bác sĩ đọc độc lập</b>. Vì vậy một tổn thương thường có 2–3 hộp gần trùng nhau. "
              "Toạ độ trong hệ thống luôn tính theo <b>pixel của ảnh gốc</b>; chỉ đổi đơn vị ở chỗ cần (ảnh 224 px cho mô hình, thang 0–999 cho chuỗi trả lời)."),
])}
<div class="two"><div>{m.xray(iid, rec.width, rec.height, raw_boxes,
   caption="Sáu hộp thô của ba bác sĩ R8, R9, R10. Ba hộp Pulmonary fibrosis ở nửa dưới, bên phải ảnh, gần trùng nhau.")}</div>
<div><table class="tbl"><tr><th>Bệnh</th><th>Bác sĩ</th><th>Hộp (pixel gốc)</th></tr>{raw_rows}</table>
<p class="note">Hộp mà bộ dữ liệu gắn cho câu hỏi này là
<span class="mono">({vn(gt.x_min, 0)}, {vn(gt.y_min, 0)}, {vn(gt.x_max, 0)}, {vn(gt.y_max, 0)})</span>, trùng với hộp của bác sĩ R8.</p></div></div>

<h2>4. Bước 3a — Gộp hộp thành vùng ứng viên</h2>
{card("Vùng ứng viên (region)", [
 ("Là gì", "Một hộp đại diện cho một tổn thương, được đánh mã R01, R02… Mô hình chỉ được chọn bằng chứng trong danh sách vùng này."),
 ("Dùng để", "Biến nhiều hộp trùng của nhiều bác sĩ thành <b>một</b> vùng cho mỗi tổn thương, để mô hình không phải chọn giữa các bản sao."),
 ("Hoạt động", "Hộp <b>cùng bệnh</b> có IoU ≥ 0,3 với nhau được gom thành một nhóm, rồi lấy trung bình toạ độ. "
              "Mỗi vùng giữ lại số bác sĩ đã vẽ nó (<span class='mono'>n_raters</span>). Vùng chỉ một bác sĩ thấy vẫn được giữ, nên không mất bệnh nào. "
              "Sau đó các vùng được xếp theo số bác sĩ giảm dần rồi theo diện tích, và giữ tối đa 8 vùng."),
 ("Ví dụ", f"Ba hộp Pulmonary fibrosis của R8, R9, R10 chồng lên nhau nên gộp thành <b>R01</b> (3 bác sĩ). "
           "Ba vùng còn lại mỗi vùng chỉ có 1 bác sĩ vẽ."),
 ("Vì sao cần", "Nếu không gộp, một tổn thương chiếm 3 chỗ trong giới hạn 8 vùng, và khi teacher che từng vùng thì phải che 3 lần cho cùng một chỗ. "
                "Xếp theo số bác sĩ làm cho R01 luôn là tổn thương được nhiều người đồng ý nhất."),
])}
<div class="two"><div>{m.xray(iid, rec.width, rec.height, fused_boxes, caption="Bốn vùng sau khi gộp. R01 (đậm) gộp từ ba hộp.")}</div>
<div><table class="tbl"><tr><th>Vùng</th><th>Bệnh</th><th class="num">Số bác sĩ</th><th>Hộp (pixel gốc)</th></tr>{fused_rows}</table>
<p class="note"><b>IoU</b> (Intersection over Union) đo hai hộp chồng nhau bao nhiêu: lấy diện tích phần chung chia cho diện tích phần hợp.
IoU = 1 là trùng khít, IoU = 0 là không chạm nhau.</p></div></div>

<h2>5. Bước 3b — Vùng đích G: câu hỏi này được trả lời bằng vùng nào</h2>
{card("Tập vùng đích G", [
 ("Là gì", "Danh sách các vùng được coi là “câu trả lời đúng” cho một câu hỏi, khi huấn luyện."),
 ("Dùng để", "Làm nhãn cho ba việc: head relevance (vùng nào liên quan), loss của pointer (vùng nào được chọn làm bằng chứng), và cổng lọc của KD-R."),
 ("Hoạt động", "Một vùng thuộc G khi nó <b>cùng bệnh</b> với câu hỏi <b>và</b> có IoU ≥ 0,5 với hộp của câu hỏi."),
 ("Vì sao cần", "Câu hỏi hỏi về <em>một chỗ cụ thể</em>, không phải mọi chỗ có cùng bệnh. Không có G thì mô hình không biết vùng nào là đúng cho câu này."),
])}
<div class="two"><div>{m.xray(iid, rec.width, rec.height, target_boxes,
   caption="R01 và hộp của câu hỏi gần trùng nhưng không khít: R01 là trung bình ba bác sĩ, hộp câu hỏi là của một người.")}</div>
<div><p>Tính IoU giữa R01 và hộp câu hỏi, bằng số thật:</p>
<pre class="code">phần chung:  rộng {vn(d["inter_w"], 1)} × cao {vn(d["inter_h"], 1)} = {vn(d["inter"])}
diện tích hộp câu hỏi = {vn(d["gt_area"])}      diện tích R01 = {vn(d["r01_area"])}
phần hợp = {vn(d["gt_area"])} + {vn(d["r01_area"])} − {vn(d["inter"])}
IoU = {vn(d["inter"])} / phần hợp = {vn(d["iou_r01"], 4)}   ≥ 0,5  → R01 thuộc G

R04 cũng là Pulmonary fibrosis nhưng ở phổi bên kia: IoU = 0 → không thuộc G
⇒ G = {e(tuple(d["targets"]))}</pre></div></div>

<h2>6. Bước 3c — Nhãn huấn luyện tính bằng hình học</h2>
{card("Nhãn hình học", [
 ("Là gì", "Các nhãn bên (trái/phải/hai bên) và số lượng tổn thương, dùng để huấn luyện các head tương ứng."),
 ("Hoạt động", "Nhãn được <b>tính từ vị trí hộp</b>, không đọc từ câu trả lời dạng chữ. "
              "Bên: so tâm hộp với đường giữa lồng ngực. Trên phim X-quang chụp thẳng, <b>nửa phải của ảnh là phổi trái của bệnh nhân</b>, và code tự đảo chiều. "
              "Số lượng: đếm hộp cùng bệnh sau khi bỏ các hộp trùng."),
 ("Ví dụ", f"Tâm R01: x = {vn(cx01)} &gt; {vn(rec.width / 2)} (giữa ảnh) → bên <b>trái</b> bệnh nhân. "
           f"Tâm R04: x = {vn(cx04)} &lt; {vn(rec.width / 2)} → bên <b>phải</b>. Hai bên đều có ⇒ side = <b>bilateral</b>, count = <b>{L.count}</b>."),
 ("Vì sao cần", "Đọc nhãn từ câu chữ dễ sai (câu trả lời do LLM sinh). Tính từ hộp thì nhãn phản ánh đúng thứ có trên ảnh."),
])}
<p class="note">{"Bản dựng này dùng giải phẫu thật từ <span class='mono'>derived/anatomy.json</span>." if real_anat else
"Máy dựng PDF này chưa có phân đoạn giải phẫu thật, nên đường giữa lấy theo giữa ảnh. "
"Trên Kaggle, pipeline <b>bắt buộc</b> dùng phân đoạn thật (PSPNet của torchxrayvision), và đường giữa lấy theo lồng ngực A_thorax."}</p>

<h2>7. Bước 3d — Bảng dữ kiện (fact table)</h2>
{card("Bảng dữ kiện", [
 ("Là gì", "Danh sách các điều có thể khẳng định về ảnh. Mỗi dòng (fact) ghi một thuộc tính, giá trị, và <b>vùng làm bằng chứng</b>."),
 ("Dùng để", "Là thứ <b>duy nhất</b> lời giải thích được phép nói. Mỗi câu giải thích phải trích một fact và một vùng của fact đó."),
 ("Hoạt động", "Tính bằng quy tắc từ vùng, giải phẫu và đầu ra của mô hình; không dùng mô hình ngôn ngữ."),
 ("Vì sao cần", "Nhờ vậy câu “xơ phổi ở hai bên [R01]” truy ngược được về hình học, thay vì phải tin chữ do mô hình sinh."),
])}
<table class="tbl"><tr><th>Fact</th><th>Thuộc tính</th><th>Giá trị</th><th>Vùng bằng chứng</th></tr>{facts_rows}</table>
<p class="note">F13 “vắng mặt Pneumothorax” xuất hiện vì điểm toàn ảnh của Pneumothorax ({vn(I["pneumothorax_score"], 2)}, <span class="mark">MINH HOẠ</span>)
thấp hơn ngưỡng vắng mặt 0,3. Không có fact CTR vì không biết phim chụp tư thế nào (PA hay AP).
{"" if real_anat else "Không có fact vùng phổi và mức lan vì bản dựng này thiếu hộp phổi."}</p>

<div class="pb"></div>
<h2>8. Bước 5 — Nhánh quyết định (student) <span class="mark">MINH HOẠ từ đây</span></h2>
{card("Nhánh quyết định", [
 ("Là gì", "Mô hình nhỏ (student) đọc ảnh, danh sách vùng và câu hỏi, rồi đưa ra câu trả lời và chọn vùng làm bằng chứng."),
 ("Hoạt động", "<b>1.</b> Backbone của detector (đóng băng, tức không học thêm) tạo bản đồ đặc trưng của ảnh. "
              "<b>2.</b> <b>ROIAlign</b> cắt đặc trưng của từng vùng thành một vector; mỗi vùng thành một <b>token</b> (vector đại diện), cộng thêm thông tin loại vùng, tên bệnh và toạ độ. "
              "Có thêm một token <b>IMG</b> cho toàn ảnh. "
              "<b>3.</b> Câu hỏi được tách thành token chữ. "
              "<b>4.</b> <b>Cross-attention</b> cho token vùng và token câu hỏi “nhìn” lẫn nhau, để mỗi vùng biết câu hỏi đang hỏi gì. "
              "<b>5.</b> Các <b>head</b> (lớp đầu ra nhỏ) đọc kết quả: loại câu hỏi, bệnh có/không, Yes/No, bên, số lượng, relevance, pointer."),
])}
<h3>Relevance — mỗi vùng có liên quan tới câu hỏi không</h3>
<p>Với mỗi vùng, head cho một xác suất từ 0 đến 1 (qua hàm sigmoid). Nhãn là 1 cho vùng thuộc G, 0 cho vùng khác.
Loss là <b>BCE</b> (binary cross-entropy): phạt khi xác suất xa nhãn.</p>
{m.bars(rel, [r.id for r in fr], colors=[PAL["fused"]] + [PAL["accent"]] * 3, fmt=lambda v: vn(v, 2))}
<h3>Pointer — chọn vùng nào làm bằng chứng</h3>
<p>Khác relevance, pointer là <b>một phân phối xác suất</b> trên tất cả vùng cộng thêm một ô <b>NO_SUPPORT</b> (∅, “không có vùng nào là bằng chứng”).
Các xác suất cộng lại bằng 1 (qua hàm softmax).</p>
<p>Loss của pointer bằng lời: lấy tổng xác suất mô hình đặt vào các vùng trong G, rồi phạt khi tổng đó nhỏ. Viết ra:
<span class="mono">L_pointer = −log Σ_(vùng ∈ G) π(vùng)</span>, trong đó π là phân phối của pointer.</p>
{m.bars(pi_s, rids, colors=col4, fmt=lambda v: vn(v, 3))}
<pre class="code">G = {{R01}}:  L_pointer = −log {vn(pi_s[0], 3)} = {vn(-math.log(pi_s[0]), 3)}
Khi dùng thật: giữ tối đa 3 vùng (top_k = 3), mỗi vùng phải ≥ 0,05 và lớn hơn ô ∅ ({vn(pi_s[-1], 3)})</pre>

<h2>9. Bước 6 — KD-R: học “teacher nhìn vào đâu”</h2>
{card("KD-R (knowledge distillation theo vùng)", [
 ("Là gì", "<b>Knowledge distillation</b> là cho mô hình nhỏ (student) học theo mô hình lớn (teacher). "
           "KD-R chỉ chuyển một thứ: teacher dựa vào vùng nào để trả lời."),
 ("Dùng để", "Dạy pointer của student chỉ vào đúng chỗ mà một mô hình mạnh hơn thật sự dùng. Teacher là MedGemma + adapter VinDr, chỉ chạy lúc huấn luyện."),
 ("Hoạt động", "<b>1.</b> Hỏi teacher trên ảnh gốc, đo <b>log-prob</b> của câu trả lời đúng (log của xác suất teacher gán cho câu trả lời; càng gần 0 càng tự tin). "
              "<b>2.</b> Tô đen từng vùng (RGB 0, 0, 0) rồi hỏi lại. "
              "<b>3.</b> Độ sụt log-prob của mỗi vùng là điểm quan trọng r của vùng đó; nếu che xong teacher lại tự tin hơn thì r = 0. "
              "<b>4.</b> Đổi các r thành phân phối π<sup>T</sup> bằng softmax, có thêm ô ∅. "
              "<b>5.</b> Lọc mẫu qua cổng (mục dưới), rồi kéo pointer của student về π<sup>T</sup>."),
 ("Vì sao cần", "Nhãn G chỉ nói “vùng nào đúng”. π<sup>T</sup> còn cho biết teacher dựa vào vùng phụ nào và bao nhiêu, ví dụ bệnh đi kèm."),
])}
<div class="panes">
  <div class="pane">{m.xray(iid, rec.width, rec.height, [], size=150, legend=False, title="ảnh gốc")}<div class="pane-n">log-prob = {vn(lp["orig"], 2)}</div></div>
  <div class="pane">{m.xray(iid, rec.width, rec.height, [{"box": r01.box, "mask": True}], size=150, legend=False, title="che R01")}<div class="pane-n">{vn(lp["R01"], 2)} → r₁ = {vn(r_vec[0], 2)}</div><div class="pane-d">sụt nhiều nhất</div></div>
  <div class="pane">{m.xray(iid, rec.width, rec.height, [{"box": fr[2].box, "mask": True}], size=150, legend=False, title="che R03")}<div class="pane-n">{vn(lp["R03"], 2)} → r₃ = 0</div><div class="pane-d">che xong còn tự tin hơn → cắt về 0</div></div>
</div>
<p>Công thức bằng lời: điểm của vùng i là độ sụt log-prob khi che vùng đó, không âm.
<span class="mono">r_i = max(0, log p_gốc − log p_che_i)</span>. Sau đó
<span class="mono">π<sup>T</sup> = softmax([r_1, …, r_M, r_∅] / τ)</span>, với τ (nhiệt độ) quyết định phân phối nhọn hay phẳng: τ nhỏ thì vùng có r lớn nhất chiếm gần hết xác suất.</p>

<h3>Cổng lọc: chỉ học từ mẫu đáng tin</h3>
<p>Mỗi mẫu có trọng số <span class="mono">w = 1[teacher đúng] · 1[m ≥ δ] · c</span>. Đọc từng phần:</p>
<table class="tbl">
<tr><th>Thành phần</th><th>Nghĩa</th></tr>
<tr><td class="mono">1[teacher đúng]</td><td>Bằng 1 nếu teacher trả lời đúng, ngược lại 0.</td></tr>
<tr><td class="mono">m</td><td>Tổng xác suất π<sup>T</sup> đặt vào các vùng trong G — teacher có nhìn đúng chỗ không.</td></tr>
<tr><td class="mono">1[m ≥ δ]</td><td>Bằng 1 khi m đạt ngưỡng δ (= 0,5 trong config).</td></tr>
<tr><td class="mono">c = exp(log p / T)</td><td>Độ tin cậy của teacher <b>đã hiệu chỉnh</b>. T được chọn trên cache sao cho độ tin cậy khớp với tỉ lệ teacher trả lời đúng thật (giảm NLL). Đây không phải xác suất thô.</td></tr>
</table>
<div class="two">
<div><div class="pane-h">τ = 1,0 (giá trị trong config)</div>
{m.bars(pi_t1, rids, colors=col4, rule=0.5, rule_label="δ = 0,5", fmt=lambda v: vn(v, 3))}
<pre class="code">m = {vn(pi_t1[0], 3)} &lt; 0,5 → không qua cổng → w = 0
mẫu này không được dùng</pre></div>
<div><div class="pane-h">τ = 0,2 (cùng dữ liệu, chỉ đổi τ)</div>
{m.bars(pi_t2, rids, colors=col4, rule=0.5, rule_label="δ = 0,5", fmt=lambda v: vn(v, 3))}
<pre class="code">m = {vn(pi_t2[0], 3)} ≥ 0,5 ✓   teacher đúng ✓
c = exp({vn(lp["orig"], 2)} / {vn(T, 1)}) = {vn(conf, 3)}   (thô, T = 1: {vn(conf_raw, 3)})
w = {vn(conf, 3)};   KL(π^T ‖ π^S) = {vn(kl, 3)}</pre></div></div>
<p><b>KL</b> (Kullback–Leibler) đo hai phân phối khác nhau bao nhiêu; bằng 0 khi giống hệt. Loss KD-R là KL giữa π<sup>T</sup> và pointer của student, nhân trọng số w.</p>
<div class="why"><strong>Điều rút ra từ ví dụ.</strong> Hai cột chỉ khác τ, nhưng một bên loại mẫu, một bên giữ.
Vì vậy mọi kết quả KD-R phải ghi kèm τ và r_∅. <span class="infer">Suy luận của người viết, chưa kiểm chứng:</span>
với τ = 1,0 và độ sụt log-prob cỡ 0,5 như ví dụ, nhiều mẫu có thể không qua δ = 0,5. Nên xem tỉ lệ giữ trong
<span class="mono">reports/kd_r_gate.json</span> sau lần chạy có MedGemma.</div>
<p class="note">Trước khi dùng KD-R, bước <span class="mono">--sensitivity</span> kiểm tra trên toàn cache rằng teacher thật sự phản ứng khi che vùng đích.
Nếu không, KD-R bị bỏ khỏi phương pháp.</p>

<h2>10. Bước 7 — Faithfulness: student có thật sự dùng vùng nó chỉ không</h2>
{card("Loss faithfulness", [
 ("Là gì", "Một loss ở GĐ 2. Nó hỏi <b>chính student</b>, không hỏi teacher."),
 ("Hoạt động", "<b>1.</b> Lần lượt <b>bỏ token</b> của từng vùng khỏi attention (không che pixel). "
              "<b>2.</b> Đo xác suất bệnh được hỏi tụt bao nhiêu. "
              "<b>3.</b> Đổi các độ tụt thành phân phối π<sup>cf</sup> (thêm ô ∅ bằng 0), rồi kéo pointer về π<sup>cf</sup> bằng KL."),
 ("Vì sao cần", "Để vùng mà pointer chỉ trùng với vùng thật sự ảnh hưởng tới câu trả lời, chứ không chỉ là vùng “nên” chỉ."),
])}
{m.bars(pi_cf, rids, colors=col4, fmt=lambda v: vn(v, 3))}
<pre class="code">logit đầy đủ = {vn(full, 1)}   bỏ R01 → {vn(I["faith_logit_drop"]["R01"], 2)} (tụt {vn(drops[0], 3)})   bỏ R02 → tụt {vn(drops[1], 3)}
bỏ R03 → tụt {vn(drops[2], 3)}   bỏ R04 → tụt {vn(drops[3], 3)}          L_faith = KL(π^cf ‖ π^S) = {vn(kl_f, 3)}</pre>
<p class="note"><span class="infer">Suy luận từ code:</span> bỏ token R01 không xoá hết thông tin của tổn thương, vì token IMG (toàn ảnh) vẫn còn.
Bảng F khi đánh giá thì che <b>pixel</b>, nên chặt hơn loss này.</p>

<h2>11. Bước 9 — Suy luận: từ đầu ra của head đến chuỗi trả lời</h2>
<table class="tbl">
<tr><th>Bước</th><th>Làm gì</th><th>Với câu ví dụ</th></tr>
<tr><td>Quyết định</td><td>So xác suất với ngưỡng đã chọn trên tập tune</td><td>Pulmonary fibrosis {vn(I["finding_probs"]["Pulmonary fibrosis"], 2)} ≥ ngưỡng → có; bên = bilateral</td></tr>
<tr><td>Answer Lock</td><td>Viết câu trả lời theo mẫu và khoá lại</td><td>“{e(d["answer"])}”</td></tr>
<tr><td>Chọn fact</td><td>Fact về bệnh được hỏi + fact trích vùng mà pointer chọn</td><td>F7, F8, F9, F11, F12 và F1–F3</td></tr>
<tr><td>Giải thích</td><td>Mỗi câu một fact và một vùng; verifier chấm</td><td>“Pulmonary fibrosis is present. [R01]” → supported</td></tr>
<tr><td>Hộp trả lời</td><td>Vùng đầu tiên pointer chọn có <b>cùng bệnh</b>; không có thì vùng cùng bệnh relevance cao nhất; không có nữa thì <b>không vẽ hộp</b></td><td>R01</td></tr>
<tr><td>Đổi toạ độ</td><td>Sang thang 0–999: toạ độ × 999 / cạnh ảnh gốc</td><td class="mono">{e(d["loc_r01"])}</td></tr>
</table>
<pre class="code">Chuỗi nộp cho scorer:
"{e(d["answer"])} {e(d["loc_r01"])}. Reasoning: Pulmonary fibrosis is present. The finding is bilateral.
 There are 2 lesions. Aortic enlargement co-occurs with Pulmonary fibrosis."</pre>

<h2>12. Chấm điểm câu trả lời</h2>
<p>Có hai nhóm bảng. <b>Bảng 4–6</b> là của bài VinDr-CXR-VQA, chấm <b>theo ảnh</b> (gom mọi câu trả lời của một ảnh).
<b>Bảng B, C</b> là của spec dự án, chấm <b>theo từng câu hỏi</b>.</p>
<table class="tbl">
<tr><th>Bảng</th><th>Đo gì</th><th>Cách chấm</th><th>Câu ví dụ</th></tr>
<tr><td>4</td><td>Câu trả lời có nêu đúng bệnh</td><td>Theo ảnh, 14 bệnh; đọc tên bệnh trong chữ, bỏ câu phủ định</td><td>Nêu PF, AE, ILD; ảnh có đúng 3 bệnh này → 3 đúng, 0 sai</td></tr>
<tr><td>5</td><td>Hộp có trúng hộp bác sĩ</td><td>IoU ≥ 0,3 với <b>bất kỳ</b> hộp bác sĩ nào, không xét bệnh</td><td>IoU(R01, hộp R8) = {vn(d["iou_r01"], 3)} → trúng</td></tr>
<tr><td>6</td><td>Ảnh có hộp tốt</td><td>IoU tốt nhất của ảnh ≥ 0,5</td><td>{vn(d["iou_r01"], 3)} → ảnh định vị tốt</td></tr>
<tr><td>B</td><td>Định vị đúng cho câu hỏi</td><td>Grounding@0,5: hộp trả lời so với hộp của câu hỏi</td><td>{vn(d["iou_r01"], 3)} ≥ 0,5 → 1</td></tr>
<tr><td>C</td><td>Lời giải thích có bằng chứng</td><td>Tỉ lệ câu supported, câu có nhắc bệnh được hỏi</td><td>4/4 supported; 3/4 nhắc PF → 0,75</td></tr>
</table>
<p class="note">Các khái niệm dễ nhầm: <b>precision</b> = trong những gì mô hình nói “có”, bao nhiêu đúng; <b>recall</b> = trong những gì thật sự có,
mô hình tìm được bao nhiêu; <b>F1</b> = trung bình điều hoà của hai số này. <b>Ngưỡng</b> (threshold) là mức cắt cố định để đổi xác suất thành có/không;
<b>score</b> và <b>xác suất</b> là đầu ra của mô hình trước khi cắt.</p>

<div class="keep"><h3>Self-test oracle — kết quả chạy thật trên toàn tập val</h3>
<p>Thay đầu ra của mô hình bằng đáp án đúng, rồi chạy đúng đường ống trên. Điểm phải gần tuyệt đối. Nếu thấp thì phần chuyển đổi hoặc chấm điểm bị lỗi,
không phải mô hình kém.</p>
<table class="tbl"><tr><th>Chỉ số</th><th class="num">Giá trị</th></tr>
<tr><td>Bảng 4: precision / recall / F1</td><td class="num mono">1,0 / 0,9943 / 0,9972</td></tr>
<tr><td>Bảng 6: ảnh có IoU ≥ 0,5</td><td class="num mono">99,85 %</td></tr>
<tr><td>Bảng B: Grounding@0,5 / mIoU</td><td class="num mono">0,9674 / 0,9049</td></tr>
<tr><td>Bảng C: supported-claim P / citation P</td><td class="num mono">1,0 / 1,0</td></tr></table>
<p class="note">Bảng B của oracle chưa đạt 1,0 vì oracle dùng vùng gộp (trung bình ba bác sĩ), còn hộp câu hỏi là hộp của một người.</p></div>

<h2>13. Huấn luyện và suy luận khác nhau ở đâu</h2>
<table class="tbl"><tr><th></th><th>Huấn luyện</th><th>Suy luận</th></tr>
<tr><td>Vùng lấy từ</td><td>Hộp bác sĩ đã gộp</td><td><b>Detector</b> (không có hộp bác sĩ)</td></tr>
<tr><td>Hộp của câu hỏi</td><td>Dùng để tính G</td><td>Không dùng</td></tr>
<tr><td>Nhãn</td><td>Có (nhãn hình học + câu âm tính)</td><td>Không có</td></tr>
<tr><td>Teacher</td><td>Đọc cache KD-R/KD-C đã tính sẵn</td><td>Không dùng</td></tr>
<tr><td>Ngưỡng</td><td>Chọn trên tune = val trừ test (359 ảnh)</td><td>Đọc từ thresholds.json</td></tr></table>

<h2>14. Chỗ tài liệu gốc và code hiện tại khác nhau</h2>
<table class="tbl"><tr><th>Điểm</th><th>PIPELINE_VISUAL ghi</th><th>Code hiện tại</th></tr>
<tr><td>Module gộp hộp</td><td><span class="mono">data/boxes.fuse_boxes</span>, IoU ≥ 0,3</td>
<td>Vùng đã gộp trong <span class="mono">data/processed</span> do <span class="mono">vindr_cxr_vqa.vindr.fuse_boxes</span> tạo (qua <span class="mono">scripts/build_data.py</span>), với <span class="mono">fuse_iou: 0.3</span>.
Hàm <span class="mono">evidencekd.data.boxes.fuse_boxes</span> và <span class="mono">configs/data.yaml</span> đặt 0,4 nhưng không tạo ra dữ liệu này. Giá trị 0,3 là đúng; tên module thì không.</td></tr>
<tr><td>Vùng lúc suy luận</td><td>“từ detector”, không nói ngưỡng</td><td>Hộp detector score ≥ 0,1 (<span class="mono">region_score_threshold</span>), tối đa 8, mỗi bệnh giữ hộp tốt nhất trước. B7 vẫn dùng 0,3.</td></tr>
<tr><td>Chú thích hình bước 1</td><td>Ba hộp Pulmonary fibrosis “ở đỉnh phổi”</td><td>Theo toạ độ thật, ba hộp nằm ở y ≈ 1.874–1.970 trên chiều cao 3.012 px, tức <b>nửa dưới</b> ảnh, không phải đỉnh phổi. Đây là lỗi chú thích, không ảnh hưởng tính toán.</td></tr>
<tr><td>Ngưỡng có bệnh</td><td>“≥ ngưỡng 0,5”</td><td>0,5 chỉ là mặc định. Ngưỡng <span class="mono">finding</span> được quét trên tune; ngưỡng <span class="mono">yes</span> được quét với câu âm tính tổng hợp trên ảnh tune.</td></tr>
</table>
<p class="note">Dựng lại: <span class="mono">python scripts/make_pipeline_explained_pdf.py</span>{" --no-xray" if not m.EMBED_XRAY else ""}.
Số thật tính lại từ <span class="mono">data/processed</span> mỗi lần dựng; {m.img_note()}.</p>
"""


CSS_EXTRA = """
.card { border: 1px solid #e2e8f0; border-left: 4px solid #0b6bcb; border-radius: 0 6px 6px 0; background: #fbfdff;
        padding: 6px 11px 4px; margin: 8px 0; break-inside: avoid; }
.card-h { font-weight: 700; font-size: 10.4pt; color: #0b3d7a; margin-bottom: 3px; }
.q { display: flex; gap: 8px; margin: 2px 0 3px; }
.qk { flex: 0 0 74px; font-size: 8.4pt; font-weight: 700; color: #0b6bcb; text-transform: uppercase; letter-spacing: .3px; padding-top: 1px; }
.qv { flex: 1; font-size: 9.4pt; }
.infer { background: #e0e7ff; color: #3730a3; font-size: 7.6pt; font-weight: 700; padding: 1px 5px; border-radius: 3px; }
.mute { color: #94a3b8; }
.keep { break-inside: avoid; }
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep-html", action="store_true")
    ap.add_argument("--no-xray", action="store_true")
    args = ap.parse_args()
    m.EMBED_XRAY = not args.no_xray
    out = args.out or os.path.join(m.REPO, "docs", "PIPELINE_EXPLAINED_noxray.pdf" if args.no_xray else "PIPELINE_EXPLAINED.pdf")
    os.chdir(m.REPO)
    d = m.collect()
    doc = ('<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>EvidenceKD-MedVQA — pipeline giải thích</title>'
           f"<style>{m.CSS}{CSS_EXTRA}</style></head><body>{build_body(d)}</body></html>")
    html_path = os.path.splitext(out)[0] + ".html"
    open(html_path, "w", encoding="utf-8").write(doc)
    browser = m.find_browser()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={out}", "file:///" + html_path.replace("\\", "/")], check=False, capture_output=True)
    if not args.keep_html and os.path.exists(html_path):
        os.remove(html_path)
    if not os.path.exists(out):
        raise SystemExit(f"[explained] {browser} produced no file")
    print(f"[explained] wrote {out} ({os.path.getsize(out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
