"""Render docs/PIPELINE_EXAMPLE.pdf — one question followed through the whole pipeline.

Part A trains on a train image (data prep, stage 1, teacher KD-R with the gate,
stage 2, KD-C); part B answers a question on a test image with the student
alone; part C shows how that one answer is scored. Numbers are illustrative,
chosen to be easy to follow; step names, thresholds and rules follow the code.

    python scripts/make_walkthrough_pdf.py [--out docs/PIPELINE_EXAMPLE.pdf] [--keep-html]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from make_pipeline_pdf import find_browser  # noqa: E402


def step(no: str, color: str, title: str, body: str, where: str = "") -> str:
    w = f'<div class="where">{where}</div>' if where else ""
    return (f'<div class="step" style="border-left-color:{color}"><div class="sh">'
            f'<span class="no" style="background:{color}">{no}</span><b>{title}</b>{w}</div>{body}</div>')


def _rect(x0, y0, x1, y1, color, label="", dash=False, lx=None, ly=None, anchor="start"):
    d = ' stroke-dasharray="40 25"' if dash else ""
    t = (f'<text x="{lx if lx is not None else x0 + 15}" y="{ly if ly is not None else y0 + 75}" fill="{color}" '
         f'font-size="70" font-weight="700" text-anchor="{anchor}">{label}</text>') if label else ""
    return f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="none" stroke="{color}" stroke-width="14"{d}/>{t}'


# the example image of the step-0 page, drawn to scale (2000 x 2400 px)
SVG = ('<svg viewBox="0 0 2000 2560" xmlns="http://www.w3.org/2000/svg">'
       '<rect x="0" y="0" width="2000" height="2400" fill="#1e293b"/>'
       + _rect(200, 250, 1800, 2000, "#94a3b8", "A_thorax", dash=True, ly=230)
       + _rect(250, 300, 950, 1900, "#38bdf8", "A_lung_right", dash=True, lx=270, ly=1880)
       + _rect(1050, 300, 1750, 1900, "#38bdf8", "A_lung_left", dash=True, lx=1730, ly=1880, anchor="end")
       + _rect(650, 1100, 1500, 1700, "#fbbf24", "R02 tim", lx=675, ly=1180)
       + _rect(1353, 1603, 1750, 1947, "#f87171", "R01 tràn dịch", lx=1750, ly=1580, anchor="end")
       + _rect(400, 600, 480, 680, "#4ade80", "R03", lx=440, ly=570, anchor="middle")
       + _rect(1500, 700, 1570, 770, "#4ade80", "R04", lx=1535, ly=670, anchor="middle")
       + '<line x1="1000" y1="250" x2="1000" y2="2000" stroke="#e2e8f0" stroke-width="8" stroke-dasharray="30 30"/>'
       + '<text x="1000" y="2200" fill="#e2e8f0" font-size="62" text-anchor="middle">đường giữa x = 1000</text>'
       + '<text x="60" y="2500" fill="#0f172a" font-size="66" font-weight="700">phổi PHẢI bệnh nhân</text>'
       + '<text x="1940" y="2500" fill="#0f172a" font-size="66" font-weight="700" text-anchor="end">phổi TRÁI bệnh nhân</text>'
       + '</svg>')

BODY = f"""
<div class="kicker">EvidenceKD-MedVQA · ví dụ xuyên suốt</div>
<h1>Một câu hỏi đi qua toàn bộ pipeline</h1>
<p class="lead">Phần A đi qua các giai đoạn huấn luyện theo đúng thứ tự notebook (GĐ 0 → dữ liệu → GĐ 1 → teacher → GĐ 2 → GĐ 3 → baseline)
trên ảnh train <span class="m">img_A</span>; phần B dùng thật trên ảnh test <span class="m">img_B</span>; phần C chấm điểm câu đó.</p>
<div class="warn"><b>Số liệu là minh hoạ</b>, chọn cho dễ theo dõi — không phải kết quả chạy. Tên bước, ngưỡng và quy tắc
đúng như code hiện tại. Ảnh train và ảnh test là khác nhau.</div>
<div class="flow"><h2>Tổng quan flow</h2>
<pre>Train:  GĐ0 detector (+ B7) → dữ liệu: anatomy, vùng, G, nhãn, câu âm → GĐ1 student (+ chọn ngưỡng)
        → teacher MedGemma: che vùng (KD-R) + viết giải thích đã lọc (KD-C)
        → GĐ2 cổng lọc + kiểm tra độ nhạy → student học π^T (+ bản không KD)
        → GĐ3 verifier + generator S → baseline MedGemma
Dùng:   ảnh + câu hỏi → detector → vùng (≥ 0,1, mỗi bệnh giữ 1 hộp) → student
        → quyết định (ngưỡng đã tune) → Answer Lock → pointer chọn vùng → hộp
        → fact → giải thích có trích vùng → verifier → chuỗi đầu ra</pre></div>

<h2 class="a">Phần A — Huấn luyện, theo thứ tự các giai đoạn trong notebook</h2>
<p class="ctx">Ảnh train <span class="m">img_A</span>, câu <i>“Where is the Pleural effusion?”</i>, đáp án, 1 hộp
<span class="m">gt_location_fixed</span> ở góc sườn hoành trái. Ba bác sĩ vẽ 5 hộp: 3 hộp tràn dịch gần trùng nhau, 2 hộp tim to.
Thứ tự dưới đây là thứ tự chạy trong <span class="m">kaggle_full_pipeline.ipynb</span> (mục 2 → 8).</p>

{step("GĐ 0", "#64748b", "Detector — Faster R-CNN", '''<ul>
<li>Train trên ảnh train: học tìm hộp 14 bệnh.</li>
<li>Dự đoán trên val/test → <span class="m">detections_val/test.json</span>, giữ mọi hộp score ≥ 0,05.</li>
<li>Chấm luôn <b>B7</b> (chỉ detector: tên bệnh + hộp score ≥ 0,3) bằng scorer VinDr.</li>
<li>Lúc train student, vùng lấy từ hộp bác sĩ — detector chỉ tạo vùng cho val/test.</li></ul>''', "notebook mục 2 · models/detector.py, eval/stage0.py")}

{step("Dữ liệu", "#64748b", "Vùng, giải phẫu, nhãn, câu âm tính", '''<ol>
<li><b>Giải phẫu:</b> PSPNet (torchxrayvision) → A_lung_left, A_lung_right, A_heart, <b>A_thorax</b> bao cả ba.</li>
<li><b>Vùng train:</b> gộp hộp bác sĩ trùng nhau — 3 hộp tràn dịch → <b>R01</b>; 2 hộp tim → <b>R02</b>. Không bỏ bệnh nào.</li>
<li><b>Vùng val/test:</b> hộp detector score ≥ 0,1, tối đa 8, mỗi bệnh giữ hộp tốt nhất trước.</li>
<li><b>Tập đích G:</b> vùng cùng bệnh, IoU ≥ 0,5 với hộp câu hỏi → <b>G = {R01}</b>.</li>
<li><b>Nhãn hình học:</b> R01 bên trái, vùng dưới, 1 tổn thương → “Pleural effusion · left · count 1”.</li>
<li><b>Câu âm tính:</b> trên ảnh train (để học) và ảnh tune (chỉ để chọn ngưỡng <span class="m">yes</span>).</li>
<li><b>Self-test oracle:</b> đưa đáp án đúng qua cả chuỗi → điểm phải gần tuyệt đối.</li></ol>
<p class="note">Chi tiết hộp → nhãn ngay bên dưới.</p>''', "notebook mục 3 · data/build_regions.py")}

<div class="keep"><h2 class="a">Chi tiết bước Dữ liệu — hộp theo bệnh thành nhãn hình học</h2>
<p class="ctx">Ảnh giả định 2000 × 2400 px, hộp ghi (x_min, y_min, x_max, y_max), gốc ở góc trên-trái. Toạ độ minh hoạ;
quy tắc đúng như <span class="m">facts/geometry.py</span> và <span class="m">data/qa_labels.py</span>.</p>
<div class="two">
<div class="fig">{SVG}</div>
<div>
<table class="tbl s"><tr><th>Vùng</th><th>Hộp</th></tr>
<tr><td>A_thorax</td><td>(200, 250, 1800, 2000) → đường giữa x = <b>1000</b></td></tr>
<tr><td>A_lung_right</td><td>(250, 300, 950, 1900) — <b>bên trái ảnh</b></td></tr>
<tr><td>A_lung_left</td><td>(1050, 300, 1750, 1900) — <b>bên phải ảnh</b></td></tr>
<tr><td>A_heart</td><td>(650, 1100, 1500, 1700)</td></tr></table>
<table class="tbl s" style="margin-top:6px"><tr><th>Bệnh</th><th>Hộp bác sĩ → sau khi gộp</th></tr>
<tr><td>Pleural effusion</td><td>(1350,1600,1750,1950) · (1370,1620,1740,1930) · (1340,1590,1760,1960) → <b>R01</b> ≈ (1353, 1603, 1750, 1947)</td></tr>
<tr><td>Cardiomegaly</td><td>(650,1100,1500,1700) · (660,1090,1490,1710) → <b>R02</b> ≈ (655, 1095, 1495, 1705)</td></tr>
<tr><td>Nodule/Mass</td><td>(400,600,480,680) và (1500,700,1570,770), hai nốt ở hai phổi → <b>R03</b>, <b>R04</b></td></tr></table>
<p class="note">Định dạng VinDr đổi sang thang 0–999: R01 → x·999/2000, y·999/2400 → <span class="m">&lt;loc_676_667_874_810&gt;</span>.</p>
</div></div></div>

<div class="keep"><h3>Nhãn hình học được tính thế nào</h3>
<table class="tbl s">
<tr><th>Thuộc tính</th><th>Quy tắc</th><th>Tính cho ví dụ</th></tr>
<tr><td><b>Bên</b></td><td>Tâm hộp so với đường giữa lồng ngực. <b>Nửa phải ảnh = phổi TRÁI bệnh nhân</b> (quy ước X-quang, code tự đảo)</td>
<td>Tâm R01 x = (1353+1750)/2 ≈ 1552 &gt; 1000 → nửa phải ảnh → <b>left</b></td></tr>
<tr><td><b>Vùng trên/giữa/dưới</b></td><td>Phần ba theo chiều dọc của <b>phổi cùng bên</b> (không phải toàn ảnh) chứa tâm hộp</td>
<td>Tâm y = 1775; phổi trái từ y 300, cao 1600 → (1775−300)/1600 = 0,92 → phần ba thứ ba → <b>lower</b></td></tr>
<tr><td><b>Số lượng</b></td><td>Số hộp cùng bệnh sau khi gộp hộp trùng (IoU ≥ 0,5)</td>
<td>Tràn dịch: 3 hộp bác sĩ trùng nhau → <b>1</b> (không đếm thành 3). Nốt: R03, R04 tách rời → <b>2</b></td></tr>
<tr><td><b>Một / hai bên</b></td><td>Các hộp cùng bệnh nằm ở bao nhiêu bên</td>
<td>Nốt: tâm R03 x = 440 (phải), R04 x = 1535 (trái) → <b>bilateral</b></td></tr>
<tr><td><b>Mức lan</b></td><td>Diện tích hộp / diện tích phổi cùng bên; ngưỡng 0,10 và 0,33</td>
<td>(397×344)/(700×1600) ≈ 0,12 → <b>moderate</b></td></tr>
<tr><td><b>CTR</b></td><td>Rộng tim / rộng lồng ngực (chỉ phim PA); &gt; 0,50 là tim to</td>
<td>850 / 1600 = <b>0,53</b></td></tr>
<tr><td><b>Đi kèm</b></td><td>Hai bệnh cùng có mặt</td><td>Tràn dịch + tim to</td></tr></table></div>

<pre>Pleural effusion · side=left · zone=lower · count=1 · extent=moderate   [R01]
Cardiomegaly     · CTR=0,53                                              [R02, A_heart, A_thorax]
Nodule/Mass      · side=bilateral · count=2                              [R03, R04]
co-occurrence    · Pleural effusion + Cardiomegaly                       [R01, R02]</pre>
<p class="note">Mỗi fact <b>ghi vùng làm bằng chứng</b> — câu giải thích “left lower [R01]” truy ngược được về hình học, không phải tin chữ do mô hình sinh.
Câu “Where is the Pleural effusion?”: <span class="m">gt_location_fixed</span> ≈ (1360, 1610, 1745, 1940), IoU với R01 ≈ 0,95 → <b>G = {{R01}}</b>
(R02 khác bệnh nên không thuộc G). Nhãn head: finding = Pleural effusion · side = left · count = 1 · pointer đích = R01.</p>

<div class="keep"><h3>Câu hỏi âm tính tổng hợp</h3>
<div class="two">
<div><p><b>Vì sao cần:</b> mọi câu trong bản phát hành đều hỏi bệnh <b>có thật</b>. Chỉ train trên đó thì mô hình học mẹo
“luôn trả lời có” — head Yes/No, fact “không thấy bệnh” và NO_SUPPORT không học được.</p>
<p><b>Cách sinh</b> (<span class="m">data/negatives.py</span>): ảnh trên có tràn dịch, tim to, nốt → bệnh <b>không có hộp</b> (Pneumothorax,
Atelectasis…) là ứng viên. <i>“Is there Pneumothorax in this chest X-ray?”</i> → <i>“No, there is no evidence of Pneumothorax in this image.”</i>
Nguồn: ảnh train + ảnh “No finding” của VinDr-CXR; cân bằng theo bệnh, 0,5 câu âm / câu thật.</p>
<p><b>Ảnh tune</b>: thêm câu âm 1:1 chỉ để chọn ngưỡng <span class="m">yes</span> — không train, không đụng test, không vào bảng nào.</p></div>
<div><table class="tbl s"><tr><th>Head</th><th>Nhãn câu âm tính</th></tr>
<tr><td>Yes/No</td><td><b>No</b></td></tr>
<tr><td>Pneumothorax có mặt?</td><td><b>0</b></td></tr>
<tr><td>Pointer</td><td><b>NO_SUPPORT</b> (G rỗng)</td></tr>
<tr><td>Hộp, bên, số lượng</td><td>không có — bỏ qua khi tính loss</td></tr></table>
<p class="note">Lúc dùng thật mong muốn: trả lời “No”, <b>không vẽ hộp</b>, pointer dồn vào NO_SUPPORT.</p></div></div></div>

{step("GĐ 1", "#0b6bcb", "Student học trả lời và chỉ vùng", '''<ul>
<li>ROIAlign cắt đặc trưng từng vùng; cross-attention trộn với câu hỏi.</li>
<li>Các head: loại câu hỏi, bệnh có/không, Yes/No, bên, số lượng, <b>relevance</b> từng vùng, <b>pointer</b> trên [R01, R02, …, NO_SUPPORT].</li>
<li>Loss kéo pointer về G = {R01}; câu âm tính kéo về NO_SUPPORT.</li>
<li>Dự đoán val/test; <b>chọn ngưỡng trên tune</b> (val∖test): <span class="m">finding</span> theo F1 mức ảnh, rồi <span class="m">yes</span> với câu âm tính tune.</li></ul>
<div class="ex">Sau GĐ 1: pointer = R01 0,55 · R02 0,25 · NO_SUPPORT 0,20</div>''', "notebook mục 4 · decision_branch.py --stage 1, pipeline.py --tune")}

{step("Teacher", "#7c3aed", "MedGemma sinh mục tiêu KD-R và KD-C (chỉ lúc train)", '''<p><b>KD-R — che vùng:</b></p><ol>
<li>MedGemma + adapter trả lời ảnh gốc: logp(đáp án đúng) = −0,2 → teacher <b>đúng</b>.</li>
<li>Che từng vùng, hỏi lại: che R01 → logp −2,0 → <b>r₁ = 1,8</b>; che R02 → logp −0,3 → <b>r₂ = 0,1</b>; thêm ô r∅.</li>
<li>Softmax(r / τ) → <b>π<sup>T</sup></b> = R01 0,80 · R02 0,12 · ∅ 0,08 → ghi vào <span class="m">cache/kd_r</span>.</li></ol>
<p><b>KD-C — lời giải thích:</b></p><ol>
<li>MedGemma viết: <i>“Blunting of the left costophrenic angle [R01]. Heart is enlarged [R02]. Effusion is due to heart failure.”</i></li>
<li>Tách mệnh đề, đối chiếu fact table: câu 1 ✓ · câu 2 ✓ (fact Cardiomegaly tại R02) · câu 3 ✗ (suy đoán nguyên nhân) → ghi vào <span class="m">cache/kd_c</span>.</li></ol>
<p class="note">Chạy theo shard, có ngân sách thời gian; thiếu MedGemma thì notebook dừng ngay từ đầu.</p>''', "notebook mục 5 · teacher/kd_r_targets.py, teacher/kd_c_targets.py")}

{step("GĐ 2", "#7c3aed", "Student học theo teacher (KD-R)", '''<ol>
<li><b>Cổng lọc</b> w = 1[teacher đúng] · 1[m ≥ δ] · c, với c = exp(logp / T), T fit trên cache:
 đúng ✓ · m = π<sup>T</sup>(G) = 0,80 ≥ δ ✓ · c = 0,85 → <b>w = 0,85</b>. Teacher sai hoặc nhìn chủ yếu vào R02 → w = 0.</li>
<li><b>Kiểm tra độ nhạy (§8)</b> trên cả cache: teacher không phản ứng khi che vùng đích → bỏ KD-R.</li>
<li>Train tiếp từ GĐ 1 với loss w · KL(π<sup>T</sup> ‖ pointer student) + faithfulness.</li>
<li>Song song <b>bản đối chứng</b> cùng lịch, λ_kd_r = 0 (dòng “Không KD” của Bảng E). Dự đoán lại, chọn lại ngưỡng.</li></ol>
<div class="ex">Sau GĐ 2: pointer = R01 0,78 · R02 0,12 · ∅ 0,10 — 0,12 trên R02 là tri thức “tim to đi kèm” từ teacher</div>''', "notebook mục 6 · kd_r_targets.py --gate --sensitivity, decision_branch.py --stage 2")}

{step("GĐ 3", "#ea580c", "Học viết và kiểm tra giải thích (KD-C)", '''<ul>
<li><b>Verifier</b> học phân loại mệnh đề supported / insufficient từ cache KD-C.</li>
<li><b>Generator S</b> (Flan-T5) học viết theo các câu đã lọc. Không có cache KD-C → học từ câu mẫu (dòng “S không KD”).</li></ul>''', "notebook mục 7 · models/verifier.py, models/generator_s.py")}

{step("Baseline", "#475569", "MedGemma trên cùng split", '''<p><b>Pretrained</b> (không adapter) và <b>B4</b> (+ adapter VinDr) trả lời val/test → đặt cạnh hệ thống đề xuất ở mọi bảng.</p>''', "notebook mục 8 · eval/medgemma_baseline.py")}

<div class="pb"></div>
<h2 class="b">Phần B — Dùng thật (notebook mục 9: ảnh test img_B, không còn MedGemma)</h2>
<p class="ctx">Đầu vào: ảnh <span class="m">img_B</span> + câu <i>“Where is the Pleural effusion?”</i></p>

{step("1", "#0b6bcb", "Detector đề xuất vùng", '''<p>Hộp detector: Cardiomegaly 0,92 · Cardiomegaly 0,40 · Pleural effusion 0,18 · Nodule 0,07 …</p>
<ul><li><b>Ngưỡng vùng 0,1</b> giữ hộp tràn dịch 0,18 (ngưỡng cũ 0,3 đã loại nó → câu không có hộp).</li>
<li><b>Giới hạn 8 vùng</b>: mỗi bệnh giữ hộp tốt nhất trước → tràn dịch không bị Cardiomegaly đẩy ra.</li></ul>
<div class="ex">Vùng: R01 Cardiomegaly · R02 Cardiomegaly · R03 Pleural effusion + A_thorax, A_heart, A_lung_left, A_lung_right</div>''', "data/regions.py")}

{step("2", "#0b6bcb", "Student chạy các head", '''<div class="ex">finding: Pleural effusion 0,62 · Cardiomegaly 0,91 … · side: left 0,88 · pointer: R03 0,70 · R01 0,15 · ∅ 0,15</div>''', "decision_branch.py predict")}

{step("3", "#0b6bcb", "Quyết định theo ngưỡng đã tune", '''<p>Pleural effusion 0,62 ≥ ngưỡng <span class="m">finding</span> → <b>có</b>. (Is_there / Yes_No còn qua ngưỡng
<span class="m">yes</span>, quét trên tune với câu âm tính tổng hợp.) Bên = left.</p>''', "inference/pipeline.py decide")}

{step("4", "#0b6bcb", "Answer Lock", '''<p>Đáp án khoá trước: <i>“Pleural effusion is on the left side.”</i> — lời giải thích không được đổi đáp án.</p>''', "inference/answer_lock.py")}

{step("5", "#0b6bcb", "Chọn bằng chứng và hộp", '''<p>Pointer chọn R03 = vùng tràn dịch đầu tiên → <span class="m">answer_box</span> = hộp R03. Pointer không chọn vùng tràn dịch nào → lấy vùng tràn dịch
relevance cao nhất. Không có vùng tràn dịch → không vẽ hộp (không bịa).</p>''', "pipeline.py answer_box")}

{step("6", "#ea580c", "Fact, giải thích, kiểm tra", '''<ul><li>Fact: “Pleural effusion · left · R03”, “Cardiomegaly · R01”, …</li>
<li>Template / generator S: <i>“Pleural effusion is seen on the left [R03]. Cardiomegaly is present [R01].”</i></li>
<li>Verifier: câu khớp fact và trích đúng vùng → supported; câu không bằng chứng bị bỏ.</li></ul>''', "facts/, inference/templates.py, verifier")}

{step("7", "#047857", "Chuỗi đầu ra (định dạng VinDr)", '''<pre>Pleural effusion is on the left side &lt;loc_612_540_905_830&gt;. Reasoning: Pleural effusion is seen
on the left [R03]. Cardiomegaly is present [R01].</pre>''', "eval/vindr_bridge.py")}

<h2 class="c">Phần C — Chấm điểm câu này (cũng mục 9)</h2>
<table class="tbl"><tr><th>Bảng</th><th>Câu này được tính thế nào</th></tr>
<tr><td><b>B (spec)</b> Grounding@0,5</td><td>IoU(hộp R03, gt_location_fixed) = 0,64 ≥ 0,5 → <b>trúng</b>; đáp án nêu đúng bệnh → Answer &amp; grounding cũng trúng</td></tr>
<tr><td><b>C (spec)</b></td><td>Câu 1 trích R03 trùng hộp tràn dịch của bác sĩ → citation đúng. Q-relevance: câu 1 nhắc bệnh được hỏi, câu 2 không</td></tr>
<tr><td><b>F (spec)</b> faithfulness</td><td>Che R03, chạy lại student → xác suất tràn dịch tụt dưới ngưỡng, đáp án đổi → vùng trích là vùng mô hình <b>thật sự dùng</b>. Đối chứng: che vùng ngẫu nhiên → không đổi</td></tr>
<tr><td><b>Bảng 4 VinDr</b></td><td>Gom chữ mọi câu trả lời của img_B: có “Pleural effusion”, ảnh có bệnh này → TP</td></tr>
<tr><td><b>Bảng 5–6 VinDr</b></td><td>Gom mọi hộp của img_B so với mọi hộp bác sĩ, không xét lớp</td></tr></table>


<p class="src">Dựng lại: python scripts/make_walkthrough_pdf.py · Công thức: docs/PIPELINE_VISUAL.pdf · Bản thuyết trình: docs/PIPELINE_DIAGRAM.pdf</p>
"""

CSS = """
@page { size: A4; margin: 11mm 12mm 10mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI","Noto Sans",system-ui,sans-serif; color: #1f2933; font-size: 9.6pt; line-height: 1.42;
       margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.kicker { font-size: 8pt; letter-spacing: 1.4px; text-transform: uppercase; color: #0b6bcb; font-weight: 700; }
h1 { font-size: 19pt; margin: 3px 0 4px; letter-spacing: -.3px; }
.lead { color: #475569; margin: 0 0 6px; }
h2 { font-size: 13pt; margin: 12px 0 6px; padding-bottom: 3px; border-bottom: 2px solid; }
h2.a { color: #7c3aed; } h2.b { color: #0b6bcb; } h2.c { color: #047857; } h2 { border-color: currentColor; }
.ctx { background: #f8fafc; border-radius: 6px; padding: 5px 9px; margin: 0 0 7px; }
.warn { background: #fff7ed; border-left: 3px solid #ea580c; padding: 5px 9px; margin: 6px 0; font-size: 9pt; }
.step { border-left: 4px solid; background: #fbfcfe; border-radius: 0 7px 7px 0; padding: 6px 10px 5px; margin: 0 0 7px; break-inside: avoid; }
.sh { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 7px; font-size: 10.6pt; margin-bottom: 3px; }
.no { color: #fff; font-weight: 800; border-radius: 5px; padding: 0 7px; font-size: 9.5pt; white-space: nowrap; }
.where { margin-left: auto; font-family: "Cascadia Mono", Consolas, monospace; font-size: 7.6pt; color: #64748b; }
.step ol, .step ul { margin: 2px 0 2px 18px; padding: 0; } .step li { margin: 1px 0; } .step p { margin: 2px 0; }
.ex { background: #eef6ff; border-radius: 5px; padding: 3px 8px; margin: 3px 0; font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.4pt; }
.m { font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.6pt; }
pre { background: #0f172a; color: #e2e8f0; border-radius: 6px; padding: 7px 10px; font-size: 8.3pt; white-space: pre-wrap; margin: 3px 0; }
.tbl { border-collapse: collapse; width: 100%; font-size: 9pt; break-inside: avoid; }
.tbl th { background: #047857; color: #fff; text-align: left; padding: 4px 7px; }
.tbl td { padding: 4px 7px; border-bottom: 1px solid #e2e8f0; vertical-align: top; } .tbl td:first-child { width: 24%; }
.pb { break-before: page; }
.flow { break-inside: avoid; }
h3 { font-size: 11pt; color: #7c3aed; margin: 9px 0 4px; }
.two { display: flex; gap: 12px; align-items: flex-start; break-inside: avoid; } .two > div { flex: 1; min-width: 0; }
.fig { flex: 0 0 37% !important; } .fig svg { width: 100%; height: auto; display: block; }
.tbl.s { font-size: 8.5pt; } .tbl.s th { background: #7c3aed; } .tbl.s td:first-child { width: auto; white-space: nowrap; }
.note { font-size: 8.6pt; color: #334155; background: #f1f5f9; border-radius: 5px; padding: 4px 8px; margin: 5px 0; }
.keep { break-inside: avoid; }
.src { color: #64748b; font-size: 8pt; margin-top: 6px; }
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "PIPELINE_EXAMPLE.pdf"))
    ap.add_argument("--keep-html", action="store_true")
    args = ap.parse_args()
    html_path = os.path.splitext(args.out)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write('<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>EvidenceKD-MedVQA — ví dụ xuyên suốt</title>'
                f"<style>{CSS}</style></head><body>{BODY}</body></html>")
    browser = find_browser()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={args.out}", "file:///" + html_path.replace("\\", "/")],
                   check=False, capture_output=True)
    if not args.keep_html and os.path.exists(html_path):
        os.remove(html_path)
    if not os.path.exists(args.out):
        raise SystemExit(f"[example] {browser} produced no file")
    print(f"[example] wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
