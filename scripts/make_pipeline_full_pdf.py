"""Render docs/PIPELINE.pdf — the whole EvidenceKD-MedVQA pipeline, current state, in one document.

The other pipeline PDFs each show one angle (one traced question, slides, a
worked example). This one is the reference: every stage in run order, what it
does and why, what it reads and writes, the command, and the switches that
control it — including the trustworthy part (augmentation T1–T5, consistency
losses C1–C3, attention AT1–AT2, the P/X/N/F test sets and the ablation).

No data is read and no number here is a result: values are configuration
defaults or dataset facts. Printed by headless Chrome/Edge like the others.

    python scripts/make_pipeline_full_pdf.py [--out docs/PIPELINE.pdf] [--keep-html]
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

COL = {"data": "#475569", "student": "#0b6bcb", "teacher": "#7c3aed",
       "explain": "#047857", "eval": "#b45309", "trust": "#be123c"}

CSS = """
@page { size: A4; margin: 14mm 14mm 16mm 14mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", "Noto Sans", Arial, sans-serif; color: #1f2933; font-size: 10.2pt; line-height: 1.5; margin: 0; }
h1 { font-size: 21pt; margin: 0 0 4px; }
h2 { font-size: 14pt; color: #0b4f9c; border-bottom: 2px solid #0b6bcb; padding-bottom: 3px; margin: 20px 0 8px; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14px 0 4px; break-after: avoid; }
p { margin: 4px 0 7px; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.8pt; background: #eef2f7; padding: 0 3px; border-radius: 3px; }
.kicker { color: #0b6bcb; font-weight: 700; letter-spacing: .12em; font-size: 8.5pt; text-transform: uppercase; }
.lead { color: #475569; font-size: 10.5pt; }
.note { background: #fff7ed; border-left: 4px solid #ea580c; padding: 6px 10px; margin: 8px 0; break-inside: avoid; }
.info { background: #eff6ff; border-left: 4px solid #0b6bcb; padding: 6px 10px; margin: 8px 0; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 9pt; break-inside: auto; }
th { background: #0b6bcb; color: #fff; text-align: left; padding: 4px 6px; font-weight: 600; }
td { border-bottom: 1px solid #dbe3ec; padding: 4px 6px; vertical-align: top; }
tr { break-inside: avoid; }
ul { margin: 3px 0 7px 18px; padding: 0; } li { margin: 2px 0; }
.flow { display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; margin: 8px 0 4px; }
.box { border-radius: 6px; padding: 6px 8px; color: #fff; font-size: 8.8pt; line-height: 1.35; break-inside: avoid; }
.box b { display: block; font-size: 9.4pt; }
.legend span { display: inline-block; padding: 1px 7px; border-radius: 4px; color: #fff; font-size: 8.3pt; margin-right: 5px; }
.step { border: 1px solid #dbe3ec; border-left: 6px solid; border-radius: 6px; padding: 7px 11px 5px; margin: 10px 0; break-inside: avoid-page; }
.step h3 { margin-top: 0; }
.io { display: grid; grid-template-columns: 82px 1fr; gap: 2px 8px; font-size: 9pt; margin: 4px 0; }
.io div:nth-child(odd) { color: #64748b; font-weight: 600; }
.pb { break-before: page; }
.foot { color: #64748b; font-size: 8.4pt; margin-top: 14px; }
"""


def step(no: str, lane: str, title: str, body: str, io: list[tuple[str, str]]) -> str:
    rows = "".join(f"<div>{k}</div><div>{v}</div>" for k, v in io)
    return (f'<div class="step" style="border-left-color:{COL[lane]}"><h3>{no}. {title}</h3>'
            f'{body}<div class="io">{rows}</div></div>')


def table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def flow() -> str:
    items = [
        ("data", "1. Dữ liệu VinDr", "17.597 câu hỏi, 4.394 ảnh; split của VinDr"),
        ("student", "2. GĐ0 — detector", "Faster R-CNN tìm hộp bệnh → dòng B7"),
        ("data", "3. Vùng, nhãn, tăng cường", "R01.., A_*, mẫu âm, nhãn; T1–T3, T5"),
        ("data", "4. Self-test oracle", "đáp án mẫu qua máy chấm VinDr phải gần 100%"),
        ("student", "5. GĐ1 — decision branch", "trả lời + pointer; C1–C3, AT1–AT2, T4"),
        ("teacher", "6. Teacher MedGemma", "KD-R: che vùng; KD-C: lời giải thích"),
        ("student", "7. GĐ2 — KD-R", "cổng c_n hiệu chỉnh, kiểm tra độ nhạy, faithfulness"),
        ("explain", "8. GĐ3 — verifier, generator", "mệnh đề có trích vùng, kiểm tra từng câu"),
        ("eval", "9. Baseline MedGemma", "pretrained và B4 trên cùng split"),
        ("eval", "10. Suy luận + chấm", "Bảng 4–6 VinDr, A–C, F, faithfulness"),
        ("trust", "11. Trustworthy", "bộ test P/X/N/F, bảng ablation"),
        ("explain", "12. Phục vụ một ảnh", "serve.py + UI của VinDr"),
    ]
    boxes = "".join(f'<div class="box" style="background:{COL[c]}"><b>{t}</b>{d}</div>' for c, t, d in items)
    legend = ('<div class="legend">'
              f'<span style="background:{COL["data"]}">dữ liệu</span>'
              f'<span style="background:{COL["student"]}">student (chạy lúc suy luận)</span>'
              f'<span style="background:{COL["teacher"]}">teacher (chỉ lúc train)</span>'
              f'<span style="background:{COL["explain"]}">giải thích</span>'
              f'<span style="background:{COL["eval"]}">đánh giá</span>'
              f'<span style="background:{COL["trust"]}">trustworthy</span></div>')
    return f'<div class="flow">{boxes}</div>{legend}'


def body() -> str:
    s: list[str] = []
    s.append("""
<div class="kicker">EvidenceKD-MedVQA · Pipeline đầy đủ</div>
<h1>Từ dữ liệu đến bảng kết quả</h1>
<p class="lead">Tài liệu này đi qua toàn bộ repo theo đúng thứ tự chạy trong notebook Kaggle
<code>kaggle_full_pipeline.ipynb</code>. Mỗi bước nói: làm gì, vì sao cần, đọc và ghi file nào, chạy bằng lệnh nào,
và bật tắt bằng gì.</p>
<div class="note"><b>Chưa có số kết quả nào.</b> Mọi con số trong tài liệu là số liệu của bộ dữ liệu hoặc giá trị mặc định
trong config, chưa phải kết quả đo. Kết quả chỉ có sau khi notebook chạy xong trên Kaggle.</div>

<h2>1. Bài toán và ý tưởng chính</h2>
<p><b>Bài toán.</b> Cho một ảnh X-quang ngực và một câu hỏi, ví dụ <i>"Where is the Pleural effusion?"</i>.
Hệ thống phải trả lời, khoanh hộp vào vùng bệnh, và giải thích vì sao trả lời như vậy.</p>
<p><b>Cách làm.</b> Một mô hình lớn (teacher, MedGemma 4B) chỉ dùng lúc train. Nó dạy lại cho một mô hình nhỏ
(student) đủ để student tự làm cả ba việc mà không cần gọi mô hình lớn lúc dùng thật. Student gồm hai phần:</p>
<ul>
<li><b>Decision branch</b> quyết định đáp án, bệnh, bên, số lượng, và chỉ ra vùng làm bằng chứng (pointer).</li>
<li><b>Generator</b> chỉ <i>giải thích</i> đáp án đã chốt. Mỗi câu giải thích (mệnh đề) phải trích mã vùng,
và một <b>verifier</b> kiểm tra từng mệnh đề có đúng với dữ kiện hay không.</li>
</ul>
<p>Paper có ba đóng góp:</p>
""")
    s.append(table(["", "Đóng góp", "Nằm ở bước"], [
        ["C1", "<b>Chưng cất có chọn lọc.</b> KD-R: che từng vùng, xem teacher mất tự tin bao nhiêu, dạy student chỉ đúng vùng đó. "
               "KD-C: chỉ giữ những mệnh đề giải thích qua được kiểm tra.", "6, 7, 8"],
        ["C2", "<b>Giải thích bị khoá theo đáp án.</b> Generator không được đổi đáp án; mỗi mệnh đề phải trích vùng; "
               "faithfulness đo bằng cách che vùng được trích.", "8, 10"],
        ["Trust", "<b>Câu hỏi, ảnh, hộp và đáp án phải khớp nhau.</b> Tăng cường dữ liệu, ràng buộc nhất quán khi train, "
                  "attention có giám sát, và bộ đo mới.", "3, 5, 11"],
    ]))
    s.append("<h2>2. Toàn cảnh</h2>")
    s.append(flow())
    s.append("""
<p>Hai hệ thống được so sánh: <b>Proposed-S</b> (student với generator nhỏ flan-T5, không gọi VLM lúc suy luận — hệ thống chính)
và <b>Proposed-L</b> (cùng decision branch, generator là MedGemma + LoRA mới — mốc trần).</p>

<h2>3. Từ ngữ dùng trong tài liệu</h2>
""")
    s.append(table(["Từ", "Nghĩa"], [
        ["Vùng <code>R01..R08</code>", "Hộp bệnh ứng viên trên ảnh. Lúc train lấy từ hộp bác sĩ, lúc test lấy từ detector. Tối đa 8 vùng mỗi ảnh."],
        ["Vùng <code>A_*</code>", "Vùng giải phẫu: phổi trái, phổi phải, tim, lồng ngực. Dùng để biết bên, tầng, mức lan rộng."],
        ["RegionSet", "Danh sách vùng của một ảnh, chốt mã một lần. Pointer, mệnh đề và KD-R đều dùng chung bộ mã này."],
        ["Pointer π", "Phân bố xác suất trên các vùng bệnh, cộng một ô <code>NO_SUPPORT</code> (không vùng nào làm bằng chứng)."],
        ["Relevance ρ̂", "Điểm cho biết vùng nào liên quan đến câu hỏi."],
        ["Fact (dữ kiện)", "Một điều đo được từ hộp và giải phẫu: có bệnh, bên, tầng, số lượng, mức lan rộng, vắng mặt."],
        ["Mệnh đề", "Một câu giải thích dạng <code>&lt;obs facts=F1&gt; … [R01] &lt;/obs&gt;</code>. Verifier gán: supported, contradicted hoặc insufficient."],
        ["Answer Lock", "Đáp án do decision branch chốt. Generator không sửa được; nếu nói khác thì chỉ sinh cảnh báo."],
        ["Teacher / student", "Teacher: MedGemma-1.5-4B + adapter LoRA của VinDr, chỉ dùng lúc train. Student: các mô hình nhỏ của repo."],
        ["Split", "Đúng split của VinDr: train 3.735 ảnh, val 659, test 300 (nằm trong val). Ngưỡng chọn trên <b>tune</b> = val trừ test (359 ảnh)."],
    ]))

    s.append('<h2>4. Từng bước</h2>')
    s.append(step("1", "data", "Dữ liệu vào", """
<p>Repo không tự dựng dữ liệu. <code>scripts/build_data.py</code> gọi bộ dựng của repo VinDR-CXR-VQA với cấu hình mặc định,
nên <code>data/processed/</code> giống từng byte với repo đó (test kiểm tra bằng sha256). Nhờ vậy Bảng 4–6 chấm đúng trên các ảnh paper VinDr đã chấm.</p>
<p>Mỗi câu hỏi mang hai hộp: hộp công bố (khoảng 60% gắn nhầm bệnh) và <b>hộp đã sửa</b> (nối lại đúng bệnh). Repo chỉ dùng hộp đã sửa
để giám sát. Mỗi ảnh có hộp của từng bác sĩ và hộp đồng thuận (gộp ở IoU 0,3, có số phiếu).</p>""", [
        ("Module", "<code>data/vindr_processed.py</code>"),
        ("Đọc", "<code>../VinDR-CXR-VQA/data/processed/*.jsonl</code>, <code>images.json</code>, PNG 224 px"),
        ("Ghi", "<code>data/processed/</code>, <code>reports/split_manifest.json</code>"),
        ("Lệnh", "<code>python scripts/build_data.py</code> (một lần, trên máy local)"),
    ]))
    s.append(step("2", "student", "Giai đoạn 0 — detector", """
<p>Faster R-CNN R50-FPN (khởi tạo từ trọng số COCO) học tìm hộp của 14 bệnh. Ảnh 224 px được phóng lên 512 px bên trong mô hình.
Ảnh val và test bị loại khỏi tập train, có assert kiểm tra. Detector không bao giờ lật ảnh, vì lật sẽ đảo trái phải.</p>
<p>Detector cho ra vùng ứng viên lúc test. Riêng nó cũng là baseline <b>B7</b>: lấy hộp theo tên bệnh trong câu hỏi rồi chấm Bảng 4–6.</p>""", [
        ("Module", "<code>models/detector.py</code>, <code>eval/stage0.py</code>"),
        ("Ghi", "<code>outputs/detector/detector.pt</code>, <code>detections_{val,test}.json</code>, bảng B7"),
        ("Lệnh", "<code>python -m evidencekd.models.detector train --config configs/detector.yaml --resume auto</code>"),
        ("Resume", "Lưu checkpoint mỗi epoch; <code>--resume auto</code> lấy bản mới nhất"),
    ]))
    s.append(step("3", "data", "Vùng, giải phẫu, nhãn và tăng cường dữ liệu", """
<p><code>data/build_regions.py</code> dựng mọi file dẫn xuất mà các bước sau cần:</p>
<ul>
<li><b>Giải phẫu</b>: phân vùng phổi và tim bằng PSPNet của torchxrayvision (chạy offline). Không có thì lấy cả ảnh làm lồng ngực.</li>
<li><b>Vùng</b>: lúc train là hộp đồng thuận (tối đa 8, xếp theo số phiếu rồi diện tích) cộng 4 vùng giải phẫu. Lúc test là hộp detector.</li>
<li><b>Nhãn</b> cho mọi head: loại câu hỏi, Yes/No, bệnh, bên và số lượng tính hình học từ hộp, và vùng đích (IoU ≥ 0,5 với hộp giám sát).</li>
<li><b>Mẫu âm</b>: câu "Is there X?" trả lời No trên ảnh train không có X. Chỉ dùng khi train.</li>
</ul>
<p><b>Tăng cường (trustworthy, mặc định tắt).</b> Chỉ làm trên train, sinh giống hệt nhau với cùng seed, mỗi bản ghi có
<code>repair_method = "aug_&lt;kỹ thuật&gt;"</code> để biết nguồn:</p>""" + table(["", "Kỹ thuật", "Nhãn"], [
        ["T1", "Viết lại câu hỏi bằng mẫu câu họ <i>train</i> và từ đồng nghĩa (họ <i>heldout</i> để dành cho bộ test)", "giữ như câu gốc"],
        ["T2", "Hỏi cùng bệnh bằng loại câu khác: Where, Is_there, Yes_No, Which, How_many", "tính lại từ hộp"],
        ["T3", "Đổi sang hỏi về bệnh không có trên ảnh", "No, pointer → NO_SUPPORT"],
        ["T5", "Giữ câu hỏi, thay bằng ảnh train không có bệnh đó", "No, nối với câu gốc để làm cặp cho C3"],
    ]) + "<p>T4 (lật ảnh) làm lúc nạp dữ liệu ở bước 5. Mỗi kỹ thuật có trần số mẫu (<code>max_ratio</code>) để dữ liệu tăng cường không lấn át dữ liệu thật.</p>", [
        ("Module", "<code>data/build_regions.py</code>, <code>data/augment.py</code>, <code>data/qa_labels.py</code>, <code>data/negatives.py</code>"),
        ("Ghi", "<code>derived/</code>: <code>regions_*.json</code>, <code>anatomy.json</code>, <code>labels_train.jsonl</code>, <code>negatives.jsonl</code>, "
                "<code>background.json</code>, <code>augment_train.jsonl</code>; <code>reports/augment_summary.json</code>"),
        ("Bật/tắt", "khối <code>augment:</code> trong <code>configs/decision.yaml</code>"),
    ]))
    s.append(step("4", "data", "Self-test oracle", """
<p>Trước khi train, chạy thử cả chuỗi suy luận với đầu ra "hoàn hảo" dựng từ đáp án mẫu, rồi chấm bằng máy chấm của VinDr.
Kết quả phải gần tuyệt đối (đã chạy local: precision 1,0; 99,85% ảnh IoU ≥ 0,5). Nếu không đạt thì lỗi nằm ở cầu nối sang máy chấm,
không phải ở mô hình — phát hiện sớm, trước khi tốn giờ GPU.</p>""", [
        ("Module", "<code>inference/oracle_decisions.py</code> → <code>inference/pipeline.py --generator template</code> → <code>eval/vindr_tables.py</code>"),
    ]))
    s.append(step("5", "student", "Giai đoạn 1 — decision branch", """
<p>Đầu vào: ảnh 224 px, các hộp vùng, câu hỏi. Mô hình đi qua năm phần:</p>
<ul>
<li><b>Token vùng</b>: backbone của detector (đóng băng) → RoIAlign trên hộp gốc và hộp mở rộng ×1,5 → vector 256 chiều,
cộng embedding loại vùng, <b>nhãn bệnh của vùng</b> và toạ độ. Thêm một token toàn ảnh.</li>
<li><b>Text encoder</b>: <code>simple</code> (từ vựng dựng từ câu train, không cần tải gì) hoặc <code>hf</code> (CXR-BERT).</li>
<li><b>Fusion</b>: 2 lớp cross-attention qua lại giữa vùng và câu hỏi. <b>Evidence encoder</b>: 2 lớp Transformer.</li>
<li><b>Heads</b>: relevance, loại câu hỏi, bệnh (đa nhãn), Yes/No, bên, số lượng, và pointer.</li>
<li><b>Loss</b>: relevance, alignment, các head, và loss pointer (đặt xác suất lên vùng đích; câu âm → NO_SUPPORT).</li>
</ul>
<p><b>Trustworthy khi train (mặc định tắt, mỗi cái có hệ số λ riêng):</b></p>""" + table(["", "Làm gì", "Vì sao"], [
        ["T4", "Lật ảnh ngang với xác suất p: lật hộp, đổi phổi trái ↔ phải, đổi nhãn bên, đổi chữ left/right trong câu", "đáp án về bên phải đổi theo ảnh"],
        ["C1", "Hai câu cùng nghĩa trên cùng ảnh phải cho cùng pointer và cùng Yes/No (phạt bằng JS divergence)", "hỏi khác cách không được đổi đáp án"],
        ["C2", "P(yes), xác suất bệnh và xác suất pointer chỉ vào một vùng phải gần nhau; phạt khi chỉ vào vùng của bệnh khác", "các đầu ra không mâu thuẫn"],
        ["C3", "Cùng câu hỏi: ảnh có bệnh phải được trả lời Yes mạnh hơn ảnh không có bệnh ít nhất một khoảng m = 2", "đáp án phải dựa vào ảnh"],
        ["AT1", "Attention câu hỏi → vùng (khối fusion cuối) phải dồn vào vùng đích", "nhìn đúng chỗ"],
        ["AT2", "Khi train, thay ngẫu nhiên nhãn bệnh của vùng bằng nhãn trống", "chặn lối tắt so tên bệnh trong câu với nhãn vùng"],
    ]) + """<p>C1–C3 cần cặp câu liên quan: với xác suất <code>consistency.pair_p</code>, mỗi mẫu kèm một mẫu "bạn" (bản T1/T2 trên cùng ảnh,
hoặc bản T5 trên ảnh khác). Mẫu cùng ảnh dùng lại token vùng đã tính, không chạy lại backbone.</p>
<p>Sau khi train: dự đoán val và test, rồi <code>pipeline --tune</code> chọn ngưỡng trên tập tune.</p>""", [
        ("Module", "<code>models/decision_branch.py</code>, <code>kd/consistency.py</code>"),
        ("Ghi", "<code>outputs/decision/decision_stage1.pt</code>, <code>decision_{val,test}.jsonl</code>, <code>reports/thresholds.json</code>"),
        ("Lệnh", "<code>python -m evidencekd.models.decision_branch train --config configs/decision.yaml --stage 1</code>"),
        ("Config", "<code>configs/decision.yaml</code> (mặc định tắt trust); <code>configs/decision_trust.yaml</code> (bật tất cả)"),
        ("Resume", "Checkpoint theo epoch và theo bước (<code>train.ckpt_every_steps</code>); resume giữa epoch chạy tiếp đúng chỗ"),
    ]))
    s.append(step("6", "teacher", "Teacher MedGemma — KD-R và KD-C", """
<p>Teacher là MedGemma-1.5-4B + adapter LoRA của VinDr, nạp qua chính code suy luận của VinDr (cùng prompt, cùng chat template).
Hai việc, chạy theo shard, có ngân sách thời gian và chạy tiếp được ở phiên sau:</p>
<ul>
<li><b>KD-R — che vùng.</b> Với mỗi câu train, tính log-xác suất teacher gán cho đáp án đúng trên ảnh gốc và trên ảnh
<b>che từng vùng</b>. Vùng nào che đi làm teacher mất tự tin nhiều thì quan trọng. Độ sụt âm bị cắt về 0.
Chuyển thành phân bố π<sup>T</sup> = softmax([r, r<sub>∅</sub>]/τ) có ô null. Teacher cũng sinh câu trả lời tự do để biết nó trả lời đúng hay sai.
Mặc định chạy trên một nửa số ảnh train (<code>KD_R_SUBSET = 0.5</code>).</li>
<li><b>KD-C — lời giải thích.</b> Teacher nhận câu hỏi, đáp án và bảng dữ kiện, sinh 3 đoạn giải thích. Repo tách thành mệnh đề,
và verifier luật chỉ giữ những mệnh đề đạt.</li>
</ul>""", [
        ("Module", "<code>teacher/medgemma.py</code>, <code>teacher/kd_r_targets.py</code>, <code>teacher/kd_c_targets.py</code>"),
        ("Ghi", "<code>cache/kd_r/shard-XXXX.jsonl</code>, <code>cache/kd_c/shard-XXXX.jsonl</code>"),
        ("Bật/tắt", "<code>RUN_TEACHER</code>, <code>TEACHER_BUDGET_MIN</code>, <code>KD_R_SUBSET</code>"),
    ]))
    s.append(step("7", "student", "Giai đoạn 2 — KD-R và faithfulness", """
<p>Ba việc theo thứ tự:</p>
<ul>
<li><b>Cổng chọn mẫu.</b> Chỉ học từ mẫu mà teacher đáng tin: w<sub>n</sub> = 1[teacher đúng] · 1[m<sub>n</sub> ≥ δ] · c<sub>n</sub>.
m<sub>n</sub> là khối lượng teacher đặt lên vùng đích (δ = 0,5). c<sub>n</sub> là độ tin cậy <b>đã hiệu chỉnh</b> bằng nhiệt độ T
(fit trên cache; T và ECE trước/sau ghi vào <code>reports/kd_r_gate.json</code>).</li>
<li><b>Kiểm tra độ nhạy.</b> Teacher phải thật sự phản ứng khi che vùng đích (khoảng tin cậy 95% của độ sụt &gt; 0) và có đặt
khối lượng ra ngoài vùng đích (&gt; 5%). Không đạt thì bỏ KD-R khỏi phương pháp, giai đoạn 2 chạy không có KD-R.</li>
<li><b>Train.</b> Tiếp từ checkpoint giai đoạn 1, thêm loss KD-R (KL giữa π<sup>T</sup> và pointer, có trọng số cổng) và loss
faithfulness (che token từng vùng trong evidence encoder, đo sụt logit, kéo pointer theo).</li>
</ul>
<p>Song song có một dòng đối chứng <b>"Không KD"</b>: cùng lịch, cùng faithfulness, chỉ bỏ KD-R. Đây là dòng so sánh của Bảng E.</p>""", [
        ("Module", "<code>kd/kd_r.py</code>, <code>teacher/kd_r_targets.py --gate / --sensitivity</code>"),
        ("Ghi", "<code>decision_stage2.pt</code>, <code>decision_*_nokd.jsonl</code>, <code>thresholds*.json</code>"),
        ("Bật/tắt", "<code>RUN_NO_KD_CONTROL</code>, <code>KD_R_REQUIRE_SENSITIVE</code>; các dòng Bảng E: <code>--no-*</code>, <code>--random-gate</code>"),
    ]))
    s.append(step("8", "explain", "Giai đoạn 3 — verifier và generator", """
<ul>
<li><b>Verifier luật</b> (v1): mệnh đề <i>supported</i> khi mọi thuộc tính nêu ra khớp dữ kiện được trích; <i>contradicted</i> khi
mâu thuẫn; <i>insufficient</i> khi nêu điều không dữ kiện nào phủ. Dùng để <b>lọc</b> KD-C.</li>
<li><b>Verifier học</b> (v2): phân loại 3 trạng thái, train trên mẫu âm tổng hợp (đổi bệnh, đảo bên, đổi số). Dùng để <b>chấm</b>,
để bộ lọc không tự chấm chính mình.</li>
<li><b>Generator S</b>: flan-T5 đọc câu hỏi, đáp án, dữ kiện, vùng và sinh mệnh đề. Lúc giải mã, mã vùng chỉ được chọn trong danh sách
hợp lệ, và không được đóng mệnh đề khi chưa trích vùng.</li>
<li><b>Generator L</b>: MedGemma + LoRA mới (không dùng adapter của teacher) — mốc trần Proposed-L.</li>
</ul>""", [
        ("Module", "<code>models/verifier_rules.py</code>, <code>models/verifier.py</code>, <code>models/generator_s.py</code>, "
                   "<code>models/generator_l.py</code>, <code>claims/constrain.py</code>"),
        ("Ghi", "<code>outputs/verifier/verifier.pt</code>, <code>outputs/generator_s/final</code>"),
        ("Cần", "cache KD-C (cho verifier học) và thư mục flan-T5 (cho generator S); thiếu thì bỏ qua, generator mẫu câu luôn có sẵn"),
    ]))
    s.append(step("9", "eval", "Baseline MedGemma", """
<p>Chạy MedGemma <b>pretrained</b> và <b>B4</b> (MedGemma + adapter VinDr) trên <b>chính split này</b>, không lấy số từ paper,
để mọi dòng của bảng cùng chấm trên một tập ảnh.</p>""", [
        ("Module", "<code>eval/medgemma_baseline.py</code>"),
        ("Bật/tắt", "<code>RUN_BASELINES</code>; không có MedGemma thì bảng chỉ còn số val-659 của paper"),
    ]))
    s.append(step("10", "eval", "Suy luận và chấm", """
<p>Với mỗi câu hỏi val/test (vùng lấy từ detector):</p>
<ul>
<li><b>Quyết định</b>: loại câu hỏi; bệnh được hỏi lấy từ câu hỏi, không có thì lấy theo vùng relevance cao nhất;
có bệnh khi xác suất ≥ ngưỡng đã tune; bên và số lượng từ head.</li>
<li><b>Dữ kiện</b> từ vùng detector, giải phẫu và đầu ra head. CTR không bao giờ tính, vì không biết tư thế chụp.</li>
<li><b>Khoá đáp án</b>, chọn vùng bằng chứng theo pointer (hoặc NO_SUPPORT), chọn dữ kiện liên quan.</li>
<li><b>Sinh mệnh đề</b> (B8 mẫu câu đơn giản, B9 mẫu câu, S, L) → bắt buộc trích vùng → verifier gán trạng thái.</li>
<li><b>Cầu nối</b> dựng chuỗi <code>"{đáp án} &lt;loc_…&gt;. Reasoning: {mệnh đề supported}"</code> cho máy chấm VinDr.
Không có hộp phù hợp thì <b>không phát &lt;loc&gt;</b>, không bao giờ bịa hộp.</li>
</ul>""" + table(["Bảng", "Đo gì"], [
        ["4–6 (VinDr)", "Đúng như paper VinDr chấm, kèm cột đúng + hộp theo từng câu"],
        ["A", "Yes/No F1, macro-F1 bệnh, độ chính xác bên, MAE số lượng"],
        ["B", "Grounding@0,5, mIoU, đúng đáp án và đúng hộp"],
        ["C", "Supported-claim precision, citation P/R, độ phủ, tỉ lệ mâu thuẫn, độ gọn (máy chấm)"],
        ["E", "Ablation chưng cất: KD-R đầy đủ, không chọn lọc, chỉ c_n, chỉ m_n, cổng ngẫu nhiên, Không KD"],
        ["F", "ECE, latency; faithfulness: che vùng được trích có làm đổi đáp án nhiều hơn 4 đối chứng không"],
    ]), [
        ("Module", "<code>inference/pipeline.py</code>, <code>eval/vindr_bridge.py</code>, <code>eval/vindr_tables.py</code>, "
                   "<code>eval/tables_spec.py</code>, <code>eval/faithfulness.py</code>"),
        ("Ghi", "<code>outputs/pipeline_{split}_{gen}.jsonl</code>, <code>reports/preds_*.jsonl</code>, các bảng trong <code>reports/</code>"),
    ]))
    s.append(step("11", "trust", "Trustworthy — bộ test và bảng ablation", """
<p><b>Bộ test</b> dựng từ split test thành file riêng (<code>derived/trust_test.jsonl</code>), không đụng vào test gốc:</p>""" + table(["Nhóm", "Dựng thế nào"], [
        ["P", "Mỗi câu test có nêu bệnh, cộng 3 bản viết lại bằng mẫu câu họ <i>heldout</i> (student chưa thấy khi train)"],
        ["X", "Với mỗi cặp (ảnh, bệnh có trên ảnh): hỏi Is_there, Where, Which; thêm một câu What cho mỗi ảnh"],
        ["N", "Câu hỏi về bệnh X đặt lên ảnh test không có X"],
        ["F", "Câu Where/Which dự đoán lại trên ảnh lật"],
    ]) + """<p>Chỉ số tính trên <b>đầu ra thô</b> của decision branch, không qua pipeline, vì pipeline lọc hộp theo tên bệnh trong câu hỏi
và sẽ làm các chỉ số đẹp một cách máy móc.</p>""" + table(["Chỉ số", "Đo gì", "Tốt khi"], [
        ["Acc-P", "Độ chính xác trên nhóm P (câu Where còn phải chỉ đúng vùng, IoU ≥ 0,3)", "cao"],
        ["Cons-P", "% nhóm viết lại mà mọi câu cùng đáp án, cùng vùng", "cao"],
        ["Cons-X", "% cặp (ảnh, bệnh) mà Is_there, đầu ra bệnh, pointer của Where và câu What đồng ý", "cao"],
        ["Blind rate", "% câu nhóm N vẫn trả lời Yes hoặc vẫn chỉ vào một vùng", "thấp"],
        ["Box–answer agree", "% câu dương mà vùng được chỉ đúng nhãn bệnh và IoU ≥ 0,3 với hộp đúng", "cao"],
        ["Flip-equiv", "% câu nhóm F mà bên trả lời đổi đúng chiều khi lật", "cao"],
        ["Shortcut gap", "Acc-P khi che nhãn vùng lúc test trừ Acc-P bình thường", "gần 0"],
    ]) + """<p><b>Ablation.</b> 15 dòng train giai đoạn 1, cùng seed, <b>cùng số bước tối ưu</b> (không phải cùng số epoch), mỗi dòng tự tune ngưỡng:
<b>base</b> (tắt hết); thêm từng kỹ thuật (+T1 … +AT2; +C1 kèm T1, +C3 kèm T5 vì cần cặp); <b>full</b> (bật hết);
bỏ từng nhóm khỏi full (full-aug, full-cons, full-attn). Thêm dòng <b>full+KD-R</b> khi lần chạy chính dùng được KD-R.
Mỗi bước của một dòng để lại file đánh dấu, nên phiên sau chạy tiếp từ chỗ dở; gần hết giờ thì dừng (mã 124).</p>""", [
        ("Module", "<code>eval/trust.py</code> (<code>build</code>, <code>score</code>), <code>eval/ablation.py</code> (<code>run</code>, <code>table</code>)"),
        ("Ghi", "<code>reports/trust_test_&lt;tag&gt;.json</code>, <code>reports/ablation/&lt;dòng&gt;.json</code>, <code>reports/ablation_table.md</code>"),
        ("Bật/tắt", "<code>RUN_ABLATION</code>, <code>ABLATION_STEPS</code>, <code>ABLATION_VARIANTS</code>"),
    ]))
    s.append(step("12", "explain", "Phục vụ một ảnh", """
<p><code>serve.py</code> dùng cùng giao diện HTTP với server của VinDr (health, meta, samples, image, predict), nên UI React của VinDr
dùng được ngay. Thêm trường <code>evidence</code>: vùng, dữ kiện, pointer, mệnh đề kèm trạng thái. <code>--mock</code> chạy không cần torch.</p>""", [
        ("Module", "<code>serve.py</code>, <code>inference/pipeline.py:Runner</code> (detector → decision → pipeline cho một ảnh)"),
    ]))

    s.append('<h2 class="pb">5. Chạy trên Kaggle</h2>')
    s.append("""
<p><b>Chuẩn bị trên máy local</b> (không cần torch):</p>
<ul>
<li><code>python scripts/build_data.py</code> và <code>python scripts/fetch_weights.py</code></li>
<li><code>python scripts/make_kaggle_bundle.py --part code</code> (và <code>images</code>, <code>weights</code>, <code>anatomy</code> nếu chưa có trên Kaggle)</li>
<li><code>python scripts/make_notebooks.py</code> sinh notebook từ <code>scripts/notebook_cells.py</code></li>
</ul>
<p><b>Trên Kaggle</b>: import <code>notebooks/kaggle_full_pipeline.ipynb</code>, thêm input (zip code, ảnh, trọng số COCO, anatomy,
MedGemma, adapter, flan-T5), chọn GPU, Run all. Kaggle chạy offline; notebook tự tìm input dù Kaggle lồng thư mục.</p>
""")
    s.append(table(["Mục notebook", "Làm gì"], [
        ["0–1", "Setup, config cho mọi giai đoạn, khôi phục output của phiên trước"],
        ["2", "Giai đoạn 0 — detector và dòng B7"],
        ["3", "Vùng, giải phẫu, mẫu âm, nhãn, tăng cường; self-test oracle"],
        ["4", "Giai đoạn 1 — decision branch, dự đoán, chọn ngưỡng"],
        ["5", "Teacher — KD-R và KD-C, có ngân sách thời gian"],
        ["6", "Giai đoạn 2 — cổng, kiểm tra độ nhạy, KD-R + faithfulness, đối chứng Không KD"],
        ["7", "Giai đoạn 3 — verifier học, generator S"],
        ["8", "Baseline MedGemma pretrained và B4"],
        ["9", "Suy luận Proposed-S và chấm mọi bảng"],
        ["10", "Trustworthy — bộ test P/X/N/F và bảng ablation"],
        ["11", "Lưu output để phiên sau chạy tiếp hoặc tải về"],
    ]))
    s.append(table(["Biến", "Mặc định", "Ý nghĩa"], [
        ["<code>SESSION_LIMIT_MIN</code>", "690", "Dừng ở 11 giờ 30 để ô lưu luôn chạy được (Kaggle tối đa 12 giờ/phiên)"],
        ["<code>SMOKE</code>", "None", "Ví dụ 64: chạy thử toàn chuỗi trên vài mẫu, số bước co lại theo"],
        ["<code>RUN_TEACHER</code>", "True", "Chạy MedGemma để tạo KD-R, KD-C"],
        ["<code>KD_R_SUBSET</code>", "0.5", "Tỉ lệ ảnh train dùng cho KD-R"],
        ["<code>TEACHER_BUDGET_MIN</code>", "420", "Số phút tối đa cho teacher trong một phiên"],
        ["<code>RUN_BASELINES</code>", "True", "Chạy MedGemma pretrained và B4"],
        ["<code>RUN_NO_KD_CONTROL</code>", "True", "Dòng Không KD của Bảng E"],
        ["<code>RUN_ABLATION</code>", "False", "Bảng ablation trustworthy"],
        ["<code>ABLATION_STEPS</code>", "None", "None = số bước của 3 epoch trên tập gốc"],
        ["<code>ABLATION_VARIANTS</code>", "None", "None = mọi dòng; ví dụ <code>[\"base\", \"full\"]</code> để chạy thử"],
    ]))
    s.append("""
<div class="info"><b>Chạy nhiều phiên.</b> Ô cuối lưu <code>evidencekd-full.zip</code> (outputs, reports, derived, cache).
Phiên sau thêm file đó làm input: bước nào có output rồi thì bỏ qua, shard teacher dở dang chạy tiếp, dòng ablation dở dang chạy tiếp từ bước đã đánh dấu.</div>
<div class="info"><b>Chạy thử trước.</b> Lần đầu nên đặt <code>SMOKE = 64</code>, <code>RUN_ABLATION = True</code>,
<code>ABLATION_VARIANTS = ["base", "full"]</code> để kiểm tra cả chuỗi chạy thông, rồi mới chạy đầy đủ.</div>

<h2>6. Những quyết định không được đảo lại</h2>
""")
    s.append(table(["Quyết định", "Vì sao"], [
        ["Phân bố KD-R có ô null r<sub>∅</sub>", "Khi không vùng nào quan trọng, phép chia thường sẽ chia cho 0; ô null cũng cho pointer chỗ đặt NO_SUPPORT."],
        ["Độ sụt âm bị cắt về 0", "Vùng mà che đi làm teacher tự tin hơn không phải bằng chứng cho đáp án."],
        ["Annotation chỉ dùng ở cổng KD-R", "Mục tiêu vẫn là toàn bộ phân bố của teacher; phần đặt ngoài vùng đích chính là tri thức cần truyền."],
        ["<i>Insufficient</i> không bao giờ thành <i>supported</i>", "\"Không biết\" không phải \"có\"."],
        ["Vắng mặt cần cả không có hộp <b>và</b> điểm toàn ảnh thấp", "Không có hộp chỉ nghĩa là chưa ai khoanh, không phải không có bệnh."],
        ["Bên trái của ảnh là phổi phải của bệnh nhân", "Hình học đảo bên; đọc bên từ chữ thì không đảo. Hai chỗ tách riêng có chủ ý."],
        ["Detector không lật ảnh; lật ở T4 thì đổi nhãn bên theo", "Lật mà không đổi nhãn sẽ đảo mọi dữ kiện trái/phải."],
        ["Chia split theo ảnh, đúng split của VinDr", "Một ảnh có 3–5 câu hỏi; chia theo câu sẽ rò rỉ. Ngưỡng chỉ chọn trên tune."],
        ["Không bịa hộp khi detector im lặng", "Hộp bịa sẽ che lỗi định vị thành một hộp sai."],
        ["Tăng cường chỉ trên train; mẫu câu đo khác mẫu câu train", "Đo bằng câu đã thấy khi train thì số đẹp giả."],
        ["Lõi code không cần torch", "Máy phát triển không có GPU và không có torch; logic nghiên cứu vẫn được test thật."],
    ]))
    s.append("""
<h2>7. Tài liệu liên quan</h2>
<ul>
<li><code>docs/MATH.md</code> / <code>MATH.pdf</code>: mọi công thức code tính, kèm <code>file:line</code> (trustworthy ở §6.10).</li>
<li><code>docs/RELATED_WORK.pdf</code>: so sánh với các bài gần đây và lỗ hổng nghiên cứu.</li>
<li><code>docs/PIPELINE_EXAMPLE.pdf</code>: một câu hỏi đi hết pipeline với số minh hoạ.</li>
<li><code>docs/superpowers/specs/2026-12-09-trustworthy-consistency-design.md</code>: thiết kế phần trustworthy.</li>
<li><code>docs/method_spec_v4.1.md</code>: đặc tả phương pháp gốc.</li>
</ul>
<p class="foot">Dựng lại: <code>python scripts/make_pipeline_full_pdf.py</code></p>
""")
    return "".join(s)


def build_html() -> str:
    return (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>EvidenceKD-MedVQA — Pipeline</title>'
            f"<style>{CSS}</style></head><body>{body()}</body></html>")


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
                    f"--print-to-pdf={os.path.abspath(args.out)}", url], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not args.keep_html:
        os.remove(html_path)
    print(f"[pdf] wrote {args.out} ({os.path.getsize(args.out) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
