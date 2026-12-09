"""Render docs/RELATED_WORK.pdf — this repository against recent papers, and what to build next.

Four tables: how the pipeline compares with the closest recent work, what is
and is not new in it, and the development directions that fill the gaps the
comparison exposes, and the research gaps in recent papers. Every claim about a paper is marked with how it was read:
"đọc phương pháp" (the method section was read) or "chỉ tóm tắt" (only a
search summary) — the second kind must be checked before it goes into a paper.

    python scripts/make_related_work_pdf.py [--out docs/RELATED_WORK.pdf] [--keep-html]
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


def e(s) -> str:
    return html.escape(str(s), quote=False)


# (name, link, read-level, task, data, teacher signal, distilled, gate, explanation, inference)
PAPERS = [
    ("EvidenceKD-MedVQA (repo này)", "", "self",
     "VQA X-quang: trả lời + định vị theo câu hỏi + giải thích",
     "VinDr-CXR-VQA (4.394 ảnh, 17,6k QA)",
     "Che từng vùng trên ảnh, đo log-prob đáp án của MedGemma sụt bao nhiêu",
     "Phân phối pointer trên vùng + NO_SUPPORT (KD-R); mệnh đề có trích vùng (KD-C)",
     "teacher đúng × khối lượng trên vùng đích ≥ δ × độ tin cậy hiệu chỉnh (T fit)",
     "Answer Lock; mỗi mệnh đề trích fact + mã vùng; verifier; lọc mức mệnh đề; faithfulness bằng can thiệp",
     "Không VLM: student nhỏ ra đáp án, hộp, lời giải thích"),
    ("VinDr-CXR-VQA (baseline B4)", "https://arxiv.org/abs/2511.00504", "repo",
     "VQA X-quang có giải thích",
     "VinDr-CXR-VQA",
     "— (không chưng cất)",
     "— (MedGemma-4B + LoRA, L_VQA + 0,5·L_bbox)",
     "—",
     "Lý do dạng văn bản tự do, không kiểm chứng; hộp là token <loc> do LLM sinh",
     "Cần VLM 4B"),
    ("APED-CXR (10/2026)", "https://arxiv.org/abs/2610.29740", "method",
     "Phân loại + định vị bệnh (không có câu hỏi)",
     "PadChest, PadChest-GR; NIH ChestX-ray14",
     "Vẽ box student đề xuất lên ảnh, hỏi MedGemma 1.5 4B có/không (kèm report); T fit",
     "Điểm bằng chứng theo box (soft BCE) vào student EfficientNet-B3",
     "Không có cổng theo teacher đúng/độ tin cậy",
     "Không có lời giải thích",
     "Không VLM, chỉ ảnh → nhãn + hộp"),
    ("Selective regional distillation (11/2026)", "https://arxiv.org/abs/2611.29783", "method",
     "Sinh báo cáo X-quang",
     "MIMIC-CXR, Chest ImaGenome, IU-Xray",
     "Thay đặc trưng vùng của student bằng của teacher, đo log-prob tăng (độ lợi u)",
     "Đặc trưng thị giác (adapter SGRA)",
     "teacher đúng ∧ student sai ∧ u > τ",
     "Báo cáo không bắt buộc trích vùng",
     "Vẫn chạy MLLM"),
    ("VV-OPD (11/2026)", "https://arxiv.org/abs/2611.35321", "method",
     "Suy luận VLM tổng quát (toán, MMMU…)",
     "Geo3K; 8 benchmark tổng quát",
     "GPT bên ngoài đánh dấu và sửa bước suy luận sai so với ảnh",
     "Phân phối token (on-policy) + xếp hạng cặp sửa lỗi",
     "có cặp đã kiểm chứng ∧ student có rollout sai",
     "Lọc mức bước/mệnh đề; không trích vùng",
     "Vẫn chạy VLM"),
    ("MedXplain-VQA (10/2025)", "https://arxiv.org/abs/2510.22803", "summary",
     "Med-VQA có giải thích nhiều thành phần",
     "—",
     "— (không chưng cất)",
     "—",
     "—",
     "Saliency attention + trích box đưa vào module suy luận; nêu vấn đề vùng tô sáng ≠ vùng thật sự ảnh hưởng",
     "—"),
    ("GEMeX (2024)", "https://arxiv.org/abs/2411.16778", "summary",
     "Benchmark Med-VQA X-quang có định vị, giải thích",
     "151k ảnh, 1,6 triệu câu hỏi",
     "—", "—", "—",
     "Mỗi câu trả lời kèm lý do và vùng làm manh mối thị giác",
     "—"),
    ("MedCLM (10/2025)", "https://arxiv.org/abs/2510.04477", "summary",
     "Med-VLM học định vị và suy luận",
     "Dữ liệu CoT dựng từ box detection",
     "—", "—", "—",
     "Curriculum từ định vị tường minh sang chỉ trả lời",
     "—"),
]
READ = {"self": ("repo", "#0b6bcb"), "repo": ("đọc repo", "#475569"),
        "method": ("đọc phương pháp", "#047857"), "summary": ("chỉ tóm tắt", "#ea580c")}

NEW = [
    ("Tín hiệu teacher = che vùng trên pixel, chưng cất thành phân phối pointer theo vùng",
     "APED-CXR hỏi có/không về box; selective distillation thay đặc trưng; không bài nào che pixel rồi đo sụt đáp án theo vùng"),
    ("Cổng có điều kiện khối lượng teacher trên vùng đích (m ≥ δ); phần trên vùng phụ là tri thức được truyền",
     "Hai bài có cổng chỉ lọc theo đúng/sai và độ lợi"),
    ("Grounding điều kiện hoá theo câu hỏi trong VQA — phân biệt hai vùng cùng lớp (so với B7)",
     "APED-CXR định vị theo lớp, không có câu hỏi"),
    ("Một student nhỏ làm trọn: trả lời + hộp + giải thích kiểm chứng, không gọi VLM",
     "APED-CXR không gọi VLM nhưng không giải thích; hai bài còn lại vẫn cần MLLM"),
    ("Answer Lock + bắt buộc trích vùng + verifier + faithfulness đo bằng can thiệp (Bảng F)",
     "Không bài nào trong ba bài đọc kỹ có"),
    ("KD-C lọc mức mệnh đề có trích vùng cho X-quang",
     "VV-OPD lọc mức bước nhưng ở miền tổng quát, verifier là GPT ngoài, không trích vùng"),
]
NOT_NEW = [
    ("Teacher chỉ dùng lúc train, student chạy chỉ với ảnh", "APED-CXR — và dùng đúng MedGemma 1.5 4B"),
    ("Hiệu chỉnh độ tin cậy teacher bằng nhiệt độ T", "APED-CXR"),
    ("Chưng cất có chọn lọc theo teacher đúng", "Selective regional distillation, VV-OPD — bài 11/2026 còn cho thấy KD không chọn lọc làm tệ đi"),
    ("Tách quyết định khỏi diễn giải; lý do kèm vùng", "Có trong nhiều hệ thống radiology; GEMeX gắn vùng vào lý do"),
]

IDEAS = [
    ("1", "Trích dẫn kiểm chứng nhân quả", "C2",
     "Mỗi vùng được trích: bỏ token vùng trong evidence encoder; xác suất finding/đáp án không sụt → mệnh đề hạ về insufficient",
     "Chưa bài nào buộc trích dẫn phải đúng nhân quả; MedXplain-VQA mới chỉ nêu vấn đề",
     "Thấp — vài forward student, không VLM",
     "inference/pipeline.py, models/verifier*.py, eval/faithfulness.py",
     "Bảng C (supported-claim P), Bảng F (đổi đáp án khi che vùng trích)", "Cao"),
    ("2", "Che vùng có đối chứng", "C1",
     "r_i = sụt(che vùng i) − sụt(che vùng cùng kích thước không tổn thương) — loại phần sụt do chính ô đen",
     "Biến điểm yếu của che vùng (arXiv 2606.17710) thành đóng góp; khác hẳn APED-CXR",
     "≈ gấp đôi forward teacher ở KD-R",
     "teacher/kd_r_targets.py, kd/kd_r.py",
     "Kiểm tra độ nhạy §8 trên hai tín hiệu; Bảng E", "Cao"),
    ("3", "Bảo đảm conformal cho mệnh đề", "C2",
     "Chọn ngưỡng verifier trên tune (val∖test) bằng conformal risk control: supported-claim P ≥ 1−α, còn lại abstain",
     "Biến “giải thích đáng tin” thành bảo đảm có kiểm soát rủi ro",
     "Rất thấp — hậu xử lý, CPU",
     "eval/tables_spec.py, inference/pipeline.py (--tune)",
     "Risk–coverage, tỉ lệ vi phạm trên test (Bảng F: ECE, AURC)", "Trung bình"),
    ("4", "Chưng cất theo đồng thuận bác sĩ", "C1",
     "Dùng n_raters (3 bác sĩ/ảnh) làm nhãn mềm cho G hoặc trọng số trong cổng KD-R",
     "Riêng của VinDr — PadChest/MIMIC không có bất đồng giữa người đọc",
     "Thấp",
     "data/qa_labels.py, kd/kd_r.py",
     "Bảng E, Grounding@0,5 theo mức đồng thuận", "Trung bình"),
    ("5", "So sánh với tín hiệu kiểu APED-CXR", "C1",
     "Thay che vùng bằng vẽ box rồi hỏi teacher có/không; giữ nguyên student và lịch",
     "Không mới — nhưng là đối chứng reviewer sẽ đòi",
     "Trung bình — thêm một chế độ teacher",
     "teacher/kd_r_targets.py, teacher/medgemma.py",
     "Thêm dòng vào Bảng E", "Bắt buộc"),
]

# (gap, evidence, read-level, repo status, status-kind: has | part | weak | todo)
GAPS = [
    ("Grounding không nhân quả — vùng tô sáng chưa chắc là vùng mô hình dùng; phần lớn chỉ đo, ít huấn luyện",
     "MedXplain-VQA; arXiv 2606.17710 (causal grounding rate); arXiv 2605.20158 (xem lại attribution X-quang)", "summary",
     "Có một phần: loss faithfulness GĐ2, Bảng F. Ý tưởng 1: trích dẫn kiểm chứng nhân quả", "part"),
    ("Mô hình không cần ảnh — VLM X-quang trả lời được chỉ từ câu chữ; benchmark không kiểm soát",
     "arXiv 2606.17710; câu hỏi VinDr-CXR-VQA nêu thẳng tên bệnh", "summary",
     "Đã nhắm vào: hỏi cùng câu trên ảnh không có bệnh (bộ N, đo Blind rate); loss C3 buộc đáp án đổi khi đổi ảnh; AT2 che nhãn vùng khi train (đo Shortcut gap)", "has"),
    ("Đáp án đúng, lập luận sai — chưng cất CoT tăng accuracy nhưng giảm độ đúng của lời giải thích",
     "arXiv 2605.28301; arXiv 2610.16713", "summary",
     "Đã nhắm vào: supported-claim precision, KD-C mức mệnh đề, Answer Lock", "has"),
    ("Chưng cất không chọn lọc gây hại; tiêu chí chọn lọc tuỳ tiện (chỉ đúng/sai, không xét teacher nhìn đâu)",
     "arXiv 2611.29783 (Micro-F1 60,44 → 56,48 khi không chọn lọc); APED-CXR không có cổng", "method",
     "Đã nhắm vào: cổng KD-R theo khối lượng trên vùng đích m ≥ δ + độ tin cậy hiệu chỉnh", "has"),
    ("Không kiểm tra tín hiệu teacher trước khi chưng cất — đề xuất đều tệ thì điểm đều thấp, không ai phát hiện",
     "APED-CXR tự nêu hạn chế", "method",
     "Đã có: kiểm tra độ nhạy §8, bỏ KD-R nếu không đạt", "has"),
    ("Nhiễu do che vùng — chính ô đen làm đáp án dịch chuyển, hiếm khi có vùng đối chứng",
     "arXiv 2606.17710", "summary",
     "Lỗ hổng của chính repo (constant_fill). Ý tưởng 2: che vùng có đối chứng", "weak"),
    ("Tập trung vùng làm mất ngữ cảnh — đưa đúng vùng GT lại giảm accuracy (mất trái/phải, toàn cảnh)",
     "arXiv 2604.27720", "summary",
     "Có một phần: token IMG, ROI ×1,5, A_thorax. Cần ablation bỏ token IMG", "part"),
    ("Chất lượng dữ liệu/đánh giá — QA do LLM sinh; 60% cặp QA bản phát hành có hộp GT thuộc bệnh khác",
     "docs/DATA_NOTES.md của repo VinDR-CXR-VQA", "repo",
     "Đã xử lý: hộp đã sửa, self-test oracle. Hệ quả: số công bố trên hộp gốc khó so sánh", "has"),
    ("Giải thích kiểm chứng vẫn cần VLM lớn lúc suy luận",
     "APED-CXR (không VLM nhưng không giải thích); 2611.29783, VV-OPD vẫn chạy MLLM", "method",
     "Đóng góp chính: student nhỏ làm trọn trả lời + hộp + giải thích", "has"),
    ("Thiếu đánh giá giải thích bởi bác sĩ — phần lớn chỉ chỉ số tự động",
     "Nhận định chung, chưa kiểm chứng có hệ thống", "summary",
     "Có trong spec (800–1000 mệnh đề, 2 bác sĩ chấm mù, kappa). Chưa thực hiện", "todo"),
    ("Đáp án không nhất quán — hỏi lại bằng cách khác hoặc loại câu khác thì đáp án đổi; hộp chỉ vào vùng của bệnh khác",
     "Nhận định chung, chưa kiểm chứng có hệ thống trên Med-VQA X-quang", "summary",
     "Đã nhắm vào: thêm câu hỏi viết lại / đổi loại / lật ảnh khi train (T1–T5), loss C1–C2 buộc các đáp án khớp nhau, AT1 dạy attention nhìn đúng vùng; đo bằng Cons-P, Cons-X, Box–answer agree, Flip-equiv", "has"),
    ("Chưa có tổ hợp grounding điều kiện hoá theo câu hỏi + chưng cất vùng trong Med-VQA",
     "Không thấy trong kết quả tìm kiếm (chưa phải bằng chứng là chưa có)", "summary",
     "Khoảng trống repo nhắm tới. Cần so với B7 và tín hiệu kiểu APED-CXR (ý tưởng 5)", "has"),
]
STATUS = {"has": ("Đã nhắm vào", "#047857"), "part": ("Một phần", "#b45309"),
          "weak": ("Điểm yếu repo", "#b91c1c"), "todo": ("Chưa làm", "#64748b")}


def build_html() -> str:
    rows = []
    for name, link, rl, task, data, sig, dist, gate, expl, inf in PAPERS:
        lab, col = READ[rl]
        nm = f'<a href="{link}">{e(name)}</a>' if link else f"<b>{e(name)}</b>"
        cls = ' class="self"' if rl == "self" else ""
        rows.append(f"<tr{cls}><td>{nm}<div class='rl' style='color:{col}'>{e(lab)}</div></td>"
                    + "".join(f"<td>{e(x)}</td>" for x in (task, data, sig, dist, gate, expl, inf)) + "</tr>")
    new_rows = "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in NEW)
    old_rows = "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in NOT_NEW)
    idea_rows = "".join(
        f"<tr><td class='n'>{e(n)}</td><td><b>{e(t)}</b><div class='tag'>{e(c)}</div></td><td>{e(w)}</td><td>{e(why)}</td>"
        f"<td>{e(cost)}</td><td class='mono'>{e(files)}</td><td>{e(meas)}</td><td class='pr pr-{e(pr).replace(' ', '')}'>{e(pr)}</td></tr>"
        for n, t, c, w, why, cost, files, meas, pr in IDEAS)
    gap_rows = "".join(
        f"<tr><td class='n'>{i}</td><td>{e(g)}</td><td>{e(ev)}<div class='rl' style='color:{READ[rl][1]}'>{e(READ[rl][0])}</div></td>"
        f"<td>{e(st)}</td><td class='st' style='color:{STATUS[k][1]}'>{e(STATUS[k][0])}</td></tr>"
        for i, (g, ev, rl, st, k) in enumerate(GAPS, 1))
    body = f"""
<div class="kicker">EvidenceKD-MedVQA · định vị đóng góp</div>
<h1>So sánh với các bài báo gần đây và hướng phát triển</h1>
<p class="lead">Ba bài sát nhất (APED-CXR, selective regional distillation, VV-OPD) đăng arXiv tháng 10–11/2026 — có thể trình bày là
công trình đồng thời. Cột dưới tên mỗi bài cho biết mức đọc: <b style="color:#047857">đọc phương pháp</b> hoặc
<b style="color:#ea580c">chỉ tóm tắt</b> (phải kiểm tra toàn văn trước khi trích dẫn trong bài).</p>

<h2>1. Bảng so sánh</h2>
<table class="tbl cmp">
<tr><th>Công trình</th><th>Bài toán</th><th>Dữ liệu</th><th>Tín hiệu teacher</th><th>Chưng cất gì</th>
<th>Cổng chọn mẫu</th><th>Giải thích &amp; kiểm chứng</th><th>Suy luận</th></tr>
{''.join(rows)}
</table>

<div class="pb"></div>
<h2>2. Điểm mới và điểm đã có</h2>
<div class="two">
<div><h3 class="ok">Repo có mà các bài trên chưa có</h3>
<table class="tbl"><tr><th>Điểm</th><th>Khác các bài ở chỗ</th></tr>{new_rows}</table></div>
<div><h3 class="warn">Không còn mới — phải ghi nhận khi viết</h3>
<table class="tbl"><tr><th>Điểm</th><th>Đã có ở</th></tr>{old_rows}</table>
<div class="why"><b>Cách định vị đóng góp.</b> Đặt cái mới ở <em>cách tạo tín hiệu</em> (che vùng + cổng theo khối lượng trên
vùng đích) và ở <em>hệ thống VQA có giải thích kiểm chứng không cần VLM</em> — không ở ý “chưng cất từ VLM sang student”
nói chung. Reviewer gần như chắc chắn hỏi APED-CXR: ý tưởng 5 trả lời trực tiếp.</div></div>
</div>

<h2>3. Ý tưởng phát triển</h2>
<table class="tbl ideas">
<tr><th>#</th><th>Ý tưởng</th><th>Làm gì</th><th>Vì sao mới / cần</th><th>Chi phí</th><th>Sửa ở đâu</th><th>Đo bằng</th><th>Ưu tiên</th></tr>
{idea_rows}
</table>
<div class="note"><b>Đề xuất:</b> làm 1 và 2 (đóng góp C2 mới, KD-R vững và khác APED-CXR), 5 là bắt buộc, 3 thêm gần như miễn phí.
<b>Quy trình:</b> spec §8 ghi “không đạt thì giảm thành phần, không thêm kỹ thuật” — các ý này phải chốt vào spec
<em>trước</em> khi chạy và trước khi mở test, không thêm sau khi thấy kết quả. Chưa ý nào được tra tài liệu riêng.</div>

<div class="pb"></div>
<h2>4. Lỗ hổng nghiên cứu trong các bài gần đây</h2>
<table class="tbl gaps">
<tr><th>#</th><th>Lỗ hổng</th><th>Bằng chứng</th><th>Repo này</th><th>Trạng thái</th></tr>
{gap_rows}
</table>
<div class="note"><b>Ưu tiên:</b> repo đã nhắm vào 3, 4, 5, 9, 11 (nền cho C1, C2; còn chờ kết quả chạy). Nên lấp thêm vì rẻ và reviewer sẽ hỏi:
2 (phép thử đổi ảnh), 6 (che vùng có đối chứng — đang là điểm yếu), 1 (trích dẫn nhân quả). Nêu ở phần hạn chế: 8 và 10.
<b>Trước khi trích vào bài:</b> đọc toàn văn các bài đang ở mức “chỉ tóm tắt” — 2606.17710, 2604.27720, 2605.28301, MedXplain-VQA.
Đây là điểm khởi đầu, chưa phải khảo sát tài liệu có hệ thống.</div>
<p class="src">Dựng lại: <span class="mono">python scripts/make_related_work_pdf.py</span> · Nguồn: các liên kết trong bảng 1;
arXiv 2606.17710 (che vùng làm phép đo grounding, cảnh báo ô đen tự làm đổi đáp án).</p>
"""
    return ('<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>EvidenceKD-MedVQA — so sánh và hướng phát triển</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")


CSS = """
@page { size: A4 landscape; margin: 9mm 10mm 8mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI","Noto Sans",system-ui,sans-serif; color: #1f2933; font-size: 9pt; line-height: 1.4;
       margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.kicker { font-size: 8pt; letter-spacing: 1.4px; text-transform: uppercase; color: #0b6bcb; font-weight: 700; }
h1 { font-size: 18pt; margin: 3px 0 4px; letter-spacing: -.3px; }
.lead { color: #475569; margin: 0 0 8px; font-size: 9.4pt; }
h2 { font-size: 12.5pt; color: #0b6bcb; border-bottom: 2px solid #0b6bcb; padding-bottom: 3px; margin: 8px 0 5px; }
h3 { font-size: 10.5pt; margin: 4px 0 5px; } h3.ok { color: #047857; } h3.warn { color: #b45309; }
.pb { break-before: page; }
table, .why, .note { break-inside: avoid; }
.tbl { border-collapse: collapse; width: 100%; font-size: 8.1pt; }
.tbl th { background: #0b6bcb; color: #fff; text-align: left; padding: 4px 6px; font-weight: 600; vertical-align: bottom; }
.tbl td { padding: 3px 6px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
.tbl tr.self td { background: #eaf3fd; }
.cmp td:first-child { width: 12%; font-weight: 600; } .cmp a { color: #1f2933; text-decoration: none; }
.rl { font-size: 7.2pt; font-weight: 700; margin-top: 2px; }
.two { display: flex; gap: 12px; } .two > div { flex: 1; min-width: 0; }
.why { background: #fff7ed; border-left: 3px solid #ea580c; padding: 5px 9px; margin-top: 6px; font-size: 8.5pt; }
.note { background: #f1f5f9; border-left: 3px solid #94a3b8; padding: 5px 9px; margin-top: 5px; font-size: 8.4pt; color: #334155; }
.ideas .n { font-weight: 800; color: #0b6bcb; width: 2%; }
.ideas td:nth-child(2) { width: 12%; } .ideas td:nth-child(6) { width: 14%; }
.tag { display: inline-block; margin-top: 3px; font-size: 7pt; font-weight: 800; color: #fff; background: #7c3aed; border-radius: 6px; padding: 0 6px; }
.mono { font-family: "Cascadia Mono", Consolas, monospace; font-size: 7.6pt; }
.pr { font-weight: 800; } .pr-Cao { color: #047857; } .pr-Bắtbuộc { color: #b91c1c; } .pr-Trungbình { color: #b45309; }
.gaps .n { font-weight: 800; color: #0b6bcb; width: 2%; }
.gaps td:nth-child(2) { width: 30%; } .gaps td:nth-child(3) { width: 26%; } .gaps .st { font-weight: 800; width: 8%; }
.src { color: #64748b; font-size: 8pt; margin-top: 6px; }
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "RELATED_WORK.pdf"))
    ap.add_argument("--keep-html", action="store_true")
    args = ap.parse_args()
    html_path = os.path.splitext(args.out)[0] + ".html"
    open(html_path, "w", encoding="utf-8").write(build_html())
    browser = find_browser()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={args.out}", "file:///" + html_path.replace("\\", "/")],
                   check=False, capture_output=True)
    if not args.keep_html and os.path.exists(html_path):
        os.remove(html_path)
    if not os.path.exists(args.out):
        raise SystemExit(f"[related] {browser} produced no file")
    print(f"[related] wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
