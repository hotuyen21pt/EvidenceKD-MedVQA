# Trustworthy consistency: tăng cường dữ liệu, attention có giám sát và bộ đo nhất quán câu hỏi–ảnh–box–đáp án

Ngày: 2026-12-09 · Repo: EvidenceKD-MedVQA · Trạng thái: chờ duyệt

## 1. Mục đích và lý do

Thêm một **đóng góp "trustworthy" cho paper**: student EvidenceKD không chỉ trả lời đúng mà câu hỏi, ảnh, box và đáp án phải **khớp nhau và phụ thuộc đúng vào nhau**. Đóng góp gồm ba phần đi cùng nhau:

1. **Lỗ hổng** của các nghiên cứu trước (bảng GAPS trong `scripts/make_related_work_pdf.py`):
   - **Gap 2 — trả lời không cần nhìn ảnh.** Câu hỏi VinDr nêu thẳng tên bệnh; benchmark không kiểm soát. Trong chính repo này còn có một lối tắt cụ thể: token vùng của student cộng `class_emb(classes)` — nhãn bệnh detector gán cho vùng (`models/decision_branch.py`, `region_tokens`), nên student có thể khớp tên bệnh trong câu hỏi với nhãn vùng mà không đọc pixel.
   - **Gap 1 — grounding không nhân quả.** Vùng được chỉ chưa chắc là vùng dùng để trả lời (đã có một phần: faithfulness GĐ2, Bảng F).
   - **Lỗ hổng mới — không nhất quán giữa các câu trên cùng một ảnh.** "Is there X?" = Yes nhưng "What abnormality?" không nêu X, hoặc "Where is X?" chỉ vào vùng bệnh khác; diễn đạt lại câu hỏi thì đáp án đổi. Các paper trước chấm từng câu độc lập.
2. **Phương pháp**: tăng cường dữ liệu + ràng buộc nhất quán + attention có giám sát, mỗi kỹ thuật một công tắc.
3. **Phép đo**: bộ chỉ số trustworthy mới, chạy trên mọi hệ thống, cộng bảng ablation từng kỹ thuật và khi kết hợp.

Người dùng đã chọn **cách A** (tăng cường + ràng buộc khi train + attention + bộ đo), diễn đạt lại bằng **mẫu câu viết tay**.

## 2. Mục tiêu / không làm / phản mục tiêu

**Mục tiêu**
- 5 kỹ thuật tăng cường dữ liệu, 3 ràng buộc nhất quán, 2 kỹ thuật attention — mỗi cái bật/tắt bằng config.
- Module đánh giá `eval/trust.py` cho 5 nhóm chỉ số (mục 6), chạy được trên prediction của student, B7, và (tuỳ chọn) MedGemma.
- Bộ chạy ablation có đồng hồ phiên Kaggle, resume được, xuất một bảng so sánh.

**Không làm (lần này)**
- MedGemma diễn đạt lại câu hỏi (cách C) — để sau, khi A chạy ổn.
- Thay đổi Bảng 4–6 VinDr, KD-R, KD-C, generator, verifier: giữ nguyên; chỉ thêm cột/bảng.
- Thử mọi tổ hợp 2^N kỹ thuật.

**Phản mục tiêu (dù chạy được vẫn là thất bại)**
- Tăng cường làm **lệch tập val/test gốc**: Bảng 4–6 và ngưỡng tune phải giữ nguyên dữ liệu phát hành.
- Câu diễn đạt lại **đổi nghĩa** (đổi bệnh, đổi bên, đổi loại câu hỏi) mà nhãn vẫn giữ nguyên.
- Mẫu câu dùng để **đo** độ bền diễn đạt lại trùng với mẫu dùng khi **train** (rò rỉ, số đẹp giả).
- Ablation chạy trên lịch train khác nhau giữa các dòng (không so sánh được).
- Bất kỳ mẫu tăng cường nào trộn vào mà không được đếm và gắn nhãn nguồn.

## 3. Ràng buộc

- Kaggle offline, GPU ≤ 22 GB, phiên 12 h; mọi bước dài dùng `sh()` + đồng hồ phiên (`SKIP_REST`, `notebook_cells.timed`) đã có.
- Không thêm dependency mới. Tăng cường sinh **tất định theo seed**, ghi ra file trong `derived/`, mỗi bản ghi có `source` (vd. `aug_paraphrase`, `aug_swap_disease`).
- Split không đổi; tăng cường **chỉ trên train**. Bộ test trustworthy dựng **từ split test** thành file riêng, không đụng `test.jsonl`.
- Text encoder mặc định là `SimpleTokenizer` học từ câu train: vocab phải dựng **sau** khi thêm câu diễn đạt lại; từ chưa gặp ở mẫu held-out thành UNK (đó chính là điều cần đo).
- 283 test hiện có phải tiếp tục pass; mỗi kỹ thuật có test riêng.

## 4. Các cách đã cân nhắc

| Cách | Nội dung | Đánh đổi | Kết quả |
|---|---|---|---|
| **A** | Tăng cường + ràng buộc nhất quán khi train + attention có giám sát + bộ đo trustworthy | Nhiều code nhất; thành một đóng góp trọn (lỗ hổng → phương pháp → phép đo) | **Chọn** |
| B | Chỉ tăng cường + bộ đo | Nhanh; đóng góp yếu, reviewer coi là kỹ thuật thường | Bỏ |
| C | Như A nhưng MedGemma sinh câu diễn đạt lại | Đa dạng thật hơn; tốn thêm ~1 phiên teacher, phải lọc câu đổi nghĩa | Để sau |

## 5. Thiết kế

### 5.1 Tăng cường dữ liệu (module mới `data/augment.py`, gọi từ `data/build_regions.py`)

Mọi bản ghi tăng cường là một `VQASample` mới với `sample_id = "{gốc}#{kỹ thuật}{k}"` và nhãn `QALabels` suy ra từ bản gốc (mục 5.1.x). Ghi `derived/augment_train.jsonl` + `derived/labels_augment.json`; tóm tắt số lượng theo kỹ thuật vào `reports/augment_summary.json`.

**T1 — Diễn đạt lại (paraphrase).** Mỗi loại câu hỏi có ~10 mẫu câu, chia **hai họ tách rời**: họ `train` (dùng để tăng cường) và họ `heldout` (chỉ dùng để dựng bộ test diễn đạt lại, mục 6). Tên bệnh được thay bằng một từ đồng nghĩa ngẫu nhiên từ `PATHOLOGY_SYNONYMS` (vindr `constants.py`; copy danh sách vào `evidencekd/labels.py` để không phụ thuộc runtime). Nhãn = nhãn bản gốc. `k` bản mỗi câu (config `augment.paraphrase.per_sample`, mặc định 2).

**T2 — Đổi loại câu hỏi trên cùng bệnh.** Từ một câu dương về bệnh X trên ảnh I, sinh các câu loại khác về X: Where/Is_there/Yes_No/Which(side)/How_many. Nhãn tính lại bằng `qa_labels` (side/count từ hộp fused + anatomy, target regions = vùng của X). Bỏ qua loại nào không suy ra được nhãn.

**T3 — Đổi tên bệnh (mọi loại câu có nêu bệnh).** Mở rộng `negatives.py` từ Yes_No/Is_there sang **Where** và **Which**: hỏi về bệnh Y không có hộp trên ảnh → `yes_no = 0`, `target_regions = ()` (pointer → NO_SUPPORT), side/count = IGNORE, `is_negative = True`. Câu What/How_many không nêu bệnh nên không áp dụng.

**T4 — Lật ảnh ngang (làm trong `DecisionDataset.__getitem__`, xác suất `augment.flip.p`, mặc định 0.5, chỉ khi train).** Lật tensor ảnh và mọi box (`x' = W − x`), hoán đổi nhãn anatomy `A_lung_left ↔ A_lung_right` (class id), hoán đổi nhãn side left↔right (bilateral giữ). Câu hỏi có chữ left/right thì hoán đổi chữ đó. Không lật mẫu đang có `pi_t` (KD-R tính trên ảnh gốc) — hoặc lật luôn: thứ tự vùng không đổi nên `pi_t` vẫn đúng; **chọn: lật được, vì thứ tự region_ids không đổi**.

**T5 — Ghép ảnh sai (image mismatch).** Giữ nguyên câu hỏi về bệnh X, thay ảnh bằng ảnh train J **không có X** (cùng split, chọn ngẫu nhiên có seed) → nhãn như T3 (No / NO_SUPPORT). Khác T3 ở chỗ **giữ câu hỏi, đổi ảnh**: tạo cặp tương phản cho ràng buộc C3. `sample_id` trỏ ảnh J; ghi `pair_of = sample_id gốc`.

Tỷ lệ mỗi kỹ thuật có trần (config `augment.<t>.max_ratio`, mặc định T1 2.0×, T2 1.0×, T3 1.0×, T5 0.5× số câu gốc) để tập train không bị tăng cường lấn át.

### 5.2 Ràng buộc nhất quán khi train (`compute_losses`, stage ≥ 1, mỗi cái một `lambda`)

Cần batch chứa **cặp liên quan**. `DecisionDataset` trả thêm, với xác suất `consistency.pair_p` (mặc định 0.5), một câu hỏi thứ hai `q2` cho **cùng ảnh** (một bản diễn đạt lại T1, hoặc câu khác loại T2 về cùng bệnh) và với T5 một ảnh thứ hai. Forward thứ hai **dùng lại token vùng** (thêm tham số `tokens=` cho `forward`, không chạy backbone lần hai).

- **C1 — Nhất quán diễn đạt lại.** q và q2 là diễn đạt lại của nhau → JS-divergence giữa phân bố pointer và giữa phân bố Yes/No của hai forward. `lambda_cons_para`.
- **C2 — Nhất quán chéo đầu ra.** Với câu nêu bệnh X: `P(yes)`, `sigmoid(finding_logit[X])` và `1 − π(NO_SUPPORT)` phải khớp → tổng `|·|` từng cặp (L1 trên xác suất). Thêm **khớp box–đáp án**: khối lượng pointer đặt lên vùng có `class ≠ X` bị phạt (`Σ_{j: class_j≠X} π_j`). `lambda_cons_cross`.
- **C3 — Phụ thuộc ảnh.** Cặp (câu q, ảnh I có X) và (câu q, ảnh J không X) từ T5 → hinge: `max(0, m − (logit_yes(I) − logit_yes(J)))`, margin `m` (mặc định 2.0). `lambda_cons_image`.

### 5.3 Attention

- **AT1 — Giám sát attention chữ→vùng.** Lấy trọng số attention `q2r` của khối fusion cuối (`need_weights=True`, trung bình các head và các token câu hỏi) trên các token vùng bệnh; KL tới phân bố đều trên G (cùng target với pointer). Câu âm tính bỏ qua. `lambda_attn`. Đồng thời **xuất** ma trận attention (token câu hỏi × vùng) trong `predict` (tuỳ chọn `--dump-attention`) để vẽ hình minh hoạ cho paper.
- **AT2 — Bỏ lối tắt nhãn vùng (class-embedding dropout).** Khi train, với xác suất `model.class_emb_drop` (mặc định 0.5), thay `class_emb(classes)` của token vùng bệnh bằng `class_emb(CLASS_PAD)`; khi suy luận giữ nguyên. Ép student đọc đặc trưng ảnh của vùng. Dòng ablation "AT2 tắt + class_emb_drop = 1.0 lúc test" đo mức student dựa vào lối tắt.

### 5.4 Config

Thêm vào `configs/decision.yaml` các khối `augment:` (T1–T5: `enabled`, tham số), `consistency:` (`pair_p`, margin), và các `lambda_cons_para`, `lambda_cons_cross`, `lambda_cons_image`, `lambda_attn`, `model.class_emb_drop`. **Mặc định tất cả tắt** → hành vi hiện tại không đổi, 283 test giữ nguyên. Một preset `configs/decision_trust.yaml` bật đủ bộ.

## 6. Đánh giá

### 6.1 Bộ test trustworthy (dựng từ split test, file `derived/trust_test.jsonl`)

- **P — diễn đạt lại:** mỗi câu test nêu bệnh → 3 bản bằng mẫu họ `heldout`.
- **X — chéo loại:** mỗi (ảnh test, bệnh có trên ảnh) → bộ Is_there + Where + Which về bệnh đó; cộng câu "What abnormality?" của ảnh.
- **N — ghép ảnh sai:** mỗi câu test nêu bệnh X → cùng câu trên một ảnh test **không có X**.
- **F — lật:** mỗi câu Which/Where → cùng câu trên ảnh lật (dự đoán chạy với cờ `--flip`).

### 6.2 Chỉ số (`eval/trust.py`, viết `reports/trust_{split}_{tag}.json` + markdown)

| Chỉ số | Định nghĩa | Lỗ hổng |
|---|---|---|
| Acc-P | Độ chính xác trên bộ P (Yes/No theo polarity, Where theo pointer IoU≥0.3 GT) | diễn đạt lại |
| Cons-P | % nhóm diễn đạt lại có **cùng** đáp án và **cùng** vùng argmax | diễn đạt lại |
| Cons-X | % (ảnh, bệnh) mà Is_there, finding head, Where-pointer, What đồng thuận | không nhất quán |
| Blind rate | % câu bộ N vẫn trả lời Yes hoặc chỉ vào một vùng (thấp = tốt) | Gap 2 |
| Box–answer agree | % câu dương có vùng được chỉ cùng class với bệnh được hỏi **và** IoU≥0.3 GT | Gap 1 |
| Flip-equiv | % câu bộ F có side đổi đúng chiều (bilateral giữ) | không nhất quán |
| Shortcut gap | Acc khi `class_emb` bị che lúc test − Acc thường (gần 0 = không dựa lối tắt) | Gap 2 |

Cộng các bảng sẵn có: Bảng 4–6 VinDr (per-question + đúng + box), spec A–C, Bảng F faithfulness.

**Áp dụng cho hệ thống khác:** B7 (detector, không có câu hỏi → Cons-P = 100% hiển nhiên, Blind rate theo luật B7 — ghi chú rõ), MedGemma base/ft chạy bộ P và N là **tuỳ chọn** (`RUN_TRUST_MEDGEMMA`, tốn thời gian teacher).

### 6.3 Ablation (bộ chạy mới `scripts/run_ablation.py` + cell notebook)

Chạy **stage 1** (không KD) với cùng lịch, cùng seed, cùng epoch cho mọi dòng:
- **Gốc** (mọi thứ tắt).
- **Thêm dần** từng kỹ thuật một: +T1, +T2, +T3, +T4, +T5, +C1, +C2, +C3, +AT1, +AT2 (mỗi dòng = gốc + một kỹ thuật).
- **Đầy đủ** (mọi thứ bật).
- **Bỏ từng nhóm** khỏi đầy đủ: −Tăng cường (T1–T5), −Nhất quán (C1–C3), −Attention (AT1–AT2).

≈ 15 lần train. Để vừa thời gian Kaggle và công bằng giữa các dòng, ablation dùng cùng `ABLATION_STEPS` bước tối ưu (mục 8b.3) — ghi rõ trong bảng. Cuối cùng: **Đầy đủ + KD-R (stage 2)** là hệ thống đề xuất, đặt cạnh B7 và MedGemma base/ft.

Mỗi lần chạy: thư mục `outputs/ablation/<tên>/`, predict test + bộ trust, tính chỉ số, ghi `reports/ablation/<tên>.json`. Chạy được qua nhiều phiên (bỏ qua dòng đã có report). Cuối cùng `reports/ablation_table.md`: hàng = cấu hình, cột = Bảng 4 F1, Yes/No F1, Đúng+box, Acc-P, Cons-P, Cons-X, Blind rate, Box–answer agree, Flip-equiv, Shortcut gap.

## 7. Phân việc (thứ tự gợi ý)

1. `labels.py` synonyms + `data/augment.py` (T1, T2, T3, T5) + test; `build_regions.py` ghi file tăng cường.
2. `DecisionDataset`: nạp tăng cường theo config, T4 lật, trả cặp cho ràng buộc; test.
3. `decision_branch`: `forward(tokens=...)`, attention weights, AT2, các loss C1–C3/AT1; test trên batch giả.
4. `eval/trust.py` + dựng bộ trust test + test (oracle phải đạt Cons ~100%, Blind ~0%).
5. `scripts/run_ablation.py` + cell notebook có đồng hồ phiên; NEEDS markers; build zip.
6. Cập nhật `docs/RELATED_WORK` GAPS (đánh dấu Gap 2 và lỗ hổng nhất quán là "đã nhắm vào") và `docs/MATH.md` (công thức C1–C3, AT1).

## 8. Quyết định của người dùng
- Cách A; diễn đạt lại bằng mẫu câu viết tay; MedGemma diễn đạt lại để sau.
- Làm trên EvidenceKD; so sánh từng kỹ thuật và khi kết hợp.

## 8b. Quyết định bổ sung sau builder check (do người viết chốt, người dùng có thể sửa)

1. **Chỉ số trust tính trên đầu ra thô của decision branch** (`yes_prob`, `finding_probs`, `pointer`, `side_probs` trong `decision_{tag}.jsonl`), không qua `inference/pipeline.py`. Lý do: pipeline lọc box theo nhãn vùng = bệnh được hỏi và lấy bệnh từ text/`gt_finding_hint`, nên Blind rate và Box–answer agree sẽ gần hoàn hảo theo cấu trúc, che mất điều cần đo. Quy tắc từ đầu ra thô: *trả lời Yes* = `yes_prob ≥ thr_yes` (ngưỡng đã tune của chính cấu hình đó); *chỉ vào vùng* = argmax pointer không phải NO_SUPPORT; *What* của một ảnh = các lớp có `finding_probs ≥ thr_finding`. Bảng 4–6 vẫn đi qua pipeline như cũ.
2. **Vùng train giữ là hộp bác sĩ** (`regions_train.json`); bộ trust test dùng **vùng detector** (`regions_test.json`). Việc `class_emb` "hoàn hảo" lúc train chính là lối tắt mà AT2 nhắm vào và Shortcut gap đo — ghi rõ trong paper là động cơ của AT2.
3. **Ablation cân bằng theo số bước tối ưu**, không theo epoch: mọi dòng dùng cùng `max_steps = ABLATION_STEPS` (mặc định = số bước 3 epoch của tập gốc ở batch hiện tại), cùng seed. Dòng tăng cường thấy dữ liệu đa dạng hơn, không thấy nhiều bước hơn.
4. **Từ đồng nghĩa dùng chung** cho train và held-out (dạng danh từ trong `VQA_SYNONYMS`); chỉ **mẫu câu** là tách họ. Acc-P đo độ bền với cách đặt câu, không đo từ chưa gặp.
5. **"Đầy đủ + KD-R" là một dòng thêm**, không thay dòng EvidenceKD hiện có ở Bảng 4–6. Chạy qua pipeline với generator template; mẫu tăng cường không có `pi_t` (KD-R chỉ áp lên mẫu gốc có cache).
6. **Mỗi dòng ablation tune lại ngưỡng** trên tune split (predict val + `pipeline --tune`), để các dòng công bằng.

## 9. Để người thực hiện tự quyết
- Câu chữ cụ thể của mẫu câu (miễn họ train/heldout tách rời và không đổi nghĩa).
- Cách lấy attention khi `need_weights` làm chậm (có thể chỉ bật ở khối cuối).
- Tên file/hàm phụ.
