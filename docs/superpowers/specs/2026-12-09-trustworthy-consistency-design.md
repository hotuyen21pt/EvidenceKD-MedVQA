# Trustworthy consistency: câu hỏi, ảnh, box và đáp án phải khớp nhau

Ngày: 2026-12-09 · Repo: EvidenceKD-MedVQA · Trạng thái: đã duyệt, đã triển khai (cập nhật cho khớp với code)

## 1. Vấn đề và mục đích

Paper cần thêm một đóng góp về độ tin cậy (trustworthy). Ý chính: student của EvidenceKD không chỉ cần trả lời đúng. Câu hỏi, ảnh, box được chỉ ra và đáp án phải khớp nhau, và đáp án phải thật sự dựa vào ảnh.

Các nghiên cứu trước có ba lỗ hổng mà đóng góp này nhắm vào (bảng GAPS trong `scripts/make_related_work_pdf.py`):

- **Trả lời mà không cần nhìn ảnh (Gap 2).** Câu hỏi của VinDr-CXR-VQA nêu thẳng tên bệnh, và benchmark không kiểm tra mô hình có thật sự nhìn ảnh không. Repo này còn có một lối tắt riêng: token của mỗi vùng được cộng thêm embedding của nhãn bệnh gắn cho vùng đó (`class_emb` trong `region_tokens`). Student có thể chỉ cần so tên bệnh trong câu hỏi với nhãn vùng mà không đọc pixel nào.
- **Vùng được chỉ chưa chắc là vùng dùng để trả lời (Gap 1).** Repo đã xử lý một phần bằng loss faithfulness ở giai đoạn 2 và Bảng F.
- **Trả lời không nhất quán trên cùng một ảnh.** Ví dụ: hỏi "Is there X?" thì trả lời Yes, nhưng hỏi "What abnormality?" lại không nhắc X; hỏi "Where is X?" thì chỉ vào vùng của bệnh khác; đổi cách đặt câu thì đáp án đổi theo. Các paper trước chấm từng câu riêng lẻ nên không thấy lỗi này.

Đóng góp gồm ba phần đi liền nhau:

1. **Lỗ hổng**: ba điểm ở trên.
2. **Phương pháp**: tăng cường dữ liệu, ràng buộc nhất quán khi train và attention có giám sát. Mỗi kỹ thuật có công tắc riêng.
3. **Cách đo**: bộ chỉ số trustworthy mới, cộng bảng ablation so sánh từng kỹ thuật và khi kết hợp.

Người dùng chọn **cách A** (xem mục 4). Câu hỏi được diễn đạt lại bằng **mẫu câu viết tay**.

## 2. Mục tiêu, phạm vi và điều không được xảy ra

**Mục tiêu**
- 5 kỹ thuật tăng cường dữ liệu, 3 ràng buộc nhất quán, 2 kỹ thuật attention. Mỗi cái bật/tắt bằng config.
- Module `eval/trust.py` tính các chỉ số trustworthy (mục 6) trên dự đoán của student.
- Bộ chạy ablation dừng đúng giờ theo đồng hồ phiên Kaggle, chạy tiếp được ở phiên sau, và xuất một bảng so sánh.

**Lần này không làm**
- Dùng MedGemma để diễn đạt lại câu hỏi (cách C). Để sau, khi cách A chạy ổn.
- Sửa Bảng 4–6 VinDr, KD-R, KD-C, generator, verifier. Chỉ thêm cột và bảng mới.
- Chạy mọi tổ hợp 2^N kỹ thuật.

**Những điều dù code chạy được vẫn tính là thất bại**
- Tăng cường làm thay đổi tập val/test gốc. Bảng 4–6 và các ngưỡng tune phải dùng đúng dữ liệu phát hành.
- Câu diễn đạt lại bị đổi nghĩa (đổi bệnh, đổi bên, đổi loại câu hỏi) mà nhãn vẫn giữ như cũ.
- Mẫu câu dùng để **đo** trùng với mẫu câu dùng khi **train**. Khi đó số đo đẹp giả vì mô hình đã thấy câu đó.
- Các dòng ablation train với lịch khác nhau, nên không so sánh được.
- Mẫu tăng cường bị trộn vào mà không được đếm và đánh dấu nguồn.

## 3. Ràng buộc

- Kaggle chạy offline, GPU tối đa 22 GB, mỗi phiên 12 giờ. Mọi bước dài chạy qua `sh()` và đồng hồ phiên có sẵn (`SKIP_REST`, `notebook_cells.timed`).
- Không thêm thư viện mới.
- Tăng cường sinh ra **giống hệt nhau với cùng seed** và được ghi ra file. Mỗi bản ghi tăng cường có `repair_method = "aug_<kỹ thuật>"` để biết nguồn.
- Không đổi cách chia split. Tăng cường **chỉ làm trên train**. Bộ test trustworthy dựng **từ split test** thành file riêng, không đụng vào `test.jsonl`.
- Text encoder mặc định (`SimpleTokenizer`) học từ vựng từ câu train, nên vocab phải dựng **sau khi** đã thêm câu tăng cường. Từ chưa gặp trong mẫu câu held-out sẽ thành UNK, và đó chính là điều cần đo.
- 283 test cũ phải tiếp tục pass. Mỗi kỹ thuật mới có test riêng.

## 4. Các cách đã cân nhắc

| Cách | Làm gì | Được và mất | Kết quả |
|---|---|---|---|
| **A** | Tăng cường + ràng buộc nhất quán khi train + attention có giám sát + bộ đo | Nhiều code nhất, nhưng thành một đóng góp trọn vẹn: lỗ hổng → phương pháp → cách đo | **Chọn** |
| B | Chỉ tăng cường + bộ đo | Nhanh, nhưng đóng góp yếu; reviewer dễ coi là kỹ thuật thông thường | Bỏ |
| C | Như A, nhưng MedGemma sinh câu diễn đạt lại | Câu đa dạng hơn; tốn thêm khoảng một phiên chạy teacher và phải lọc câu bị đổi nghĩa | Để sau |

## 5. Thiết kế

### 5.1 Tăng cường dữ liệu (`data/augment.py`, gọi từ `data/build_regions.py`)

Mỗi mẫu tăng cường là một `VQASample` mới, có `sample_id = "{id gốc}#{kỹ thuật}{k}"` (ví dụ `img_0#para1`). `build_regions` ghi các mẫu vào `derived/augment_train.jsonl`, ghi nhãn của chúng nối tiếp vào `derived/labels_train.jsonl`, và đếm số lượng theo kỹ thuật vào `reports/augment_summary.json`. Khi tăng cường tắt, file `augment_train.jsonl` cũ (nếu có) bị xoá để không lọt vào lần train sau.

**T1 — Diễn đạt lại câu hỏi.** Mỗi loại câu hỏi (Where, Is_there, Yes_No, Which, How_many) có hai họ mẫu câu **không trùng nhau**:
- họ `train` dùng để tăng cường;
- họ `heldout` chỉ dùng để dựng bộ test diễn đạt lại (mục 6).

Tên bệnh được thay bằng một từ đồng nghĩa dạng danh từ (`NOUN_SYNONYMS`, lấy từ `VQA_SYNONYMS` trong `labels.py`). Nhãn giữ nguyên như câu gốc. Mỗi câu sinh `k` bản (`augment.paraphrase.per_sample`, mặc định 2). Chỉ áp dụng cho câu có nêu đúng bệnh của mẫu đó. Có test kiểm tra mọi câu sinh ra vẫn nêu đúng bệnh ban đầu.

**T2 — Hỏi cùng bệnh bằng loại câu khác.** Từ một câu dương về bệnh X trên ảnh I, sinh các câu loại khác về X: Where, Is_there, Yes_No, Which (bên nào), How_many. Nhãn được tính lại bằng `labels_for`: bên và số lượng lấy từ các hộp đã gộp (fused) của X và phân vùng giải phẫu, vùng đích là các vùng của X. Loại nào không suy ra được nhãn thì bỏ qua: Where cần có box giám sát; Which và How_many cần X có hộp trên ảnh.

**T3 — Hỏi về bệnh không có trên ảnh.** Lấy một câu Where, Which, Is_there hoặc Yes_No, đổi sang hỏi về bệnh Y không có hộp nào trên ảnh. Nhãn: trả lời No (`yes_no = 0`), không có vùng đích (pointer phải chọn NO_SUPPORT), `is_negative = True`. Câu What và How_many không nêu bệnh nên không áp dụng.

**T4 — Lật ảnh ngang.** Làm ngay lúc nạp dữ liệu trong `DecisionDataset`, với xác suất `augment.flip.p` (mặc định 0.5), chỉ khi train. Khi lật:
- lật ảnh và mọi box (`x' = W − x`);
- đổi nhãn giải phẫu phổi trái ↔ phổi phải;
- đổi nhãn bên left ↔ right (bilateral giữ nguyên);
- đổi chữ "left"/"right" trong câu hỏi (chỉ đổi nguyên từ, nên "bright" không bị đổi).

Thứ tự các vùng không đổi, nên mục tiêu KD-R (`pi_t`) vẫn đúng sau khi lật.

**T5 — Ghép câu hỏi với ảnh sai.** Giữ nguyên câu hỏi về bệnh X, thay ảnh bằng một ảnh train J **không có X** (chọn ngẫu nhiên theo seed). Nhãn giống T3: No, không có vùng đích. Khác T3 ở chỗ T5 **giữ câu hỏi và đổi ảnh**, nên tạo được cặp đối chứng cho ràng buộc C3. Mẫu ghi `reason = "pair_of:<id gốc>"` để nối với câu gốc.

Mỗi kỹ thuật có giới hạn số mẫu, tính theo bội số của số câu gốc (`augment.<kỹ thuật>.max_ratio`; mặc định T1 2.0, T2 1.0, T3 1.0, T5 0.5). Nhờ vậy dữ liệu tăng cường không lấn át dữ liệu thật.

### 5.2 Ràng buộc nhất quán khi train

Ràng buộc nhất quán cần train trên **cặp câu liên quan**. Với xác suất `consistency.pair_p`, mỗi mẫu train kèm thêm một mẫu "bạn" lấy từ cùng câu gốc:
- một bản diễn đạt lại (T1) hoặc một câu khác loại về cùng bệnh (T2), trên **cùng ảnh**;
- hoặc bản ghép ảnh sai (T5), trên **ảnh khác**.

Khi mẫu bạn ở cùng ảnh, lần chạy thứ hai **dùng lại token vùng** đã tính (tham số `tokens=` của `forward`), không chạy lại backbone. Khi trong batch có cặp khác ảnh, mẫu bạn được chạy đầy đủ.

Mỗi ràng buộc có một hệ số `lambda` riêng trong `loss:`. Hệ số bằng 0 thì loss đó không được tính.

- **C1 — Hỏi khác cách thì phải trả lời như nhau.** Với cặp cùng ảnh, cùng bệnh: phạt độ khác nhau (JS-divergence) giữa hai phân bố pointer và giữa hai phân bố Yes/No. Hệ số `lambda_cons_para`.
- **C2 — Các đầu ra phải đồng ý với nhau.** Với câu hỏi về bệnh X, ba con số sau phải gần nhau: `P(yes)`, `sigmoid(finding_logit[X])` và `1 − π(NO_SUPPORT)` (xác suất pointer chỉ vào một vùng nào đó). Loss là tổng độ lệch tuyệt đối. Thêm một phần phạt khi pointer chỉ vào vùng mang nhãn bệnh khác X (`Σ π_j` trên các vùng có class ≠ X). Hệ số `lambda_cons_cross`.
- **C3 — Đáp án phải phụ thuộc vào ảnh.** Với cùng câu hỏi q, ảnh I có X phải được trả lời "yes" mạnh hơn ảnh J không có X ít nhất một khoảng `m`: `max(0, m − (logit_yes(I) − logit_yes(J)))`, với `m = consistency.margin` (mặc định 2.0). Hệ số `lambda_cons_image`.

### 5.3 Attention

- **AT1 — Dạy attention nhìn đúng vùng.** Lấy trọng số attention từ câu hỏi sang vùng của khối fusion cuối, lấy trung bình qua các head và các token câu hỏi. Phạt KL giữa phân bố này và phân bố đều trên các vùng đích G (cùng đích với pointer). Câu âm tính bỏ qua. Hệ số `lambda_attn`. Lệnh `predict --dump-attention` xuất ma trận attention (token câu hỏi × vùng) để vẽ hình cho paper.
- **AT2 — Bỏ lối tắt qua nhãn vùng.** Khi train, với xác suất `model.class_emb_drop`, embedding nhãn bệnh của mỗi vùng bị thay bằng embedding "trống" (`CLASS_PAD`). Khi suy luận thì giữ nguyên. Cách này buộc student phải đọc đặc trưng ảnh của vùng thay vì chỉ đọc nhãn. Lệnh `predict --no-class-emb` che toàn bộ nhãn vùng lúc test để đo student dựa vào lối tắt nhiều đến đâu (chỉ số Shortcut gap).

### 5.4 Config

Mọi tham số mới nằm trong `configs/decision.yaml`:
- khối `augment:` cho T1–T5 (`enabled`, `per_sample`, `max_ratio`, `p`);
- khối `consistency:` (`pair_p`, `margin`);
- trong `loss:`: `lambda_cons_para`, `lambda_cons_cross`, `lambda_cons_image`, `lambda_attn`;
- trong `model:`: `class_emb_drop`.

**Mặc định tất cả đều tắt**, nên hành vi cũ không đổi. File `configs/decision_trust.yaml` là bản bật đủ mọi kỹ thuật (giống dòng `full` của ablation; có test kiểm tra hai bên khớp nhau).

## 6. Đánh giá

### 6.1 Bộ test trustworthy

Dựng từ split test bằng `python -m evidencekd.eval.trust build`, ghi vào `derived/trust_test.jsonl`. Gồm bốn nhóm:

- **P — diễn đạt lại:** mỗi câu test có nêu bệnh, cộng 3 bản viết lại bằng mẫu câu họ `heldout`.
- **X — hỏi chéo loại:** với mỗi cặp (ảnh test, bệnh có trên ảnh), hỏi Is_there, Where và Which về bệnh đó; thêm một câu "What abnormality?" cho mỗi ảnh.
- **N — ghép ảnh sai:** mỗi câu test có nêu bệnh X, đặt lên một ảnh test **không có X**.
- **F — lật ảnh:** mỗi câu Where/Which, dự đoán lại trên ảnh lật (`predict --flip`). Các câu nhóm F được ghi thêm vào `derived/trust_flip.jsonl` để lần dự đoán lật chỉ chạy nhóm này.

### 6.2 Chỉ số

`python -m evidencekd.eval.trust score` ghi `reports/trust_test_<tag>.json` và bản markdown. Mỗi chỉ số có dạng `{value, n}` và chỉ tính trên những câu có dự đoán. Vì vậy một lần predict bị dừng giữa chừng vẫn chấm được, không bị lỗi.

| Chỉ số | Đo gì | Lỗ hổng |
|---|---|---|
| Acc-P | Độ chính xác trên nhóm P. Câu Yes/No chấm theo đáp án yes/no; câu Where còn phải chỉ vào vùng có IoU ≥ 0.3 với hộp đúng | Diễn đạt lại |
| Cons-P | % nhóm diễn đạt lại mà mọi câu cho **cùng** đáp án và chỉ **cùng** một vùng | Diễn đạt lại |
| Cons-X | % cặp (ảnh, bệnh) mà câu Is_there, đầu ra finding, pointer của câu Where và câu What đều đồng ý | Không nhất quán |
| Blind rate | % câu nhóm N vẫn trả lời Yes hoặc vẫn chỉ vào một vùng. **Càng thấp càng tốt** | Gap 2 |
| Box–answer agree | % câu dương mà vùng được chỉ mang đúng nhãn bệnh được hỏi **và** có IoU ≥ 0.3 với hộp đúng | Gap 1 |
| Flip-equiv | % câu nhóm F mà bên trả lời đổi đúng chiều khi lật ảnh (bilateral giữ nguyên) | Không nhất quán |
| Shortcut gap | Acc-P khi che nhãn vùng lúc test, trừ Acc-P bình thường. Gần 0 nghĩa là không dựa vào lối tắt | Gap 2 |

Các bảng có sẵn vẫn giữ: Bảng 4–6 VinDr (chấm theo từng câu, cộng cột đúng + box), bảng A–C của spec, Bảng F faithfulness.

**Hệ thống khác:** bảng ablation đặt B7 và MedGemma base/ft cạnh các dòng của student, nhưng chỉ với số Bảng 4–6; ô trust của chúng để trống. Chạy bộ trust cho MedGemma là việc tuỳ chọn, chưa làm trong lần này.

### 6.3 Ablation

Bộ chạy là `src/evidencekd/eval/ablation.py`, gọi từ mục 10 của notebook Kaggle khi `RUN_ABLATION = True`. Mọi dòng train **giai đoạn 1** (chưa có KD), cùng seed, cùng số bước tối ưu. Có 15 dòng:

- **base**: mọi kỹ thuật tắt.
- **Thêm từng kỹ thuật một**: +T1, +T2, +T3, +T4, +T5, +C1, +C2, +C3, +AT1, +AT2. Riêng +C1 bật kèm T1 và +C3 bật kèm T5, vì hai loss này cần cặp câu do T1/T5 tạo ra; nếu không có cặp thì dòng đó không khác gì base.
- **full**: bật tất cả.
- **Bỏ từng nhóm khỏi full**: full-aug (bỏ T1–T5), full-cons (bỏ C1–C3), full-attn (bỏ AT1–AT2).

Thêm một dòng **full+KD-R**: tiếp tục từ checkpoint giai đoạn 1 của `full`, train giai đoạn 2 có KD-R. Dòng này chỉ chạy khi lần chạy chính dùng được KD-R. Đây là hệ thống đề xuất, đặt cạnh B7 và MedGemma.

Mỗi dòng chạy lần lượt các bước: tăng cường → train → dự đoán val → tune ngưỡng → dự đoán test → pipeline → chấm VinDr → dự đoán bộ trust (thường, lật, che nhãn vùng) → tính chỉ số trust. Mỗi bước xong để lại một file đánh dấu, nên phiên sau chạy tiếp từ bước còn dở. Khi gần hết giờ phiên, bộ chạy dừng và trả mã 124. Dòng đã có `reports/ablation/<tên>.json` thì được bỏ qua.

Cuối cùng `python -m evidencekd.eval.ablation table` ghi `reports/ablation_table.md`. Mỗi hàng là một cấu hình. Các cột: Bảng 4 F1, Yes/No F1, Đúng + box, Acc-P, Cons-P, Cons-X, Blind rate, Box–answer agree, Flip-equiv, Shortcut gap.

## 7. Thứ tự làm

1. `data/augment.py` (T1, T2, T3, T5) và test; `build_regions.py` ghi file tăng cường.
2. `DecisionDataset`: nạp mẫu tăng cường, lật ảnh (T4), ghép cặp cho ràng buộc; test.
3. `decision_branch`: `forward(tokens=...)`, xuất attention, AT2, các loss C1–C3 và AT1; test trên batch giả.
4. `eval/trust.py`: dựng bộ trust test và tính chỉ số; test với dự đoán "đáp án mẫu" (phải đạt Cons ≈ 100%, Blind ≈ 0%).
5. `eval/ablation.py` và cell notebook có đồng hồ phiên; NEEDS markers; build zip.
6. Cập nhật GAPS trong `RELATED_WORK` (đánh dấu Gap 2 và lỗ hổng nhất quán là "đã nhắm vào") và `docs/MATH.md` (công thức C1–C3, AT1, AT2).

## 8. Quyết định của người dùng

- Chọn cách A; diễn đạt lại bằng mẫu câu viết tay; để MedGemma diễn đạt lại sau.
- Làm trên EvidenceKD; so sánh từng kỹ thuật riêng và khi kết hợp.

## 8b. Quyết định thêm sau khi rà soát (người viết chốt, người dùng có thể đổi)

1. **Chỉ số trust tính trên đầu ra thô của decision branch** (`yes_prob`, `finding_probs`, `pointer`, `side_probs` trong file `decision_*.jsonl`), không đi qua `inference/pipeline.py`. Lý do: pipeline lọc box theo nhãn vùng trùng với bệnh được hỏi và lấy tên bệnh từ câu hỏi, nên Blind rate và Box–answer agree sẽ gần như hoàn hảo một cách máy móc, che mất đúng điều cần đo. Cách đọc đầu ra thô:
   - *trả lời Yes* khi `yes_prob ≥ ngưỡng yes` (ngưỡng đã tune của chính cấu hình đó);
   - *chỉ vào vùng* khi argmax của pointer không phải NO_SUPPORT;
   - *What* của một ảnh là các bệnh có `finding_probs ≥ ngưỡng finding`.

   Bảng 4–6 vẫn đi qua pipeline như cũ.
2. **Vùng lúc train vẫn là hộp bác sĩ** (`regions_train.json`); bộ trust test dùng **vùng do detector tìm** (`regions_test.json`). Lúc train, nhãn vùng luôn đúng, và đó chính là lối tắt mà AT2 nhắm vào và Shortcut gap đo. Paper cần nói rõ đây là lý do có AT2.
3. **Các dòng ablation bằng nhau về số bước tối ưu, không phải số epoch.** Mọi dòng dùng cùng `max_steps = ABLATION_STEPS` (mặc định bằng số bước của 3 epoch trên tập gốc) và cùng seed. Khi có `max_steps`, lịch learning rate cũng tính theo số bước này. Dòng có tăng cường được thấy dữ liệu đa dạng hơn, nhưng không được train nhiều bước hơn.
4. **Từ đồng nghĩa dùng chung** cho train và held-out; chỉ **mẫu câu** là tách họ. Acc-P đo độ bền với cách đặt câu, không đo khả năng hiểu từ chưa gặp.
5. **full+KD-R là một dòng thêm**, không thay dòng EvidenceKD hiện có ở Bảng 4–6. Mẫu tăng cường không có mục tiêu KD-R (`pi_t`); KD-R chỉ áp lên mẫu gốc có trong cache.
6. **Mỗi dòng ablation tự tune lại ngưỡng** trên tập tune (dự đoán val rồi `pipeline --tune`), để các dòng so sánh công bằng.

## 9. Để người thực hiện tự quyết

- Câu chữ cụ thể của mẫu câu, miễn là hai họ `train` và `heldout` không trùng nhau và không đổi nghĩa.
- Cách lấy attention nếu `need_weights` làm chậm (hiện chỉ bật ở khối fusion cuối).
- Tên file và hàm phụ.
