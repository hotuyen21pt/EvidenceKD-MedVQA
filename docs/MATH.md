# Công thức toán học dùng trong EvidenceKD-MedVQA

Mọi công thức dưới đây đều được trích từ mã nguồn thật trong `src/evidencekd/`, kèm
đường dẫn `file:line` để đối chiếu. Thứ tự theo pipeline: dữ liệu → hình học →
mô hình → chưng cất → suy luận → đánh giá.

Ký hiệu chung:

| Ký hiệu | Nghĩa |
|---|---|
| $I$ | ảnh X-quang ngực |
| $Q$ | câu hỏi |
| $a^*$ | đáp án đúng (đã bỏ token `<loc>`) |
| $\mathcal R = \{R_1 \dots R_M\}$ | tập vùng ứng viên (finding regions) |
| $\mathcal A$ | 4 vùng giải phẫu `A_thorax, A_heart, A_lung_left, A_lung_right` |
| $\mathcal F$ | bảng fact suy ra bằng luật |
| $c$ | lớp bệnh (1 trong 14 lớp `VQA_CLASSES`) |
| $T$ / $S$ | teacher (MedGemma) / student |
| $G_c$ | tập vùng trả lời đúng câu hỏi (target regions) |

---

## 1. Hình học bounding box

### 1.1 Diện tích và suy biến
`src/evidencekd/data/boxes.py:45-57`

$$w = \max(0,\ x_{\max}-x_{\min}), \qquad h = \max(0,\ y_{\max}-y_{\min}), \qquad A = w\cdot h$$

Box gọi là **suy biến** (degenerate) khi $A \le 0$ — bị loại trước mọi phép gộp,
vì một box diện tích 0 không thể là bằng chứng.

### 1.2 Clipping về khung ảnh
`src/evidencekd/data/boxes.py:60`

$$x' = \min\big(\max(x,\ 0),\ W\big) \qquad \text{(tương tự cho } y, H)$$

### 1.3 Rescale theo tỉ lệ resize ảnh
`src/evidencekd/data/boxes.py:76`

$$(x,y) \mapsto (s_x x,\ s_y y), \qquad s_x = \frac{W_{\text{resized}}}{W}, \quad s_y = \frac{H_{\text{resized}}}{H}$$

Toạ độ box **phải** được rescale cùng ảnh, không rescale trước
(`configs/data.yaml` → `image.rescale_boxes_with_image: true`).

### 1.4 IoU (Intersection over Union)
`src/evidencekd/data/boxes.py:111`

$$\mathrm{IoU}(a,b) = \frac{|a \cap b|}{|a| + |b| - |a \cap b|}$$

với

$$|a \cap b| = \max\!\big(0,\ \min(a_{x_1},b_{x_1}) - \max(a_{x_0},b_{x_0})\big)\cdot
              \max\!\big(0,\ \min(a_{y_1},b_{y_1}) - \max(a_{y_0},b_{y_0})\big)$$

Trả về $0$ nếu một trong hai box suy biến hoặc mẫu số $\le 0$.

### 1.5 Toạ độ chuẩn hoá `norm1000`
`src/evidencekd/eval/vindr_bridge.py:37`

$$\tilde x = \mathrm{clip}\Big(\Big\lfloor x \cdot \tfrac{1000}{W} \Big\rceil,\ 0,\ 1000\Big),
\qquad \tilde y = \mathrm{clip}\Big(\Big\lfloor y \cdot \tfrac{1000}{H} \Big\rceil,\ 0,\ 1000\Big)$$

Sinh ra chuỗi `<loc_{x0}_{y0}_{x1}_{y1}>` để khớp với scorer của VinDr-CXR-VQA.

---

## 2. Gộp box đa người đọc (Box Fusion — quyết định D4)

`src/evidencekd/data/boxes.py:130` · `configs/data.yaml:box_fusion`

Mỗi ảnh train của VinDr-CXR được **3 bác sĩ đọc độc lập, không hội chẩn**, nên
không tồn tại một ground-truth box duy nhất. Thuật toán: greedy single-linkage
clustering theo từng lớp, rồi lấy trung bình toạ độ (họ Weighted Box Fusion,
nhưng **không có trọng số** vì annotation của bác sĩ không kèm confidence).

**Bước 1 — phân cụm.** Duyệt box theo diện tích giảm dần; box $b$ gia nhập cụm
$C$ đầu tiên thoả

$$\mathrm{IoU}\big(\bar b(C),\ b\big) \ \ge\ \theta_{\text{fuse}}, \qquad \theta_{\text{fuse}} = 0.4$$

(detector dùng $\theta_{\text{fuse}} = 0.3$ để trùng với `gt_location_fixed` — `configs/detector.yaml:data.fuse_iou`)

**Bước 2 — đại diện cụm** (`_mean_box`, `boxes.py:202`):

$$\bar b(C) = \frac{1}{|C|}\sum_{b \in C} (x_{\min}, y_{\min}, x_{\max}, y_{\max})_b$$

**Bước 3 — giữ lại số người đồng thuận:**

$$n_{\text{raters}}(C) = \big|\{\,\texttt{rad_id}(b) : b \in C\,\}\big|$$

$n_{\text{raters}}$ **không bị trung bình hoá đi** — đó chính là tín hiệu phân
biệt SUPPORTED / INSUFFICIENT.

**Bước 4 — sắp xếp xác định** (để `region_id` ổn định giữa các lần chạy):

$$\text{sort by } (-n_{\text{raters}},\ -A,\ \text{class_name})$$

### 2.1 Mức đồng thuận → trạng thái bằng chứng
`src/evidencekd/data/boxes.py:220`

$$\mathrm{agreement} = \begin{cases}
\textsf{SUPPORTED} & n_{\text{raters}} \ \ge\ \max\!\big(2,\ \lfloor N/2 \rfloor + 1\big) \\[4pt]
\textsf{INSUFFICIENT} & \text{ngược lại}
\end{cases} \qquad N = 3$$

**CONTRADICTED không bao giờ sinh ra ở đây**: bác sĩ không vẽ box ≠ bác sĩ khẳng
định không có bệnh. Coi im lặng là phủ định chính là suy luận mà spec cấm (§1.1).

---

## 3. Fact table suy ra bằng luật

`src/evidencekd/facts/geometry.py` — toàn bộ bảng fact §4.2 của spec. Không có
mô hình ngôn ngữ nào tham gia; mỗi fact mang `evidence_ids` truy vết về vùng sinh ra nó.

### 3.1 Tâm box
`geometry.py:102`

$$\mathbf{c}(b) = \left(\frac{x_{\min}+x_{\max}}{2},\ \frac{y_{\min}+y_{\max}}{2}\right)$$

### 3.2 Bên (laterality) — có **đảo chiều**
`geometry.py:106`

$$x_{\text{mid}} = \frac{\mathrm{thorax}_{x_{\min}} + \mathrm{thorax}_{x_{\max}}}{2}
\quad\text{(hoặc } W/2 \text{ khi không có anatomy)}$$

$$\mathrm{side}(b) = \begin{cases}
\textbf{right} & c_x(b) < x_{\text{mid}} \\
\textbf{left}  & c_x(b) \ge x_{\text{mid}}
\end{cases}$$

> ⚠️ Trên phim ngực thẳng, phổi **phải** của bệnh nhân hiện ở **trái** màn hình.
> Phép đảo này nằm ở đây; đọc "side" từ văn bản là phép khác, nằm ở
> `data/answer_norm.py:parse_side`. **Không được gộp hai hàm này.**

Khi không có cả thorax lẫn $W$ → trả về `None` (từ chối khẳng định, hơn là đoán bừa).

### 3.3 Vùng phổi theo chiều dọc (zone)
`geometry.py:132`

$$k = \left\lfloor \frac{c_y(b) - y_{\text{lung}}^{\min}}{h_{\text{lung}}} \cdot 3 \right\rfloor,
\qquad \mathrm{zone} = (\text{upper},\ \text{middle},\ \text{lower})_{\,\mathrm{clip}(k,\,0,\,2)}$$

Đo theo **phổi**, không theo ảnh — nếu đo theo ảnh thì phim có nhiều bụng dưới
cơ hoành sẽ đẩy mọi thứ lên "upper".

### 3.4 NMS tham lam trong cùng lớp
`geometry.py:152`

Duyệt theo diện tích giảm dần, giữ $b$ nếu

$$\forall\,k \in \mathcal K_{\text{kept}}:\quad \mathrm{IoU}(b, k) < \theta_{\text{nms}}, \qquad \theta_{\text{nms}} = 0.5$$

### 3.5 Đếm tổn thương
`geometry.py:165`

$$\mathrm{count}(c) = \big|\,\mathrm{NMS}\big(\{\,b : \mathrm{class}(b)=c,\ A(b)>0\,\},\ \theta_{\text{nms}}=0.5\big)\,\big|$$

Trong nhãn huấn luyện bị chặn trên: $\mathrm{count} \leftarrow \min(\mathrm{count},\ 4)$ (5 lớp: 0,1,2,3,4+) — `data/qa_labels.py:66`.

### 3.6 Một bên hay hai bên
`geometry.py:173`

$$\mathrm{laterality}(c) = \begin{cases}
\textbf{bilateral} & \big|\{\mathrm{side}(b) : \mathrm{class}(b)=c\}\big| > 1 \\
s & \text{tập chỉ có một phần tử } \{s\} \\
\text{None} & \text{tập rỗng}
\end{cases}$$

### 3.7 Mức lan rộng (extent)
`geometry.py:191`

$$\rho = \frac{\big|\,b \cap \mathrm{lung}_{\mathrm{side}(b)}\,\big|}{A_{\mathrm{lung}}^{\mathrm{side}(b)}}$$

$$\mathrm{extent} = \begin{cases}
\textbf{focal}      & \rho < 0.10 \\
\textbf{moderate}   & 0.10 \le \rho < 0.33 \\
\textbf{extensive}  & \rho \ge 0.33
\end{cases}
\qquad \texttt{EXTENT_BANDS} = (0.10,\ 0.33)$$

Nếu $A_{\mathrm{lung}}$ không xác định → trả `None`. Một khẳng định "lan rộng"
không có mẫu số là khẳng định bịa.

### 3.8 Tỉ lệ tim-ngực (CTR)
`geometry.py:215`

$$\mathrm{CTR} = \frac{w_{\text{heart}}}{w_{\text{thorax}}}, \qquad \mathrm{CTR} > 0.50 \Rightarrow \text{cardiomegaly}$$

**Chỉ tính trên phim PA.** Phim AP phóng đại bóng tim nên sẽ over-call một cách
hệ thống; view không rõ → trả `None`, **không** mặc định là PA.

### 3.9 Vắng mặt (absence) — hai điều kiện
`geometry.py:282` (cuối hàm `build_fact_table`)

$$\textsf{absence}(c) \iff \big(\nexists\, R_i : \mathrm{class}(R_i) = c\big)\ \wedge\ \big(p_{\text{img}}(c) < \theta_{\text{abs}}\big),
\qquad \theta_{\text{abs}} = 0.3$$

Nếu **không có** điểm whole-image head → không sinh fact nào cả (không sinh
absence). Đây là lựa chọn bảo thủ có chủ đích.

### 3.10 Đồng xuất hiện (co-occurrence)

Mọi cặp không thứ tự $(c_a, c_b),\ a<b$ trong tập lớp hiện diện **và** có box.

---

## 4. Vùng ứng viên (RegionSet)

### 4.1 Từ annotation (train, QA+Full)
`src/evidencekd/data/regions.py:110`

$$\mathcal R = \mathrm{top}_{M}\Big(\big\{\,f \in \texttt{boxes_fused} :
\mathrm{class}(f) \in \texttt{VQA_CLASSES},\ n_{\text{raters}}(f) \ge 1,\ A(f)>0 \,\big\}\Big)$$

sắp xếp theo $(-n_{\text{raters}},\ -A,\ \text{class})$, $M = 8$ (`max_regions`).
Tức $R_{01}$ luôn là tổn thương được đồng thuận nhiều nhất.

### 4.2 Từ detector (val/test, inference)
`src/evidencekd/data/regions.py:126`

$$\mathcal R = \mathrm{top}_{M}\Big(\mathrm{NMS}_{\text{class-aware}}\big(\{\,d : \mathrm{score}(d) \ge \tau_{\text{det}}\,\},\ \theta_{\text{nms}}\big)\Big)$$

$\tau_{\text{det}} = 0.3$, $\theta_{\text{nms}} = 0.5$, $M = 8$, sắp theo score giảm dần.

### 4.3 Vùng mục tiêu $G_c$ (dùng cho pointer, relevance, alignment)
`src/evidencekd/data/regions.py:145`

$$G_c = \big\{\,R_i \in \mathcal R_{\text{finding}} \ :\ \mathrm{class}(R_i) = \mathrm{class}(b^{gt})
\ \wedge\ \mathrm{IoU}(R_i,\ b^{gt}) \ge \theta_G \,\big\}, \qquad \theta_G = 0.5$$

---

## 5. Nhãn giám sát (QALabels)

`src/evidencekd/data/qa_labels.py`

### 5.1 Multi-hot nhãn bệnh (chế độ `qa_full`)
`qa_labels.py:55`

$$y_c = \mathbb 1\big[\,\exists\, f \in \texttt{boxes_fused} : \mathrm{class}(f) = c \,\big], \qquad c = 1 \dots 14$$

Sửa chữa: nếu lớp được hỏi $c^*$ có $y_{c^*} = 0$ (không có box riêng,
`repair_method = unavailable`) thì vẫn **ép** $y_{c^*} \leftarrow 1$, vì bản
release khẳng định nó có mặt.

### 5.2 Chế độ `qa_only`

$$y_c = \mathbb 1[\,c = c^*\,], \qquad \text{side/count đọc từ văn bản đáp án qua } \texttt{answer_norm}$$

### 5.3 Nhãn âm tổng hợp
`src/evidencekd/data/negatives.py:48`

Số câu "No" mong muốn cho lớp $c$:

$$n^{-}_c = \big\lfloor\, n^{+}_c \cdot r \,\big\rceil, \qquad r = 0.5 \ \ (\texttt{negatives_ratio})$$

với $n^{+}_c$ là số cặp QA dương của lớp $c$ trong train. Pool ứng viên = ảnh
VQA **không có** box lớp $c$, cộng ảnh VinDr "No finding" ngoài tập VQA.

---

## 6. Nhánh quyết định (Decision Branch)

`src/evidencekd/models/decision_branch.py` · `configs/decision.yaml:loss`

### 6.1 Token vùng: ROIAlign + ngữ cảnh ×1.5
`decision_branch.py:278`

Hộp ngữ cảnh mở rộng quanh cùng tâm:

$$w' = \gamma\,(x_{\max}-x_{\min}),\quad h' = \gamma\,(y_{\max}-y_{\min}), \qquad \gamma = 1.5$$

$$b_{\text{ctx}} = \Big(\max(0,\ c_x - \tfrac{w'}{2}),\ \max(0,\ c_y - \tfrac{h'}{2}),\
\min(W,\ c_x + \tfrac{w'}{2}),\ \min(H,\ c_y + \tfrac{h'}{2})\Big)$$

Token cuối cùng:

$$\mathbf h_i = \mathrm{Merge}\big[\,\mathrm{FC}_{\text{roi}}(\mathrm{ROIAlign}(b_i)) \,\Vert\, \mathrm{FC}_{\text{ctx}}(\mathrm{ROIAlign}(b_{\text{ctx},i}))\,\big]
+ E_{\text{kind}} + E_{\text{class}} + \mathrm{FC}_{\text{coord}}(\hat b_i)$$

với toạ độ chuẩn hoá $\hat b_i = b_i / (W,H,W,H) \cdot s$.

### 6.2 Head relevance (BCE)
`decision_branch.py:368`

$$\mathcal L_{\text{rel}} = \mathrm{BCE}\big(\hat\rho_j,\ \mathbb 1[R_j \in G_c]\big),
\qquad \hat\rho_j = \sigma\!\big(\mathrm{FC}([\mathbf h_j \Vert \mathbf q])\big)$$

Mẫu âm tổng hợp bị loại khỏi loss này.

### 6.3 Pooling có trọng số theo relevance
`decision_branch.py:335`

$$\mathbf v = \sum_j \mathrm{softmax}_j(\hat\rho^{\text{logit}})\cdot \mathbf h_j \cdot \mathbb 1[\text{mask}_j]$$

### 6.4 Alignment tương phản (InfoNCE đa-positive)
`decision_branch.py:370-377`

$$s_j = \frac{\langle \mathbf z^{r}_j,\ \mathbf z^{q}\rangle}{\tau}, \qquad
\mathbf z^{r}_j = \frac{W_r \mathbf h_j}{\lVert W_r \mathbf h_j\rVert},\quad
\mathbf z^{q} = \frac{W_q \mathbf q}{\lVert W_q \mathbf q\rVert}, \qquad \tau = 0.07$$

$$\boxed{\ \mathcal L_{\text{align}} = \mathbb E\Big[\ \log\!\sum_{j} e^{s_j}\ -\ \log\!\sum_{j \in G_c} e^{s_j}\ \Big]\ }$$

Chỉ tính trên mẫu có ít nhất một positive. Dạng này tương đương
$-\log \frac{\sum_{j\in G_c} e^{s_j}}{\sum_j e^{s_j}}$ — InfoNCE với **nhiều**
positive, cài bằng hiệu hai `logsumexp` để ổn định số học.

### 6.5 Các head trả lời

| Head | Loss | Ghi chú |
|---|---|---|
| question type (6) | $\mathrm{CE}$ | `ignore_index = -1` |
| finding (14) | $\mathrm{BCE}$ trên whole-image token | |
| Yes/No (2) | $\mathrm{CE}$ | |
| side (3) | $\mathrm{CE}$ | |
| count (5) | $\mathrm{CE}$ | lớp 0,1,2,3,4+ |

### 6.6 Pointer: logit tích vô hướng có scale + null slot
`decision_branch.py:339-343`

$$\ell_j = \frac{\langle W_r \mathbf h_j,\ W_q \mathbf q\rangle}{\sqrt d},
\qquad \ell_{\varnothing} = \frac{\langle \mathbf u_{\varnothing},\ W_q \mathbf q\rangle}{\sqrt d},
\qquad \pi^S = \mathrm{softmax}\big([\ell_1 \dots \ell_M,\ \ell_\varnothing]\big)$$

Vùng bị mask nhận logit $-10^4$. **Null slot luôn ở cuối.**

### 6.7 Loss pointer — marginal log-likelihood trên $G_c$
`decision_branch.py:391-397`

$$\boxed{\ \mathcal L_{\text{ptr}} = -\,\mathbb E\Big[\log \sum_{j \in G_c} \pi^S_j\Big]\ }$$

Cài bằng `logsumexp` trên `log_softmax` đã mask. Với mẫu âm tổng hợp, mục tiêu
chuyển hết sang null slot: $G_c \leftarrow \{\varnothing\}$.

### 6.8 Loss faithfulness phản thực (stage 2)
`decision_branch.py:406-423`

Với từng vùng $j$, bỏ token vùng đó rồi đo độ tụt của logit lớp được hỏi:

$$d_j = \max\!\Big(0,\ \log\sigma\big(z_{c^*}\big) - \log\sigma\big(z_{c^*}^{\setminus j}\big)\Big)\cdot \mathbb 1[\text{mask}_j]$$

$$\pi^{cf} = \mathrm{softmax}\big([d_1 \dots d_M,\ 0]\big)$$

$$\boxed{\ \mathcal L_{\text{faith}} = \mathrm{KL}\big(\pi^{cf} \,\Vert\, \pi^S\big)
= \sum_k \pi^{cf}_k \big(\log \pi^{cf}_k - \log \pi^S_k\big)\ }$$

$\pi^{cf}$ tính trong `torch.no_grad()` — nó là **mục tiêu**, không phải thứ
để student tự dịch chuyển.

### 6.9 Tổng hợp mục tiêu
`decision_branch.py:424-429` · `configs/decision.yaml:loss`

$$\boxed{\ \mathcal L = \lambda_{\text{rel}}\mathcal L_{\text{rel}}
+ \lambda_{\text{align}}\mathcal L_{\text{align}}
+ \lambda_{\text{ans}}\!\!\sum_{k \in \{\text{qtype, find, yn, side, cnt}\}}\!\!\mathcal L_k
+ \lambda_{\text{ptr}}\mathcal L_{\text{ptr}}
+ \lambda_{\text{KD-R}}\mathcal L_{\text{KD-R}}
+ \lambda_{\text{faith}}\mathcal L_{\text{faith}}\ }$$

$$\lambda_{\text{rel}} = \lambda_{\text{align}} = \lambda_{\text{ans}} = \lambda_{\text{ptr}} = \lambda_{\text{KD-R}} = 1.0,
\qquad \lambda_{\text{faith}} = 0.5$$

Stage 1 tắt hai số hạng cuối. **Tất cả đều là lựa chọn cấu hình, chưa tune.**

### 6.10 Ràng buộc nhất quán và attention (trustworthy, spec 2026-12-09)
`src/evidencekd/kd/consistency.py` · `decision_branch.py:_trust_losses` · `configs/decision.yaml:loss, consistency, model`

Mục này gồm bốn loss và một kỹ thuật train. Chúng dạy student trả lời nhất quán: hỏi khác cách thì đáp như nhau, các đầu ra không mâu thuẫn nhau, và đáp án phải dựa vào ảnh. Tất cả mặc định tắt (hệ số bằng 0).

**Ký hiệu**

| Ký hiệu | Nghĩa |
|---|---|
| $\pi = \mathrm{softmax}(\mathtt{ptr\_logits})$ | phân bố pointer trên $M_f$ vùng bệnh, cộng ô cuối $\pi_\varnothing$ = NO_SUPPORT (không chỉ vùng nào) |
| $p_{\text{yes}} = \mathrm{softmax}(\text{yn})_1$ | xác suất trả lời Yes |
| $f_X$ | logit của đầu ra finding cho bệnh được hỏi $X$ |
| $y(q, I) = \text{yn}_1 - \text{yn}_0$ | "logit yes" của câu $q$ trên ảnh $I$ |

**C1 — hỏi khác cách thì trả lời như nhau.** Áp dụng cho cặp câu $q, q'$ trên cùng ảnh, cùng bệnh (một bản diễn đạt lại, hoặc một câu khác loại về cùng bệnh). Loss đo độ khác nhau giữa hai phân bố pointer và giữa hai phân bố Yes/No bằng Jensen–Shannon (JS):

$$\mathcal L_{\text{C1}} = \mathrm{JS}\big(\pi(q)\,\|\,\pi(q')\big) + \mathrm{JS}\big(p_{\text{yn}}(q)\,\|\,p_{\text{yn}}(q')\big),\qquad
\mathrm{JS}(P\|Q) = \tfrac12\mathrm{KL}(P\|M) + \tfrac12\mathrm{KL}(Q\|M),\ M = \tfrac{P+Q}{2}$$

JS bằng 0 khi hai phân bố trùng nhau, và đối xứng nên không câu nào trong cặp được coi là "chuẩn".

**C2 — các đầu ra phải đồng ý với nhau.** Với câu hỏi về bệnh $X$, ba con số "có X không" phải gần nhau: $p_{\text{yes}}$, $\sigma(f_X)$ và xác suất pointer chỉ vào một vùng nào đó ($1-\pi_\varnothing$). Số hạng cuối phạt khối lượng pointer đặt lên vùng mang nhãn bệnh khác $X$ (box không khớp đáp án):

$$\mathcal L_{\text{C2}} = \big|p_{\text{yes}} - \sigma(f_X)\big| + \big|p_{\text{yes}} - (1-\pi_{\varnothing})\big| + \sum_{j:\ \text{class}_j \ne X} \pi_j$$

Ví dụ: student nói Yes ($p_{\text{yes}} = 0.9$) nhưng pointer đặt 0.8 vào NO_SUPPORT thì số hạng thứ hai là $|0.9 - 0.2| = 0.7$.

**C3 — đáp án phải phụ thuộc vào ảnh.** Cùng câu $q$, ảnh $I$ có $X$ và ảnh $J$ không có $X$ (cặp do T5 tạo ra). Câu trả lời trên $I$ phải nghiêng về Yes hơn trên $J$ ít nhất một khoảng $m$:

$$\mathcal L_{\text{C3}} = \max\big(0,\ m - (y(q, I) - y(q, J))\big),\qquad m = 2$$

Nếu student trả lời giống nhau trên hai ảnh (không nhìn ảnh) thì loss bằng $m$.

**AT1 — dạy attention nhìn đúng vùng.** Lấy trọng số attention từ câu hỏi sang vùng của khối fusion cuối, trung bình qua các head và các token câu hỏi, rồi chuẩn hoá lại trên các vùng bệnh hợp lệ; gọi kết quả là $a_j$. Đích $u$ là phân bố đều trên tập vùng đúng $G_c$ (cùng đích với pointer). Câu âm tính (không có vùng đúng) bỏ qua:

$$\mathcal L_{\text{AT1}} = \mathrm{KL}(u\,\|\,a) = \sum_{j \in G_c} \tfrac{1}{|G_c|}\Big(\log\tfrac{1}{|G_c|} - \log a_j\Big)$$

**AT2 — bỏ lối tắt qua nhãn vùng.** Token vùng có cộng embedding nhãn bệnh của vùng, nên student có thể trả lời chỉ bằng cách so tên bệnh trong câu hỏi với nhãn này. Khi train, mỗi vùng bệnh bị thay embedding nhãn bằng $e_{\text{class}}(\text{PAD})$ với xác suất $p$ (`model.class_emb_drop`, dùng 0.5 trong ablation). Lúc suy luận giữ nguyên. Mức student dựa vào lối tắt được đo bằng:

$$\text{Shortcut gap} = \text{Acc-P}(\text{che mọi nhãn vùng lúc test}) - \text{Acc-P}(\text{bình thường})$$

Gần 0 nghĩa là student không phụ thuộc vào nhãn vùng.

**Mục tiêu tổng.** Cộng vào mục tiêu $\mathcal L$ của §6.9:

$$\mathcal L_{\text{trust}} = \mathcal L + \lambda_{\text{C1}}\mathcal L_{\text{C1}} + \lambda_{\text{C2}}\mathcal L_{\text{C2}} + \lambda_{\text{C3}}\mathcal L_{\text{C3}} + \lambda_{\text{AT1}}\mathcal L_{\text{AT1}}$$

Mặc định mọi $\lambda = 0$. Ablation dùng $\lambda_{\text{C1}} = \lambda_{\text{C2}} = \lambda_{\text{C3}} = 0.5$, $\lambda_{\text{AT1}} = 0.2$ (`lambda_cons_para`, `lambda_cons_cross`, `lambda_cons_image`, `lambda_attn`). Đây là lựa chọn cấu hình, chưa tune.

---

## 7. KD-R — chưng cất vùng bằng phản thực

`src/evidencekd/kd/kd_r.py` · `configs/kd_r.yaml` · `src/evidencekd/teacher/kd_r_targets.py`

### 7.1 Log-xác suất đáp án của teacher
`src/evidencekd/teacher/medgemma.py:159`

$$\log p_T(a^* \mid I, Q) = \frac{1}{|a^*|}\sum_{t=1}^{|a^*|} \log p_T\big(a^*_t \mid a^*_{<t},\ I,\ Q\big)$$

Đây là **trung bình** theo token (không phải tổng) — nên không thiên vị đáp án ngắn.

### 7.2 Độ liên quan phản thực
`kd_r.py:53`

$$\boxed{\ r^T_i = \max\Big(0,\ \log p_T(a^* \mid I, Q) - \log p_T(a^* \mid I_{\setminus i}, Q)\Big)\ }$$

Clip về 0 là **không thể cấu hình lại** (README "Decisions that must not be
reverted"): một vùng mà che đi lại làm teacher *tự tin hơn* không phải bằng
chứng cho đáp án; cho nó khối lượng âm sẽ khiến softmax thưởng cho vùng phản bác.

Toán tử che (`medgemma.py:25`): `constant_fill` (mặc định, fill $=0$) hoặc
`blur` (Gaussian, $\sigma = 8$). Đây là **trục ablation**, không phải lựa chọn đã chốt.

### 7.3 Phân phối teacher có null slot
`kd_r.py:75`

$$\boxed{\ \pi^T = \mathrm{softmax}\Big(\big[\,r^T_1,\ \dots,\ r^T_M,\ r_\varnothing\,\big] \big/ \tau_T\Big)\ }
\qquad \tau_T = 1.0,\quad r_\varnothing = 0.0$$

Cài bằng log-sum-exp trick: $\exp(\ell_k - \max_j \ell_j)$ rồi chuẩn hoá.

Vì sao cần null slot: chuẩn hoá thường $r_i / \sum_j r_j$ **chia cho 0** khi mọi
vùng đều không liên quan. Softmax với slot thứ $M{+}1$ luôn xác định (mọi $r_i=0$
→ phân phối đều), và cho pointer của student một chỗ đặt khối lượng `NO_SUPPORT`.

> $r_\varnothing$ **phải được báo cáo cùng mọi kết quả KD-R** — nó thay đổi mục tiêu.

### 7.4 Khối lượng trên vùng mục tiêu
`kd_r.py:113`

$$m_n = \sum_{i \in G_c} \pi^T_{n,i}$$

Chỉ số chạy trên **vùng**, không bao gồm null slot (slot cuối không bao giờ được
tính là target).

### 7.5 Confidence hiệu chỉnh nhiệt độ
`src/evidencekd/teacher/kd_r_targets.py:160`

$$c_n = \min\Big(1,\ \exp\big(\log p_T(a^*\mid I,Q)\,/\,T\big)\Big)$$

$T$ fit trên split `tune`. Logit thô **không phải** xác suất hiệu chỉnh (master prompt §10.5).

### 7.6 Cổng chọn mẫu
`kd_r.py:151` · `configs/kd_r.yaml:gate`

$$\boxed{\ w_n = \mathbb 1\big[\hat a^T_n = a^*_n\big]\cdot \mathbb 1\big[m_n \ge \delta\big]\cdot c_n\ }
\qquad \delta = 0.5$$

Ba công tắc `use_correctness / use_mass / use_confidence` phục vụ **Bảng E**
(ablation), không phải núm tinh chỉnh:

| Hàng Bảng E | Công thức |
|---|---|
| `unfiltered` ("không chọn lọc") | $w_n = 1$ |
| `confidence_only` | $w_n = c_n$ |
| `mass_only` | $w_n = \mathbb 1[m_n \ge \delta]$ |
| `random_gate` | tập con ngẫu nhiên **cùng retention rate** với cổng đầy đủ |

### 7.7 KL divergence
`kd_r.py:193`

$$D_{\mathrm{KL}}(p \Vert q) = \sum_i p_i \log \frac{p_i}{q_i} \quad \text{(nats)}$$

Quy ước: $p_i = 0 \Rightarrow$ số hạng bằng 0 (giới hạn $0\log 0$);
$q_i = 0$ với $p_i > 0 \Rightarrow +\infty$ (báo lỗi, không làm tròn ngầm).

### 7.8 Loss KD-R toàn batch
`kd_r.py:219` (tham chiếu thuần Python) và `kd_r.py:248` (torch)

$$\boxed{\ \mathcal L_{\text{KD-R}} = \frac{\sum_n w_n\, D_{\mathrm{KL}}\!\big(\pi^T_n \,\Vert\, \pi^S_{n,c_0}\big)}{\sum_n w_n + \epsilon}\ }
\qquad \epsilon = 10^{-8}$$

Bản torch tính trực tiếp từ logit student để ổn định số học:

$$D_{\mathrm{KL}} = \sum_k \pi^T_k\Big(\log \max(\pi^T_k,\ 10^{-12}) - \texttt{log_softmax}(\ell^S)_k\Big)$$

Batch bị gate sạch ($\sum w_n = 0$) trả về $0$ — không gradient, và đó là đúng.

> **Annotation chỉ dùng ở cổng.** $m_n$ lọc *mẫu nào* được đóng góp; mục tiêu
> chưng cất vẫn là **toàn bộ** phân phối của teacher, kể cả khối lượng trên vùng
> annotation không hề nhắc tới. Cắt mục tiêu về đúng box annotation sẽ vứt bỏ
> chính tín hiệu mà KD-R tồn tại để truyền (spec §4.4).

### 7.9 KD-R che có đối chứng (tín hiệu `matched`)
`kd_r.py:140` (`control_boxes`) · `kd_r.py:195` (`matched_relevance`) · `kd_r.py:209` (`kd_r_signals`) ·
`teacher/kd_r_targets.py:175` (cổng), `:285` (độ nhạy) · `models/decision_branch.py:80` (chọn tín hiệu) ·
`configs/teacher.yaml:kd_r.control_k` · `configs/decision.yaml:kd_r.signal`

**Vấn đề.** Độ sụt ở §7.1 lẫn hai phần: phần do mất thông tin ở vùng $i$, và phần
do chính ô che. MedGemma chưa từng thấy X-quang có ô đen, nên có thể kém tự tin
chỉ vì ảnh có ô lạ. Phần thứ hai lớn dần theo diện tích ô, nên vùng to dễ bị coi
là quan trọng hơn thực tế.

**Vùng đối chứng.** Với mỗi vùng $i$ (hộp $b_i$, rộng $w_i$, cao $h_i$), chọn $K$
hộp $c_{i1},\dots,c_{iK}$ cùng cỡ $w_i \times h_i$:

- nằm trong $A_{\text{thorax}}$; nếu không đủ chỗ thì nằm trong cả ảnh, và hộp lớn
  hơn ảnh thì bị cắt về đúng ảnh;
- không chồng lên hộp bệnh nào của ảnh. Nếu sau 64 lần thử chưa đủ $K$ hộp không
  chồng, lấy những hộp chồng ít nhất và ghi tỉ lệ chồng vào `control_overlap`;
- vị trí ngẫu nhiên đều, seed là chuỗi `"<sample_id>:<region_id>"`, nên chạy lại
  ra đúng các hộp đó.

**Độ liên quan có đối chứng.** Gọi $\ell_0 = \log p_T(a^*\mid I,Q)$ và
$\ell_{\setminus b} = \log p_T(a^*\mid I_{\setminus b},Q)$ là log-xác suất khi che hộp $b$:

$$d_i = \ell_0 - \ell_{\setminus b_i}, \qquad
\bar d^{\,c}_i = \frac{1}{|K_i|}\sum_{k\in K_i}\big(\ell_0 - \ell_{\setminus c_{ik}}\big), \qquad
r^{m}_i = \max\big(0,\ d_i - \bar d^{\,c}_i\big)$$

$K_i$ là các đối chứng có log-xác suất hữu hạn. Không còn đối chứng nào thì
$r^m_i = 0$. Che vùng và che đối chứng chịu cùng nhiễu "ảnh có ô lạ", nên phép
trừ triệt tiêu phần nhiễu đó. Phân phối của teacher giữ nguyên dạng §7.2:

$$\pi^{T,m} = \mathrm{softmax}\big([r^m_1 \ldots r^m_M,\ r_\varnothing]/\tau_T\big)$$

**Một lần chạy teacher, hai tín hiệu.** Mỗi câu cần $1 + M(1+K)$ lượt teacher. Cache
lưu `logp_control`, `control_drop` $=\bar d^{\,c}$, `relevance_matched`, `pi_t_matched`
bên cạnh `pi_t` cũ. Cổng §7.5 tính riêng cho từng tín hiệu, vì $m_n$ tính trên
$\pi^T$ hay $\pi^{T,m}$ sẽ khác nhau: `weight` và `weight_matched`. Giai đoạn 2 đọc
tín hiệu theo `kd_r.signal`, và loss §7.8 giữ nguyên, chỉ thay $\pi^T$ bằng $\pi^{T,m}$.

**Kiểm tra độ nhạy** (`--sensitivity [--signal matched]`) chạy cho cả hai tín hiệu.
Với tín hiệu có đối chứng, độ sụt ở vùng đích là $\max_{i\in G}(d_i - \bar d^{\,c}_i)$,
không cắt về 0. File `reports/kd_r_sensitivity.json` ghi thêm
`control_drop_target` $= \mathbb E[\bar d^{\,c}_{i^\star}]$: mức sụt khi **chỉ che
vùng đối chứng** của vùng đích. Đây là số đo trực tiếp của nhiễu do ô che.

> **Hệ quả cần biết.** Phép trừ làm mọi $r_i$ nhỏ lại, nên $\pi^{T,m}$ phẳng hơn và
> dồn về ô null nhiều hơn. Khối lượng trên vùng đích có thể giảm, khiến ít mẫu qua
> cổng $m_n \ge \delta$ hơn. Bảng ablation 2×2 (`base+KD-R`, `base+KD-Rm`,
> `full+KD-R`, `full+KD-Rm`) đo xem tổng thể có tốt hơn không.

---

## 8. KD-C — chưng cất mệnh đề có lọc

`src/evidencekd/kd/kd_c.py`

### 8.1 Loss
`kd_c.py:230`

$$\boxed{\ \mathcal L_{\text{KD-C}} = -\sum_{c \in \mathcal C_{\text{pass}}}\sum_t
\log p_S\big(y_{c,t} \mid y_{c,<t},\ Q,\ a,\ \mathcal F_{\text{sel}},\ \{\mathbf h_i\}\big)\ }$$

Cài bằng `cross_entropy` với `ignore_index = pad_id` (padding **phải** được mask,
nếu không loss phụ thuộc vào cách ghép batch).

### 8.2 Ba cổng độc lập cho một mệnh đề quan sát

$$c \in \mathcal C_{\text{pass}} \iff
\underbrace{\text{khớp fact đã khai báo}}_{\text{(1) grammar}}\ \wedge\
\underbrace{\text{trích đúng vùng của fact đó}}_{\text{(2) citation}}\ \wedge\
\underbrace{\mathrm{verifier}(c) = \textsf{SUPPORTED}}_{\text{(3)}}$$

### 8.3 Độ mịn lọc — tham số hạng nhất của Bảng E

| `granularity` | Quy tắc |
|---|---|
| `none` | $\mathcal C_{\text{pass}} = \mathcal C$ (không kiểm tra gì) |
| `sample` | một mệnh đề hỏng ⟹ **bỏ cả rationale**: $\mathcal C_{\text{pass}} = \emptyset$ |
| `claim` | mỗi mệnh đề tự chịu trách nhiệm (phương pháp đề xuất) |

### 8.4 Retention rate
`kd_c.py:73`

$$\mathrm{retention} = \frac{\big|\mathcal C_{\text{pass}}\big|}{\big|\mathcal C_{\text{obs}}\big|}$$

Phải ghi lại để hàng control "KD-C chọn ngẫu nhiên" được **khớp cùng retention** —
nếu không, so sánh bị nhiễu bởi lượng dữ liệu mỗi hàng nhìn thấy.

### 8.5 Hợp nhất 3 rationale
`kd_c.py:186`

Teacher sinh $n = 3$ rationale ($T = 0.7$). Mục tiêu = **hợp** các mệnh đề đạt,
khử trùng lặp theo text đã chuẩn hoá $\mathrm{norm}(t) = $ lower + collapse whitespace.
Nối cả 3 sẽ lặp một quan sát ba lần và dạy student dài dòng — điều mà chỉ số
"độ gọn" của Bảng C phạt.

---

## 9. Suy luận

### 9.1 Chọn bằng chứng từ pointer
`src/evidencekd/inference/answer_lock.py:140`

$$\textsf{NO_SUPPORT} \iff \pi^S_\varnothing \ \ge\ \max_j \pi^S_j$$

Ngược lại:

$$\mathcal E = \Big\{\,R_j \ :\ j \in \mathrm{top}_K(\pi^S),\ \ \pi^S_j \ge p_{\min},\ \ \pi^S_j > \pi^S_\varnothing \,\Big\}$$

$K = 3$ (`pointer_top_k`), $p_{\min} = 0.05$ (`pointer_min_probability`).
Không bao giờ bịa region id.

### 9.2 Ngưỡng quyết định
`src/evidencekd/inference/pipeline.py:46,74`

$$\mathcal P = \{\,c : p_{\text{img}}(c) \ge \theta_{\text{find}}\,\}, \qquad
\text{present} = \big[c^* \in \mathcal P\big] \ \wedge\ \big[p_{\text{yes}} \ge \theta_{\text{yes}}\big]$$

Mặc định $\theta_{\text{find}} = 0.5,\ \theta_{\text{yes}} = 0.5,\ \theta_{\text{abs}} = 0.3$.

$$\mathrm{side} = \arg\max_s p_{\text{side}}(s), \qquad \mathrm{count} = \arg\max_k p_{\text{count}}(k)$$

### 9.3 Tune ngưỡng $\theta_{\text{find}}$
`pipeline.py:278`

Trên split `tune` (= val trừ test), quét $\theta \in \{0.10,\ 0.15,\ \dots,\ 0.90\}$:

$$\theta^* = \arg\max_\theta\ \frac{2\,\mathrm{TP}(\theta)}{2\,\mathrm{TP}(\theta) + \mathrm{FP}(\theta) + \mathrm{FN}(\theta)}$$

với TP/FP/FN gộp **mức ảnh** giữa tập lớp dự đoán và `vqa_classes_present`.
Test **không bao giờ** tham gia việc chọn ngưỡng.

---

## 10. Chỉ số đánh giá

### 10.1 F1 (dùng khắp nơi)
`src/evidencekd/eval/tables_spec.py:26`

$$F_1 = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}$$

Macro-F1 chỉ lấy trung bình trên lớp có $\mathrm{TP} + \mathrm{FN} > 0$ — lớp
vắng mặt báo **N/A**, không báo 0 (quy tắc nhà, spec §5).

### 10.2 Average Precision (VOC all-point, 2010+)
`src/evidencekd/eval/detection.py:28`

Ghép tham lam 1-1 theo score giảm dần; một GT đã khớp thì không khớp lại:

$$\mathrm{TP}_k = \mathbb 1\big[\exists\,g \text{ chưa dùng}:\ \mathrm{IoU}(d_k, g) \ge \theta \ \wedge\ \mathrm{IoU} \text{ lớn nhất}\big]$$

$$\mathrm{Recall}_k = \frac{\sum_{i\le k}\mathrm{TP}_i}{N_{gt}}, \qquad
\mathrm{Prec}_k = \frac{\sum_{i\le k}\mathrm{TP}_i}{k}$$

Bao lồi đơn điệu rồi tích phân:

$$\tilde p_i = \max_{j \ge i} p_j, \qquad
\mathrm{AP} = \sum_i \big(\mathrm{rec}_i - \mathrm{rec}_{i-1}\big)\cdot \tilde p_i$$

### 10.3 mAP
`detection.py:80`

$$\mathrm{mAP}@\theta = \frac{1}{|\mathcal C_\theta|}\sum_{c \in \mathcal C_\theta} \mathrm{AP}_c(\theta),
\qquad
\mathrm{mAP}@[.5{:}.95] = \frac{1}{10}\sum_{\theta \in \{0.50,\,0.55,\,\dots,\,0.95\}} \mathrm{mAP}@\theta$$

$\mathcal C_\theta$ **loại** lớp không có GT box (báo N/A, không tính là 0).

### 10.4 Recall@k
`src/evidencekd/data/boxes.py:240`

$$\mathrm{R}@k = \frac{\big|\{\,g \in \mathcal G :\ \exists\,p \in \mathrm{top}_k(\mathcal P),\ \mathrm{class}(p)=\mathrm{class}(g) \wedge \mathrm{IoU}(p,g) \ge 0.5 \,\}\big|}{|\mathcal G|}$$

Trả `NaN` khi $\mathcal G = \emptyset$ — để bị loại khỏi trung bình, không bị
tính là 0 hay 1.

### 10.5 Grounding và mIoU (Bảng B)
`src/evidencekd/eval/tables_spec.py:107` · `vindr_bridge.py:145`

$$\mathrm{Grounding}@\theta = \frac{1}{N}\sum_n \mathbb 1\big[\mathrm{IoU}(\hat b_n,\ b^{gt}_n) \ge \theta\big], \qquad
\mathrm{mIoU} = \frac{1}{N}\sum_n \mathrm{IoU}(\hat b_n,\ b^{gt}_n)$$

$$\text{Answer\&Grounding} = \frac{1}{N}\sum_n \mathbb 1\big[\text{đáp án đúng}\big]\cdot \mathbb 1\big[\mathrm{IoU} \ge \theta\big]$$

Không có box dự đoán ⟹ $\mathrm{IoU} = 0$ (không bỏ mẫu).

### 10.6 Count MAE (Bảng A)

$$\mathrm{MAE} = \frac{1}{N}\sum_n \big|\hat k_n - k^{gt}_n\big| \qquad \text{(chỉ câu \texttt{How_many})}$$

### 10.7 Các chỉ số mệnh đề (Bảng C)
`tables_spec.py:125-148`

$$\text{Supported-claim P} = \frac{\#\{\text{obs}: \mathrm{status}=\textsf{supported}\}}{\#\text{obs}}
\qquad
\text{Contradiction rate} = \frac{\#\{\text{obs}: \mathrm{status}=\textsf{contradicted}\}}{\#\text{obs}}$$

$$\text{Citation P} = \frac{\#\{\text{trích dẫn } R : \exists\,b \in \text{boxes_raw},\ \mathrm{class}(b)=\mathrm{label}(R) \wedge \mathrm{IoU}(R,b) \ge 0.5\}}{\#\text{trích dẫn}}$$

$$\text{Citation R} = \frac{\#\{\text{mẫu có ít nhất một vùng được trích dẫn khớp } b^{gt}\}}{\#\text{mẫu có } b^{gt}}$$

$$\text{Coverage} = \frac{\#\{\text{mẫu có} \ge 1 \text{ obs}\}}{N}, \qquad
\text{Conciseness} = \frac{\#\text{obs}}{N}, \qquad
\text{Q-relevance} = \frac{\#\{\text{obs nhắc tên lớp được hỏi}\}}{\#\text{obs}}$$

### 10.8 Expected Calibration Error (Bảng F)
`tables_spec.py:30`

$$\mathrm{ECE} = \sum_{m=1}^{B} \frac{|B_m|}{N}\ \big|\ \mathrm{conf}(B_m) - \mathrm{acc}(B_m)\ \big|,
\qquad B = 10$$

$$B_m = \Big\{\,i : p_i \in \big[\tfrac{m-1}{B},\ \tfrac{m}{B}\big)\Big\},\quad
\mathrm{conf}(B_m) = \frac{1}{|B_m|}\sum_{i \in B_m} p_i,\quad
\mathrm{acc}(B_m) = \frac{1}{|B_m|}\sum_{i \in B_m} y_i$$

Bin cuối đóng ở bên phải để $p = 1.0$ được tính.

### 10.9 Faithfulness bằng can thiệp (Bảng F)
`src/evidencekd/eval/faithfulness.py`

Che **pixel** vùng rồi đo tỉ lệ đổi đáp án:

$$\mathrm{flip}(\text{ctrl}) = \frac{1}{N}\sum_n \mathbb 1\Big[\ \mathrm{present}_n^{\setminus \text{ctrl}} \ne \mathrm{present}_n
\ \ \vee\ \ \mathrm{yes}_n^{\setminus \text{ctrl}} \ne \mathrm{yes}_n \ \Big]$$

Năm điều kiện đối chứng: `cited`, `random`, `uncited_top`, `other_image`, `anatomy`.

$$\boxed{\ \textsf{faithful} \iff \mathrm{flip}(\texttt{cited}) \ >\ \max_{\text{ctrl} \ne \texttt{cited}} \mathrm{flip}(\text{ctrl})\ }$$

---

## 11. Verifier dựa luật

`src/evidencekd/models/verifier_rules.py:66`

Với mỗi thuộc tính $\alpha \in \{\text{finding},\ \text{side},\ \text{zone},\ \text{count},\ \text{extent}\}$
mà câu văn khẳng định, đối chiếu với fact được trích dẫn:

$$\mathrm{status} = \begin{cases}
\textsf{CONTRADICTED} & \exists\,\alpha:\ \text{văn bản khẳng định } v_\alpha \ \wedge\ \forall f \in \mathcal F_\alpha:\ f.\mathrm{value} \ne v_\alpha \\[4pt]
\textsf{INSUFFICIENT} & \exists\,\alpha:\ \text{văn bản khẳng định } v_\alpha \ \wedge\ \mathcal F_\alpha = \emptyset \\[4pt]
\textsf{INSUFFICIENT} & \#\{\text{thuộc tính kiểm được}\} = 0 \\[4pt]
\textsf{SUPPORTED} & \text{ngược lại}
\end{cases}$$

`INSUFFICIENT` **không bao giờ** được nâng thành `SUPPORTED` (master prompt §7.5).
Verifier luật dùng làm **bộ lọc KD-C**; verifier học (`verifier.py`) mới là thứ
**chấm điểm** — để bộ lọc không tự chấm bài của chính nó.

---

## 12. Chia tập và chống rò rỉ

`src/evidencekd/data/splits.py:59`

Chia **theo ảnh**, không theo câu hỏi (mỗi ảnh mang 3–5 câu; chia theo câu sẽ
làm rò rỉ phim):

$$n_{\text{val}} = \big\lfloor n \cdot f_{\text{val}} \big\rceil, \qquad
n_{\text{test}} = \big\lfloor n \cdot f_{\text{test}} \big\rceil$$

Id được **sort trước khi shuffle** với `random.Random(seed)`, nên kết quả xác
định hoàn toàn theo seed. Manifest ghi lại:

$$\mathrm{sha256}\big(\text{sorted}(\text{train}) \Vert \text{sorted}(\text{val}) \Vert \text{sorted}(\text{test})\big)$$

Ràng buộc bất biến: $\text{train} \cap \text{val} = \text{train} \cap \text{test} = \text{val} \cap \text{test} = \emptyset$,
kiểm tại **mọi** điểm vào stage (`assert_images_held_out`).

> Lưu ý: split thực tế trong `data/processed` đến từ `vindr_cxr_vqa.build_dataset`
> với config mặc định (seed 42, val_ratio 0.15, test = 300 ảnh con của val),
> **không** từ hàm trên — xem `scripts/build_data.py:41` và `reports/split_manifest.json`.

---

## 13. Lịch học và tối ưu

### 13.1 Detector (stage 0)
`src/evidencekd/models/detector.py:117` · `configs/detector.yaml:train`

SGD: $\mathrm{lr} = 0.01$, momentum $= 0.9$, weight decay $= 10^{-4}$.

Hệ số nhân learning rate:

$$f(\text{step}) = \underbrace{\Big[0.001 + 0.999\cdot\tfrac{\text{step}}{W}\Big]_{\text{step} < W}}_{\text{warmup},\ W = 500}
\ \times\ \prod_{m \in \mathcal M} 0.1^{\,\mathbb 1[\text{step} \ge m]}$$

$\mathcal M = \{6 \times \text{steps_per_epoch}\}$ (`lr_milestones: [6]`), 8 epoch.

### 13.2 Decision branch
`configs/decision.yaml:train`

AdamW: $\mathrm{lr} = 10^{-4}$, weight decay $= 0.01$, warmup 300 step, AMP.
6 epoch stage 1 + 4 epoch stage 2, batch 16.

### 13.3 Generator S (flan-T5-base)
`configs/generator.yaml:generator_s`

AdamW: $\mathrm{lr} = 3\times10^{-4}$, wd $= 0.01$, warmup 200, 5 epoch, beam $= 2$.

### 13.4 Generator L (MedGemma + LoRA)
`configs/generator.yaml:generator_l`

LoRA: $r = 16$, $\alpha = 32$, dropout $= 0.1$ trên `q_proj, k_proj, v_proj, o_proj`.
Trọng số thích nghi:

$$W' = W + \frac{\alpha}{r}\,BA, \qquad B \in \mathbb R^{d \times r},\ A \in \mathbb R^{r \times k}$$

AdamW $\mathrm{lr} = 2\times10^{-5}$, batch 1 × grad_accum 16 (batch hiệu dụng 16).
**Adapter mới hoàn toàn — không bao giờ dùng lại adapter của teacher.**

---

## 14. Bảng tra nhanh hằng số

| Hằng số | Giá trị | Nguồn |
|---|---|---|
| $\theta_{\text{fuse}}$ (gộp box, QA) | 0.40 | `configs/data.yaml:box_fusion.iou_threshold` |
| $\theta_{\text{fuse}}$ (gộp box, detector) | 0.30 | `configs/detector.yaml:data.fuse_iou` |
| $\theta_G$ (target region) | 0.50 | `configs/decision.yaml:data.region_iou_threshold` |
| $\theta_{\text{nms}}$ | 0.50 | `geometry.py:152`, `configs/detector.yaml` |
| $\tau_{\text{det}}$ (score vùng đề xuất val/test) | 0.10 | `configs/decision.yaml:data.region_score_threshold` |
| $\tau_{\text{B7}}$ (score detector cho B7) | 0.30 | `configs/detector.yaml:eval.score_threshold` |
| $M$ (max regions) | 8 | `configs/decision.yaml:data.max_regions` |
| $\gamma$ (ngữ cảnh ROI) | 1.5 | `configs/decision.yaml:model.expand_ratio` |
| $\tau$ (InfoNCE) | 0.07 | `configs/decision.yaml:loss.align_tau` |
| $\tau_T$ (softmax teacher) | 1.0 | `configs/kd_r.yaml:relevance.tau_teacher` |
| $r_\varnothing$ (null slot) | 0.0 | `configs/kd_r.yaml:relevance.r_null` |
| $\delta$ (cổng KD-R) | 0.50 | `configs/kd_r.yaml:gate.delta` |
| $\epsilon$ (mẫu số KD-R) | $10^{-8}$ | `kd_r.py:47` |
| $K$ (pointer top-k) | 3 | `configs/decision.yaml:model.pointer_top_k` |
| $p_{\min}$ (pointer) | 0.05 | `configs/decision.yaml:model.pointer_min_probability` |
| $\theta_{\text{find}}$ | 0.50 (tune lại) | `pipeline.py:46` |
| $\theta_{\text{yes}}$ | 0.50 | `pipeline.py:46` |
| $\theta_{\text{abs}}$ | 0.30 | `pipeline.py:46` |
| EXTENT_BANDS | (0.10, 0.33) | `geometry.py:55` |
| CTR_THRESHOLD | 0.50 | `geometry.py:58` |
| $r$ (tỉ lệ negative) | 0.50 | `configs/decision.yaml:data.negatives_ratio` |
| ECE bins | 10 | `tables_spec.py:30` |
| IoU range cho mAP | 0.50…0.95, bước 0.05 | `detection.py:16` |
| norm1000 scale | 1000 | `vindr_bridge.py` |

> **Mọi giá trị trên đều là *lựa chọn cấu hình*, không phải tối ưu đã đo.**
> Ngưỡng chỉ được chọn trên train/val; test mở đúng một lần (spec §8).

---

## 15. Những chỗ cố ý **không** có công thức

Đáng ghi lại, vì mỗi chỗ là một quyết định:

| Tình huống | Hành vi | Lý do |
|---|---|---|
| Không có thorax lẫn $W$ | `side = None` | đoán bên còn tệ hơn từ chối trả lời |
| Không biết $A_{\text{lung}}$ | `extent = None` | khẳng định "lan rộng" không mẫu số là bịa |
| View không phải PA | `CTR = None` | phim AP phóng đại tim ⟹ over-call hệ thống |
| Không có whole-image score | không sinh fact `absence` | im lặng ≠ phủ định |
| Lớp không có GT box | AP, F1 báo **N/A** | N/A không phải 0 (spec §5) |
| $\mathcal G = \emptyset$ trong Recall@k | `NaN` | để bị loại khỏi trung bình |
| Bác sĩ không vẽ box | `INSUFFICIENT`, **không** `CONTRADICTED` | không vẽ ≠ khẳng định vắng mặt |
| Mọi mẫu bị gate KD-R | loss $= 0$ | không gradient là đúng, không phải lỗi |
| Pointer: null thắng | `NO_SUPPORT` | cấm ép chọn một vùng (master prompt §9.1) |
