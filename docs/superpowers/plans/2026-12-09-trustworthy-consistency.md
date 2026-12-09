# Trustworthy Consistency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add five data augmentations, three consistency losses and two attention techniques to the EvidenceKD decision branch, a trustworthiness evaluation, and an ablation runner that tabulates each technique alone and combined.

**Architecture:** Augmented samples are generated offline (pure Python, `data/augment.py`) into `derived/`, flip happens on the fly in `DecisionDataset`, losses live in `compute_losses`, every technique is gated by config and off by default. Trust metrics are pure Python over `decision_*.jsonl` rows (`eval/trust.py`). `eval/ablation.py` drives one variant per call so the notebook's session clock (`sh()`) can stop and resume it.

**Tech Stack:** Python 3.11+, PyTorch/torchvision (Kaggle only), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-09-trustworthy-consistency-design.md` (read §5, §6, §8b).

## Global Constraints

- All new config defaults are **off**; with them off, training, predict and every existing test behave exactly as before (283 tests pass).
- Augmentation only on `train`. `val.jsonl`/`test.jsonl`, `negatives_tune.jsonl` and Tables 4–6 are untouched. Trust sets are separate files built from the `test` split.
- Deterministic: every generator takes `seed` (`cfg.train.seed`); same seed → byte-identical files.
- Every augmented record: `sample_id = f"{orig}#{tech}{k}"`, `repair_method = "aug_<tech>"` (tech ∈ `para`, `qtype`, `swap`, `mismatch`), counted in `reports/augment_summary.json`.
- Paraphrase templates: two disjoint families `train` / `heldout` per question type; a test asserts no string is in both. Synonyms (noun forms) shared.
- Ablation rows: same `max_steps` (`ABLATION_STEPS`), same seed, stage 1, thresholds re-tuned per row.
- Trust metrics read raw decision-head outputs (spec §8b.1), trust test regions = `derived/regions_test.json` (detector).
- Kaggle: offline, ≤ 22 GB, every long step through `sh()` (session clock). This machine has no torch: torch code gets `pytest.importorskip("torch")` tests plus the notebook `SMOKE` run.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A paraphrase that changes meaning (drops the disease name, names another class) → `finding_in_text(new_q)` must equal the original class; Task 1 test asserts it for every generated question.
2. Flip with a question containing "left"/"right" and a bilateral side label → words and side swap, bilateral stays; Task 2 test.
3. Image-mismatch partner that actually has the class (a near-duplicate fused box) → never chosen; Task 1 test with an image whose `boxes_fused` contains the class.
4. Trust metrics on a decision file missing some trust samples (resumed/killed predict) → metrics over the rows present, with `n` reported, never a KeyError; Task 4 test.
5. Ablation variant rerun after a kill mid-train → resumes from checkpoint and skips finished steps (report exists ⇒ skip); Task 5 test on the step planner.

---

### Task 1: Offline augmentation (T1, T2, T3, T5) and its labels

**Files:**
- Create: `src/evidencekd/data/augment.py`
- Modify: `src/evidencekd/data/build_regions.py` (after the negatives block, before labels are written), `configs/decision.yaml` (new `augment:` block, all `enabled: false`)
- Test: `tests/test_augment.py`

**Interfaces:**
- Consumes: `VQASample`, `ImageRecord`, `QALabels`, `labels_for`, `negative_labels`, `finding_in_text`, `VQA_SYNONYMS`.
- Produces:
  - `PARAPHRASES: dict[str, dict[str, tuple[str, ...]]]` — `PARAPHRASES[family][qtype]`, family ∈ {"train","heldout"}, templates with `{finding}`; types Where, Is_there, Yes_No, Which.
  - `NOUN_SYNONYMS: dict[str, tuple[str, ...]]` — noun forms per class (subset of `VQA_SYNONYMS` + the class name itself).
  - `@dataclass(frozen=True) AugmentSpec(paraphrase: int = 0, qtype: bool = False, swap: bool = False, mismatch: bool = False, max_ratio: dict[str,float] = {"para":2.0,"qtype":1.0,"swap":1.0,"mismatch":0.5}, seed: int = 42)`
  - `paraphrase(sample, k: int, rng, family="train") -> list[VQASample]`
  - `change_qtype(sample, rec) -> list[VQASample]`
  - `swap_disease(sample, rec, rng) -> list[VQASample]` (Where/Which/Is_there/Yes_No; picks a class absent from `rec.boxes_fused`)
  - `mismatch_image(sample, images_without: dict[str, list[ImageRecord]], rng) -> VQASample | None` (extra field via `reason = "pair_of:<orig sample_id>"`)
  - `augment(train: list[VQASample], images: dict[str, ImageRecord], spec: AugmentSpec) -> list[VQASample]`
  - `augment_labels(samples, images, region_sets, anatomy, *, mode, iou_threshold) -> list[QALabels]` — positives via `labels_for`, swap/mismatch via `negative_labels`.
  - Files: `derived/augment_train.jsonl` (samples, same dict shape `write_negatives` uses), appended rows in `derived/labels_train.jsonl`, `reports/augment_summary.json` `{"para": n, "qtype": n, "swap": n, "mismatch": n, "original": n}`.
  - Loader: `load_augmented(path) -> list[VQASample]` (reuse `load_negatives` parsing).

- [ ] **Step 1: Write failing tests** in `tests/test_augment.py`:
  - `test_template_families_are_disjoint`: `set(all train strings) & set(all heldout strings) == set()`; each family ≥ 4 templates per type.
  - `test_paraphrase_keeps_the_class`: for every class and every template, `finding_in_text(q) == cls`.
  - `test_paraphrase_ids_and_tag`: ids `f"{sid}#para0"`, `repair_method == "aug_para"`, answer/gt fields unchanged.
  - `test_swap_disease_picks_an_absent_class`: image with fused Cardiomegaly → swapped class ≠ Cardiomegaly and not in fused; label `yes_no == 0`, `target_regions == ()`, `is_negative`.
  - `test_mismatch_never_uses_an_image_with_the_class` (Review Focus 3).
  - `test_augment_is_deterministic_and_capped`: same seed → equal lists; `len(para) ≤ 2.0 × originals`.
  - `test_all_off_returns_nothing`: `augment(train, images, AugmentSpec()) == []`.
- [ ] **Step 2:** `pytest tests/test_augment.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement `augment.py`. `change_qtype` builds Where/Is_there/Yes_No/Which from the train family's first template of that type; skip How_many/What (not class-named). `build_regions.py`: when any `augment.*` enabled and `data.mode == "qa_full"`, call `augment`, write files, append labels. Config block mirrors `AugmentSpec`.
- [ ] **Step 4:** `pytest tests -q` → all pass (283 + new).
- [ ] **Step 5:** Commit `feat(data): offline question augmentation (paraphrase, qtype, swap, mismatch)`.

### Task 2: Dataset — augmented samples, flip (T4), consistency pairs

**Files:**
- Modify: `src/evidencekd/models/decision_branch.py` (`DecisionDataset`, `collate`, `_datasets`, `train` vocab), new pure helpers in `src/evidencekd/data/augment.py`
- Test: `tests/test_augment.py` (pure helpers), `tests/test_decision_torch.py` (importorskip torch)

**Interfaces:**
- Produces (pure, in `augment.py`):
  - `flip_box(box: tuple[float,float,float,float], width: float) -> tuple` → `(W-x1, y0, W-x0, y1)`
  - `flip_question(text: str) -> str` swaps whole words left↔right (case kept)
  - `FLIP_SIDE = {0: 1, 1: 0, 2: 2}` over `SIDES = ("left","right","bilateral")`
  - `FLIP_ANATOMY = {A_LUNG_LEFT: A_LUNG_RIGHT, A_LUNG_RIGHT: A_LUNG_LEFT}`
  - `pair_index(samples) -> dict[str, list[int]]` — for each sample index, indices of its paraphrase siblings (same `sample_id` before `#`) and mismatch partner (`reason` `pair_of:`).
- Produces (torch): `DecisionDataset(..., flip_p: float = 0.0, pair_p: float = 0.0, rng_seed: int = 0)`; item gains `"pair"`: `None` or `{"q_ids", "question", "image", "boxes", "kinds", "classes", "n_finding", "kind": "para"|"mismatch"}`; `collate` adds `"pair_*"` tensors and `"pair_kind"` list (missing pairs masked by `"pair_mask"` bool (B,)).
- `_datasets(..., include_augmented: bool)` loads `augment_train.jsonl`; `train()` builds the vocab from originals + negatives + augmented questions.

- [ ] **Step 1:** Failing tests: `test_flip_box_roundtrip` (flip twice = identity; `flip_box((10,0,30,5),100)==(70,0,90,5)`), `test_flip_question_swaps_words` ("Left lung, right side" → "Right lung, left side"; "bright" unchanged), `test_flip_side_keeps_bilateral` (Review Focus 2), `test_pair_index_links_siblings`. Torch test (`importorskip`): `flip_p=1.0` item → image equals `torch.flip(orig, [2])`, side label swapped.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Flip only when `train` (flip_p>0) — applies to image, all boxes, anatomy class ids, side label, question text; `pi_t` unchanged (region order unchanged). Pair: with prob `pair_p`, choose a random sibling from `pair_index`.
- [ ] **Step 4:** `pytest tests -q` → pass.
- [ ] **Step 5:** Commit `feat(decision): flip augmentation and consistency pairs in the dataset`.

### Task 3: Model — attention output, class-embedding dropout, consistency and attention losses

**Files:**
- Modify: `src/evidencekd/models/decision_branch.py` (`CrossBlock`, `region_tokens`, `forward`, `compute_losses`), `configs/decision.yaml`
- Create: `src/evidencekd/kd/consistency.py` (pure-math loss helpers on tensors)
- Test: `tests/test_decision_torch.py` (importorskip torch)

**Interfaces:**
- `CrossBlock.forward(r, rmask, q, qmask, need_weights=False) -> (r, q, attn | None)`; `attn` = q→r weights averaged over heads `(B, Lq, 1+M)`.
- `region_tokens(..., drop_class: torch.BoolTensor | None = None)` — where True, `classes` replaced by `CLASS_PAD` before `class_emb`.
- `forward(batch, *, drop_region=None, tokens=None, questions=None)` returns existing keys + `"tokens"` (B,1+M,d) + `"attn_q2r"` (from last block) . `tokens=` skips the backbone; `questions=` overrides `q_ids/q_mask` (pair forward).
- In `consistency.py`:
  - `js_divergence(p_logits, q_logits, mask=None) -> Tensor` (mean over batch)
  - `cross_consistency(yes_logits, finding_logit_asked, ptr_logits, region_class, asked) -> Tensor` = mean of |P(yes)−σ(f)| + |P(yes)−(1−π_null)| + Σ_{class_j≠asked} π_j
  - `image_margin(yes_pos_logit, yes_neg_logit, margin=2.0) -> Tensor` = mean relu(m − (yes_pos − yes_neg)) with yes logit = logit[1]−logit[0]
  - `attention_target_kl(attn_regions, target, mask) -> Tensor` = KL(uniform over target ‖ normalised attention over finding regions), rows with no target skipped.
- Config: `model.class_emb_drop: 0.0`, `consistency: {pair_p: 0.0, margin: 2.0}`, `loss.lambda_cons_para: 0.0`, `lambda_cons_cross: 0.0`, `lambda_cons_image: 0.0`, `lambda_attn: 0.0`.

- [ ] **Step 1:** Failing torch tests: `test_js_zero_for_equal`, `test_cross_consistency_zero_when_consistent` (P(yes)=σ(f)=1−π_null and no off-class mass → 0), `test_image_margin_zero_when_separated`, `test_attention_kl_zero_on_target`, `test_forward_reuses_tokens` (tiny model, random backbone: `forward(batch, tokens=out["tokens"])` equals `forward(batch)` in eval mode), `test_losses_off_by_default` (no new keys in `compute_losses` with default cfg).
- [ ] **Step 2:** Run (Kaggle/torch env) → FAIL.
- [ ] **Step 3:** Implement. `compute_losses`: C1 when `pair_kind=="para"` rows exist (JS on pointer + yes); C2 on rows with `asked != IGNORE`; C3 when `pair_kind=="mismatch"`; AT1 from `attn_q2r[:, :, 1:1+Mf]` averaged over valid question tokens; weights from `cfg.loss.lambda_*`. Pair forward: `model(pair_batch, tokens=None)` for mismatch (different image), `tokens=out["tokens"], questions=...` for para. `class_emb_drop`: Bernoulli per finding region, train mode only.
- [ ] **Step 4:** `pytest tests -q` locally (torch tests skip) → pass; torch tests pass in the SMOKE notebook run (Task 5).
- [ ] **Step 5:** Commit `feat(decision): consistency losses, attention supervision, class-embedding dropout`.

### Task 4: Trust test sets, predict on them, trust metrics

**Files:**
- Create: `src/evidencekd/eval/trust.py`
- Modify: `src/evidencekd/models/decision_branch.py` (`predict(..., samples_path=None, flip=False, no_class_emb=False, dump_attention=False)` + CLI `--samples`, `--flip`, `--no-class-emb` (every finding region's class → `CLASS_PAD`, for Shortcut gap), `--dump-attention` (adds `"attn"`: question-token × finding-region weights to each row))
- Test: `tests/test_trust.py`

**Interfaces:**
- `build_trust_sets(test: list[VQASample], images, *, seed) -> list[dict]` — each row: VQASample dict + `{"group": str, "variant": "P"|"X"|"N"|"F", "expect_yes": bool, "asked": cls, "gt_box": [4]|None, "expect_side": str|None}`; written to `derived/trust_test.jsonl` by `python -m evidencekd.eval.trust build --config ...`.
- `predict --samples derived/trust_test.jsonl [--flip]` reads those samples instead of the split (rows keep `sample_id`).
- `trust_metrics(trust_rows: list[dict], decisions: dict[str, dict], flipped: dict[str, dict], regions: dict[str, RegionSet], thresholds: dict) -> dict` with keys `acc_p, cons_p, cons_x, blind_rate, box_answer_agree, flip_equiv, n` (each `{"value": float|None, "n": int}`); `shortcut_gap` filled by the ablation runner from two predicts.
- CLI: `python -m evidencekd.eval.trust score --config --decisions D --flipped DF --thresholds T --tag NAME` → `reports/trust_test_<NAME>.json` + `.md`.

- [ ] **Step 1:** Failing tests on synthetic rows/decisions: `test_trust_families_heldout_only` (P questions come from `PARAPHRASES["heldout"]`), `test_oracle_decisions_score_perfect` (decisions built from expectations → cons_p=cons_x=box_answer_agree=flip_equiv=1.0, blind_rate=0.0), `test_blind_rate_counts_yes_on_mismatch`, `test_missing_rows_reduce_n_not_crash` (Review Focus 4).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement per spec §6.2 and §8b.1 rules (Yes = `yes_prob ≥ thresholds["yes"]`; pointed region = argmax pointer ≠ null; box agree = pointed region label == asked AND IoU(region box, gt_box) ≥ 0.3).
- [ ] **Step 4:** `pytest tests -q` → pass.
- [ ] **Step 5:** Commit `feat(eval): trustworthiness test sets and metrics`.

### Task 5: Ablation runner, notebook section, docs, bundle

**Files:**
- Create: `src/evidencekd/eval/ablation.py`
- Modify: `scripts/notebook_cells.py` (new `FULL_TRUST` cell + NEEDS markers), `scripts/make_notebooks.py` (cell after stage 3, wrapped in `nc.timed`, setup vars `RUN_ABLATION = False`, `ABLATION_STEPS = None`), `configs/decision_trust.yaml` (preset: everything on), `scripts/make_related_work_pdf.py` (Gap 2 → "has", add consistency gap row), `docs/MATH.md` (C1–C3, AT1 formulas)
- Test: `tests/test_ablation.py`

**Interfaces:**
- `VARIANTS: dict[str, dict]` — names `base`, `+T1`…`+T5`, `+C1`…`+C3`, `+AT1`, `+AT2`, `full`, `full-aug`, `full-cons`, `full-attn`; value = nested config overrides (e.g. `{"augment": {"paraphrase": 2}}`, `{"consistency": {"pair_p": 0.5}, "loss": {"lambda_cons_para": 0.5}}`). Default λ: cons_para 0.5, cons_cross 0.5, cons_image 0.5, attn 0.2; `class_emb_drop` 0.5; `flip.p` 0.5.
- `steps_for(variant, out_dir, reports_dir) -> list[str]` — remaining steps among `["augment","train","predict_val","tune","predict_test","pipeline","vindr","predict_trust","predict_trust_flip","predict_trust_noclass","trust"]`, skipping those whose output exists.
- `python -m evidencekd.eval.ablation run --config configs/decision.yaml --variant NAME --steps N` executes remaining steps (subprocess to existing CLIs; augmentation files per variant under `derived/ablation/<NAME>/`), writes `reports/ablation/<NAME>.json` last.
- `python -m evidencekd.eval.ablation table` → `reports/ablation_table.md` with columns: Bảng4 F1, Yes/No F1, Đúng+box, Acc-P, Cons-P, Cons-X, Blind, Box–ans, Flip, Shortcut gap; plus rows B7 and MedGemma base/ft from existing reports where present (blank cells otherwise).
- Row **full+KD-R** (spec §8b.5): not a variant here — the notebook's existing stage 2 run with `configs/decision_trust.yaml` as the decision config when `RUN_ABLATION`; its report is picked up by `table` as an extra row.
- MedGemma trust rows (`RUN_TRUST_MEDGEMMA`, spec §6.2) are out of this plan; `table` leaves their trust cells blank.
- Notebook: for each variant `sh("evidencekd.eval.ablation", "run", ..., check=False)`, then `table`; outputs saved by `FULL_SAVE` (add `outputs/ablation/*/decision_stage1.pt`? no — only reports + derived/ablation to keep the zip small; checkpoints kept only for the variant in progress).

- [ ] **Step 1:** Failing tests: `test_variants_cover_spec` (all 17 names present; `base` has no overrides; each `+X` differs from base in exactly one technique), `test_steps_skip_finished` (temp dirs with some outputs → only later steps; report present → `[]`, Review Focus 5), `test_table_renders_blank_for_missing_metrics`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; notebook cell; NEEDS markers `"def steps_for"` (ablation.py), `"def trust_metrics"` (trust.py), `"def augment("` (augment.py); regenerate notebooks (`python scripts/make_notebooks.py`), all code cells compile.
- [ ] **Step 4:** `pytest tests -q` → pass; `PYTHONIOENCODING=utf-8 python scripts/make_kaggle_bundle.py --part code`; verify zip contains the three new modules.
- [ ] **Step 5:** Commit `feat(eval): ablation runner and trust section in the Kaggle notebook`; push only when the user asks.
- [ ] **Step 6 (Kaggle, user-run):** `SMOKE = 64`, `RUN_ABLATION = True` with variants `base` and `full` — torch tests of Tasks 2–3 are exercised; then the full run across sessions.
