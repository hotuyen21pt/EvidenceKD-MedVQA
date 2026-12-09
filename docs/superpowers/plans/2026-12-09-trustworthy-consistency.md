# Trustworthy Consistency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** all five tasks are implemented (commits `0ed1438` → `bae204b`). This document was updated afterwards to describe what was actually built. Every place where the build differs from the first version of the plan is recorded as a `Ruling:` line in `.superpowers/sdd/2026-12-09-trustworthy-consistency/progress.md`.

**Goal:** Teach the EvidenceKD decision branch to give answers that agree with the question, the image and the box it points to, and measure how well it does. This adds five data augmentations, three consistency losses and two attention techniques, a set of trust metrics, and an ablation runner that compares each technique alone and combined.

**How it fits together:**
- New training questions are generated once, offline, in pure Python (`data/augment.py`) and written to `derived/`.
- Image flipping happens on the fly in `DecisionDataset`.
- The new losses live in `compute_losses`.
- Every technique has its own config switch, and all are off by default.
- Trust metrics are pure Python over the `decision_*.jsonl` rows (`eval/trust.py`).
- `eval/ablation.py` runs one ablation row per call, so the notebook's session clock (`sh()`) can stop it and a later session can resume it.

**Tech stack:** Python 3.11+, PyTorch and torchvision (Kaggle, or the local Docker image `ekd-test:cpu`), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-09-trustworthy-consistency-design.md` (§5, §6 and §8b matter most).

## Global Constraints

- New config options are **off** by default. With them off, training, predict and every existing test behave exactly as before.
- Augmentation runs on the `train` split only. `val.jsonl`, `test.jsonl`, `negatives_tune.jsonl` and Tables 4–6 are not touched. The trust test sets are separate files built from the `test` split.
- Generation is deterministic: every generator takes a `seed` (`cfg.train.seed`), and the same seed gives identical output.
- Every augmented record has `sample_id = f"{orig}#{tech}{k}"` and `repair_method = "aug_<tech>"`, where `tech` is `para`, `qtype`, `swap` or `mismatch`. Records are counted in `reports/augment_summary.json`.
- Paraphrase templates come in two families, `train` and `heldout`, for each question type. A test checks that no template appears in both. Synonyms are shared between the families.
- All ablation rows use the same number of optimiser steps (`ABLATION_STEPS`), the same seed and stage 1, and each row tunes its own thresholds.
- Trust metrics read the raw decision-head outputs (spec §8b.1). Trust test regions come from the detector (`derived/regions_test.json`).
- Kaggle runs offline with at most 22 GB of GPU memory. Every long step goes through `sh()` so the session clock can stop it.
- Torch is not installed on the development machine. Torch tests use `pytest.importorskip("torch")` and run in Docker:
  `MSYS_NO_PATHCONV=1 docker run --rm -v "<repo>:/repo" -w /repo -e PYTHONPATH=src ekd-test:cpu python -m pytest tests -q -p no:cacheprovider`
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

The cases below are the ones most likely to hurt a user if they break. Each one has a test.

1. **A paraphrase that changes the meaning** (drops the disease name, or names another disease). Every generated question must still name the original disease: `finding_in_text(new_q) == original class` (Task 1).
2. **Flipping a question that says "left" or "right", with a bilateral side label.** The words and the side label swap; bilateral stays bilateral (Task 2).
3. **An image-mismatch partner that actually has the disease** (for example a near-duplicate box). Such an image must never be chosen (Task 1).
4. **Scoring a decision file that is missing some trust rows** (a predict that was killed or resumed). Metrics are computed over the rows that exist and report `n`; nothing crashes (Task 4).
5. **Re-running an ablation row after a kill in the middle of training.** It resumes from its checkpoint and skips finished steps; a row whose report exists is skipped entirely (Task 5).

---

### Task 1: Offline augmentation (T1, T2, T3, T5) and its labels

**Files:**
- Create: `src/evidencekd/data/augment.py`
- Modify: `src/evidencekd/data/build_regions.py` (after the negatives, before labels are written), `configs/decision.yaml` (new `augment:` block, everything off)
- Test: `tests/test_augment.py`

**Interfaces:**
- Uses: `VQASample`, `ImageRecord`, `QALabels`, `labels_for`, `negative_labels`, `finding_in_text`, `VQA_SYNONYMS`.
- Provides:
  - `PARAPHRASES[family][qtype]`: template strings with a `{finding}` slot. Families are `"train"` and `"heldout"`; types are Where, Is_there, Yes_No, Which and How_many.
  - `NOUN_SYNONYMS[cls]`: noun forms that can fill `{finding}`.
  - `AugmentSpec(paraphrase=0, qtype=False, swap=False, mismatch=False, max_ratio={"para": 2.0, "qtype": 1.0, "swap": 1.0, "mismatch": 0.5}, seed=42)`, and `spec_from_config(cfg)`.
  - `paraphrase(sample, k, rng, family="train")`, `change_qtype(sample, rec)`, `swap_disease(sample, rec, rng)`, `images_without(images, split="train")`, `mismatch_image(sample, pools, rng)`. A mismatch sample links back to its original with `reason = "pair_of:<orig sample_id>"`.
  - `augment(train, images, spec) -> list[VQASample]`: runs every enabled technique and caps each one.
  - `augment_labels(samples, images, region_sets, anatomy, *, mode, iou_threshold)`: positives through `labels_for`; swap and mismatch through `negative_labels`.
  - `write_augmented(samples, path)` and `load_augmented(path)`.
  - Files: `derived/augment_train.jsonl`, extra rows in `derived/labels_train.jsonl`, and `reports/augment_summary.json` = `{"para", "qtype", "swap", "mismatch", "original"}`. When augmentation is off, `build_regions` deletes any old `augment_train.jsonl`.

- [x] **Step 1: Write the failing tests** in `tests/test_augment.py`:
  - `test_template_families_are_disjoint`: no string is in both families, and each family has at least 4 templates per type.
  - `test_paraphrase_keeps_the_class`: for every class, noun and template, `finding_in_text(q) == cls`.
  - `test_paraphrase_ids_and_tag`: ids are `"{sid}#para0"`, `"{sid}#para1"`; `repair_method == "aug_para"`; answer and ground-truth fields unchanged.
  - `test_paraphrase_skips_questions_that_name_no_class`.
  - `test_change_qtype_asks_the_same_finding_another_way`.
  - `test_swap_disease_picks_an_absent_class`.
  - `test_mismatch_never_uses_an_image_with_the_class` (Review Focus 3).
  - `test_all_off_returns_nothing` and `test_augment_is_deterministic_and_capped`.
  - `test_augment_labels_positive_and_negative`, `test_write_and_load_roundtrip`, `test_shipped_config_leaves_augmentation_off`.
- [x] **Step 2:** `pytest tests/test_augment.py -v` fails (module missing).
- [x] **Step 3:** Implement `augment.py`. `change_qtype` builds each new type from the first `train` template of that type. Skip a type whose label cannot be derived: Where needs a supervision box; Which and How_many need boxes of the disease. In `build_regions.py`, when any `augment.*` switch is on and `data.mode == "qa_full"`, call `augment`, write the files and append the labels.
- [x] **Step 4:** `pytest tests -q`: all pass.
- [x] **Step 5:** Commit `feat(data): offline question augmentation (paraphrase, qtype, swap, mismatch)`.

### Task 2: Dataset — augmented samples, flip (T4), consistency pairs

**Files:**
- Modify: `src/evidencekd/models/decision_branch.py` (`DecisionDataset`, `collate`, `_datasets`, the vocab in `train`); pure helpers in `src/evidencekd/data/augment.py`
- Test: `tests/test_augment.py` (pure helpers), `tests/test_decision_torch.py` (torch)

**Interfaces:**
- Pure helpers in `augment.py`:
  - `flip_box(box, width)` returns `(W - x1, y0, W - x0, y1)`.
  - `flip_question(text)` swaps the whole words left ↔ right and keeps their case.
  - `FLIP_SIDE = {0: 1, 1: 0, 2: 2}` over `SIDES = ("left", "right", "bilateral")`.
  - `FLIP_ANATOMY = {A_LUNG_LEFT: A_LUNG_RIGHT, A_LUNG_RIGHT: A_LUNG_LEFT}`.
  - `pair_index(samples) -> {sample_id: [indices]}`. The original, its paraphrases and its question-type variants are all linked to each other. A mismatch sample is linked only to its original. Swaps and synthetic negatives have no partner.
  - `pair_kind(a, b)` returns `"mismatch"`, `"qtype"` or `"para"`.
- Dataset: `DecisionDataset(..., flip_p=0.0, pair_p=0.0, rng_seed=0)`. Each item gains `"pair"`, which is `None` or a full item of the partner plus `"kind"`. `collate` adds the partner batch as `pair_*`, a `pair_mask` (B,) and a `pair_kind` list. Rows without a partner repeat their own item and are masked out.
- `_datasets(..., include_augmented, flip_p, pair_p)` loads `augment_train.jsonl`. `train()` builds the vocab from original, negative and augmented questions, plus their flipped wording when flipping is on. Settings: `augment.flip.enabled/p` and `consistency.pair_p`.

- [x] **Step 1:** Failing tests: `test_flip_box_roundtrip`, `test_flip_question_swaps_words` ("Left lung, right side" → "Right lung, left side"; "bright" unchanged), `test_flip_side_keeps_bilateral` (Review Focus 2), `test_pair_index_links_siblings`. Torch tests: `test_flip_item` (image equals `torch.flip(orig, [2])`; side, boxes, lung label and question all flipped) and `test_pairs_collate`.
- [x] **Step 2:** Run them: they fail.
- [x] **Step 3:** Implement. Flip only during training (`flip_p > 0`). Flip the image, every box, the lung anatomy ids, the side label and the question text. Region order does not change, so the KD-R target `pi_t` stays valid. With probability `pair_p`, attach a random partner from `pair_index`, flipped the same way as the item. Random draws use torch's RNG, which the DataLoader seeds per worker.
- [x] **Step 4:** `pytest tests -q`: all pass.
- [x] **Step 5:** Commit `feat(decision): flip augmentation and consistency pairs in the dataset`.

### Task 3: Model — attention output, class-embedding dropout, consistency and attention losses

**Files:**
- Modify: `src/evidencekd/models/decision_branch.py` (`CrossBlock`, `region_tokens`, `forward`, `compute_losses`), `configs/decision.yaml`
- Create: `src/evidencekd/kd/consistency.py` (loss formulas on tensors only, no model)
- Test: `tests/test_decision_torch.py`

**Interfaces:**
- `CrossBlock.forward(r, rmask, q, qmask, need_weights=False) -> (r, q, attn)`. `attn` holds the question → region weights averaged over heads, shape `(B, Lq, 1+M)`, or `None`. Only the last fusion block returns weights.
- `region_tokens(..., drop_class=None)`: where `drop_class` is True, the region's class is replaced by `CLASS_PAD` before `class_emb`.
- `forward(batch, *, drop_region=None, tokens=None, questions=None)` returns the old keys plus `"tokens"`, `"attn_q2r"` and `"q_mask"`. `tokens=` reuses region tokens and skips the backbone. `questions=` replaces the question (used for the partner forward). The model has `class_emb_drop` (from `model.class_emb_drop`; applied only in training) and `no_class_emb` (hide every label; used by predict).
- `consistency.py`:
  - `js_divergence(p_logits, q_logits, mask=None)`: mean Jensen–Shannon divergence over the selected rows.
  - `cross_consistency(yes_logits, finding_logit_asked, ptr_logits, region_class, asked)`: mean of |P(yes) − σ(f)| + |P(yes) − (1 − π_null)| + Σ π_j over regions whose class differs from the asked one.
  - `image_margin(yes_pos_logits, yes_neg_logits, margin=2.0)`: mean relu(m − (yes_pos − yes_neg)), where yes = logit[1] − logit[0].
  - `attention_target_kl(attn_regions, target, mask)`: KL(uniform over the target regions ‖ attention renormalised over the finding regions). Rows with no target are skipped.
- Config: `model.class_emb_drop: 0.0`, `consistency.margin: 2.0`, and `loss.lambda_cons_para`, `lambda_cons_cross`, `lambda_cons_image`, `lambda_attn`, all `0.0`.

- [x] **Step 1:** Failing torch tests: `test_js_zero_for_equal`, `test_cross_consistency_zero_when_consistent`, `test_image_margin_zero_when_separated`, `test_attention_kl_zero_on_target`, `test_forward_reuses_tokens` (in eval mode, `forward(batch, tokens=out["tokens"])` equals `forward(batch)`), `test_losses_off_by_default` (the default config adds no new loss keys), `test_pair_losses_para_and_mismatch`.
- [x] **Step 2:** Run in Docker against the code before the change: they fail.
- [x] **Step 3:** Implement `_trust_losses`, called from `compute_losses`. Each loss runs only when its lambda is above 0:
  - **C2** on every row that asks about a disease.
  - **AT1** from `attn_q2r[:, :, 1:1+Mf]`, averaged over the real question tokens.
  - **C1** on `"para"` and `"qtype"` pairs.
  - **C3** on `"mismatch"` pairs. The positive is the row on the image that has the disease, whichever half of the pair it is in.

  If every partner in the batch is on the same image as its row, reuse the region tokens; otherwise run the partner batch in full.
- [x] **Step 4:** `pytest tests -q` passes locally, and the torch tests pass in Docker.
- [x] **Step 5:** Commit `feat(decision): consistency losses, attention supervision, class-embedding dropout`.

### Task 4: Trust test sets, predict on them, trust metrics

**Files:**
- Create: `src/evidencekd/eval/trust.py`
- Modify: `src/evidencekd/models/decision_branch.py`: `predict(..., samples_path=None, flip=False, no_class_emb=False, dump_attention=False)` and the CLI options `--samples`, `--flip`, `--no-class-emb`, `--dump-attention`
- Test: `tests/test_trust.py`, `tests/test_decision_torch.py::test_predict_trust_probes`

**Interfaces:**
- `build_trust_sets(test, images, *, seed) -> list[dict]`. Each row is a `VQASample` dict plus `group`, `variant` (`"P"`, `"X"`, `"N"` or `"F"`), `expect_yes`, `asked`, `gt_box`, `gt_boxes` and `expect_side`. Every row has its own id, `"{orig}#t{variant}{k}"`.
- `write_trust_sets(rows, derived_dir)` writes `trust_test.jsonl` (all rows) and `trust_flip.jsonl` (F rows only). CLI: `python -m evidencekd.eval.trust build --config ...`.
- `predict --samples derived/trust_test.jsonl [--flip | --no-class-emb | --dump-attention]` reads the questions from that file instead of the split. Regions still come from `--split`.
- `trust_metrics(trust_rows, decisions, flipped, regions, thresholds)` returns `acc_p`, `cons_p`, `cons_x`, `blind_rate`, `box_answer_agree`, `flip_equiv` and `n`, each as `{"value": float | None, "n": int}`. The ablation runner adds `shortcut_gap`.
- CLI: `python -m evidencekd.eval.trust score --config --decisions D --flipped DF --thresholds T --tag NAME` writes `reports/trust_test_<NAME>.json` and `.md`.

- [x] **Step 1:** Failing tests: `test_trust_families_heldout_only`, `test_oracle_decisions_score_perfect` (decisions that do exactly what each row expects give 1.0 everywhere and a blind rate of 0.0), `test_blind_rate_counts_yes_on_mismatch`, `test_missing_rows_reduce_n_not_crash` (Review Focus 4), `test_write_and_render`.
- [x] **Step 2:** Run them: they fail.
- [x] **Step 3:** Implement the rules from spec §6.2 and §8b.1:
  - the model says Yes when `yes_prob ≥ thresholds["yes"]`;
  - the pointed region is the pointer's argmax, unless that is NO_SUPPORT;
  - a box agrees when the pointed region's label is the asked disease **and** its IoU with a ground-truth box is at least 0.3;
  - Acc-P scores yes/no polarity, and a Where question must also hit the box.
- [x] **Step 4:** `pytest tests -q`: all pass.
- [x] **Step 5:** Commit `feat(eval): trustworthiness test sets and metrics`.

### Task 5: Ablation runner, notebook section, docs, bundle

**Files:**
- Create: `src/evidencekd/eval/ablation.py`, `configs/decision_trust.yaml` (everything on, same as the `full` row)
- Modify: `scripts/notebook_cells.py` (new `FULL_TRUST` cell, NEEDS markers, `FULL_SAVE`), `scripts/make_notebooks.py` (section 10 after the evaluation cell, wrapped in `nc.timed`; setup variables `RUN_ABLATION = False`, `ABLATION_STEPS = None`, `ABLATION_VARIANTS = None`), `src/evidencekd/models/decision_branch.py` (a step budget also sets the LR schedule length), `scripts/make_related_work_pdf.py`, `docs/MATH.md` §6.10
- Test: `tests/test_ablation.py`

**Interfaces:**
- `TECHNIQUES[name]` holds the config overrides for one technique. `REQUIRES = {"C1": ("T1",), "C3": ("T5",)}`, because those losses need the pairs T1 and T5 create.
- `VARIANTS` maps the 15 row names to their sets of techniques: `base`, `+T1` … `+AT2`, `full`, `full-aug`, `full-cons`, `full-attn`. `variant_overrides(name)` merges the overrides. Values: λ for cons_para, cons_cross and cons_image = 0.5; λ attn = 0.2; `class_emb_drop` = 0.5; `flip.p` = 0.5; `pair_p` = 0.5.
- `EXTRA = {"full+KD-R": "full"}`: a stage-2 row with KD-R that starts from `full`'s stage-1 checkpoint. It runs only when the main notebook run used KD-R.
- `steps_for(variant, out_dir, reports_dir) -> list[str]`: the steps still to run, in this order: `augment, train, predict_val, tune, predict_test, pipeline, vindr, predict_trust, predict_trust_flip, predict_trust_noclass, trust`. A finished step leaves a marker in `<out_dir>/.done/`. The list is empty once `reports_dir/<variant>.json` exists.
- `python -m evidencekd.eval.ablation run --config ... --variant NAME [--steps N] [--limit N] [--deadline UNIX]`:
  - work files go to `outputs/ablation/NAME/`, with derived files linked from the main `derived/`;
  - per-row reports go to `reports/ablation/NAME/`;
  - `reports/ablation/NAME.json` is written last;
  - when the deadline is near, the command stops and exits 124.
- `python -m evidencekd.eval.ablation table` writes `reports/ablation_table.md` with the columns Bảng 4 F1, Yes/No F1, Đúng + box, Acc-P, Cons-P, Cons-X, Blind, Box–ans, Flip and Shortcut gap. It adds B7 and MedGemma base/ft rows from existing reports, with blank trust cells.
- Notebook section 10: build the trust sets, then for each row call `sh("evidencekd.eval.ablation", "run", ..., check=False)`; exit 124 sets `SKIP_REST`. Then call `table`. `FULL_SAVE` zips only the rows that are still unfinished, so they can resume.

- [x] **Step 1:** Failing tests: `test_variants_cover_spec` (15 names; `base` has no overrides; each `+X` turns on X plus whatever it requires), `test_overrides_make_spec_and_config_on`, `test_steps_skip_finished` (Review Focus 5), `test_table_renders_blank_for_missing_metrics`, `test_run_resumes_after_deadline_and_writes_report`, `test_trust_preset_matches_full_variant`.
- [x] **Step 2:** Run them: they fail.
- [x] **Step 3:** Implement the runner and the notebook cell. Add the NEEDS markers `"def augment("`, `"def pair_index"`, `"def cross_consistency"`, `"def trust_metrics"` and `"def steps_for"`. Regenerate the notebooks with `python scripts/make_notebooks.py` and check that every code cell compiles.
- [x] **Step 4:** `pytest tests -q` passes. Build the bundle with `PYTHONIOENCODING=utf-8 python scripts/make_kaggle_bundle.py --part code` and check that the zip contains the new modules and `configs/decision_trust.yaml`. Regenerate `docs/MATH.pdf` and `docs/RELATED_WORK.pdf`.
- [x] **Step 5:** Commit `feat(eval): ablation runner and trust section in the Kaggle notebook`. Push only when the user asks.
- [ ] **Step 6 (on Kaggle, run by the user):** set `SMOKE = 64`, `RUN_ABLATION = True` and `ABLATION_VARIANTS = ["base", "full"]` for a quick check. Then do the full run, which can span several sessions.
