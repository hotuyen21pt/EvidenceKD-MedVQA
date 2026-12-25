"""Cell sources shared by the Kaggle notebook generators.

Same pattern as ``VinDR-CXR-VQA/scripts/notebook_cells.py``: the notebooks are
GENERATED (``make_notebooks.py``) and never hand-edited; ``tests/test_notebooks.py``
fails when the ``.ipynb`` on disk drifts from what the generator produces.

Every cell is plain Python that runs inside Kaggle. Markdown is written in
Vietnamese, code comments in English.
"""
from __future__ import annotations

import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# 0. Finders — locate attached inputs however Kaggle nested them
# ---------------------------------------------------------------------------
FINDERS = r'''
import os, sys, glob, json, shutil, zipfile, subprocess, time

def find_inputs(marker, root="/kaggle/input", max_depth=8):
    """Every directory under root that contains `marker` (a relative path).

    The depth budget is spent by Kaggle's own nesting, not by ours: a dataset
    mounted as `datasets/<owner>/<slug>/` and a model as
    `models/<owner>/<model>/<framework>/<variation>/<version>/` already sit at
    depth 3 and 6. Six left no headroom, and running out is silent -- the
    input is simply "not attached". `train`/`test` are pruned below, so the
    extra levels cost no time on the image datasets.
    """
    hits = []
    if not os.path.isdir(root):
        return hits
    root_depth = root.rstrip("/").count("/")
    for cur, dirs, files in os.walk(root):
        depth = cur.count("/") - root_depth
        if depth >= max_depth:
            dirs[:] = []
        # never descend into the image folders themselves (thousands of files)
        dirs[:] = [d for d in dirs if d not in ("train", "test")]
        if os.path.exists(os.path.join(cur, marker)):
            hits.append(cur)
    hits.sort(key=lambda p: (p.count("/"), p))
    return hits

def tree(root="/kaggle/input", max_depth=4, limit=60):
    """Print what is attached, shallow, so a wrong attachment is obvious."""
    n = 0
    root_depth = root.rstrip("/").count("/")
    for cur, dirs, files in os.walk(root):
        depth = cur.count("/") - root_depth
        if depth >= max_depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if d not in ("train", "test")]
        print("  " * depth + os.path.basename(cur) + "/" + ("" if depth else f"   ({cur})"))
        for f in sorted(files)[:5]:
            print("  " * (depth + 1) + f)
        if len(files) > 5:
            print("  " * (depth + 1) + f"... {len(files) - 5} more")
        n += 1
        if n >= limit:
            print("  ..."); break

def unpack(marker, dest="/kaggle/working/unpacked"):
    """Extract any attached .zip whose listing contains `marker`; return the dir."""
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        try:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
                if not any(n.startswith(marker) or ("/" + marker) in n for n in names):
                    continue
                out = os.path.join(dest, os.path.splitext(os.path.basename(z))[0])
                if not os.path.isdir(out):
                    print(f"unpacking {z} -> {out}")
                    zf.extractall(out)
                return out
        except zipfile.BadZipFile:
            continue
    return None

def locate(marker, what):
    hits = find_inputs(marker)
    if not hits:
        up = unpack(marker)
        if up:
            hits = find_inputs(marker, root=up) or [up]
    if not hits:
        tree()
        raise SystemExit(f"Không tìm thấy {what} (cần thư mục chứa `{marker}`). "
                         f"Hãy Add Input dataset tương ứng rồi chạy lại.")
    return hits[0]
'''

# ---------------------------------------------------------------------------
# 1. Code freshness check
# ---------------------------------------------------------------------------
CODE_CHECK = r'''
NEEDS = {
    "src/evidencekd/models/detector.py": ["def train", "def predict", "def latest_checkpoint"],
    "src/evidencekd/eval/stage0.py": ["def main", "def _write_vindr_config"],
    "src/evidencekd/eval/vindr_bridge.py": ["def detector_rows", "def oracle_rows", "def grounding_success"],
    "src/evidencekd/eval/detection.py": ["def mean_average_precision"],
    "src/evidencekd/data/detection_dataset.py": ["def build_index", "class VinDrDetectionDataset"],
    "src/evidencekd/data/vindr_processed.py": ["def load_images", "def splits_from_images", "def rescale_processed"],
    "src/evidencekd/preflight.py": ["def run"],
    "src/evidencekd/inference/pipeline.py": ["def run_split", "def resolve_generator_config"],
    "vindr_cxr_vqa/evaluate.py": ["def eval_boxes", "def eval_vqa", "def eval_vqa_lesion"],
    "vindr_cxr_vqa/vindr.py": ["def fuse_boxes", "def load_images"],
}

def missing_markers(root):
    out = []
    for rel, snippets in NEEDS.items():
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            out.append(f"{rel}: file missing"); continue
        src = open(p, encoding="utf-8").read()
        for s in snippets:
            if s not in src:
                out.append(f"{rel}: `{s}` not found")
    return out
'''

# ---------------------------------------------------------------------------
# 2. Resolve inputs and copy code into a writable work dir
# ---------------------------------------------------------------------------
RESOLVE = r'''
WORK = "/kaggle/working/evidencekd"

CODE_ROOT = BUNDLE or next((h for h in find_inputs("src/evidencekd") if not missing_markers(h)), None)
if CODE_ROOT is None:
    CODE_ROOT = locate("src/evidencekd", "code bundle (evidencekd-kaggle-code.zip)")
bad = missing_markers(CODE_ROOT)
if bad:
    raise SystemExit("Code đính kèm đã CŨ hoặc thiếu — dựng lại bằng "
                     "`python scripts/make_kaggle_bundle.py --part code` rồi upload phiên bản mới:\n  " + "\n  ".join(bad))

PROCESSED_ROOT = locate("data/processed/train.jsonl", "dữ liệu đã dựng (data/processed)")
USE_DICOM = bool(globals().get("USE_DICOM", False))
DICOM_MAX_SIDE = int(globals().get("DICOM_MAX_SIDE", 1024))
# The 224 px bundle, never the DICOM set (which also holds dataset/train_data/train
# but no label CSVs); that one is chosen by USE_DICOM below.
_plain = [h for h in find_inputs("dataset/train_data/train")
          if not os.path.exists(os.path.join(h, "dataset", "DICOM_SOURCE.json"))]
IMAGES_ROOT = IMAGES or (_plain[0] if _plain else "") or \
    ("" if USE_DICOM else locate("dataset/train_data/train", "ảnh VinDr (dataset/train_data/train)"))

WEIGHTS_PATH = WEIGHTS
if not WEIGHTS_PATH:
    cands = glob.glob("/kaggle/input/**/fasterrcnn_resnet50_fpn_coco*.pth", recursive=True)
    if not cands:
        up = unpack("weights/")
        if up:
            cands = glob.glob(os.path.join(up, "**/*.pth"), recursive=True)
    WEIGHTS_PATH = cands[0] if cands else ""

if os.path.isdir(WORK):
    shutil.rmtree(WORK)
os.makedirs(WORK)
for item in ("src", "configs", "scripts", "vindr_cxr_vqa", "pyproject.toml", "README.md", "docs"):
    s = os.path.join(CODE_ROOT, item)
    if os.path.isdir(s):
        shutil.copytree(s, os.path.join(WORK, item), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif os.path.isfile(s):
        shutil.copy2(s, WORK)
os.chdir(WORK)
for p in (os.path.join(WORK, "src"), WORK):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["PYTHONPATH"] = os.path.join(WORK, "src") + os.pathsep + WORK + os.pathsep + os.environ.get("PYTHONPATH", "")

# --- images: the 224 px bundle, or the full-resolution PNGs from the DICOMs ---
# USE_DICOM = True takes the dataset VinDR-CXR-VQA's kaggle_dicom_subset.ipynb
# makes (found by its DICOM_SOURCE.json), the same images the VinDr baseline is
# trained and scored on, pairs it with the label CSVs of the code bundle and
# re-scales data/processed to it. Questions, the split and every box in original
# pixels stay as they are, so the scores remain comparable with VinDR-CXR-VQA.
from evidencekd.data.vindr_processed import read_resize_factors, rescale_processed

def find_dicom_set(max_side):
    for d in find_inputs("DICOM_SOURCE.json"):
        try:
            with open(os.path.join(d, "DICOM_SOURCE.json"), encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        if meta.get("max_side") == max_side:
            return d
    return ""

IMAGE_SOURCE = {"use_dicom": False, "max_side": 224}
if USE_DICOM:
    HR = find_dicom_set(DICOM_MAX_SIDE)
    if not HR:
        tree()
        raise SystemExit(f"USE_DICOM = True nhưng không thấy bộ ảnh DICOM (cạnh dài {DICOM_MAX_SIDE}, có DICOM_SOURCE.json). "
                         "Add Input output của notebook kaggle_dicom_subset (repo VinDR-CXR-VQA), "
                         "hoặc đặt USE_DICOM = False để dùng ảnh 224 px.")
    hr_imgs = os.path.join(HR, "train_data", "train")
    csv_dirs = [os.path.join(CODE_ROOT, "vindr_csv")] + ([os.path.join(IMAGES_ROOT, "dataset")] if IMAGES_ROOT else [])
    csv_src = next((d for d in csv_dirs if os.path.isfile(os.path.join(d, "annotations_train.csv"))), "")
    if not csv_src:
        raise SystemExit("Thiếu annotations_train.csv / image_labels_train.csv: code zip cũ. Dựng lại bằng "
                         "`python scripts/make_kaggle_bundle.py --part code` (có vindr_csv/) rồi upload.")
    IMAGES_ROOT = "/kaggle/working/vindr_images"
    _ds = os.path.join(IMAGES_ROOT, "dataset")
    shutil.rmtree(IMAGES_ROOT, ignore_errors=True)
    os.makedirs(os.path.join(_ds, "train_data"))
    for f in ("annotations_train.csv", "image_labels_train.csv"):
        shutil.copy2(os.path.join(csv_src, f), _ds)
    os.symlink(hr_imgs, os.path.join(_ds, "train_data", "train"))
    _src = os.path.join(PROCESSED_ROOT, "data", "processed")
    PROCESSED_ROOT = "/kaggle/working/processed_dicom"
    shutil.rmtree(PROCESSED_ROOT, ignore_errors=True)
    _info = rescale_processed(_src, os.path.join(PROCESSED_ROOT, "data", "processed"),
                              read_resize_factors(os.path.join(hr_imgs, "resize_factors.csv")))
    IMAGE_SOURCE = {"use_dicom": True, "max_side": DICOM_MAX_SIDE}
    print(f"USE_DICOM: ảnh {hr_imgs}\n  nhãn {csv_src}\n  data/processed đổi tỷ lệ -> {PROCESSED_ROOT}: {_info}")
else:
    print("USE_DICOM = False: ảnh 224 px tại", IMAGES_ROOT)

def _desc(src):
    return f"PNG {src.get('max_side')} px từ DICOM" if src.get("use_dicom") else "bộ 224 px"

def check_image_source(path, what):
    """Stop when earlier outputs were made on other images than this session's.

    ``path`` None: outputs from before image_source.json existed, i.e. 224 px.
    """
    prev = {"use_dicom": False, "max_side": 224}
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
    same = bool(prev.get("use_dicom")) == IMAGE_SOURCE["use_dicom"] and \
        (not IMAGE_SOURCE["use_dicom"] or prev.get("max_side") == IMAGE_SOURCE["max_side"])
    if not same:
        raise SystemExit(f"{what} được làm trên {_desc(prev)}, phiên này dùng {_desc(IMAGE_SOURCE)}: "
                         "không resume lẫn hai loại ảnh. Bỏ input đó (chạy lại từ đầu) hoặc đổi USE_DICOM.")

def record_image_source(reports="/kaggle/working/reports"):
    os.makedirs(reports, exist_ok=True)
    with open(os.path.join(reports, "image_source.json"), "w", encoding="utf-8") as f:
        json.dump(IMAGE_SOURCE, f)

n_png = len(glob.glob(os.path.join(IMAGES_ROOT, "dataset/train_data/train/*.png")))
print("CODE_ROOT      ", CODE_ROOT)
print("PROCESSED_ROOT ", PROCESSED_ROOT)
print("IMAGES_ROOT    ", IMAGES_ROOT, f"({n_png} PNG)")
print("WEIGHTS_PATH   ", WEIGHTS_PATH or "(none — backbone from scratch)")
print("WORK           ", WORK)
'''

# ---------------------------------------------------------------------------
# 3. Offline detection + install
# ---------------------------------------------------------------------------
OFFLINE = r'''
import socket

def has_internet(host="pypi.org", port=443, timeout=4):
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False

OFFLINE = (not has_internet()) if OFFLINE is None else OFFLINE
print("OFFLINE =", OFFLINE)
if OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
'''

INSTALL = r'''
if not OFFLINE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--retries", "1", "--timeout", "15", "pyyaml"], check=False)
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__,
      "cuda", torch.cuda.is_available(),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB" if torch.cuda.is_available() else "")
'''

# ---------------------------------------------------------------------------
# 4. Config rewrite for Kaggle
# ---------------------------------------------------------------------------
CONFIG = r'''
from evidencekd.utils.config import load_config, dump_config

cfg = load_config(os.path.join(WORK, "configs", "detector.yaml"))
cfg["paths"]["dataset_dir"] = os.path.join(IMAGES_ROOT, "dataset")
cfg["paths"]["processed_dir"] = os.path.join(PROCESSED_ROOT, "data", "processed")
cfg["paths"]["output_dir"] = "/kaggle/working/outputs"
cfg["paths"]["reports_dir"] = "/kaggle/working/reports"
cfg["model"]["coco_weights"] = WEIGHTS_PATH

vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
cfg["train"]["batch_size"] = 8 if vram >= 14 else 4
cfg["train"]["num_workers"] = 2
cfg["train"]["amp"] = bool(torch.cuda.is_available())
# train on every VinDr-CXR image attached when the full 15,000 are there,
# else on the 3,735 VQA training images only
cfg["data"]["image_source"] = "all" if n_png >= 10000 else "vqa_train"
if EPOCHS is not None:
    cfg["train"]["epochs"] = int(EPOCHS)

CFG_PATH = os.path.join(WORK, "configs", "kaggle.yaml")
dump_config(cfg, CFG_PATH)
print(open(CFG_PATH).read())
assert os.path.isdir(cfg["paths"]["dataset_dir"]), cfg["paths"]["dataset_dir"]
assert os.path.isfile(os.path.join(cfg["paths"]["processed_dir"], "train.jsonl"))
'''

PREFLIGHT = r'''
r = subprocess.run([sys.executable, "-m", "evidencekd.preflight", "--config", CFG_PATH])
if r.returncode != 0:
    raise SystemExit("preflight FAIL — sửa các dòng [FAIL] ở trên trước khi train")
'''

VERIFY = r'''
# Bridge self-test: the answer key replayed through evidencekd -> vindr scorer
# must score VQA precision 1.0 and localization 100% at IoU >= 0.5.
r = subprocess.run([sys.executable, "-m", "evidencekd.eval.stage0", "--config", CFG_PATH,
                    "--oracle", "--split", "val", "--out-dir", "/kaggle/working/reports"])
if r.returncode != 0:
    raise SystemExit("Cầu nối sang scorer VinDr bị hỏng — không train tiếp")
manifest = os.path.join(WORK, "reports", "split_manifest.json")
print(open(manifest).read() if os.path.isfile(manifest) else "(no split manifest in bundle)")
'''

# ---------------------------------------------------------------------------
# 5. Train / checkpoints / predict / eval / vis / save
# ---------------------------------------------------------------------------
TRAIN = r'''
OUT = "/kaggle/working/outputs/detector"
os.makedirs(OUT, exist_ok=True)
if RESUME:
    # bring checkpoints from a previous session's output (attached as input)
    prev = sorted(glob.glob("/kaggle/input/**/detector/checkpoint-*.pt", recursive=True)) + \
           sorted(glob.glob("/kaggle/input/**/checkpoint-*.pt", recursive=True))
    if prev:
        _src = sorted(glob.glob("/kaggle/input/**/reports/image_source.json", recursive=True))
        check_image_source(_src[0] if _src else None, "Checkpoint phiên trước")
    seen = set()
    for p in prev:
        if os.path.basename(p) in seen:
            continue
        seen.add(os.path.basename(p))
        dst = os.path.join(OUT, os.path.basename(p))
        if not os.path.exists(dst):
            print("resume: copying", p)
            shutil.copy2(p, dst)
record_image_source()
cmd = [sys.executable, "-m", "evidencekd.models.detector", "train", "--config", CFG_PATH,
       "--output-dir", OUT, "--max-steps", str(MAX_STEPS), "--resume", "auto" if RESUME else "none"]
if EPOCHS is not None:
    cmd += ["--epochs", str(EPOCHS)]
if LIMIT:
    cmd += ["--limit", str(LIMIT)]
print("$", " ".join(cmd))
t0 = time.time()
subprocess.run(cmd, check=True)
print(f"train took {(time.time() - t0) / 60:.1f} min")
'''

CHECKPOINTS = r'''
for p in sorted(glob.glob(os.path.join(OUT, "*.pt"))):
    print(f"{os.path.getsize(p) / 2**20:8.0f} MB  {p}")
assert os.path.isfile(os.path.join(OUT, "detector.pt")), "detector.pt chưa được ghi"
'''

PREDICT = r'''
CKPT = os.path.join(OUT, "detector.pt")
DETS = {}
for split in ("val", "test"):
    DETS[split] = f"/kaggle/working/outputs/detections_{split}.json"
    subprocess.run([sys.executable, "-m", "evidencekd.models.detector", "predict", "--config", CFG_PATH,
                    "--checkpoint", CKPT, "--split", split, "--out", DETS[split],
                    "--batch-size", str(cfg["train"]["batch_size"])], check=True)
'''

EVAL = r'''
REPORTS = "/kaggle/working/reports"
for split in ("val", "test"):
    subprocess.run([sys.executable, "-m", "evidencekd.eval.stage0", "--config", CFG_PATH,
                    "--detections", DETS[split], "--split", split, "--out-dir", REPORTS], check=True)
'''

COMPARE = r'''
from vindr_cxr_vqa.results import PAPER
from evidencekd.eval.vindr_tables import t4_main

# T4 is the baseline repo's headline: per question, P and R against the asked
# lesion (VinDR-CXR-VQA docs/PROTOCOL.md). The paper's rows carry its printed
# numbers, whose counting it does not state.
def row(name, v, d, l):
    v = v or {}
    f = lambda x: format(x, ".3f") if isinstance(x, (int, float)) else "–"
    return (f"| {name} | {f(v.get('f1'))} | {f(v.get('precision'))} | {f(v.get('recall'))} | "
            f"{d['precision']:.3f} | {d['recall']:.3f} | {d['miou_tp']:.3f} | "
            f"{l['iou_ge_0.5_pct']:.1f} | {l['iou_ge_0.3_pct']:.1f} |")

for split in ("val", "test"):
    rep = json.load(open(os.path.join(REPORTS, f"stage0_{split}_b7.json")))
    t = rep.get("vindr_tables")
    print(f"\n### {split}  (B7 = detector giai đoạn 0, hộp theo tên finding trong câu hỏi)\n")
    print("| Hệ thống | T4 F1 | T4 P | T4 R | T5 P | T5 R | T5 mIoU | T6 IoU≥.5 % | T6 IoU≥.3 % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in ("Pretrained", "Fine-tuned"):
        print(row(f"Paper {name} (val-659)", PAPER["vqa"][name], PAPER["detection"][name], PAPER["localization"][name]))
    if t:
        print(row(f"B7 detector ({split})", t4_main(t), t["detection"], t["localization"]))
    m, g = rep.get("map", {}), rep.get("grounding", {})
    print(f"\nmAP@.5 {m.get('map_50', float('nan')):.3f} · mAP@[.5:.95] {m.get('map_50_95', float('nan')):.3f} · "
          f"Grounding@.5 {g.get('grounding_at_iou', float('nan')):.3f} · mIoU {g.get('miou', float('nan')):.3f}")
'''

VIS = r'''
from PIL import Image, ImageDraw
from evidencekd.data.vindr_processed import load_images, splits_from_images
from evidencekd.eval.vindr_bridge import load_detections

FIG = "/kaggle/working/outputs/figures"; os.makedirs(FIG, exist_ok=True)
images = load_images(cfg["paths"]["processed_dir"])
dets = load_detections(DETS["val"])
picked = sorted(dets, key=lambda k: -len(dets[k]))[:6]
UP = 3
for iid in picked:
    rec = images[iid]
    im = Image.open(os.path.join(cfg["paths"]["dataset_dir"], rec.image_path)).convert("RGB")
    im = im.resize((im.width * UP, im.height * UP))
    dr = ImageDraw.Draw(im)
    for f in rec.boxes_fused:
        b = f.box
        dr.rectangle([b.x_min * rec.fx * UP, b.y_min * rec.fy * UP, b.x_max * rec.fx * UP, b.y_max * rec.fy * UP], outline=(60, 220, 60), width=2)
        dr.text((b.x_min * rec.fx * UP + 2, b.y_min * rec.fy * UP + 2), b.class_name, fill=(60, 220, 60))
    for d in dets[iid]:
        if d.score < cfg["eval"]["score_threshold"]:
            continue
        b = d.box
        dr.rectangle([b.x_min * rec.fx * UP, b.y_min * rec.fy * UP, b.x_max * rec.fx * UP, b.y_max * rec.fy * UP], outline=(240, 60, 60), width=2)
        dr.text((b.x_min * rec.fx * UP + 2, b.y_max * rec.fy * UP - 12), f"{b.class_name} {d.score:.2f}", fill=(240, 60, 60))
    im.save(os.path.join(FIG, f"{iid}.png"))
print("figures ->", FIG, sorted(os.listdir(FIG)))
from IPython.display import display
for iid in picked[:3]:
    display(Image.open(os.path.join(FIG, f"{iid}.png")))
'''

SAVE = r'''
# detector.pt (model only) + the newest checkpoint (for resume) + reports
stage = "/kaggle/working/detector_bundle"
shutil.rmtree(stage, ignore_errors=True); os.makedirs(os.path.join(stage, "detector"))
shutil.copy2(os.path.join(OUT, "detector.pt"), os.path.join(stage, "detector"))
from evidencekd.models.detector import latest_checkpoint
ck = latest_checkpoint(OUT)
if ck:
    shutil.copy2(ck, os.path.join(stage, "detector"))
for extra in ("train_config.json", "train_log.jsonl", "train_index_summary.json"):
    p = os.path.join(OUT, extra)
    if os.path.isfile(p):
        shutil.copy2(p, os.path.join(stage, "detector"))
shutil.copytree("/kaggle/working/reports", os.path.join(stage, "reports"), dirs_exist_ok=True)
for split in ("val", "test"):
    shutil.copy2(DETS[split], stage)
zip_path = shutil.make_archive("/kaggle/working/evidencekd-detector", "zip", stage)
print(f"{os.path.getsize(zip_path) / 2**20:.0f} MB ->", zip_path)
print("\nTải file này ở tab Output; phiên sau Add Input nó để resume hoặc chạy notebook predict.")
for p in sorted(glob.glob("/kaggle/working/reports/*.json")):
    print(" ", p)
'''

# ---------------------------------------------------------------------------
# Predict-notebook specific
# ---------------------------------------------------------------------------
FIND_DETECTOR = r'''
CKPT = CHECKPOINT
if not CKPT:
    cands = glob.glob("/kaggle/input/**/detector.pt", recursive=True)
    if not cands:
        up = unpack("detector/")
        if up:
            cands = glob.glob(os.path.join(up, "**/detector.pt"), recursive=True)
    if not cands:
        cands = sorted(glob.glob("/kaggle/input/**/checkpoint-*.pt", recursive=True))
    if not cands:
        tree()
        raise SystemExit("Không tìm thấy detector.pt / checkpoint-*.pt — Add Input output của notebook train (evidencekd-detector.zip)")
    CKPT = cands[0]
print("CHECKPOINT", CKPT, f"({os.path.getsize(CKPT) / 2**20:.0f} MB)")
OUT = os.path.dirname(CKPT)
_src = glob.glob(os.path.join(os.path.dirname(OUT), "reports", "image_source.json"))
check_image_source(_src[0] if _src else None, f"Detector {CKPT}")
'''

ASK = r'''
# Run the detector on one image of your own (or a dataset image) and print
# every box in original-pixel space and as the <loc_...> token VinDr uses.
from PIL import Image
from evidencekd.models.detector import load_for_inference
from evidencekd.labels import VQA_CLASSES
from evidencekd.eval.vindr_bridge import loc_token
from evidencekd.data.boxes import Box

model, device = load_for_inference(cfg, CKPT)
img = Image.open(IMAGE_PATH).convert("RGB")
W, H = ORIGINAL_SIZE or img.size
x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(img.height, img.width, 3).permute(2, 0, 1).float().div(255).to(device)
with torch.no_grad():
    p = model([x])[0]
fx, fy = img.width / W, img.height / H
print(f"{IMAGE_PATH}  ({img.width}x{img.height}, original {W}x{H})")
for b, l, s in zip(p["boxes"].tolist(), p["labels"].tolist(), p["scores"].tolist()):
    if s < cfg["eval"]["score_threshold"]:
        continue
    box = Box(b[0] / fx, b[1] / fy, b[2] / fx, b[3] / fy, class_name=VQA_CLASSES[l - 1])
    print(f"  {box.class_name:20s} {s:.2f}  px {[round(v) for v in (box.x_min, box.y_min, box.x_max, box.y_max)]}  {loc_token(box, W, H)}")
'''


# ---------------------------------------------------------------------------
# notebook writers
# ---------------------------------------------------------------------------
def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def timed(text: str) -> str:
    """Wrap a full-pipeline cell so it yields to the session clock.

    Once ``SKIP_REST`` is set (session time used up, or the teacher left
    unfinished) the cell only says so. An exception raised after it was set --
    a step stopped mid-way leaves a file missing -- is reported, not raised:
    Kaggle stops "Run All" at the first error, and the save cell after it is
    the one thing a cut-short session must still reach. Errors while time is
    left are raised exactly as before.
    """
    body = "\n".join(("        " + ln) if ln.strip() else ln for ln in text.strip("\n").splitlines())
    return ("if SKIP_REST:\n"
            "    print('bỏ qua ô này --', SKIP_REST, '-> phiên sau Add Input evidencekd-full.zip để chạy tiếp')\n"
            "else:\n"
            "    print(f'[đồng hồ phiên] còn {minutes_left():.0f} phút')\n"
            "    try:\n"
            f"{body}\n"
            "    except BaseException as _e:\n"
            "        if not SKIP_REST:\n"
            "            raise\n"
            "        print('ô dừng giữa chừng --', SKIP_REST, '|', repr(_e)[:300])\n")


def notebook(cells: list[dict]) -> dict:
    # No `kaggle` metadata block and no accelerator key on purpose: importing
    # a notebook that carries them resets the user's attached inputs.
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(nb: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")


# ===========================================================================
# Full-pipeline notebook cells (stages 0-3 + evaluation in one session chain)
# ===========================================================================
FULL_NEEDS = r'''
NEEDS.update({
    "src/evidencekd/models/decision_branch.py": ["def train", "def predict"],
    "src/evidencekd/data/build_regions.py": ["def main"],
    "src/evidencekd/inference/pipeline.py": ["def run_split", "def tune_thresholds"],
    "src/evidencekd/inference/oracle_decisions.py": ["def write_oracle"],
    "src/evidencekd/eval/tables_spec.py": ["def compute"],
    "src/evidencekd/eval/vindr_tables.py": ["def evaluate"],
    "src/evidencekd/eval/medgemma_baseline.py": ["def baseline_rows", "def adapter_for"],
    "src/evidencekd/teacher/kd_r_targets.py": ["def generate_shard", "def gate_shards"],
    "src/evidencekd/teacher/medgemma.py": ["TEACHER_4BIT_BELOW_GB"],
    "src/evidencekd/teacher/kd_c_targets.py": ["def generate_shard"],
    "src/evidencekd/models/generator_s.py": ["def train"],
    "src/evidencekd/models/verifier.py": ["def train"],
    # the anatomy / calibrated-gate fixes: an older code zip lacks these
    "src/evidencekd/data/anatomy.py": ["def load_anatomy_sources", "cache_dir=weights_dir"],
    "src/evidencekd/data/build_regions.py": ["--require-anatomy", "--anatomy-weights-dir", "--region-score-threshold"],
    "src/evidencekd/data/regions.py": ["def region_score_threshold", "best box of each class"],
    "src/evidencekd/inference/pipeline.py": ["def run_split", "def tune_thresholds", "def tune_yes_threshold"],
    "src/evidencekd/models/decision_branch.py": ["def train", "def predict", "negatives_tune.jsonl"],
    "src/evidencekd/kd/kd_r.py": ["def fit_temperature", "def expected_calibration_error"],
    # trustworthy consistency (spec 2026-12-09): augmentation, trust probes, ablation runner
    "src/evidencekd/data/augment.py": ["def augment(", "def pair_index"],
    "src/evidencekd/kd/consistency.py": ["def cross_consistency"],
    "src/evidencekd/eval/trust.py": ["def trust_metrics"],
    "src/evidencekd/eval/ablation.py": ["def steps_for"],
})
'''

FULL_MODELS = r'''
# Optional inputs for the later stages. Leave "" to auto-detect; a stage is
# skipped (with a message) when its model is not attached.
def _find_dir(markers, prefer=None):
    for m in markers:
        hits = find_inputs(m)
        if prefer:
            hits = sorted(hits, key=lambda h: (prefer not in h.lower(), h.count("/"), h))
        if hits:
            return hits[0]
    return ""

def model_type_of(d):
    """`model_type` from a checkpoint's config.json, "" when unreadable."""
    try:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            return str(json.load(f).get("model_type") or "")
    except Exception:
        return ""

def is_image_text_model(d):
    """True when config.json describes a vision-language checkpoint.

    The teacher loads through `AutoModelForImageTextToText`, which takes only
    these. "Has a config.json" does not: the flan-T5 attached for generator S
    has one, and a session with no MedGemma attached picked it as the teacher
    -- every KD-R and KD-C shard then died with "Unrecognized configuration
    class T5Config for this kind of AutoModel". A vision tower is exactly what
    the loader needs, so ask for that rather than for a name.
    """
    try:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
    except Exception:
        return False
    return bool(c.get("vision_config") or c.get("vision_tower"))

if MEDGEMMA:
    if not is_image_text_model(MEDGEMMA):
        raise SystemExit(f"MEDGEMMA={MEDGEMMA} is not a vision-language checkpoint "
                         f"(model_type={model_type_of(MEDGEMMA)!r}); the teacher needs MedGemma, "
                         "not the flan-T5 that generator S uses.")
else:
    _vlm = [d for d in find_inputs("config.json")
            if glob.glob(os.path.join(d, "*.safetensors")) and is_image_text_model(d)]
    MEDGEMMA = next(iter(sorted(_vlm, key=lambda h: ("medgemma" not in h.lower(), h.count("/"), h))), "")
def model_hidden_size(d):
    """hidden_size of the language model in a checkpoint's config.json, 0 when unknown."""
    try:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
    except Exception:
        return 0
    return int((c.get("text_config") or {}).get("hidden_size") or c.get("hidden_size") or 0)

def adapter_hidden_size(d):
    """Input width of the adapter's q_proj LoRA (= base hidden_size), 0 when unknown.

    Read from the safetensors header only -- no torch, no 100 MB load.
    """
    import struct
    p = os.path.join(d, "adapter_model.safetensors")
    try:
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
    except Exception:
        return 0
    for k, v in h.items():
        if "q_proj.lora_A" in k and isinstance(v, dict):
            return int(v["shape"][1])
    return 0

def pick_adapter(cands, base):
    """The adapter whose LoRA width matches `base`.

    The first adapter_config.json under /kaggle/input is not necessarily ours:
    a session with another input attached loaded an r=4 LoRA for a 5376-wide
    model (27B) onto MedGemma-4B (2560) and every KD-R shard died in
    load_state_dict with "size mismatch ... q_proj.lora_A".
    """
    cands = [c for c in dict.fromkeys(cands) if c]
    want = model_hidden_size(base) if base else 0
    for c in cands:
        print(f"  adapter candidate {c}  width={adapter_hidden_size(c) or '?'}  (MedGemma width={want or '?'})")
    if want:
        ok = [c for c in cands if adapter_hidden_size(c) in (want, 0)]
        ok.sort(key=lambda c: (adapter_hidden_size(c) != want,
                               not any(t in c.lower() for t in ("evidencekd", "vindr", "adapter")), c.count("/")))
        return ok[0] if ok else ""
    return cands[0] if cands else ""

def _adapters_under(root):
    return [os.path.dirname(p) for p in glob.glob(os.path.join(root, "**/adapter_config.json"), recursive=True)
            if "checkpoint-" not in p]

if ADAPTER:
    _w, _m = adapter_hidden_size(ADAPTER), model_hidden_size(MEDGEMMA) if MEDGEMMA else 0
    if _w and _m and _w != _m:
        raise SystemExit(f"ADAPTER={ADAPTER} is a LoRA for a {_w}-wide model, MEDGEMMA={MEDGEMMA} is {_m}-wide. "
                         "Point ADAPTER at the VinDr adapter trained on this MedGemma.")
else:
    ADAPTER = pick_adapter(_adapters_under("/kaggle/input"), MEDGEMMA)
if not ADAPTER:
    up = unpack("adapter_config.json")
    if up:
        ADAPTER = pick_adapter(_adapters_under(up), MEDGEMMA)
GEN_S_MODEL = GEN_S_MODEL or _find_dir(["spiece.model"], prefer="t5")
if not GEN_S_MODEL:
    up = unpack("spiece.model")   # evidencekd-flan-t5-base.zip when Kaggle did not extract it
    if up:
        GEN_S_MODEL = next(iter(sorted(find_inputs("spiece.model", root=up), key=lambda h: h.count("/"))), "")


def adapter_base(d):
    """``base_model_name_or_path`` of a LoRA adapter, "" when unreadable."""
    try:
        with open(os.path.join(d, "adapter_config.json"), encoding="utf-8") as f:
            return str(json.load(f).get("base_model_name_or_path") or "")
    except Exception:
        return ""

def is_medgemma_15(name):
    n = name.lower().replace("_", "-")
    return "1.5" in n or "medgemma-1-5" in n or "/1-5" in n

# The VinDr adapter is trained on google/medgemma-4b-it. MedGemma 1.5 has the
# same width, so it loads without a word -- and the teacher silently runs a
# LoRA on weights it never saw. Stop instead.
if MEDGEMMA and ADAPTER and adapter_base(ADAPTER) and \
        is_medgemma_15(adapter_base(ADAPTER)) != is_medgemma_15(MEDGEMMA):
    raise SystemExit(f"Adapter {ADAPTER} được train trên {adapter_base(ADAPTER)!r}, nhưng MEDGEMMA = {MEDGEMMA}. "
                     "Add Input đúng biến thể MedGemma của adapter (Models -> medgemma -> 4b-it cho adapter VinDr).")
print("ADAPTER BASE", adapter_base(ADAPTER) or "(không rõ)" if ADAPTER else "")
print("MEDGEMMA   ", f"{MEDGEMMA}  (model_type={model_type_of(MEDGEMMA)!r})" if MEDGEMMA
      else "(none attached with a vision tower -> teacher / KD / generator L skipped)")
print("ADAPTER    ", ADAPTER or "(none -> teacher skipped)")
print("GEN_S_MODEL", GEN_S_MODEL or "(none -> generator S skipped; template generator only)")
# RUN_TEACHER=True without the teacher used to print one line and carry on: the
# session then spent hours on stage 1 and ended "successfully" with no KD-R, no
# KD-C, no stage 2 and no Không-KD control. Stop before any training instead.
if globals().get("RUN_TEACHER") and not (MEDGEMMA and ADAPTER):
    raise SystemExit(
        "RUN_TEACHER=True nhưng thiếu " + " và ".join(n for n, v in (("MedGemma", MEDGEMMA), ("adapter VinDr", ADAPTER)) if not v)
        + " -> KD-R/KD-C/giai đoạn 2/baseline sẽ KHÔNG chạy.\n"
        "  MedGemma: Add Input -> Models -> 'medgemma' -> google/medgemma-4b-it (đúng base của adapter VinDr), framework Transformers "
        "(chấp nhận license trên trang model trước).\n"
        "  Adapter: Add Input dataset evidencekd-kaggle-adapter.\n"
        "  Hoặc đặt RUN_TEACHER = False nếu cố ý chạy không có teacher.")
'''

FULL_ANATOMY = r'''
# --- anatomy segmenter (torchxrayvision + PSPNet weights), checked HERE so a
# missing input stops the session before stage 0 spends hours, not after.
TXRV_WEIGHTS_FILE = "pspnet_chestxray_best_model_4.pth"
TXRV_DIR = "/kaggle/working/txrv_weights"

def _txrv_importable():
    return subprocess.run([sys.executable, "-c", "import torchxrayvision"], capture_output=True).returncode == 0

def _txrv_files(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        up = unpack("txrv/")   # evidencekd-kaggle-anatomy.zip when Kaggle did not extract it
        if up:
            hits = sorted(glob.glob(os.path.join(up, "**", pattern), recursive=True))
    return hits

def ensure_txrv():
    """torchxrayvision installed (build_regions runs in a subprocess, so test it
    there) + PSPNet weights in TXRV_DIR. Returns the weights dir, or ""."""
    if not _txrv_importable():
        whl = _txrv_files("torchxrayvision-*.whl")
        if whl:
            # --no-deps: torch, torchvision, scikit-image, pandas, imageio... are in the Kaggle image
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", whl[-1]], check=False)
        elif not OFFLINE:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchxrayvision==1.5.7"], check=False)
        if not _txrv_importable():
            r = subprocess.run([sys.executable, "-c", "import torchxrayvision"], capture_output=True, text=True)
            print("torchxrayvision import failed:\n", r.stderr[-1500:])
            return ""
    w = _txrv_files(TXRV_WEIGHTS_FILE)
    if w:
        os.makedirs(TXRV_DIR, exist_ok=True)
        if not os.path.isfile(os.path.join(TXRV_DIR, TXRV_WEIGHTS_FILE)):
            shutil.copy2(w[0], TXRV_DIR)
        return TXRV_DIR
    if not OFFLINE:
        return os.path.expanduser("~/.torchxrayvision")   # PSPNet downloads its weights itself
    print(f"{TXRV_WEIGHTS_FILE} not attached and no internet")
    return ""

TXRV_WEIGHTS_DIR = ensure_txrv()

print("ANATOMY    ", TXRV_WEIGHTS_DIR or "(none -> torchxrayvision / PSPNet weights missing)")
if not TXRV_WEIGHTS_DIR and REQUIRE_ANATOMY:
    tree()
    raise SystemExit("Thiếu giải phẫu: Add Input dataset `evidencekd-kaggle-anatomy` (wheel torchxrayvision + "
                     "pspnet_chestxray_best_model_4.pth) hoặc bật Internet. Spec chạy QA+Full trên phân đoạn "
                     "phổi/tim thật; muốn chạy fallback cả ảnh thì đặt REQUIRE_ANATOMY = False.")
'''

FULL_CONFIG = r'''
from evidencekd.utils.config import load_config, dump_config
OUT = "/kaggle/working/outputs"; REPORTS = "/kaggle/working/reports"; DERIVED = "/kaggle/working/derived"
CACHE = "/kaggle/working/cache"
for d in (OUT, REPORTS, DERIVED, CACHE):
    os.makedirs(d, exist_ok=True)
# bring back everything a previous session produced (evidencekd-full.zip attached as input)
_restored = []
for sub in ("outputs", "reports", "derived", "cache"):
    for p in glob.glob(f"/kaggle/input/**/evidencekd_full/{sub}", recursive=True):
        shutil.copytree(p, f"/kaggle/working/{sub}", dirs_exist_ok=True); print("restored", p); _restored.append(p)
for p in glob.glob("/kaggle/input/**/detector/detector.pt", recursive=True):
    os.makedirs(os.path.join(OUT, "detector"), exist_ok=True)
    if not os.path.exists(os.path.join(OUT, "detector", "detector.pt")):
        _rep = glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)), "reports", "image_source.json"))
        check_image_source(_rep[0] if _rep else None, f"Detector {p}")
        shutil.copy2(p, os.path.join(OUT, "detector")); print("restored", p)
if _restored:
    check_image_source(os.path.join(REPORTS, "image_source.json"), "Output phiên trước (evidencekd-full)")
record_image_source(REPORTS)

vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
CFG = {}
common = {"dataset_dir": os.path.join(IMAGES_ROOT, "dataset"), "processed_dir": os.path.join(PROCESSED_ROOT, "data", "processed"),
          "output_dir": OUT, "reports_dir": REPORTS, "derived_dir": DERIVED, "cache_dir": CACHE}
for name in ("detector", "decision", "teacher", "generator"):
    cfg = load_config(os.path.join(WORK, "configs", f"{name}.yaml"))
    for k, v in common.items():
        cfg["paths"][k] = v
    if name == "detector":
        cfg["model"]["coco_weights"] = WEIGHTS_PATH
        cfg["train"]["batch_size"] = 8 if vram >= 14 else 4
        cfg["data"]["image_source"] = "all" if n_png >= 10000 else "vqa_train"
    if name == "decision":
        cfg["paths"]["detector_checkpoint"] = os.path.join(OUT, "detector", "detector.pt")
        cfg["paths"]["kd_r_cache"] = os.path.join(CACHE, "kd_r")
        cfg["train"]["batch_size"] = 16 if vram >= 14 else 8
        if globals().get("REGION_SCORE_THRESHOLD") is not None:
            cfg["data"]["region_score_threshold"] = float(REGION_SCORE_THRESHOLD)
    if name == "teacher":
        cfg["model"]["name"] = MEDGEMMA or cfg["model"]["name"]
        cfg["model"]["adapter"] = ADAPTER
        cfg["kd_r"]["subset_fraction"] = KD_R_SUBSET
        cfg["kd_r"]["control_k"] = int(globals().get("KD_R_CONTROL_K", 2))
    if name == "generator":
        cfg["generator_s"]["model"] = GEN_S_MODEL or cfg["generator_s"]["model"]
        cfg["generator_l"]["model"] = MEDGEMMA or cfg["generator_l"]["model"]
    CFG[name] = os.path.join(WORK, "configs", f"kaggle_{name}.yaml")
    dump_config(cfg, CFG[name])
print(CFG)
assert os.path.isfile(os.path.join(common["processed_dir"], "train.jsonl"))

# Kaggle kills a session at 12 h and keeps NOTHING of a run that did not finish,
# so evidencekd-full.zip (the last cell) must always be reached. Every step gets
# the time left before SESSION_LIMIT_MIN - SAVE_RESERVE_MIN; a step that would run
# past it is stopped (all training resumes from its last checkpoint, the KD caches
# from their last row), SKIP_REST is set, and the remaining cells only print why.
SKIP_REST = ""

def minutes_left():
    t0 = globals().get("SESSION_T0") or time.time()
    return globals().get("SESSION_LIMIT_MIN", 690) - (time.time() - t0) / 60

def sh(*args, check=True):
    global SKIP_REST
    cmd = [sys.executable, "-m", *[str(a) for a in args]]
    left = minutes_left() - globals().get("SAVE_RESERVE_MIN", 20)
    if SKIP_REST or left < 1:
        SKIP_REST = SKIP_REST or "hết giờ phiên"
        print("$ (bỏ qua --", SKIP_REST + ")", " ".join(cmd[2:]), flush=True)
        return 124
    print("$", " ".join(cmd), f"   [còn {left:.0f} phút trước khi lưu]", flush=True)
    t0 = time.time()
    try:
        rc = subprocess.run(cmd, timeout=left * 60).returncode
    except subprocess.TimeoutExpired:
        SKIP_REST = "hết giờ phiên"
        print(f"  -> dừng sau {(time.time() - t0) / 60:.1f} min: hết giờ phiên. Phiên sau Add Input "
              "evidencekd-full.zip, bước này chạy tiếp từ checkpoint / dòng cache cuối.", flush=True)
        return 124
    print(f"  -> exit {rc} in {(time.time() - t0) / 60:.1f} min", flush=True)
    if check and rc != 0:
        raise SystemExit(f"step failed: {' '.join(cmd)}")
    return rc
'''

FULL_STAGE0 = r'''
DET = os.path.join(OUT, "detector", "detector.pt")
if os.path.isfile(DET) and not RETRAIN_DETECTOR:
    print("detector.pt present -> stage 0 training skipped")
else:
    sh("evidencekd.preflight", "--config", CFG["detector"])
    sh("evidencekd.models.detector", "train", "--config", CFG["detector"], "--output-dir", os.path.join(OUT, "detector"),
       "--resume", "auto", *(["--epochs", str(DETECTOR_EPOCHS)] if DETECTOR_EPOCHS else []),
       *(["--limit", str(SMOKE)] if SMOKE else []))
for split in ("val", "test"):
    p = os.path.join(OUT, f"detections_{split}.json")
    if not os.path.isfile(p) or RETRAIN_DETECTOR:
        sh("evidencekd.models.detector", "predict", "--config", CFG["detector"], "--checkpoint", DET, "--split", split, "--out", p)
    sh("evidencekd.eval.stage0", "--config", CFG["detector"], "--detections", p, "--split", split, "--out-dir", REPORTS)
'''

FULL_DERIVED = r'''
# --- anatomy: spec §3 "phân vùng phổi/tim có sẵn, đóng băng" -------------------
# TXRV_WEIGHTS_DIR was resolved (and torchxrayvision installed) in the setup cell.
def anatomy_segmented():
    p = os.path.join(DERIVED, "anatomy.json")
    if not os.path.isfile(p):
        return 0
    return sum(1 for v in json.load(open(p, encoding="utf-8")).values() if v.get("source") == "txrv")

seg_before = anatomy_segmented()
if TXRV_WEIGHTS_DIR:
    anat_flag = ["--anatomy-weights-dir", TXRV_WEIGHTS_DIR] + (["--require-anatomy"] if REQUIRE_ANATOMY else [])
else:
    anat_flag = ["--no-anatomy"]
    print("REQUIRE_ANATOMY=False -> fallback anatomy (A_thorax = cả ảnh; không có zone/extent)")
sh("evidencekd.data.build_regions", "--config", CFG["decision"], *anat_flag)
seg_after = anatomy_segmented()
print(f"anatomy: {seg_after} ảnh phân đoạn thật (trước bước này: {seg_before})")
# Labels (side) and facts depend on anatomy. A checkpoint trained on whole-image
# fallback anatomy no longer matches the derived data -> retrain from stage 1.
ANATOMY_UPGRADED = seg_before == 0 and seg_after > 0
if ANATOMY_UPGRADED and os.path.isfile(os.path.join(OUT, "decision", "decision_stage1.pt")) and not RETRAIN_DECISION:
    RETRAIN_DECISION = True
    print("giải phẫu vừa chuyển từ fallback sang phân đoạn thật -> RETRAIN_DECISION = True "
          "(checkpoint cũ học trên nhãn bên/fact cũ)")
# self-test of the whole inference chain with the answer key: must be ~perfect
sh("evidencekd.inference.oracle_decisions", "--config", CFG["decision"], "--split", "val")
sh("evidencekd.inference.pipeline", "--config", CFG["decision"], "--split", "val", "--generator", "template",
   "--decision", os.path.join(OUT, "decision_val_oracle.jsonl"), "--regions", os.path.join(DERIVED, "regions_val_annotation.json"), "--tag", "oracle")
sh("evidencekd.eval.vindr_tables", "--config", CFG["decision"], "--pred", os.path.join(REPORTS, "preds_val_oracle.jsonl"), "--split", "val")
'''

FULL_STAGE1 = r'''
DEC_DIR = os.path.join(OUT, "decision")
S1 = os.path.join(DEC_DIR, "decision_stage1.pt")
if not os.path.isfile(S1) or RETRAIN_DECISION:
    sh("evidencekd.models.decision_branch", "train", "--config", CFG["decision"], "--stage", "1", "--output-dir", DEC_DIR,
       "--resume", "auto", *(["--epochs", str(DECISION_EPOCHS)] if DECISION_EPOCHS else []), *(["--limit", str(SMOKE)] if SMOKE else []))
for split in ("val", "test"):
    sh("evidencekd.models.decision_branch", "predict", "--config", CFG["decision"], "--checkpoint", S1, "--split", split,
       "--out", os.path.join(OUT, f"decision_{split}.jsonl"))
sh("evidencekd.inference.pipeline", "--config", CFG["decision"], "--tune")
'''

FULL_TEACHER = r'''
HAVE_TEACHER = bool(MEDGEMMA and ADAPTER) and RUN_TEACHER
if not HAVE_TEACHER:
    print("teacher skipped (needs MedGemma + the VinDr adapter attached, and RUN_TEACHER=True)")
    if ADAPTER and not MEDGEMMA:
        # the adapter alone means the teacher was meant to run; say why it will not
        print("  the VinDr adapter IS attached but no MedGemma base is. Add Input the MedGemma model"
              " (a config.json carrying a vision_config) -- without it KD-R and KD-C produce nothing"
              " and stage 2 falls back to the stage-1 checkpoint.")
else:
    t_start = time.time()
    TEACHER_INCOMPLETE = []
    def budget_left():
        return (time.time() - t_start) / 60 < TEACHER_BUDGET_MIN and not SKIP_REST

    def run_shards(module, kind):
        """Shards are check=False so one bad sample cannot lose a whole session.
        But when EVERY shard fails the cache stays empty, stage 2 silently
        degrades to stage 1 and the run still exits 0 -- so stop here instead."""
        tried = fails = 0
        for shard in range(KD_SHARDS):
            if not budget_left():
                print(f"{kind}: time budget reached; resume next session")
                TEACHER_INCOMPLETE.append(f"{kind} dừng ở shard {shard}/{KD_SHARDS}"); break
            tried += 1
            rc = sh(module, "--config", CFG["teacher"], "--shard", shard, "--n-shards", KD_SHARDS,
                    *(["--limit", str(SMOKE)] if SMOKE else []), check=False)
            fails += (rc != 0)
        if fails and not any(x.startswith(kind) for x in TEACHER_INCOMPLETE):
            TEACHER_INCOMPLETE.append(f"{kind}: {fails} shard lỗi")
        produced = len(glob.glob(os.path.join(CACHE, kind.lower().replace("-", "_"), "*.jsonl")))
        print(f"{kind}: {tried} shard chay, {fails} fail, {produced} file cache")
        if tried and not produced:
            raise SystemExit(
                f"{kind}: TAT CA {tried} shard deu that bai, cache rong. Doc traceback dau tien o tren -- "
                "neu khong dung lai day thi stage 2 se am tham bo qua va ca phien ket thuc exit 0 nhu the da chay.")
        return produced

    # One sample first. A config or loader mistake kills every shard in the
    # same way, and learning that after 30 identical failures has now cost
    # three teacher stages -- the traceback also ends up buried in the weight
    # loader's progress bars, where it is hard to even find. The row this
    # writes is kept: the real shard 0 resumes past it.
    print("[canary] one KD-R sample before the shard loop", flush=True)
    if sh("evidencekd.teacher.kd_r_targets", "--config", CFG["teacher"],
          "--shard", 0, "--n-shards", KD_SHARDS, "--limit", 1, check=False):
        raise SystemExit("KD-R canary that fails on one sample fails on all 30 shards. "
                         "Doc traceback ngay o tren -- dung chay tiep.")

    run_shards("evidencekd.teacher.kd_r_targets", "KD-R")
    # the gate (calibrated c_n) and the sensitivity check run at the start of
    # stage 2, so a KD-R cache restored from an earlier session goes through them too
    run_shards("evidencekd.teacher.kd_c_targets", "KD-C")
    if TEACHER_INCOMPLETE and not ALLOW_PARTIAL_KD and not SMOKE:
        # Stage 2 on a half-filled cache would distil from half the teacher, and the
        # next session would find decision_stage2.pt and never redo it. Save and stop.
        SKIP_REST = SKIP_REST or ("teacher chưa xong (" + "; ".join(TEACHER_INCOMPLETE) + ")")
        print("!!", SKIP_REST, "-> giai đoạn 2/3, baseline, eval để phiên sau. "
              "Ô cuối vẫn lưu evidencekd-full.zip; phiên sau Add Input file đó, teacher chạy tiếp phần còn lại.")
'''

FULL_STAGE2 = r'''
FINAL_DEC = S1
NOKD_DEC = ""          # the "Không KD" control of Table E, same stage-2 schedule
KDRM_DEC = ""          # stage 2 on the matched-control KD-R target (README "Che vùng có đối chứng")
KD_R_USED = False      # plain occlusion target passed the sensitivity check (or the check is off)
KD_RM_USED = False     # matched-control target passed it
DEC_DIR_NOKD = os.path.join(OUT, "decision_nokd")
DEC_DIR_KDRM = os.path.join(OUT, "decision_kdrm")

# Stage 2 with lambda_kd_r = 0: pointer + faithfulness exactly as in the proposed
# run, only the KD-R term removed -- the comparison Table E needs.
_c = load_config(CFG["decision"]); _c["loss"]["lambda_kd_r"] = 0.0
CFG["decision_nokd"] = os.path.join(WORK, "configs", "kaggle_decision_nokd.yaml"); dump_config(_c, CFG["decision_nokd"])
# Same stage 2, KD-R target = matched-control occlusion (pi_t_matched / weight_matched in the cache)
_c = load_config(CFG["decision"]); _c.setdefault("kd_r", {})["signal"] = "matched"
CFG["decision_kdrm"] = os.path.join(WORK, "configs", "kaggle_decision_kdrm.yaml"); dump_config(_c, CFG["decision_kdrm"])

def stage2(cfg_path, out_dir, suffix):
    ck = os.path.join(out_dir, "decision_stage2.pt")
    os.makedirs(out_dir, exist_ok=True)
    v1 = os.path.join(DEC_DIR, "vocab.json")
    if out_dir != DEC_DIR and os.path.isfile(v1):
        # --init S1 loads with strict=False: a vocab rebuilt here would mis-index S1's
        # question embeddings silently. Same vocab as stage 1, always.
        shutil.copy2(v1, os.path.join(out_dir, "vocab.json"))
    if not os.path.isfile(ck) or RETRAIN_DECISION:
        sh("evidencekd.models.decision_branch", "train", "--config", cfg_path, "--stage", "2", "--output-dir", out_dir,
           "--init", S1, "--resume", "auto", *(["--limit", str(SMOKE)] if SMOKE else []))
    for split in ("val", "test"):
        sh("evidencekd.models.decision_branch", "predict", "--config", cfg_path, "--checkpoint", ck, "--split", split,
           "--out", os.path.join(OUT, f"decision_{split}{suffix}.jsonl"))
    sh("evidencekd.inference.pipeline", "--config", CFG["decision"], "--tune",
       "--decision", os.path.join(OUT, f"decision_val{suffix}.jsonl"),
       "--thresholds", os.path.join(REPORTS, f"thresholds{suffix}.json"))
    return ck

if glob.glob(os.path.join(CACHE, "kd_r", "*.jsonl")):
    # spec §4.4: w_n = 1[teacher đúng]·1[m_n ≥ δ]·c_n with c_n CALIBRATED. Without
    # --temperature the gate fits T on the cache; T and ECE before/after -> kd_r_gate.json
    sh("evidencekd.teacher.kd_r_targets", "--config", CFG["teacher"], "--gate")
    print(open(os.path.join(REPORTS, "kd_r_gate.json")).read())
    # spec §8 "Trước KD-R": the teacher must react to masking the target region and
    # put mass off-target; if not, KD-R leaves the method (no detector-ensemble teacher here)
    # one check per signal; reports/kd_r_sensitivity.json also has control_drop_target,
    # the drop from masking only a same-size control = the mask artifact itself
    sens_rc = sh("evidencekd.teacher.kd_r_targets", "--config", CFG["teacher"], "--sensitivity", check=False)
    KD_R_USED = sens_rc == 0 or not KD_R_REQUIRE_SENSITIVE
    if sens_rc != 0:
        print("!! teacher KHÔNG nhạy với che vùng (spec §8) -> "
              + ("bỏ KD-R che thường" if not KD_R_USED
                 else "KD_R_REQUIRE_SENSITIVE=False: vẫn dùng KD-R, phải ghi rõ khi báo cáo"))
    _sens = json.load(open(os.path.join(REPORTS, "kd_r_sensitivity.json"), encoding="utf-8"))
    if "matched" in _sens:
        rcm = sh("evidencekd.teacher.kd_r_targets", "--config", CFG["teacher"], "--sensitivity", "--signal", "matched", check=False)
        KD_RM_USED = rcm == 0 or not KD_R_REQUIRE_SENSITIVE
        print(f"che có đối chứng: sụt khi che vùng đích {_sens['mean_drop_target']:.3f}, "
              f"sụt khi chỉ che vùng đối chứng {_sens.get('control_drop_target', float('nan')):.3f} "
              f"-> dùng: {KD_RM_USED}")
    else:
        print("cache không có vùng đối chứng (KD_R_CONTROL_K = 0) -> chỉ có KD-R che thường")
    if KD_R_USED:
        FINAL_DEC = stage2(CFG["decision"], DEC_DIR, "")
        if KD_RM_USED:
            KDRM_DEC = stage2(CFG["decision_kdrm"], DEC_DIR_KDRM, "_kdrm")
    elif KD_RM_USED:
        print("chỉ tín hiệu che có đối chứng qua kiểm tra -> hệ thống chính dùng nó")
        FINAL_DEC = stage2(CFG["decision_kdrm"], DEC_DIR, "")
    if KD_R_USED or KD_RM_USED:
        if RUN_NO_KD_CONTROL:
            NOKD_DEC = stage2(CFG["decision_nokd"], DEC_DIR_NOKD, "_nokd")
    else:
        print("!! không tín hiệu KD-R nào qua kiểm tra -> giai đoạn 2 chạy không có KD-R; C1 chỉ còn KD-C")
        FINAL_DEC = stage2(CFG["decision_nokd"], DEC_DIR_NOKD, "")
else:
    print("no KD-R cache -> stage 2 skipped; the stage-1 decision branch is evaluated")
print("decision checkpoint for evaluation:", FINAL_DEC, "| KD-R used:", KD_R_USED, "| KD-R matched used:", KD_RM_USED,
      "| KD-R matched row:", KDRM_DEC or "(none)", "| Không-KD control:", NOKD_DEC or "(none)")
'''

FULL_STAGE3 = r'''
VERIFIER = ""
GEN_S = ""
V_PT = os.path.join(OUT, "verifier", "verifier.pt")
GS_FINAL = os.path.join(OUT, "generator_s", "final")
if os.path.isfile(V_PT) and not RETRAIN_GENERATOR:
    VERIFIER = V_PT; print("verifier.pt da co -> bo qua train")
elif glob.glob(os.path.join(CACHE, "kd_c", "*.jsonl")):
    sh("evidencekd.models.verifier", "train", "--config", CFG["generator"], "--output-dir", os.path.join(OUT, "verifier"), check=False)
    if os.path.isfile(V_PT):
        VERIFIER = V_PT
if os.path.isdir(GS_FINAL) and not RETRAIN_GENERATOR:
    GEN_S = GS_FINAL; print("generator_s/final da co -> bo qua train")
elif GEN_S_MODEL:
    rc = sh("evidencekd.models.generator_s", "train", "--config", CFG["generator"], "--output-dir", os.path.join(OUT, "generator_s"),
            *(["--limit", str(SMOKE)] if SMOKE else []), check=False)
    if rc == 0 and os.path.isdir(GS_FINAL):
        GEN_S = GS_FINAL
print("verifier:", VERIFIER or "rules only", "| generator S:", GEN_S or "not trained (template generator)")
'''

FULL_BASELINES = r'''
# B4 (MedGemma + adapter VinDr) va pretrained (cung base, khong adapter) CHAY TREN
# CHINH SPLIT nay -- de "co cai thien khong" tra loi duoc, thay vi dat canh hang so
# val-659 cua paper. Ton kem: ~959 sinh/tag cho ca hai split, nen co resume.
BASELINES = []
if not RUN_BASELINES:
    print("baselines bi tat (RUN_BASELINES=False)")
elif not MEDGEMMA:
    print("khong co MedGemma -> khong co B4/pretrained; bang so sanh chi con hang so val-659 cua paper")
else:
    BASELINES = ["pretrained"] + (["b4"] if ADAPTER else [])
    if not ADAPTER:
        print("co MedGemma nhung thieu adapter -> chi chay pretrained, KHONG co B4")
    for split in BASELINE_SPLITS:
        for tag in BASELINES:
            sh("evidencekd.eval.medgemma_baseline", "--config", CFG["teacher"], "--split", split, "--tag", tag,
               "--batch-size", BASELINE_BATCH, *(["--limit", str(SMOKE)] if SMOKE else []), check=False)
print("baselines:", BASELINES or "(none)")
'''

FULL_EVAL = r'''
preds = {}
for split in ("val", "test"):
    gens = [("template", [])] + ([("s", ["--generator-dir", GEN_S, "--generator-config", CFG["generator"]])] if GEN_S else [])
    for gen, extra in gens:
        sh("evidencekd.inference.pipeline", "--config", CFG["decision"], "--split", split, "--generator", gen, *extra,
           *(["--verifier", VERIFIER] if VERIFIER else []))
        sh("evidencekd.eval.tables_spec", "--config", CFG["decision"], "--pipeline", os.path.join(OUT, f"pipeline_{split}_{gen}.jsonl"), "--split", split)
        preds.setdefault(split, []).append(os.path.join(REPORTS, f"preds_{split}_{gen}.jsonl"))
    # Table E controls: "Không KD" and KD-R on the matched-control target. Same template
    # generator / verifier as the main row, their own decisions and thresholds.
    for tag, dec in (("nokd", NOKD_DEC), ("kdrm", KDRM_DEC)):
        if not dec:
            continue
        sh("evidencekd.inference.pipeline", "--config", CFG["decision"], "--split", split, "--generator", "template",
           "--decision", os.path.join(OUT, f"decision_{split}_{tag}.jsonl"),
           "--thresholds", os.path.join(REPORTS, f"thresholds_{tag}.json"), "--tag", tag,
           *(["--verifier", VERIFIER] if VERIFIER else []))
        sh("evidencekd.eval.tables_spec", "--config", CFG["decision"], "--pipeline", os.path.join(OUT, f"pipeline_{split}_{tag}.jsonl"), "--split", split)
        preds[split].append(os.path.join(REPORTS, f"preds_{split}_{tag}.jsonl"))
    # B7 (ablation noi bo) va hai baseline MedGemma, deu tren split nay
    for tag in ("b7", "pretrained", "b4"):
        p = os.path.join(REPORTS, f"preds_{split}_{tag}.jsonl")
        if os.path.isfile(p):
            preds[split].append(p)
    sh("evidencekd.eval.vindr_tables", "--config", CFG["decision"], "--pred", *preds[split], "--split", split, check=False)
sh("evidencekd.eval.faithfulness", "--config", CFG["decision"], "--checkpoint", FINAL_DEC,
   "--pipeline", os.path.join(OUT, "pipeline_test_template.jsonl"), "--split", "test", "--limit", "300", check=False)
'''

FULL_TRUST = r'''
# Trustworthy consistency (spec 2026-12-09 §6): the P/X/N/F probe sets, then one
# stage-1 run per ablation row (same step budget, same seed, own thresholds).
# Each row resumes from its last finished step in a later session; a finished row is skipped.
from evidencekd.eval.ablation import VARIANTS
if not os.path.isfile(os.path.join(DERIVED, "trust_test.jsonl")):
    sh("evidencekd.eval.trust", "build", "--config", CFG["decision"])
if RUN_ABLATION:
    deadline = SESSION_T0 + (SESSION_LIMIT_MIN - SAVE_RESERVE_MIN - 1) * 60   # one minute before sh() would cut it
    # KD-R rows (2x2: base/full x plain/matched) only for a signal that passed the sensitivity check
    from evidencekd.eval.ablation import EXTRA, kd_r_signal
    ok = {"occlusion": bool(globals().get("KD_R_USED")), "matched": bool(globals().get("KD_RM_USED"))}
    rows = list(ABLATION_VARIANTS or VARIANTS) + ([n for n in EXTRA if ok[kd_r_signal(n)]] if not ABLATION_VARIANTS else [])
    for name in rows:
        if SKIP_REST:
            break
        rc = sh("evidencekd.eval.ablation", "run", "--config", CFG["decision"], "--variant", name,
                *(["--steps", str(ABLATION_STEPS)] if ABLATION_STEPS else []),
                *(["--limit", str(SMOKE)] if SMOKE else []), "--deadline", str(deadline), check=False)
        if rc == 124:
            SKIP_REST = SKIP_REST or "hết giờ phiên (ablation)"
        elif rc != 0:
            print(f"!! ablation {name} lỗi (exit {rc}) -> bỏ qua dòng này, chạy dòng tiếp")
    sh("evidencekd.eval.ablation", "table", "--config", CFG["decision"], check=False)
    p = os.path.join(REPORTS, "ablation_table.md")
    if os.path.isfile(p):
        print(open(p, encoding="utf-8").read())
else:
    print("RUN_ABLATION = False -> chỉ dựng bộ trust test; bật RUN_ABLATION để chạy bảng ablation")
'''

FULL_SAVE = r'''
stage = "/kaggle/working/evidencekd_full"
shutil.rmtree(stage, ignore_errors=True)
for sub in ("reports", "derived", "cache"):
    if os.path.isdir(f"/kaggle/working/{sub}"):
        shutil.copytree(f"/kaggle/working/{sub}", os.path.join(stage, sub))
os.makedirs(os.path.join(stage, "outputs"), exist_ok=True)
keep = ["detector/detector.pt", "decision/decision_stage1.pt", "decision/decision_stage2.pt", "decision/vocab.json",
        "decision_nokd/decision_stage2.pt", "decision_nokd/vocab.json",
        "decision_kdrm/decision_stage2.pt", "decision_kdrm/vocab.json", "decision_val_kdrm.jsonl", "decision_test_kdrm.jsonl",
        "verifier/verifier.pt", "generator_s/final", "detections_val.json", "detections_test.json",
        "decision_val.jsonl", "decision_test.jsonl", "decision_val_nokd.jsonl", "decision_test_nokd.jsonl"] + [os.path.basename(p) for p in glob.glob(os.path.join(OUT, "pipeline_*.jsonl"))]
for k in keep:
    p = os.path.join(OUT, k)
    if os.path.isdir(p):
        shutil.copytree(p, os.path.join(stage, "outputs", k), dirs_exist_ok=True)
    elif os.path.isfile(p):
        os.makedirs(os.path.dirname(os.path.join(stage, "outputs", k)), exist_ok=True); shutil.copy2(p, os.path.join(stage, "outputs", k))
# ablation rows still in progress keep their checkpoint/decisions so the next session resumes them;
# finished rows live on in reports/ablation (outputs of finished rows are not zipped)
for d in glob.glob(os.path.join(OUT, "ablation", "*")):
    name = os.path.basename(d)
    if os.path.isdir(d) and not os.path.isfile(os.path.join(REPORTS, "ablation", name + ".json")):
        shutil.copytree(d, os.path.join(stage, "outputs", "ablation", name), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("checkpoint-*.pt") if os.path.isfile(os.path.join(d, ".done", "train")) else None)
zip_path = shutil.make_archive("/kaggle/working/evidencekd-full", "zip", "/kaggle/working", "evidencekd_full")
print(f"{os.path.getsize(zip_path) / 2**20:.0f} MB ->", zip_path)
print("Phiên sau: Add Input file này để resume mọi giai đoạn (checkpoint, cache KD, report).")
for p in sorted(glob.glob(os.path.join(REPORTS, "*.json"))):
    print(" ", os.path.basename(p))
'''
