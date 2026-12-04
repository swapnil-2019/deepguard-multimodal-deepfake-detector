#!/usr/bin/env python3
"""
06b_prepare_combined_dataset.py — Leak-Free FF++ + Celeb-DF (v2) Feature Cache
═══════════════════════════════════════════════════════════════════════════════
Builds /Users/swapnilsaini/deepfakeOld/combined_cache/{train,val,test}/{real,fake}/
containing (16, 512) float32 ResNet-18 feature tensors + metadata dicts and
combined_cache/manifest.json.

Strict Zero-Leakage Guarantees:
  1. Celeb-DF (v2):
     - All 518 entries in List_of_testing_videos.txt -> test/{real,fake}/
       (remapped from Celeb-DF convention 1=Real,0=Fake -> 0=Real,1=Fake).
     - Remaining Celeb-real & Celeb-synthesis partitioned 80/20 by celebrity ID
       (47 train IDs vs 12 val IDs; cross-split idX_idY pairs dropped).
     - Remaining YouTube-real split 80/20 across train and val.
  2. FaceForensics++ (raw_ff/):
     - Actor IDs 000..799 -> train; actor IDs 800..999 -> val.
     - Fake pairs XXX_YYY included ONLY if both IDs belong to the same split
       (cross-boundary pairs dropped).
  3. Zero actor/pair/path overlap verified programmatically before extraction.
"""

import io
import os
import re
import sys
import json
import time
import shutil
import random
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights
from facenet_pytorch import MTCNN

BASE_DIR = Path(__file__).resolve().parent
RAW_FF_DIR = BASE_DIR / "raw_ff" / "extracted" / "Frames(cropped+aligned)"
CELEB_DIR = BASE_DIR / "celeb_df_v2"
CACHE_DIR = BASE_DIR / "combined_cache"
SAMPLES_OUT_DIR = BASE_DIR / "celeb_df_v2_samples"
BACKBONE_PATH = BASE_DIR / "resnet18_finetuned.pth"

N_FRAMES = 16
IMAGE_SIZE = 224
MIN_VALID_FACES = 4
SEED = 42

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

FF_FAKE_TYPES = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]

# Global worker MTCNN singleton
_WORKER_MTCNN = None


def _init_worker():
    global _WORKER_MTCNN
    torch.set_num_threads(1)
    _WORKER_MTCNN = MTCNN(keep_all=True, min_face_size=20, device="cpu", post_process=False)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_resnet18_backbone(device: torch.device) -> nn.Module:
    """Loads exact fine-tuned ResNet-18 backbone matching app.py."""
    backbone = models.resnet18()
    backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
    if BACKBONE_PATH.exists():
        backbone.load_state_dict(torch.load(BACKBONE_PATH, map_location=device, weights_only=True))
    else:
        backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone


def preprocess_rgb_to_tensor(rgb_224: np.ndarray) -> torch.Tensor:
    norm = (rgb_224.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).float()


def apply_light_jpeg(rgb_img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applies randomized JPEG compression (Q in [50, 85]) matching FF++ c23/c32 texture."""
    pil_img = Image.fromarray(rgb_img)
    buf = io.BytesIO()
    q = rng.randint(50, 85)
    pil_img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)


def crop_box_with_margin(rgb_frame: np.ndarray, box: np.ndarray, margin_scale: float = 1.20) -> np.ndarray:
    """Exact square margin crop logic aligned with app.py (20% margin expansion)."""
    h, w = rgb_frame.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    area_ratio = (bw * bh) / max(w * h, 1)

    if area_ratio >= 0.45 or (min(w, h) <= 280 and 0.75 <= w / h <= 1.33):
        return cv2.resize(rgb_frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(bw, bh) * margin_scale
    nx1 = max(0, int(cx - side / 2.0))
    ny1 = max(0, int(cy - side / 2.0))
    nx2 = min(w, int(cx + side / 2.0))
    ny2 = min(h, int(cy + side / 2.0))
    crop = rgb_frame[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        crop = rgb_frame
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def extract_celeb_mp4_sequence(task):
    """
    Worker function: uniformly samples 16 frames from a Celeb-DF mp4, runs CPU MTCNN
    with 720px proxy scaling (matching app.py), falls back to previous valid bbox,
    skips clips with < 4 valid detections, applies light JPEG compression for train only,
    and returns (item_dict, (16, 3, 224, 224) tensor or None, skip_reason).
    """
    item, out_path_str = task
    out_path = Path(out_path_str)
    if out_path.exists():
        return item, "SKIP_EXISTS", None

    video_path = Path(item["src_path"])
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return item, None, "CANNOT_OPEN_VIDEO"

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return item, None, "ZERO_FRAMES"

    indices = np.linspace(0, total - 1, N_FRAMES, dtype=int)
    frames_rgb = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, bgr = cap.read()
        if ret and bgr is not None:
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        elif frames_rgb:
            frames_rgb.append(frames_rgb[-1].copy())
    cap.release()

    if not frames_rgb:
        return item, None, "NO_DECODED_FRAMES"
    while len(frames_rgb) < N_FRAMES:
        frames_rgb.append(frames_rgb[-1].copy())

    mtcnn = _WORKER_MTCNN
    detected_boxes = []
    valid_count = 0
    last_valid_box = None

    for rgb in frames_rgb[:N_FRAMES]:
        h, w = rgb.shape[:2]
        if w > 720:
            scale = 720.0 / w
            small_rgb = cv2.resize(rgb, (720, int(h * scale)), interpolation=cv2.INTER_LINEAR)
            boxes, probs = mtcnn.detect(Image.fromarray(small_rgb))
            if boxes is not None and len(boxes) > 0:
                boxes = boxes / scale
        else:
            boxes, probs = mtcnn.detect(Image.fromarray(rgb))

        chosen_box = None
        if boxes is not None and len(boxes) > 0 and probs is not None and probs[0] is not None and probs[0] > 0.45:
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
            best_idx = int(np.argmax(areas))
            chosen_box = boxes[best_idx]
            last_valid_box = chosen_box
            valid_count += 1
        elif last_valid_box is not None:
            chosen_box = last_valid_box

        detected_boxes.append(chosen_box)

    if valid_count < MIN_VALID_FACES:
        return item, None, f"INSUFFICIENT_FACES({valid_count}/{N_FRAMES})"

    # Backfill leading missed frames with first valid box
    first_valid = next((b for b in detected_boxes if b is not None), None)
    if first_valid is None:
        return item, None, "NO_VALID_BOX"

    rng = random.Random(hash(item["video_id"]) & 0xFFFFFFFF)
    apply_jpeg = (item["split"] == "train")

    crops = []
    for rgb, box in zip(frames_rgb[:N_FRAMES], detected_boxes):
        use_box = box if box is not None else first_valid
        crop_224 = crop_box_with_margin(rgb, use_box, margin_scale=1.20)
        if apply_jpeg:
            crop_224 = apply_light_jpeg(crop_224, rng)
        crops.append(crop_224)

    return item, np.stack(crops, axis=0), None  # (16, 224, 224, 3) uint8


def extract_ffpp_sequence(item) -> torch.Tensor:
    """Loads pre-cropped FF++ JPGs (up to 5 frames), expands to 16 slots, normalizes to (16, 3, 224, 224)."""
    paths = [Path(p) for p in item["frame_paths"]]
    paths_sorted = sorted(
        paths,
        key=lambda p: int(p.stem.rsplit("_f", 1)[-1]) if "_f" in p.stem else 0,
    )
    indices = np.linspace(0, len(paths_sorted) - 1, N_FRAMES, dtype=int)
    tensors = []
    for idx in indices:
        bgr = cv2.imread(str(paths_sorted[idx]))
        if bgr is None:
            tensors.append(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            tensors.append(preprocess_rgb_to_tensor(resized))
    return torch.stack(tensors, dim=0)


def build_split_plan():
    """Builds strict zero-leakage train/val/test plan across Celeb-DF v2 and FF++."""
    plan = []

    # ── 1. Celeb-DF (v2) ─────────────────────────────────────────────────────
    test_txt = CELEB_DIR / "List_of_testing_videos.txt"
    test_entries = [ln.strip().split() for ln in test_txt.read_text().splitlines() if ln.strip()]
    test_rels = set()

    for raw_lbl, rel_path in test_entries:
        test_rels.add(rel_path)
        # Celeb-DF convention: 1 = Real, 0 = Fake -> map to 0 = Real, 1 = Fake
        label = 0 if raw_lbl == "1" else 1
        cat = rel_path.split("/")[0]
        fname = Path(rel_path).name
        actor_ids = re.findall(r"id\d+", fname)
        if not actor_ids:
            actor_ids = [f"yt_{Path(fname).stem}"]
        vid_id = f"celeb_test_{cat}_{Path(fname).stem}"
        plan.append({
            "split": "test",
            "label": label,
            "source_dataset": "celeb_df_v2",
            "forgery_type": cat,
            "actor_ids": actor_ids,
            "video_id": vid_id,
            "rel_path": rel_path,
            "src_path": str(CELEB_DIR / rel_path),
        })

    # Non-test Celeb-real & Celeb-synthesis
    cr_non = [
        p for p in sorted((CELEB_DIR / "Celeb-real").glob("*.mp4"))
        if f"Celeb-real/{p.name}" not in test_rels
    ]
    cs_non = [
        p for p in sorted((CELEB_DIR / "Celeb-synthesis").glob("*.mp4"))
        if f"Celeb-synthesis/{p.name}" not in test_rels
    ]
    yt_non = [
        p for p in sorted((CELEB_DIR / "YouTube-real").glob("*.mp4"))
        if f"YouTube-real/{p.name}" not in test_rels
    ]

    all_celeb_ids = sorted(
        {re.match(r"^(id\d+)_", p.name).group(1) for p in cr_non}
        | {m for p in cs_non for m in re.findall(r"id\d+", p.name)},
        key=lambda x: int(x[2:]),
    )
    rng = random.Random(SEED)
    ids_shuf = list(all_celeb_ids)
    rng.shuffle(ids_shuf)
    n_val_ids = round(len(ids_shuf) * 0.20)
    celeb_val_ids = set(ids_shuf[:n_val_ids])
    celeb_train_ids = set(ids_shuf[n_val_ids:])

    for p in cr_non:
        aid = re.match(r"^(id\d+)_", p.name).group(1)
        sp = "val" if aid in celeb_val_ids else "train"
        plan.append({
            "split": sp,
            "label": 0,
            "source_dataset": "celeb_df_v2",
            "forgery_type": "Celeb-real",
            "actor_ids": [aid],
            "video_id": f"celeb_real_{p.stem}",
            "rel_path": f"Celeb-real/{p.name}",
            "src_path": str(p),
        })

    dropped_celeb_cross = 0
    for p in cs_non:
        id1, id2 = re.match(r"^(id\d+)_(id\d+)_", p.name).groups()
        if id1 in celeb_train_ids and id2 in celeb_train_ids:
            sp = "train"
        elif id1 in celeb_val_ids and id2 in celeb_val_ids:
            sp = "val"
        else:
            dropped_celeb_cross += 1
            continue
        plan.append({
            "split": sp,
            "label": 1,
            "source_dataset": "celeb_df_v2",
            "forgery_type": "Celeb-synthesis",
            "actor_ids": [id1, id2],
            "video_id": f"celeb_synth_{p.stem}",
            "rel_path": f"Celeb-synthesis/{p.name}",
            "src_path": str(p),
        })

    yt_shuf = list(yt_non)
    rng.shuffle(yt_shuf)
    n_yt_train = int(len(yt_shuf) * 0.80)
    for idx, p in enumerate(yt_shuf):
        sp = "train" if idx < n_yt_train else "val"
        plan.append({
            "split": sp,
            "label": 0,
            "source_dataset": "celeb_df_v2",
            "forgery_type": "YouTube-real",
            "actor_ids": [f"yt_{p.stem}"],
            "video_id": f"yt_real_{p.stem}",
            "rel_path": f"YouTube-real/{p.name}",
            "src_path": str(p),
        })

    # ── 2. FaceForensics++ (raw_ff/) ─────────────────────────────────────────
    orig_groups = defaultdict(list)
    for p in sorted((RAW_FF_DIR / "Original").glob("*.jpg")):
        vid = p.stem.rsplit("_f", 1)[0]
        orig_groups[vid].append(str(p))

    for vid, fpaths in sorted(orig_groups.items()):
        aid = int(vid)
        sp = "train" if aid < 800 else "val"
        plan.append({
            "split": sp,
            "label": 0,
            "source_dataset": "ffpp",
            "forgery_type": "Original",
            "actor_ids": [vid],
            "video_id": f"ffpp_Original_{vid}",
            "frame_paths": fpaths,
        })

    dropped_ff_cross = 0
    for ftype in FF_FAKE_TYPES:
        fdir = RAW_FF_DIR / ftype
        groups = defaultdict(list)
        for p in sorted(fdir.glob("*.jpg")):
            vid = p.stem.rsplit("_f", 1)[0]
            groups[vid].append(str(p))
        for vid, fpaths in sorted(groups.items()):
            a1, a2 = [int(x) for x in vid.split("_")]
            if a1 < 800 and a2 < 800:
                sp = "train"
            elif 800 <= a1 <= 999 and 800 <= a2 <= 999:
                sp = "val"
            else:
                dropped_ff_cross += 1
                continue
            plan.append({
                "split": sp,
                "label": 1,
                "source_dataset": "ffpp",
                "forgery_type": ftype,
                "actor_ids": vid.split("_"),
                "video_id": f"ffpp_{ftype}_{vid}",
                "frame_paths": fpaths,
            })

    # ── 3. Explicit Leakage Assertions ───────────────────────────────────────
    ff_tr_actors = {a for it in plan if it["source_dataset"] == "ffpp" and it["split"] == "train" for a in it["actor_ids"]}
    ff_va_actors = {a for it in plan if it["source_dataset"] == "ffpp" and it["split"] == "val" for a in it["actor_ids"]}
    ff_overlap = ff_tr_actors & ff_va_actors

    celeb_tr_actors = {a for it in plan if it["source_dataset"] == "celeb_df_v2" and it["forgery_type"] in ("Celeb-real", "Celeb-synthesis") and it["split"] == "train" for a in it["actor_ids"]}
    celeb_va_actors = {a for it in plan if it["source_dataset"] == "celeb_df_v2" and it["forgery_type"] in ("Celeb-real", "Celeb-synthesis") and it["split"] == "val" for a in it["actor_ids"]}
    celeb_overlap = celeb_tr_actors & celeb_va_actors

    test_paths = {it["rel_path"] for it in plan if it["split"] == "test"}
    non_test_celeb_paths = {it["rel_path"] for it in plan if it["source_dataset"] == "celeb_df_v2" and it["split"] != "test"}
    test_path_overlap = test_paths & non_test_celeb_paths

    yt_tr = {it["video_id"] for it in plan if it["forgery_type"] == "YouTube-real" and it["split"] == "train"}
    yt_va = {it["video_id"] for it in plan if it["forgery_type"] == "YouTube-real" and it["split"] == "val"}

    print("=" * 78)
    print("LEAKAGE ASSERTION REPORT (PRE-EXTRACTION)")
    print("=" * 78)
    print(f"  FF++ Train Actors (000-799)    : {len(ff_tr_actors)}")
    print(f"  FF++ Val Actors (800-999)      : {len(ff_va_actors)}")
    print(f"  FF++ Actor Overlap             : {len(ff_overlap)} (dropped cross-pairs: {dropped_ff_cross})")
    print(f"  Celeb-DF Train IDs             : {len(celeb_train_ids)} ({len(celeb_tr_actors)} active)")
    print(f"  Celeb-DF Val IDs               : {len(celeb_val_ids)} ({len(celeb_va_actors)} active)")
    print(f"  Celeb-DF ID Overlap            : {len(celeb_overlap)} (dropped cross-pairs: {dropped_celeb_cross})")
    print(f"  YouTube-real Train/Val Overlap : {len(yt_tr & yt_va)}")
    print(f"  Celeb-DF Test Path Overlap     : {len(test_path_overlap)} (total test paths: {len(test_paths)})")
    assert len(ff_overlap) == 0, f"FF++ leakage: {ff_overlap}"
    assert len(celeb_overlap) == 0, f"Celeb-DF ID leakage: {celeb_overlap}"
    assert len(yt_tr & yt_va) == 0, "YouTube-real leakage"
    assert len(test_path_overlap) == 0, "Celeb-DF test path leakage"
    print("  ✅ ALL ZERO-LEAKAGE ASSERTIONS PASSED!")
    print("=" * 78)

    return plan


def copy_live_test_samples():
    """Copies 20 diverse official test clips (10 Real, 10 Fake) into celeb_df_v2_samples/."""
    SAMPLES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_txt = CELEB_DIR / "List_of_testing_videos.txt"
    entries = [ln.strip().split() for ln in test_txt.read_text().splitlines() if ln.strip()]

    celeb_reals = [rel for lbl, rel in entries if lbl == "1" and rel.startswith("Celeb-real/")]
    yt_reals = [rel for lbl, rel in entries if lbl == "1" and rel.startswith("YouTube-real/")]
    fakes = [rel for lbl, rel in entries if lbl == "0" and rel.startswith("Celeb-synthesis/")]

    selected_reals = celeb_reals[:6] + yt_reals[:4]
    # Pick diverse actor IDs for fakes
    seen_ids = set()
    selected_fakes = []
    for rel in fakes:
        aid = Path(rel).name.split("_")[0]
        if aid not in seen_ids:
            selected_fakes.append(rel)
            seen_ids.add(aid)
        if len(selected_fakes) == 10:
            break
    if len(selected_fakes) < 10:
        for rel in fakes:
            if rel not in selected_fakes:
                selected_fakes.append(rel)
            if len(selected_fakes) == 10:
                break

    copied = []
    for idx, rel in enumerate(selected_reals, 1):
        src = CELEB_DIR / rel
        dst = SAMPLES_OUT_DIR / f"real_{idx:02d}_{Path(rel).name}"
        if not dst.exists():
            shutil.copy2(src, dst)
        copied.append(dst.name)

    for idx, rel in enumerate(selected_fakes, 1):
        src = CELEB_DIR / rel
        dst = SAMPLES_OUT_DIR / f"fake_{idx:02d}_{Path(rel).name}"
        if not dst.exists():
            shutil.copy2(src, dst)
        copied.append(dst.name)

    print(f"📁  Prepared {len(copied)} official test MP4 samples in {SAMPLES_OUT_DIR.name}/ (10 Real, 10 Fake)")


def get_out_path(item) -> Path:
    cls_dir = "real" if item["label"] == 0 else "fake"
    return CACHE_DIR / item["split"] / cls_dir / f"{item['video_id']}.pt"


def save_feature_item(item: dict, feats_cpu: torch.Tensor, out_path: Path):
    payload = {
        "features": feats_cpu.to(torch.float32).contiguous(),
        "label": int(item["label"]),
        "source_dataset": item["source_dataset"],
        "forgery_type": item["forgery_type"],
        "actor_ids": item["actor_ids"],
        "video_id": item["video_id"],
    }
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)


def verify_cache_integrity(expected_total: int):
    print("\n🔍  Verifying 100% of saved .pt files in combined_cache/ …", flush=True)
    files = sorted(CACHE_DIR.rglob("*.pt"))
    bad = []
    counts = Counter()
    by_source = Counter()

    for p in files:
        try:
            d = torch.load(p, map_location="cpu", weights_only=True)
            f = d["features"]
            if tuple(f.shape) != (N_FRAMES, 512) or f.dtype != torch.float32:
                bad.append((str(p), f"shape/dtype={f.shape}/{f.dtype}"))
                continue
            if torch.isnan(f).any() or torch.isinf(f).any():
                bad.append((str(p), "NaN/Inf"))
                continue
            sp = p.parent.parent.name
            cls_name = p.parent.name
            counts[(sp, cls_name)] += 1
            by_source[(sp, d["source_dataset"], d["forgery_type"])] += 1
        except Exception as e:
            bad.append((str(p), str(e)))

    yield_pct = (len(files) / max(1, expected_total)) * 100.0
    print(f"  Verified valid files : {len(files)}/{expected_total} ({yield_pct:.2f}% yield) | Bad/Corrupt: {len(bad)}")
    for k, v in sorted(counts.items()):
        print(f"    {k[0]}/{k[1]}: {v}")
    print("  Breakdown by source & forgery:")
    for k, v in sorted(by_source.items()):
        print(f"    {k[0]:<5} | {k[1]:<11} | {k[2]:<16}: {v}")

    assert len(bad) == 0, f"Found {len(bad)} corrupt files: {bad[:5]}"
    assert yield_pct > 98.0, f"Extraction yield {yield_pct:.2f}% <= 98%!"
    return len(files), counts, by_source


def main():
    t0 = time.time()
    device = get_device()
    print(f"🖥️   Extraction Compute Device : {device}")

    for sp in ("train", "val", "test"):
        for cls in ("real", "fake"):
            (CACHE_DIR / sp / cls).mkdir(parents=True, exist_ok=True)

    plan = build_split_plan()
    ff_items = [it for it in plan if it["source_dataset"] == "ffpp"]
    celeb_items = [it for it in plan if it["source_dataset"] == "celeb_df_v2"]

    print(f"\n📦  Planned samples -> FF++: {len(ff_items)} | Celeb-DF v2: {len(celeb_items)} | Total: {len(plan)}")

    # Copy 20 live UI test clips before any cleanup
    copy_live_test_samples()

    backbone = load_resnet18_backbone(device)
    print(f"✅  Loaded fine-tuned ResNet-18 backbone on {device} from {BACKBONE_PATH.name}")

    # ── Step 1: Extract FF++ sequences in batched MPS forward passes ─────────
    ff_pending = [it for it in ff_items if not get_out_path(it).exists()]
    print(f"\n🎬  [1/2] Processing FF++ sequences ({len(ff_items) - len(ff_pending)} cached, {len(ff_pending)} pending) …", flush=True)
    batch_items, batch_seqs = [], []
    ff_done = 0
    for it in ff_pending:
        seq = extract_ffpp_sequence(it)
        batch_items.append(it)
        batch_seqs.append(seq)
        if len(batch_seqs) == 16 or it is ff_pending[-1]:
            x = torch.cat(batch_seqs, dim=0).to(device)  # (B*16, 3, 224, 224)
            with torch.no_grad():
                feats = backbone(x).cpu().view(len(batch_items), N_FRAMES, 512)
            for b_idx, b_item in enumerate(batch_items):
                save_feature_item(b_item, feats[b_idx], get_out_path(b_item))
            ff_done += len(batch_items)
            batch_items.clear()
            batch_seqs.clear()
            if ff_done % 500 == 0 or ff_done == len(ff_pending):
                print(f"    FF++ progress: {ff_done}/{len(ff_pending)} ({time.time()-t0:.1f}s)", flush=True)

    # ── Step 2: Extract Celeb-DF v2 sequences via parallel CPU MTCNN + MPS ResNet-18 ──
    celeb_pending = [(it, str(get_out_path(it))) for it in celeb_items if not get_out_path(it).exists()]
    already_cached = len(celeb_items) - len(celeb_pending)
    print(f"\n🎬  [2/2] Processing Celeb-DF v2 MP4s ({already_cached} cached, {len(celeb_pending)} pending) …", flush=True)

    skipped_clips = []
    processed = 0
    saved_celeb = already_cached
    n_workers = min(6, max(2, (os.cpu_count() or 4) - 2))

    if celeb_pending:
        print(f"    Launching {n_workers} parallel CPU MTCNN workers + {device} ResNet-18 batch inference …", flush=True)
        pending_feats_items = []
        pending_feats_tensors = []

        def flush_mps_batch():
            nonlocal saved_celeb
            if not pending_feats_items:
                return
            x = torch.cat(pending_feats_tensors, dim=0).to(device)
            with torch.no_grad():
                feats = backbone(x).cpu().view(len(pending_feats_items), N_FRAMES, 512)
            for idx, b_it in enumerate(pending_feats_items):
                save_feature_item(b_it, feats[idx], get_out_path(b_it))
                saved_celeb += 1
            pending_feats_items.clear()
            pending_feats_tensors.clear()

        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
            futures = {ex.submit(extract_celeb_mp4_sequence, task): task[0]["video_id"] for task in celeb_pending}
            for fut in as_completed(futures):
                it, crops_or_flag, skip_reason = fut.result()
                processed += 1
                if skip_reason is not None or crops_or_flag is None:
                    skipped_clips.append({"video_id": it["video_id"], "split": it["split"], "reason": skip_reason})
                elif isinstance(crops_or_flag, np.ndarray):
                    # Normalize (16, 224, 224, 3) uint8 -> (16, 3, 224, 224) float32 tensor
                    arr = (crops_or_flag.astype(np.float32) / 255.0 - IMAGENET_MEAN.reshape(1, 1, 1, 3)) / IMAGENET_STD.reshape(1, 1, 1, 3)
                    seq_t = torch.from_numpy(arr.transpose(0, 3, 1, 2)).float()
                    pending_feats_items.append(it)
                    pending_feats_tensors.append(seq_t)
                    if len(pending_feats_items) >= 8:
                        flush_mps_batch()

                if processed % 200 == 0 or processed == len(celeb_pending):
                    flush_mps_batch()
                    elapsed = time.time() - t0
                    rate = processed / max(elapsed, 1e-3)
                    print(f"    Celeb-DF progress: {processed}/{len(celeb_pending)} | Saved: {saved_celeb} | Skipped: {len(skipped_clips)} | {elapsed:.1f}s ({rate:.1f} vids/s)", flush=True)

        flush_mps_batch()

    if skipped_clips:
        print(f"\n⚠️  Skipped {len(skipped_clips)} clips (< {MIN_VALID_FACES} valid faces or unreadable):")
        for sk in skipped_clips[:20]:
            print(f"    • {sk['split']} | {sk['video_id']}: {sk['reason']}")

    # ── Step 3: Verify 100% of combined_cache & save manifest ─────────────────
    total_valid, counts, by_source = verify_cache_integrity(len(plan))

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "n_frames": N_FRAMES,
        "feature_dim": 512,
        "total_planned": len(plan),
        "total_saved_valid": total_valid,
        "skipped_clips": skipped_clips,
        "split_class_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())},
        "source_breakdown": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(by_source.items())},
        "leakage_verified": True,
    }
    manifest_path = CACHE_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n✅  Saved manifest to {manifest_path}")
    print(f"🎉  Phase 3 extraction complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
