"""
06_prepare_ff_dataset.py — FaceForensics++ Dataset Organizer
Reads the downloaded Kaggle dataset:
  raw_ff/faceforensics-c32-frames-cropped-aligned.zip (auto-unzipped)
  Structure inside zip:
    Frames(cropped+aligned)/Original/   ← real face frames
    Frames(cropped+aligned)/Deepfakes/  ← fake (Deepfakes manipulation)
    Frames(cropped+aligned)/Face2Face/  ← fake
    Frames(cropped+aligned)/FaceSwap/   ← fake
    Frames(cropped+aligned)/NeuralTextures/ ← fake
    Frames(cropped+aligned)/FaceShifter/   ← fake

Groups frames by video ID (e.g. 000_003_f0..f4 → video "000_003"),
builds 16-frame sequences per video, splits into train/val (80/20),
and saves them as .pt tensors in:
  ff_dataset/train/real/*.pt   shape (16, 3, 224, 224)
  ff_dataset/train/fake/*.pt
  ff_dataset/val/real/*.pt
  ff_dataset/val/fake/*.pt

Run after download completes:
    .venv/bin/python 06_prepare_ff_dataset.py
"""

import os
import glob
import zipfile
import shutil
import random
import numpy as np
import cv2
import torch
from pathlib import Path
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
RAW_DIR      = Path("raw_ff")
ZIP_PATH     = RAW_DIR / "faceforensics-c32-frames-cropped-aligned.zip"
EXTRACT_DIR  = RAW_DIR / "extracted"
OUT_DIR      = Path("ff_dataset")
IMAGE_SIZE   = 224
N_FRAMES     = 16
VAL_RATIO    = 0.20
SEED         = 42
# Use ALL fake types for maximum diversity
FAKE_TYPES   = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
REAL_TYPE    = "Original"
# Cap per manipulation type to keep dataset balanced
MAX_PER_TYPE = 300   # videos per fake type (adjust if disk space is tight)

random.seed(SEED)
np.random.seed(SEED)


def normalize_frame(bgr: np.ndarray, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Resize + ImageNet normalize to (3, H, W) float32."""
    rgb     = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    t       = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    mean    = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std     = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t - mean) / std


def group_frames_by_video(folder: Path) -> dict[str, list[Path]]:
    """Groups frame files by their video ID prefix (e.g. '000_003')."""
    jpgs   = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
    groups = defaultdict(list)
    for p in jpgs:
        # filename like: 000_003_f4.jpg → vid_id = "000_003"
        parts  = p.stem.rsplit("_f", 1)
        vid_id = parts[0] if len(parts) == 2 else p.stem
        groups[vid_id].append(p)
    return dict(groups)


def build_sequence(frame_paths: list[Path]) -> torch.Tensor:
    """Pick N_FRAMES evenly spaced from sorted frame list → (N, 3, 224, 224)."""
    sorted_paths = sorted(frame_paths,
                          key=lambda p: int(p.stem.rsplit("_f", 1)[-1])
                          if "_f" in p.stem else 0)
    indices = np.linspace(0, len(sorted_paths) - 1, N_FRAMES, dtype=int)
    tensors = []
    for idx in indices:
        bgr = cv2.imread(str(sorted_paths[idx]))
        if bgr is None:
            tensors.append(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))
        else:
            tensors.append(normalize_frame(bgr))
    return torch.stack(tensors, dim=0)   # (16, 3, 224, 224)


def save_split(video_groups: dict, label: str, split: str, out_root: Path, limit: int = None):
    """Build + save .pt sequence tensors for one label/split."""
    out_dir = out_root / split / label
    out_dir.mkdir(parents=True, exist_ok=True)

    items = list(video_groups.items())
    if limit:
        items = items[:limit]

    saved = 0
    for vid_id, paths in items:
        seq = build_sequence(paths)
        torch.save(seq, out_dir / f"{vid_id}.pt")
        saved += 1
    return saved


def main():
    # ── Unzip if needed ───────────────────────────────────────────────────────
    if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"📦  Unzipping {ZIP_PATH.name} …")
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(EXTRACT_DIR)
        print("    Done.\n")
    else:
        print(f"📦  Already extracted → {EXTRACT_DIR}\n")

    # Find the frames root (handle nested dirs)
    frames_root = None
    for candidate in EXTRACT_DIR.rglob("Original"):
        if candidate.is_dir():
            frames_root = candidate.parent
            break
    if frames_root is None:
        raise FileNotFoundError("Could not find 'Original' folder inside extracted zip.")
    print(f"📂  Frames root: {frames_root}\n")

    # ── Clear old ff_dataset ──────────────────────────────────────────────────
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    summary = []

    # ── Real videos ──────────────────────────────────────────────────────────
    real_dir = frames_root / REAL_TYPE
    if not real_dir.exists():
        raise FileNotFoundError(f"Real folder not found: {real_dir}")
    real_groups = group_frames_by_video(real_dir)
    all_real    = list(real_groups.keys())
    random.shuffle(all_real)
    n_val_real  = max(1, int(len(all_real) * VAL_RATIO))
    val_real    = set(all_real[:n_val_real])

    for split in ["train", "val"]:
        subset = {k: real_groups[k] for k in all_real
                  if (k in val_real) == (split == "val")}
        n = save_split(subset, "real", split, OUT_DIR)
        summary.append((split, "real", n))
        print(f"  ✅  {split}/real : {n} sequences saved")

    # ── Fake videos (all manipulation types) ─────────────────────────────────
    all_fake_groups = {}
    for ftype in FAKE_TYPES:
        fake_dir = frames_root / ftype
        if not fake_dir.exists():
            print(f"  ⚠️   {ftype} folder not found, skipping.")
            continue
        groups = group_frames_by_video(fake_dir)
        # Prefix vid_id with type to avoid collisions
        for vid_id, paths in groups.items():
            all_fake_groups[f"{ftype}_{vid_id}"] = paths

    all_fake   = list(all_fake_groups.keys())
    random.shuffle(all_fake)
    n_val_fake = max(1, int(len(all_fake) * VAL_RATIO))
    val_fake   = set(all_fake[:n_val_fake])

    for split in ["train", "val"]:
        subset = {k: all_fake_groups[k] for k in all_fake
                  if (k in val_fake) == (split == "val")}
        n = save_split(subset, "fake", split, OUT_DIR)
        summary.append((split, "fake", n))
        print(f"  ✅  {split}/fake : {n} sequences saved")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'Split':<8} {'Label':<6} {'Sequences'}")
    print("─" * 28)
    for split, label, n in summary:
        print(f"{split:<8} {label:<6} {n}")
    print("─" * 28)
    total = sum(r[2] for r in summary)
    print(f"{'':8} {'TOTAL':<6} {total}")
    print(f"\n✅  ff_dataset/ ready for 07_train_ff.py")


if __name__ == "__main__":
    main()
