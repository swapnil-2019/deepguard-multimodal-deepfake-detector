#!/usr/bin/env python3
"""
retrain_all_manipulations_v2.py
Comprehensive multi-manipulation training pipeline for DeepGuard:
1. Fine-tunes ResNet-18 (layer2, layer3, layer4) on 16,000 balanced frames across
   ALL 5 FaceForensics++ manipulation types (Deepfakes, FaceSwap, Face2Face,
   FaceShifter, NeuralTextures) and Real sequences with robust webcam/compression augs.
2. Completely clears ff_cache and re-extracts fresh 512-d features for ALL sequences.
3. Trains VideoDeepfakeDetector (BiMamba-BiLSTM) with type-balanced sampling and
   top-k frame suspicion aggregation.
4. Tunes optimal Youden's J threshold tau_V on the validation set.
5. Saves resnet18_finetuned.pth, best_video_detector.pth, and video_config.json.
"""

import os
import sys
import io
import time
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.models as models
from torchvision.models import ResNet18_Weights
import torchvision.transforms as T
import torchvision.transforms.functional as TF

sys.path.insert(0, str(Path(__file__).parent))
from video_detector_module import VideoDeepfakeDetector

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🖥️  Using compute device: {device}")

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ── 1. Refined Augmentation Engine ──────────────────────────────────────────

def apply_robust_augmentations(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Applies realistic low-res / compression / webcam augmentations while preserving
    subtle manipulation cues (e.g. NeuralTextures / Face2Face boundary artifacts):
      - 50% RandomHorizontalFlip
      - 50% Mild Brightness/Contrast/Color jitter (+/- 12%)
      - 35% Downscale face crop (min 120x120) & resize back (webcam softness)
      - 25% Mild Gaussian blur (sigma 0.3-0.7)
      - 25% Additive sensor noise (std 0.008)
      - 40% Random JPEG compression (quality 50-85)
    """
    if random.random() < 0.5:
        img_tensor = TF.hflip(img_tensor)

    if random.random() < 0.5:
        factor = random.uniform(0.88, 1.12)
        img_tensor = torch.clamp(img_tensor * factor, 0.0, 1.0)

    if random.random() < 0.35:
        low_res = random.choice([120, 140, 160, 180])
        img_tensor = TF.resize(img_tensor, [low_res, low_res], interpolation=T.InterpolationMode.BILINEAR, antialias=True)
        img_tensor = TF.resize(img_tensor, [224, 224], interpolation=T.InterpolationMode.BILINEAR, antialias=True)

    if random.random() < 0.25:
        sigma = random.uniform(0.3, 0.7)
        img_tensor = TF.gaussian_blur(img_tensor, kernel_size=[3, 3], sigma=[sigma, sigma])

    if random.random() < 0.25:
        noise = torch.randn_like(img_tensor) * random.uniform(0.005, 0.012)
        img_tensor = torch.clamp(img_tensor + noise, 0.0, 1.0)

    if random.random() < 0.40:
        pil_img = TF.to_pil_image(img_tensor)
        buf = io.BytesIO()
        q = random.randint(50, 85)
        pil_img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img_tensor = TF.to_tensor(Image.open(buf))

    return img_tensor


# ── 2. Multi-Manipulation Frame Dataset ─────────────────────────────────────

class MultiManipulationFrameDataset(Dataset):
    def __init__(self, samples_list, augment: bool = True):
        self.samples = samples_list
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pt_path, frame_idx, label = self.samples[idx]
        seq = torch.load(pt_path, weights_only=True)  # (16, 3, 224, 224)
        frame = seq[frame_idx]

        # Un-normalize to [0, 1]
        img = torch.clamp(frame * IMAGENET_STD + IMAGENET_MEAN, 0.0, 1.0)

        if self.augment:
            img = apply_robust_augmentations(img)

        # Re-normalize for ResNet-18
        norm_img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return norm_img, torch.tensor([label], dtype=torch.float32)


# ── 3. Step 1: Fine-Tune ResNet-18 ──────────────────────────────────────────

def finetune_resnet18(epochs=6, batch_size=64):
    print("\n🔨  [Step 1/3] Fine-tuning ResNet-18 on balanced multi-manipulation frames …")

    fake_by_type = defaultdict(list)
    for p in Path("ff_dataset/train/fake").glob("*.pt"):
        mtype = p.name.split("_")[0]
        fake_by_type[mtype].append(p)

    print("    Available fake sequences by type:")
    for mtype, flist in sorted(fake_by_type.items()):
        print(f"      • {mtype:<16}: {len(flist)} files")

    real_paths = sorted(Path("ff_dataset/train/real").glob("*.pt"))
    print(f"      • Real            : {len(real_paths)} files")

    # Sample 400 sequences per fake type x 4 frames = 1600 frames per type -> 8000 fake frames
    fake_samples = []
    for mtype, flist in fake_by_type.items():
        flist_shuffled = list(flist)
        random.seed(42)
        random.shuffle(flist_shuffled)
        chosen = flist_shuffled[:400]
        for p in chosen:
            for f_idx in [2, 6, 10, 14]:
                fake_samples.append((p, f_idx, 1.0))

    # Real samples: 800 sequences x 10 frames = 8000 real frames
    real_samples = []
    for p in real_paths:
        for f_idx in [0, 1, 3, 5, 7, 9, 11, 13, 14, 15]:
            real_samples.append((p, f_idx, 0.0))

    all_train = real_samples + fake_samples
    random.seed(42)
    random.shuffle(all_train)
    print(f"    Total training frames: {len(all_train)} ({len(real_samples)} Real : {len(fake_samples)} Fake across 5 types)")

    # Validation samples: 100 sequences real x 2 frames = 200 real frames, 40 per fake type x 2 frames = 400 fake frames
    val_fake_by_type = defaultdict(list)
    for p in Path("ff_dataset/val/fake").glob("*.pt"):
        mtype = p.name.split("_")[0]
        val_fake_by_type[mtype].append(p)

    val_samples = []
    val_real_paths = sorted(Path("ff_dataset/val/real").glob("*.pt"))
    for p in val_real_paths[:150]:
        for f_idx in [0, 8]:
            val_samples.append((p, f_idx, 0.0))
    for mtype, flist in val_fake_by_type.items():
        for p in flist[:30]:
            for f_idx in [0, 8]:
                val_samples.append((p, f_idx, 1.0))

    train_ds = MultiManipulationFrameDataset(all_train, augment=True)
    val_ds   = MultiManipulationFrameDataset(val_samples, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Initialize ResNet-18
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

    # Unfreeze layer2, layer3, layer4, and fc
    for name, param in model.named_parameters():
        if "layer2" in name or "layer3" in name or "layer4" in name or "fc" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(512, 1)
    )
    model = model.to(device)

    # Differential learning rates
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "layer2" in n and p.requires_grad], "lr": 3e-5},
        {"params": [p for n, p in model.named_parameters() if "layer3" in n and p.requires_grad], "lr": 6e-5},
        {"params": [p for n, p in model.named_parameters() if ("layer4" in n or "fc" in n) and p.requires_grad], "lr": 1e-4},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    backbone_save_path = Path("resnet18_finetuned.pth")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        scheduler.step()
        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item() * imgs.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_loss /= len(val_ds)
        val_acc = (correct / total) * 100.0
        elapsed = time.time() - t0

        print(f"    Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% ({elapsed:.1f}s)")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), backbone_save_path)

    print(f"✅  ResNet-18 fine-tuning complete! Saved to {backbone_save_path.name}")
    return backbone_save_path


# ── 4. Step 2: Clear and Re-Extract 100% Fresh Features ─────────────────────

def extract_all_features(backbone_weights: Path):
    print("\n📦  [Step 2/3] Re-extracting 100% fresh 512-d features into ff_cache …")
    
    # Clean old cache to eliminate stale features
    ff_cache = Path("ff_cache")
    if ff_cache.exists():
        shutil.rmtree(ff_cache)
        print("    Cleared stale ff_cache directory.")
    
    backbone = models.resnet18()
    backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
    backbone.load_state_dict(torch.load(backbone_weights, map_location=device, weights_only=True))
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    splits = ["train", "val"]
    for sp in splits:
        # 1. Real sequences
        src_real = Path(f"ff_dataset/{sp}/real")
        dst_real = Path(f"ff_cache/{sp}/real")
        dst_real.mkdir(parents=True, exist_ok=True)
        r_files = sorted(src_real.glob("*.pt"))
        print(f"    Extracting {sp}/real ({len(r_files)} files) …", end="", flush=True)
        t0 = time.time()
        with torch.no_grad():
            for pt_file in r_files:
                seq = torch.load(pt_file, weights_only=True).to(device)
                feats = backbone(seq)  # (16, 512)
                torch.save(feats.cpu(), dst_real / pt_file.name)
        print(f" done in {time.time()-t0:.1f}s ✓")

        # 2. Fake sequences (ALL files across all 5 types)
        src_fake = Path(f"ff_dataset/{sp}/fake")
        dst_fake = Path(f"ff_cache/{sp}/fake")
        dst_fake.mkdir(parents=True, exist_ok=True)
        f_files = sorted(src_fake.glob("*.pt"))
        print(f"    Extracting {sp}/fake ({len(f_files)} files across all 5 types) …", end="", flush=True)
        t0 = time.time()
        with torch.no_grad():
            for pt_file in f_files:
                seq = torch.load(pt_file, weights_only=True).to(device)
                feats = backbone(seq)
                torch.save(feats.cpu(), dst_fake / pt_file.name)
        print(f" done in {time.time()-t0:.1f}s ✓")

    print("✅  All fresh features extracted successfully!")


# ── 5. Step 3: Train VideoDeepfakeDetector with Balanced Sampler ────────────

class BalancedFeatureDataset(Dataset):
    def __init__(self, split: str, augment: bool = False):
        self.samples = []
        self.type_counts = defaultdict(int)
        
        # Real
        d_real = Path(f"ff_cache/{split}/real")
        for p in sorted(d_real.glob("*.pt")):
            self.samples.append((p, 0.0, "Real"))
            self.type_counts["Real"] += 1
            
        # Fake
        d_fake = Path(f"ff_cache/{split}/fake")
        for p in sorted(d_fake.glob("*.pt")):
            mtype = p.name.split("_")[0]
            self.samples.append((p, 1.0, mtype))
            self.type_counts[mtype] += 1
            
        self.augment = augment
        print(f"  [{split}] Loaded {len(self.samples)} sequences: {dict(self.type_counts)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, label, _ = self.samples[idx]
        feat = torch.load(p, weights_only=True)  # (16, 512)

        if self.augment:
            if random.random() < 0.5:
                noise = torch.randn_like(feat) * random.uniform(0.008, 0.018)
                feat = feat + noise
            if random.random() < 0.3:
                shift = random.choice([-1, 1])
                feat = torch.roll(feat, shifts=shift, dims=0)

        return feat, torch.tensor([label], dtype=torch.float32)

    def get_balanced_sampler(self):
        """Weights Real as 50% and divides the other 50% equally among the 5 fake types."""
        num_reals = self.type_counts["Real"]
        num_fake_types = len(self.type_counts) - 1
        
        weights = []
        for _, label, mtype in self.samples:
            if label == 0.0:
                # Real gets 0.50 of total probability mass
                w = 0.50 / max(num_reals, 1)
            else:
                # Each fake type gets (0.50 / 5) = 0.10 of total probability mass
                type_count = self.type_counts[mtype]
                w = (0.50 / num_fake_types) / max(type_count, 1)
            weights.append(w)
            
        return WeightedRandomSampler(weights, num_samples=len(self.samples), replacement=True)


def train_video_detector(epochs=15, batch_size=32):
    print("\n🏋️  [Step 3/3] Training VideoDeepfakeDetector (BiMamba-BiLSTM) on balanced multi-type sequences …")

    train_ds = BalancedFeatureDataset("train", augment=True)
    val_ds   = BalancedFeatureDataset("val", augment=False)

    sampler = train_ds.get_balanced_sampler()
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = VideoDeepfakeDetector().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_score = 0.0
    best_threshold = 0.45
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            video_prob, frame_probs = model.forward_with_frames(feats)
            loss_seq = criterion(video_prob, labels)
            target_frames = labels.expand(-1, 32)
            loss_frames = criterion(frame_probs, target_frames)
            
            # Loss combining sequence prob and frame probs
            loss = 0.60 * loss_seq + 0.40 * loss_frames
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        scheduler.step()
        train_loss = total_loss / len(train_ds)

        # Validation evaluation with Top-8 Frame Aggregation
        model.eval()
        val_agg_scores = []
        val_labels = []
        with torch.no_grad():
            for feats, labels in val_loader:
                feats = feats.to(device)
                v_prob, f_probs = model.forward_with_frames(feats)
                # Composite score: 0.60 * sequence + 0.40 * top_8_frames
                top8_mean = torch.topk(f_probs, k=8, dim=1).values.mean(dim=1, keepdim=True)
                composite_score = 0.60 * v_prob + 0.40 * top8_mean
                val_agg_scores.extend(composite_score.cpu().numpy().flatten())
                val_labels.extend(labels.numpy().flatten())

        val_agg_scores = np.array(val_agg_scores)
        val_labels = np.array(val_labels)

        # Youden's J search: max (TPR - FPR) with FAR <= 15%
        best_j = -1.0
        opt_thr = 0.45
        opt_acc = 0.0
        opt_far = 0.0
        opt_tpr = 0.0

        for thr in np.linspace(0.25, 0.70, 46):
            preds = (val_agg_scores >= thr).astype(int)
            TP = np.sum((preds == 1) & (val_labels == 1))
            FP = np.sum((preds == 1) & (val_labels == 0))
            TN = np.sum((preds == 0) & (val_labels == 0))
            FN = np.sum((preds == 0) & (val_labels == 1))

            tpr = TP / max(TP + FN, 1)
            fpr = FP / max(FP + TN, 1)
            acc = (TP + TN) / len(val_labels) * 100.0
            far = fpr * 100.0
            j = tpr - fpr

            if far <= 15.0 and j > best_j:
                best_j = j
                opt_thr = thr
                opt_acc = acc
                opt_far = far
                opt_tpr = tpr * 100.0

        print(f"    Epoch {epoch:2d}/{epochs:2d} | TrLoss: {train_loss:.4f} | Opt Thr: {opt_thr:.2f} | Val Acc: {opt_acc:.1f}% | Recall: {opt_tpr:.1f}% | FAR: {opt_far:.1f}%")

        if opt_acc >= best_score:
            best_score = opt_acc
            best_threshold = opt_thr
            best_metrics = {"val_accuracy": opt_acc, "real_far": opt_far, "recall": opt_tpr, "threshold": opt_thr}
            torch.save(model.state_dict(), "best_video_detector.pth")

    print(f"\n✅  Saved best_video_detector.pth (Val Acc: {best_score:.1f}%, Real-FAR: {best_metrics.get('real_far', 0):.1f}%, Threshold: {best_threshold:.2f})")

    config = {
        "visual_threshold": round(float(best_threshold), 3),
        "val_accuracy": round(float(best_score), 2),
        "real_far": round(float(best_metrics.get("real_far", 0)), 2),
        "recall": round(float(best_metrics.get("recall", 0)), 2),
        "top_k_frames": 8,
        "alpha_seq": 0.60,
        "alpha_topk": 0.40,
        "backbone": "resnet18_finetuned.pth",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open("video_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("✅  Saved visual config to video_config.json")


def main():
    t_start = time.time()
    backbone_weights = finetune_resnet18(epochs=6, batch_size=64)
    extract_all_features(backbone_weights)
    train_video_detector(epochs=15, batch_size=32)
    print(f"\n🚀 Total training & extraction completed in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
