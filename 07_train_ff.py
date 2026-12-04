#!/usr/bin/env python3
"""
07_train_ff.py — 30-Epoch Visual BiMamba-BiLSTM Detector with Webcam & Codec Robustness
═══════════════════════════════════════════════════════════════════════════════════════
Implements comprehensive 30-epoch training of VideoDeepfakeDetector (Mamba S6 + BiLSTM +
Temporal Change Analyzer) on balanced multi-manipulation features (Deepfakes, FaceSwap,
Face2Face, FaceShifter, NeuralTextures, and Real):
  1. Codec & Indoor Webcam Feature Augmentations (Gaussian noise, feature dropout, jitter)
  2. Balanced Type Sampling (Real: 50%, 5 Fake Types: 10% each)
  3. Top-8 Suspicious Frame Attention Aggregation (0.60 * seq + 0.40 * top8_mean)
  4. Label Smoothing (0.05) with AdamW + CosineAnnealingLR(T_max=30)
  5. Optimal Youden's J Threshold Calibration -> video_threshold.json & video_config.json
"""

import os
import sys
import time
import json
import random
from pathlib import Path
from collections import defaultdict
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ── Device & Reproducibility ─────────────────────────────────────────────────
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🖥️  Visual Training Device: {device}")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

FF_CACHE     = Path("ff_cache")
MODEL_SAVE   = Path("best_video_detector.pth")
THRESH_SAVE  = Path("video_threshold.json")
CONFIG_SAVE  = Path("video_config.json")

BATCH_SIZE   = 64
EPOCHS       = 30
LR           = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.05

sys.path.insert(0, str(Path(__file__).parent))
from video_detector_module import VideoDeepfakeDetector


# ── Balanced Dataset with Codec & Webcam Noise Augmentation ──────────────────

class BalancedRobustFFDataset(Dataset):
    def __init__(self, split: str, augment: bool = False):
        self.augment = augment
        self.samples = []
        self.type_counts = defaultdict(int)

        # Real
        d_real = FF_CACHE / split / "real"
        if d_real.exists():
            for p in sorted(d_real.glob("*.pt")):
                self.samples.append((p, 0.0, "Real"))
                self.type_counts["Real"] += 1

        # Fake across all 5 types
        d_fake = FF_CACHE / split / "fake"
        if d_fake.exists():
            for p in sorted(d_fake.glob("*.pt")):
                mtype = p.name.split("_")[0]
                self.samples.append((p, 1.0, mtype))
                self.type_counts[mtype] += 1

        print(f"  [{split}] Preloading {len(self.samples)} cached sequences into RAM: {dict(self.type_counts)} …", end="", flush=True)
        t0 = time.time()
        self.feats = []
        self.labels = []
        self.types = []
        for p, l, mtype in self.samples:
            feat = torch.load(p, weights_only=True)  # (16, 512)
            self.feats.append(feat)
            self.labels.append(l)
            self.types.append(mtype)
        print(f" done in {time.time()-t0:.1f}s ✓")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feat = self.feats[idx].clone()
        label = self.labels[idx]

        if self.augment:
            # 1. Webcam sensor noise simulation
            if random.random() < 0.60:
                noise = torch.randn_like(feat) * random.uniform(0.008, 0.025)
                feat = feat + noise

            # 2. Block compression / codec artifact simulation (feature dropout)
            if random.random() < 0.40:
                mask = (torch.rand_like(feat) > 0.08).float()
                feat = feat * mask

            # 3. Inter-frame temporal jitter / micro-drift
            if random.random() < 0.35:
                shift = random.choice([-1, 1])
                feat = torch.roll(feat, shifts=shift, dims=0)

            # 4. Global lighting / contrast scale jitter
            if random.random() < 0.50:
                scale = random.uniform(0.90, 1.10)
                feat = feat * scale

        return feat, torch.tensor([label], dtype=torch.float32)

    def get_balanced_sampler(self, num_samples=2400):
        """Weights Real at 50% and divides the other 50% equally among the 5 fake types."""
        num_reals = self.type_counts["Real"]
        num_fake_types = max(1, len(self.type_counts) - 1)

        weights = []
        for _, label, mtype in self.samples:
            if label == 0.0:
                w = 0.50 / max(num_reals, 1)
            else:
                type_count = self.type_counts[mtype]
                w = (0.50 / num_fake_types) / max(type_count, 1)
            weights.append(w)

        return WeightedRandomSampler(weights, num_samples=num_samples, replacement=True)


# ── Training Routine ─────────────────────────────────────────────────────────

def train_video_model():
    print("\n📦  Loading FaceForensics++ multi-manipulation features from ff_cache/ …")
    train_ds = BalancedRobustFFDataset("train", augment=True)
    val_ds   = BalancedRobustFFDataset("val", augment=False)

    sampler = train_ds.get_balanced_sampler(num_samples=2400)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,   num_workers=0)

    print(f"\n🏋️   Training 32-Frame Visual BiMamba-BiLSTM for {EPOCHS} epochs …")
    model = VideoDeepfakeDetector().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_val_score = 0.0

    print(f"{'Epoch':>5}  {'TrLoss':>7}  {'ValLoss':>7}  {'ValAcc(0.5)':>12}  {'OptThr':>8}  {'OptAcc':>8}  {'Time':>5}")
    print("─" * 62)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        # Train
        model.train()
        tr_loss = 0.0
        tr_total = 0
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            smooth_labels = labels * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH

            optimizer.zero_grad()
            video_prob, frame_probs = model.forward_with_frames(feats)

            loss_seq = criterion(video_prob, smooth_labels)
            target_frames = smooth_labels.expand(-1, 32)
            loss_frames = criterion(frame_probs, target_frames)
            loss = 0.60 * loss_seq + 0.40 * loss_frames

            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * len(labels)
            tr_total += len(labels)

        scheduler.step()
        tr_loss /= max(1, tr_total)

        # Validation with Top-8 Frame Suspicion Aggregation
        model.eval()
        val_loss = 0.0
        val_total = 0
        val_scores = []
        val_labels = []

        with torch.no_grad():
            for feats, labels in val_loader:
                feats = feats.to(device)
                v_prob, f_probs = model.forward_with_frames(feats)

                loss_v = criterion(v_prob, labels.to(device))
                val_loss += loss_v.item() * len(labels)
                val_total += len(labels)

                # Composite score: 0.60 * seq + 0.40 * top_8_frames
                top8_mean = torch.topk(f_probs, k=8, dim=1).values.mean(dim=1, keepdim=True)
                composite = 0.60 * v_prob + 0.40 * top8_mean
                val_scores.extend(composite.cpu().numpy().flatten())
                val_labels.extend(labels.numpy().flatten())

        val_loss /= max(1, val_total)
        val_scores = np.array(val_scores)
        val_labels = np.array(val_labels)

        acc_050 = ((val_scores >= 0.50).astype(int) == val_labels.astype(int)).mean() * 100.0

        # Quick optimal threshold search on val
        best_j = -999.0
        opt_thr = 0.50
        opt_acc = 0.0
        for thr in np.linspace(0.30, 0.85, 56):
            preds = (val_scores >= thr).astype(int)
            TP = np.sum((preds == 1) & (val_labels == 1))
            FP = np.sum((preds == 1) & (val_labels == 0))
            TN = np.sum((preds == 0) & (val_labels == 0))
            FN = np.sum((preds == 0) & (val_labels == 1))
            tpr = TP / max(TP + FN, 1)
            fpr = FP / max(FP + TN, 1)
            acc = (TP + TN) / len(val_labels) * 100.0
            j = tpr - fpr
            if j > best_j:
                best_j = j
                opt_thr = thr
                opt_acc = acc

        elapsed = time.time() - t0
        is_best = opt_acc >= best_val_score
        marker = " ★" if is_best else ""
        if is_best:
            best_val_score = opt_acc
            torch.save(model.state_dict(), MODEL_SAVE)

        print(f"{epoch:5d}  {tr_loss:7.4f}  {val_loss:7.4f}  {acc_050:11.1f}%  {opt_thr:8.3f}  {opt_acc:7.1f}%  {elapsed:4.0f}s{marker}")

    # ── Final Calibration on Best Checkpoint ─────────────────────────────────
    print(f"\n🎯  Calibrating Optimal Decision Threshold tau_V on Best Model …")
    model.load_state_dict(torch.load(MODEL_SAVE, map_location=device, weights_only=True))
    model.eval()

    val_scores = []
    val_labels = []
    val_types = []

    with torch.no_grad():
        for i in range(len(val_ds)):
            feat, label = val_ds[i]
            feat = feat.unsqueeze(0).to(device)
            v_prob, f_probs = model.forward_with_frames(feat)
            top8_mean = torch.topk(f_probs, k=8, dim=1).values.mean(dim=1).item()
            score = 0.60 * v_prob.item() + 0.40 * top8_mean
            val_scores.append(score)
            val_labels.append(int(label.item()))
            val_types.append(val_ds.types[i])

    val_scores = np.array(val_scores)
    val_labels = np.array(val_labels)
    val_types  = np.array(val_types)

    best_j = -999.0
    final_thr = 0.50
    final_acc = 0.0
    final_far = 0.0
    final_tpr = 0.0

    for thr in np.linspace(0.20, 0.85, 66):
        preds = (val_scores >= thr).astype(int)
        TP = np.sum((preds == 1) & (val_labels == 1))
        FP = np.sum((preds == 1) & (val_labels == 0))
        TN = np.sum((preds == 0) & (val_labels == 0))
        FN = np.sum((preds == 0) & (val_labels == 1))
        tpr = TP / max(TP + FN, 1)
        fpr = FP / max(FP + TN, 1)
        acc = (TP + TN) / len(val_labels) * 100.0
        far = fpr * 100.0
        j = tpr - fpr
        if j > best_j:
            best_j = j
            final_thr = thr
            final_acc = acc
            final_far = far
            final_tpr = tpr * 100.0

    print(f"   Optimal Youden Threshold tau_V : {final_thr:.3f}")
    print(f"   Validation Accuracy           : {final_acc:.2f}%")
    print(f"   Fake Recall (TPR)             : {final_tpr:.2f}%")
    print(f"   Real False-Alarm Rate (FAR)   : {final_far:.2f}%")

    # Per-type breakdown
    print(f"\n📊  Per-Type Breakdown at tau_V = {final_thr:.3f}:")
    preds_opt = (val_scores >= final_thr).astype(int)
    for t in ["Real", "Deepfakes", "FaceSwap", "Face2Face", "FaceShifter", "NeuralTextures"]:
        idx = (val_types == t)
        if idx.sum() > 0:
            expected = 0 if t == "Real" else 1
            acc_t = (preds_opt[idx] == expected).mean() * 100.0
            mean_sc = val_scores[idx].mean()
            print(f"   • {t:<16}: Acc={acc_t:5.1f}% | Mean Score={mean_sc:.4f} (N={idx.sum()})")

    # Save to both video_threshold.json and video_config.json
    out_dict = {
        "visual_threshold": round(float(final_thr), 3),
        "val_accuracy": round(float(final_acc), 2),
        "real_far": round(float(final_far), 2),
        "recall": round(float(final_tpr), 2),
        "top_k_frames": 8,
        "alpha_seq": 0.60,
        "alpha_topk": 0.40,
        "epochs": EPOCHS,
        "backbone": "resnet18_finetuned.pth",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(THRESH_SAVE, "w") as f:
        json.dump(out_dict, f, indent=2)
    with open(CONFIG_SAVE, "w") as f:
        json.dump(out_dict, f, indent=2)

    print(f"✅  Saved {MODEL_SAVE.name}, {THRESH_SAVE.name}, and {CONFIG_SAVE.name} successfully!")


if __name__ == "__main__":
    train_video_model()
