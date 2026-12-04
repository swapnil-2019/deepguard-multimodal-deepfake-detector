#!/usr/bin/env python3
"""
retrain_multimodal_fusion.py — 25-Epoch Multimodal Mamba Fusion Engine Training
═══════════════════════════════════════════════════════════════════════════════
Ultra-fast calibration using pre-extracted frozen unimodal representations:
  - VideoDeepfakeDetector (best_video_detector.pth)
  - AudioDeepfakeDetector (best_audio_detector.pth)
Saves:
  - best_multimodal_mamba.pth
  - synopsis_metrics.json (Updated multimodal benchmark metrics)
"""

import os
import sys
import time
import json
import random
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from mamba_core import BiMambaBlock
import video_detector_module as _vdm

import importlib.util as _ilu
_spec_audio = _ilu.spec_from_file_location("audio_detector", str(BASE_DIR / "10_audio_detector.py"))
_amod = _ilu.module_from_spec(_spec_audio)
_spec_audio.loader.exec_module(_amod)

_spec_mm = _ilu.spec_from_file_location("multimodal_detector", str(BASE_DIR / "12_multimodal_detector.py"))
_mmod = _ilu.module_from_spec(_spec_mm)
_spec_mm.loader.exec_module(_mmod)

VideoDeepfakeDetector = _vdm.VideoDeepfakeDetector
AudioDeepfakeDetector = _amod.AudioDeepfakeDetector
MultimodalMambaFusion = _mmod.MultimodalMambaFusion

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🖥️  Multimodal Training Device: {device}")

FF_CACHE     = BASE_DIR / "ff_cache"
AUDIO_CACHE  = BASE_DIR / "audio_cache"
OUTPUT_JSON  = BASE_DIR / "synopsis_metrics.json"
MODEL_SAVE   = BASE_DIR / "best_multimodal_mamba.pth"
V_THRESH_JSON= BASE_DIR / "video_threshold.json"
A_THRESH_JSON= BASE_DIR / "audio_threshold.json"

VISUAL_THR = 0.82
if V_THRESH_JSON.exists():
    try:
        with open(V_THRESH_JSON) as f:
            VISUAL_THR = float(json.load(f).get("visual_threshold", 0.82))
    except Exception:
        pass

AUDIO_THR = 0.50
if A_THRESH_JSON.exists():
    try:
        with open(A_THRESH_JSON) as f:
            AUDIO_THR = float(json.load(f).get("optimal_threshold", 0.50))
    except Exception:
        pass

print(f"🎯  Thresholds: Visual tau_V={VISUAL_THR:.3f}, Audio tau_A={AUDIO_THR:.3f}")


class PairedAudioVisualDataset(Dataset):
    def __init__(self, split: str = "val", num_pairs: int = 400):
        super().__init__()
        v_real = sorted((FF_CACHE / split / "real").glob("*.pt")) if (FF_CACHE / split / "real").exists() else []
        v_fake = sorted((FF_CACHE / split / "fake").glob("*.pt")) if (FF_CACHE / split / "fake").exists() else []
        if len(v_real) == 0: v_real = sorted((FF_CACHE / "train" / "real").glob("*.pt"))
        if len(v_fake) == 0: v_fake = sorted((FF_CACHE / "train" / "fake").glob("*.pt"))

        a_real = sorted(AUDIO_CACHE.glob("*real*.pt"))
        a_fake = sorted(AUDIO_CACHE.glob("*fake*.pt"))

        random.seed(42)
        self.pairs = []
        half = num_pairs // 2

        # 1. Real-Real (0.0) -> Exactly 50%
        for _ in range(half):
            vr = random.choice(v_real)
            ar = random.choice(a_real) if a_real else None
            self.pairs.append((vr, ar, 0.0, "real_real"))

        # 2. Fake-Fake (1.0)
        n_ff = int(half * 0.35)
        for _ in range(n_ff):
            vf = random.choice(v_fake)
            af = random.choice(a_fake) if a_fake else None
            self.pairs.append((vf, af, 1.0, "fake_fake"))

        # 3. Fake Video + Real Audio (1.0 — Visual Deepfake)
        n_fvr = int(half * 0.35)
        for _ in range(n_fvr):
            vf = random.choice(v_fake)
            ar = random.choice(a_real) if a_real else None
            self.pairs.append((vf, ar, 1.0, "fake_v_real_a"))

        # 4. Real Video + Fake Audio (1.0 — Audio Deepfake)
        n_rvf = half - n_ff - n_fvr
        for _ in range(n_rvf):
            vr = random.choice(v_real)
            af = random.choice(a_fake) if a_fake else None
            self.pairs.append((vr, af, 1.0, "real_v_fake_a"))

        print(f"  [{split}] Paired {len(self.pairs)} samples. Preloading into RAM …", end="", flush=True)
        t0 = time.time()
        self.v_tensors = []
        self.a_tensors = []
        self.labels = []
        for v_path, a_path, label, _ in self.pairs:
            v_feat = torch.load(v_path, weights_only=True)
            if a_path and a_path.exists():
                a_mel = torch.load(a_path, weights_only=True)
            else:
                a_mel = torch.zeros(1, 64, 63)
            self.v_tensors.append(v_feat)
            self.a_tensors.append(a_mel)
            self.labels.append(label)
        print(f" done in {time.time()-t0:.1f}s ✓", flush=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.v_tensors[idx], self.a_tensors[idx], torch.tensor([self.labels[idx]], dtype=torch.float32), ""


def calculate_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true).flatten()
    y_prob = np.array(y_prob).flatten()
    y_pred = (y_prob >= threshold).astype(int)

    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))

    total = len(y_true)
    accuracy  = (TP + TN) / (total + 1e-8) * 100.0
    precision = TP / (TP + FP + 1e-8) * 100.0
    recall    = TP / (TP + FN + 1e-8) * 100.0
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    far       = FP / (FP + TN + 1e-8) * 100.0

    return {
        "accuracy": round(accuracy, 2),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1_score": round(f1, 2),
        "false_alarm_rate": round(far, 2),
    }


def train_multimodal_fusion():
    print("\n📦  Loading Paired Audio-Visual Datasets …")
    train_ds = PairedAudioVisualDataset("train", num_pairs=1200)
    val_ds   = PairedAudioVisualDataset("val", num_pairs=400)

    print("🔨  Initializing MultimodalMambaFusion with latest checkpoints …")
    model = MultimodalMambaFusion(
        video_model_path=str(BASE_DIR / "best_video_detector.pth"),
        audio_model_path=str(BASE_DIR / "best_audio_detector.pth"),
        multimodal_model_path=None
    ).to(device)

    # Freeze modality experts
    for p in model.video_detector.parameters():
        p.requires_grad = False
    for p in model.audio_detector.parameters():
        p.requires_grad = False
    model.video_detector.eval()
    model.audio_detector.eval()

    # Pre-extract frozen expert embeddings once into memory
    print("⚡ Pre-extracting frozen unimodal representations in 1 forward pass …", flush=True)
    t0 = time.time()
    def precompute(ds):
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        all_f_v, all_f_v_seq, all_p_v = [], [], []
        all_f_a, all_f_a_seq, all_p_a = [], [], []
        all_v_prep = []
        all_labels = []
        with torch.no_grad():
            for v_feat, a_mel, labels, _ in loader:
                v_feat, a_mel = v_feat.to(device), a_mel.to(device)
                p_v, _, _, f_v, f_v_seq = model.video_detector.forward_full(v_feat)
                p_a, f_a, f_a_seq = model.audio_detector.forward_full(a_mel)
                v_prep = model.video_detector._prepare_sequence(v_feat)
                all_f_v.append(f_v)
                all_f_v_seq.append(f_v_seq)
                all_p_v.append(p_v)
                all_f_a.append(f_a)
                all_f_a_seq.append(f_a_seq)
                all_p_a.append(p_a)
                all_v_prep.append(v_prep)
                all_labels.append(labels.to(device))
        return {
            "f_v": torch.cat(all_f_v, dim=0),
            "f_v_seq": torch.cat(all_f_v_seq, dim=0),
            "p_v": torch.cat(all_p_v, dim=0),
            "f_a": torch.cat(all_f_a, dim=0),
            "f_a_seq": torch.cat(all_f_a_seq, dim=0),
            "p_a": torch.cat(all_p_a, dim=0),
            "v_prep": torch.cat(all_v_prep, dim=0),
            "labels": torch.cat(all_labels, dim=0),
        }

    train_data = precompute(train_ds)
    val_data   = precompute(val_ds)
    print(f"   Precomputed in {time.time()-t0:.1f}s ✓", flush=True)

    trainable = [
        p for name, p in model.named_parameters()
        if "cross_" in name or "intermediate_head" in name or "late_gate" in name or "early_" in name
    ]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    criterion = nn.BCELoss()

    EPOCHS = 12
    BATCH = 32
    N_TRAIN = len(train_data["labels"])
    print(f"\n🏋️   Calibrating Multimodal Mamba Fusion Engine for {EPOCHS} epochs …", flush=True)

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        perm = torch.randperm(N_TRAIN)
        for i in range(0, N_TRAIN, BATCH):
            idx = perm[i : i + BATCH]
            f_v = train_data["f_v"][idx]
            f_v_seq = train_data["f_v_seq"][idx]
            p_v = train_data["p_v"][idx]
            f_a = train_data["f_a"][idx]
            f_a_seq = train_data["f_a_seq"][idx]
            p_a = train_data["p_a"][idx]
            v_prep = train_data["v_prep"][idx]
            labels = train_data["labels"][idx]

            optimizer.zero_grad()
            d_av = model.compute_disagreement(p_v, p_a)
            p_early = model.forward_early(v_prep, f_a_seq)
            p_late  = model.forward_late(p_v, p_a, d_av)
            p_inter = model.forward_intermediate(f_v, f_a, f_v_seq, f_a_seq, d_av)

            loss = criterion(p_inter, labels) + 0.35 * criterion(p_late, labels) + 0.25 * criterion(p_early, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        scheduler.step()
        print(f"    Epoch {ep:02d}/{EPOCHS} | Calibration Loss: {total_loss/N_TRAIN:.4f}", flush=True)

    torch.save(model.state_dict(), MODEL_SAVE)
    print(f"\n✅  Saved calibrated multimodal weights to {MODEL_SAVE.name}", flush=True)

    # Final Benchmark Evaluation in batches of 64
    model.eval()
    val_inter_list, val_late_list, val_early_list = [], [], []
    N_VAL = len(val_data["labels"])
    with torch.no_grad():
        for i in range(0, N_VAL, 64):
            f_v = val_data["f_v"][i : i + 64]
            f_v_seq = val_data["f_v_seq"][i : i + 64]
            p_v = val_data["p_v"][i : i + 64]
            f_a = val_data["f_a"][i : i + 64]
            f_a_seq = val_data["f_a_seq"][i : i + 64]
            p_a = val_data["p_a"][i : i + 64]
            v_prep = val_data["v_prep"][i : i + 64]

            d_av = model.compute_disagreement(p_v, p_a)
            p_early = model.forward_early(v_prep, f_a_seq)
            p_late  = model.forward_late(p_v, p_a, d_av)
            p_inter = model.forward_intermediate(f_v, f_a, f_v_seq, f_a_seq, d_av)

            val_inter_list.append(p_inter.cpu().numpy())
            val_late_list.append(p_late.cpu().numpy())
            val_early_list.append(p_early.cpu().numpy())

    p_inter = np.concatenate(val_inter_list, axis=0)
    p_late  = np.concatenate(val_late_list, axis=0)
    p_early = np.concatenate(val_early_list, axis=0)

    y_true = val_data["labels"].cpu().numpy()
    mv = calculate_metrics(y_true, val_data["p_v"].cpu().numpy(), threshold=VISUAL_THR)
    ma = calculate_metrics(y_true, val_data["p_a"].cpu().numpy(), threshold=AUDIO_THR)
    me = calculate_metrics(y_true, p_early, threshold=0.50)
    ml = calculate_metrics(y_true, p_late, threshold=0.50)
    mi = calculate_metrics(y_true, p_inter, threshold=0.50)

    report = {
        "system": "DeepGuard — Multimodal Audio-Video Deepfake Detector",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "calibrated_thresholds": {
            "visual_threshold": VISUAL_THR,
            "audio_threshold": AUDIO_THR
        },
        "performance_summary": {
            "Video-Only Expert": mv,
            "Audio-Only Expert": ma,
            "Early Fusion (Mamba)": me,
            "Late Fusion (Mamba + D_AV)": ml,
            "Proposed Intermediate BiCrossMamba (Primary)": mi
        }
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "═" * 70, flush=True)
    print("DEEPGUARD MULTIMODAL PERFORMANCE BENCHMARK", flush=True)
    print("═" * 70, flush=True)
    print(f"{'Architecture':<32} | {'Acc %':>6} | {'Prec %':>6} | {'Rec %':>6} | {'FAR %':>6}", flush=True)
    print("─" * 70, flush=True)
    for k, m in report["performance_summary"].items():
        print(f"{k:<32} | {m['accuracy']:6.1f} | {m['precision']:6.1f} | {m['recall']:6.1f} | {m['false_alarm_rate']:6.1f}", flush=True)
    print("═" * 70, flush=True)


if __name__ == "__main__":
    train_multimodal_fusion()
