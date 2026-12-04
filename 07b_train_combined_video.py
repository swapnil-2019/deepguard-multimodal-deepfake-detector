#!/usr/bin/env python3
"""
07b_train_combined_video.py — Combined FF++ & Celeb-DF v2 Video BiMamba Training
════════════════════════════════════════════════════════════════════════════════
1. Pre-Training Baseline Audit:
   Evaluates existing best_video_detector.pth (FF-only) on leak-free:
     - FF++ Leak-Free Val (870 clips)
     - Celeb-DF Leak-Free Val (298 clips)
     - Celeb-DF Official Test (518 clips)
2. Balanced Combined Training:
   - WeightedRandomSampler:
       * 50% Real: 25% FF++ Original + 12.5% Celeb-real + 12.5% YouTube-real
       * 50% Fake: 25% Celeb-synthesis + 5% each of 5 FF++ manipulation types
     (Strict 50:50 Real:Fake balance overall AND within each dataset domain!)
   - Feature-space regularization, gradient clipping, CosineAnnealingLR, early stopping.
   - Model selection strictly by Mean Leak-Free Validation ROC-AUC:
       0.5 * FF++_Val_AUC + 0.5 * CelebDF_Val_AUC
3. Calibration & Evaluation:
   - Youden's J threshold on combined leak-free validation set stored inside
     best_video_detector_combined.pth metadata.
   - Reports ROC-AUC, Macro-F1, Real Recall, Fake Recall, Balanced Accuracy across
     all 3 leak-free evaluation splits.
"""

import os
import sys
import json
import time
import random
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from video_detector_module import VideoDeepfakeDetector

CACHE_DIR = BASE_DIR / "combined_cache"
BASELINE_CKPT = BASE_DIR / "best_video_detector.pth"
VIDEO_CFG_PATH = BASE_DIR / "video_config.json"
COMBINED_CKPT = BASE_DIR / "best_video_detector_combined.pth"
METRICS_JSON = BASE_DIR / "combined_video_metrics.json"

SEED = 42
BATCH_SIZE = 64
EPOCHS = 35
PATIENCE = 10
LR = 8e-4
WEIGHT_DECAY = 1e-3
LABEL_SMOOTH = 0.05
SAMPLES_PER_EPOCH = 6000

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CombinedFeatureDataset(Dataset):
    def __init__(self, split: str, augment: bool = False, source_filter: str = None):
        self.augment = augment
        self.features = []
        self.labels = []
        self.sources = []
        self.forgery_types = []
        self.video_ids = []

        split_dir = CACHE_DIR / split
        pt_files = sorted(split_dir.rglob("*.pt"))
        t0 = time.time()
        for p in pt_files:
            d = torch.load(p, map_location="cpu", weights_only=True)
            if source_filter and d["source_dataset"] != source_filter:
                continue
            self.features.append(d["features"].float())
            self.labels.append(float(d["label"]))
            self.sources.append(d["source_dataset"])
            self.forgery_types.append(d["forgery_type"])
            self.video_ids.append(d["video_id"])

        counts = Counter(zip(self.sources, self.forgery_types))
        tag = f"{split}/{source_filter}" if source_filter else split
        print(f"  [{tag}] Loaded {len(self.labels)} clips in {time.time()-t0:.2f}s | {dict(sorted(counts.items()))}", flush=True)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feat = self.features[idx].clone()
        label = self.labels[idx]

        if self.augment:
            if random.random() < 0.60:
                feat = feat + torch.randn_like(feat) * random.uniform(0.008, 0.025)
            if random.random() < 0.40:
                mask = (torch.rand_like(feat) > 0.08).float()
                feat = feat * mask
            if random.random() < 0.35:
                feat = torch.roll(feat, shifts=random.choice([-1, 1]), dims=0)
            if random.random() < 0.50:
                feat = feat * random.uniform(0.90, 1.10)

        return feat, torch.tensor([label], dtype=torch.float32)

    def get_domain_balanced_sampler(self, num_samples: int = SAMPLES_PER_EPOCH) -> WeightedRandomSampler:
        """
        50% Real:
          - 25.0% FF++ Original
          - 12.5% Celeb-real
          - 12.5% YouTube-real
        50% Fake:
          - 25.0% Celeb-synthesis
          -  5.0% each for 5 FF++ manipulation types (Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures)
        """
        type_counts = Counter(self.forgery_types)
        ff_fakes = [t for t in ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"] if type_counts[t] > 0]
        n_ff_fakes = max(1, len(ff_fakes))

        target_mass = {
            "Original": 0.25,
            "Celeb-real": 0.125,
            "YouTube-real": 0.125,
            "Celeb-synthesis": 0.25,
        }
        for ft in ff_fakes:
            target_mass[ft] = 0.25 / n_ff_fakes

        weights = []
        for ftype in self.forgery_types:
            mass = target_mass.get(ftype, 0.05)
            weights.append(mass / max(1, type_counts[ftype]))

        return WeightedRandomSampler(weights, num_samples=num_samples, replacement=True)


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact ROC-AUC via sorted unique thresholds and trapezoidal integration."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_prob[order]

    distinct_idx = np.where(np.diff(s_sorted))[0]
    thr_idx = np.r_[distinct_idx, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[thr_idx]
    fps = (1 + thr_idx) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    fpr = fps / float(n_neg)
    tpr = tps / float(n_pos)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    return float(trapz_fn(tpr, fpr))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    real_recall = tn / max(1, tn + fp)
    fake_recall = tp / max(1, tp + fn)
    bal_acc = 0.5 * (real_recall + fake_recall)

    # Macro-F1 across Real (0) and Fake (1)
    prec_fake = tp / max(1, tp + fp)
    f1_fake = (2 * prec_fake * fake_recall / (prec_fake + fake_recall)) if (prec_fake + fake_recall) > 0 else 0.0

    prec_real = tn / max(1, tn + fn)
    f1_real = (2 * prec_real * real_recall / (prec_real + real_recall)) if (prec_real + real_recall) > 0 else 0.0
    macro_f1 = 0.5 * (f1_fake + f1_real)

    auc = compute_roc_auc(y_true, y_prob)

    return {
        "n": int(len(y_true)),
        "n_real": int(tn + fp),
        "n_fake": int(tp + fn),
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(auc) * 100.0, 2),
        "macro_f1": round(float(macro_f1) * 100.0, 2),
        "real_recall": round(float(real_recall) * 100.0, 2),
        "fake_recall": round(float(fake_recall) * 100.0, 2),
        "balanced_acc": round(float(bal_acc) * 100.0, 2),
        "raw_acc": round(float((tp + tn) / max(1, len(y_true))) * 100.0, 2),
    }


@torch.no_grad()
def predict_scores(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    scores, labels = [], []
    for feats, lbls in loader:
        feats = feats.to(device)
        v_prob, f_probs = model.forward_with_frames(feats)
        top8_mean = torch.topk(f_probs, k=8, dim=1).values.mean(dim=1, keepdim=True)
        composite = 0.60 * v_prob + 0.40 * top8_mean
        scores.extend(composite.cpu().numpy().flatten().tolist())
        labels.extend(lbls.numpy().flatten().tolist())
    return np.array(labels, dtype=np.int64), np.array(scores, dtype=np.float64)


def calibrate_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray, far_cap: float = 0.25) -> float:
    """Finds Youden's J threshold maximizing (TPR - FPR) on combined validation set."""
    best_j = -999.0
    best_thr = 0.50
    for thr in np.linspace(0.15, 0.85, 141):
        preds = (y_prob >= thr).astype(np.int64)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        tn = np.sum((preds == 0) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        j = tpr - fpr
        if fpr <= far_cap and j > best_j:
            best_j = j
            best_thr = float(thr)
    if best_j < -900:
        # Fallback unconstrained Youden's J
        for thr in np.linspace(0.15, 0.85, 141):
            preds = (y_prob >= thr).astype(np.int64)
            tp = np.sum((preds == 1) & (y_true == 1))
            fp = np.sum((preds == 1) & (y_true == 0))
            tn = np.sum((preds == 0) & (y_true == 0))
            fn = np.sum((preds == 0) & (y_true == 1))
            j = (tp / max(1, tp + fn)) - (fp / max(1, fp + tn))
            if j > best_j:
                best_j = j
                best_thr = float(thr)
    return round(best_thr, 4)


def load_model_weights(model: nn.Module, ckpt_path: Path, device: torch.device) -> float:
    obj = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        model.load_state_dict(obj["state_dict"])
        return float(obj.get("calibrated_threshold", 0.50))
    model.load_state_dict(obj)
    return 0.82


def print_eval_table(title: str, results: dict):
    print("\n" + "═" * 94)
    print(title)
    print("═" * 94)
    print(f"{'Split':<28} | {'N':>4} | {'Thr':>5} | {'AUC %':>6} | {'Mac-F1':>6} | {'RealRec':>7} | {'FakeRec':>7} | {'BalAcc':>6}")
    print("─" * 94)
    for name, m in results.items():
        print(
            f"{name:<28} | {m['n']:4d} | {m['threshold']:5.3f} | {m['roc_auc']:6.2f} | "
            f"{m['macro_f1']:6.2f} | {m['real_recall']:6.2f}% | {m['fake_recall']:6.2f}% | {m['balanced_acc']:5.2f}%"
        )
    print("═" * 94)


def main():
    t0 = time.time()
    device = get_device()
    print(f"🖥️   Training Device : {device}")

    print("\n📦  Loading leak-free combined splits from combined_cache/ …")
    train_ds = CombinedFeatureDataset("train", augment=True)
    ff_val_ds = CombinedFeatureDataset("val", augment=False, source_filter="ffpp")
    celeb_val_ds = CombinedFeatureDataset("val", augment=False, source_filter="celeb_df_v2")
    celeb_test_ds = CombinedFeatureDataset("test", augment=False, source_filter="celeb_df_v2")

    ff_val_loader = DataLoader(ff_val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    celeb_val_loader = DataLoader(celeb_val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    celeb_test_loader = DataLoader(celeb_test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 1. Pre-Training Baseline Audit (FF-only best_video_detector.pth) ─────
    baseline_thr = 0.82
    if VIDEO_CFG_PATH.exists():
        try:
            baseline_thr = float(json.loads(VIDEO_CFG_PATH.read_text()).get("visual_threshold", 0.82))
        except Exception:
            pass

    baseline_model = VideoDeepfakeDetector().to(device)
    load_model_weights(baseline_model, BASELINE_CKPT, device)

    y_ffv, p_ffv_base = predict_scores(baseline_model, ff_val_loader, device)
    y_cdv, p_cdv_base = predict_scores(baseline_model, celeb_val_loader, device)
    y_cdt, p_cdt_base = predict_scores(baseline_model, celeb_test_loader, device)

    baseline_results = {
        "FF++ Leak-Free Val": compute_metrics(y_ffv, p_ffv_base, baseline_thr),
        "Celeb-DF Leak-Free Val": compute_metrics(y_cdv, p_cdv_base, baseline_thr),
        "Celeb-DF Official Test (518)": compute_metrics(y_cdt, p_cdt_base, baseline_thr),
    }
    print_eval_table(f"PRE-TRAINING BASELINE AUDIT (FF-only {BASELINE_CKPT.name}, thr={baseline_thr:.3f})", baseline_results)

    # ── 2. Combined Balanced Training ────────────────────────────────────────
    sampler = train_ds.get_domain_balanced_sampler(num_samples=SAMPLES_PER_EPOCH)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)

    model = VideoDeepfakeDetector().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_mean_auc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    print(f"\n🏋️   Training VideoDeepfakeDetector on Combined FF++ + Celeb-DF v2 ({EPOCHS} epochs max, early stop patience={PATIENCE}) …")
    print(f"{'Ep':>3} | {'TrLoss':>7} | {'FF_AUC':>7} | {'CDF_AUC':>7} | {'MeanAUC':>7} | {'Time':>5}")
    print("─" * 52)

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_n = 0

        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            smooth_labels = labels * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH

            optimizer.zero_grad()
            video_prob, frame_probs = model.forward_with_frames(feats)
            loss_seq = criterion(video_prob, smooth_labels)
            loss_frames = criterion(frame_probs, smooth_labels.expand(-1, 32))
            loss = 0.60 * loss_seq + 0.40 * loss_frames
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss += loss.item() * len(labels)
            tr_n += len(labels)

        scheduler.step()
        tr_loss /= max(1, tr_n)

        # Evaluate by Mean Leak-Free Validation ROC-AUC
        _, p_ffv = predict_scores(model, ff_val_loader, device)
        _, p_cdv = predict_scores(model, celeb_val_loader, device)
        ff_auc = compute_roc_auc(y_ffv, p_ffv) * 100.0
        cd_auc = compute_roc_auc(y_cdv, p_cdv) * 100.0
        mean_auc = 0.5 * (ff_auc + cd_auc)

        dt = time.time() - ep_t0
        is_best = mean_auc > best_mean_auc
        marker = " ★" if is_best else ""
        print(f"{epoch:3d} | {tr_loss:7.4f} | {ff_auc:6.2f}% | {cd_auc:6.2f}% | {mean_auc:6.2f}% | {dt:4.1f}s{marker}", flush=True)

        if is_best:
            best_mean_auc = mean_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"⏹️   Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, Mean Val AUC: {best_mean_auc:.2f}%).")
                break

    # ── 3. Calibrate Threshold on Best Combined Checkpoint & Benchmark ───────
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    _, p_ffv_best = predict_scores(model, ff_val_loader, device)
    _, p_cdv_best = predict_scores(model, celeb_val_loader, device)
    _, p_cdt_best = predict_scores(model, celeb_test_loader, device)

    # Calibrate Youden's J equally weighting FF++ val and Celeb-DF val (domain-balanced Youden)
    # Build domain-balanced combined val predictions or pool directly:
    # Let's optimize mean balanced accuracy / Youden across both domains!
    best_j_comb = -999.0
    opt_thr = 0.50
    for thr in np.linspace(0.20, 0.85, 131):
        m_ff = compute_metrics(y_ffv, p_ffv_best, float(thr))
        m_cd = compute_metrics(y_cdv, p_cdv_best, float(thr))
        j_ff = (m_ff["real_recall"] + m_ff["fake_recall"]) / 100.0 - 1.0
        j_cd = (m_cd["real_recall"] + m_cd["fake_recall"]) / 100.0 - 1.0
        mean_j = 0.5 * (j_ff + j_cd)
        if mean_j > best_j_comb:
            best_j_comb = mean_j
            opt_thr = round(float(thr), 4)

    # Also compute pooled validation Youden's J for comparison
    y_all_val = np.concatenate([y_ffv, y_cdv])
    p_all_val = np.concatenate([p_ffv_best, p_cdv_best])
    pooled_thr = calibrate_youden_threshold(y_all_val, p_all_val, far_cap=0.30)

    combined_results = {
        "FF++ Leak-Free Val": compute_metrics(y_ffv, p_ffv_best, opt_thr),
        "Celeb-DF Leak-Free Val": compute_metrics(y_cdv, p_cdv_best, opt_thr),
        "Celeb-DF Official Test (518)": compute_metrics(y_cdt, p_cdt_best, opt_thr),
    }
    print_eval_table(
        f"COMBINED MODEL RESULTS (Epoch {best_epoch}, Mean Val AUC={best_mean_auc:.2f}%, Domain-Balanced Youden thr={opt_thr:.3f}, Pooled thr={pooled_thr:.3f})",
        combined_results,
    )

    # Breakdown on Celeb-DF Official Test by category (Celeb-real, YouTube-real, Celeb-synthesis)
    print("\n📊  Celeb-DF Official Test Breakdown by Subfolder:")
    for ftype in ["Celeb-real", "YouTube-real", "Celeb-synthesis"]:
        idx = np.array([i for i, ft in enumerate(celeb_test_ds.forgery_types) if ft == ftype])
        sub_y = y_cdt[idx]
        sub_p = p_cdt_best[idx]
        expected = 0 if "real" in ftype else 1
        correct = int(np.sum(((sub_p >= opt_thr).astype(int) == expected)))
        print(f"    • {ftype:<16}: {correct:3d}/{len(idx):3d} correct ({correct/len(idx)*100:5.2f}%) | mean_score={sub_p.mean():.4f}")

    # Save checkpoint with metadata (using pure Python types so weights_only=True succeeds!)
    ckpt_payload = {
        "state_dict": best_state,
        "calibrated_threshold": float(opt_thr),
        "pooled_youden_threshold": float(pooled_thr),
        "best_epoch": int(best_epoch),
        "mean_val_roc_auc": round(float(best_mean_auc), 2),
        "alpha_seq": 0.60,
        "alpha_topk": 0.40,
        "top_k_frames": 8,
        "backbone": "resnet18_finetuned.pth",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": combined_results,
    }
    torch.save(ckpt_payload, COMBINED_CKPT)
    print(f"\n💾  Saved combined checkpoint + metadata to {COMBINED_CKPT.name}")

    report = {
        "baseline_ff_only": baseline_results,
        "combined_ff_celebdf": combined_results,
        "best_epoch": int(best_epoch),
        "mean_val_roc_auc": round(float(best_mean_auc), 2),
        "calibrated_threshold": float(opt_thr),
        "pooled_youden_threshold": float(pooled_thr),
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"💾  Saved comparison report to {METRICS_JSON.name}")


if __name__ == "__main__":
    main()
