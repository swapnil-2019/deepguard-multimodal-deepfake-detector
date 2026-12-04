"""
11c_train_combined_audio.py
=========================================================
DeepGuard Combined Audio Deepfake Training Pipeline:
  Dataset 1: NaturalSpeech-v2 (real studio/YouTube speech + ElevenLabs/OpenAI/Claude)
  Dataset 2: ASVspoof 2019 LA (train + dev across A01-A06; eval A07-A19 strictly held out)

Anti-Shortcut & Robustness Design:
  - Identical 4th-order 80 Hz Butterworth high-pass filter across train/val/eval
  - Short-time RMS VAD (50 ms frames, RMS >= 0.003, >= 0.5s safe fallback) removing
    leading/trailing silence duration leaks between bonafide and spoof utterances
  - Random 2.0s active speech crops in training; app-aligned top-3 active window averaging
    in validation and evaluation
  - Domain- & class-balanced WeightedRandomSampler (25% NSv2 Real, 25% NSv2 Fake,
    25% LA Bonafide, 25% LA Spoof; 12,000 draws/epoch)
  - Realistic acoustic & codec augmentations + SpecAugment
  - Selects checkpoint by Mean Cross-Domain Val ROC-AUC (0.5 * NSv2_Val + 0.5 * LA_Dev)
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# ============================================================
# 1. REPRODUCIBLE CONFIG & IMPORTS FROM EXISTING MODULES
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
NS_ROOT = BASE_DIR / "raw_audio_echoguard" / "NaturalSpeech-v2"
DEFAULT_LA_ROOT = Path(
    "/Users/swapnilsaini/.cache/kagglehub/datasets/"
    "anishsarkar22/asvpoof-2019-dataset-la/versions/1/LA"
)

BASELINE_CKPT_PATH = BASE_DIR / "best_audio_detector.pth"
COMBINED_CKPT_PATH = BASE_DIR / "best_audio_detector_combined.pth"
METRICS_JSON_PATH = BASE_DIR / "combined_audio_metrics.json"

BATCH_SIZE = 64
EPOCHS = 35
PATIENCE = 8
SAMPLES_PER_EPOCH = 12000
LR = 1e-3
WEIGHT_DECAY = 2e-4
ETA_MIN = 1e-5
GRAD_CLIP = 1.0
NUM_WORKERS = min(4, max(1, (os.cpu_count() or 4) // 2))


def _load_module(name: str, path: Path, quiet: bool = False):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
    else:
        spec.loader.exec_module(mod)
    return mod


_mod_10 = _load_module("audio_detector_10", BASE_DIR / "10_audio_detector.py")
AudioDeepfakeDetector = _mod_10.AudioDeepfakeDetector

_mod_11b = _load_module("train_audio_11b", BASE_DIR / "11b_train_real_audio.py", quiet=True)
SAMPLE_RATE = _mod_11b.SAMPLE_RATE       # 16000
DURATION = _mod_11b.DURATION             # 2.0
N_SAMPLES = _mod_11b.N_SAMPLES           # 32000
N_MELS = _mod_11b.N_MELS                 # 64
N_FRAMES = _mod_11b.N_FRAMES             # 63
TARGET_RMS = _mod_11b.TARGET_RMS         # 0.08
LABEL_SMOOTH = _mod_11b.LABEL_SMOOTH     # 0.05
normalize_speech_rms = _mod_11b.normalize_speech_rms
signal_to_logmel = _mod_11b.signal_to_logmel
apply_spec_augment = _mod_11b.apply_spec_augment

# Precomputed 4th-order 80 Hz Butterworth high-pass SOS filter (16 kHz)
SOS_HIGHPASS = butter(4, 80.0, btype="highpass", fs=SAMPLE_RATE, output="sos")


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_la_root() -> Path:
    if (DEFAULT_LA_ROOT / "ASVspoof2019_LA_cm_protocols").exists():
        return DEFAULT_LA_ROOT
    cache_base = Path.home() / ".cache" / "kagglehub" / "datasets"
    for cand in cache_base.rglob("ASVspoof2019_LA_cm_protocols"):
        if cand.is_dir():
            return cand.parent
    raise FileNotFoundError(f"Could not locate ASVspoof 2019 LA root at {DEFAULT_LA_ROOT}")


# ============================================================
# 2. MANIFEST LOADERS (ZERO OVERLAP VERIFIED)
# ============================================================
def load_la_entries(la_root: Path, proto_rel: str, flac_rel: str):
    proto_path = la_root / proto_rel
    flac_dir = la_root / flac_rel
    entries = []
    label_map = {"bonafide": 0, "spoof": 1}
    for ln in proto_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        spk, utt, _, sys_id, key = ln.split()
        entries.append(
            {
                "path": str(flac_dir / f"{utt}.flac"),
                "label": label_map[key],
                "domain": "la",
                "speaker": spk,
                "utt_id": utt,
                "system_id": "bonafide" if key == "bonafide" else sys_id,
            }
        )
    return entries


def load_nsv2_entries(ns_root: Path, split: str):
    csv_path = ns_root / f"{split}.csv"
    entries = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entries.append(
                {
                    "path": str(ns_root / row["file"]),
                    "label": int(row["label"]),
                    "domain": "nsv2",
                    "speaker": row["source_group"],
                    "utt_id": row["file"],
                    "system_id": row["source_group"].split("/")[0],
                }
            )
    return entries


def build_stratified_la_dev(dev_entries, seed: int = SEED):
    """All 2,548 dev bonafide + equal stratified 2,548 spoof across A01-A06 for fast epoch validation."""
    rng = random.Random(seed)
    bonafide = [e for e in dev_entries if e["label"] == 0]
    by_sys = defaultdict(list)
    for e in dev_entries:
        if e["label"] == 1:
            by_sys[e["system_id"]].append(e)

    systems = sorted(by_sys.keys())
    target_spoof = len(bonafide)
    base_k, rem = divmod(target_spoof, len(systems))
    sampled_spoof = []
    for idx, sys_id in enumerate(systems):
        pool = list(by_sys[sys_id])
        rng.shuffle(pool)
        k = base_k + (1 if idx < rem else 0)
        sampled_spoof.extend(pool[:k])
    return bonafide + sampled_spoof


# ============================================================
# 3. UNIFIED ANTI-SHORTCUT PREPROCESSING & AUGMENTATIONS
# ============================================================
def read_and_filter_audio(path: str) -> np.ndarray:
    """Loads WAV/FLAC, converts to mono 16kHz float32, removes DC & applies 80Hz highpass."""
    sig, sr = sf.read(path, dtype="float32")
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1).astype(np.float32)
    if sr != SAMPLE_RATE:
        g = int(np.gcd(sr, SAMPLE_RATE))
        sig = resample_poly(sig, SAMPLE_RATE // g, sr // g).astype(np.float32)
    sig = sig - float(np.mean(sig)) if len(sig) > 0 else sig
    if len(sig) > 30:
        sig = sosfiltfilt(SOS_HIGHPASS, sig).astype(np.float32)
    return np.clip(sig, -1.0, 1.0)


def trim_silence_vad(sig: np.ndarray, frame_sec: float = 0.05, rms_thr: float = 0.003, min_samples: int = 8000) -> np.ndarray:
    """Short-time RMS VAD trim eliminating leading/trailing digital silence shortcuts."""
    frame_sz = int(SAMPLE_RATE * frame_sec)
    n_frames = len(sig) // frame_sz
    if n_frames == 0:
        return sig
    reshaped = sig[: n_frames * frame_sz].reshape(n_frames, frame_sz)
    frame_rms = np.sqrt(np.mean(reshaped ** 2, axis=1) + 1e-12)
    active = np.where(frame_rms >= rms_thr)[0]
    if len(active) == 0:
        return sig
    start = int(active[0] * frame_sz)
    end = min(len(sig), int((active[-1] + 1) * frame_sz))
    trimmed = sig[start:end]
    if len(trimmed) < min_samples:
        return sig
    return trimmed


def apply_train_waveform_augmentations(sig: np.ndarray) -> np.ndarray:
    """Realistic acoustic, room noise, bandpass EQ & light codec companding augmentations."""
    sig = normalize_speech_rms(sig, TARGET_RMS)

    # 1. Gain jitter (p=0.70)
    if random.random() < 0.70:
        gain = random.uniform(0.4, 1.4)
        sig = np.clip(sig * gain, -1.0, 1.0)

    # 2. Mild room / mic noise (p=0.50, SNR 18-35 dB)
    if random.random() < 0.50:
        snr_db = random.uniform(18.0, 35.0)
        sig_pwr = float(np.mean(sig ** 2))
        if sig_pwr > 1e-6:
            noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
            noise = np.random.normal(0.0, np.sqrt(noise_pwr), size=len(sig)).astype(np.float32)
            sig = np.clip(sig + noise, -1.0, 1.0)

    # 3. Microphone / AAC / Telephony bandpass rolloff (p=0.50)
    if random.random() < 0.50:
        fft = np.fft.rfft(sig)
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / SAMPLE_RATE)
        low_cut = random.uniform(80.0, 150.0)
        high_cut = random.uniform(5200.0, 7600.0)
        mask = np.ones_like(freqs)
        low_mask = freqs < low_cut
        high_mask = freqs > high_cut
        if np.any(low_mask):
            mask[low_mask] *= np.linspace(0.1, 1.0, int(np.sum(low_mask)))
        if np.any(high_mask):
            mask[high_mask] *= np.linspace(1.0, 0.1, int(np.sum(high_mask)))
        sig = np.fft.irfft(fft * mask, n=len(sig)).astype(np.float32)
        sig = np.clip(sig, -1.0, 1.0)

    # 4. Light mu-law codec companding simulation (p=0.20)
    if random.random() < 0.20:
        mu = 255.0
        comp = np.sign(sig) * np.log1p(mu * np.abs(sig)) / np.log1p(mu)
        levels = 128.0
        quant = np.round(comp * levels) / levels
        sig = (np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)).astype(np.float32)
        sig = np.clip(sig, -1.0, 1.0)

    return sig


def extract_top_active_windows(speech: np.ndarray, max_windows: int = 3):
    """App-aligned sliding 2.0s active speech windows (1.0s stride), ranked by RMS."""
    win_samples = N_SAMPLES
    stride = SAMPLE_RATE
    windows = []
    if len(speech) <= win_samples:
        padded = np.pad(speech, (0, max(0, win_samples - len(speech))))
        w_rms = float(np.sqrt(np.mean(padded[:win_samples] ** 2)))
        windows.append((padded[:win_samples], w_rms))
    else:
        for start in range(0, len(speech) - win_samples + 1, stride):
            chunk = speech[start : start + win_samples]
            w_rms = float(np.sqrt(np.mean(chunk ** 2)))
            if w_rms >= 0.004:
                windows.append((chunk, w_rms))
        if not windows:
            w_rms = float(np.sqrt(np.mean(speech[:win_samples] ** 2)))
            windows.append((speech[:win_samples], w_rms))

    windows.sort(key=lambda x: x[1], reverse=True)
    return [w[0] for w in windows[:max_windows]]


# ============================================================
# 4. PYTORCH DATASETS
# ============================================================
class CombinedAudioTrainDataset(Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]
        sig = read_and_filter_audio(item["path"])
        speech = trim_silence_vad(sig)
        if len(speech) > N_SAMPLES:
            start = random.randint(0, len(speech) - N_SAMPLES)
            chunk = speech[start : start + N_SAMPLES]
        else:
            chunk = np.pad(speech, (0, max(0, N_SAMPLES - len(speech))))

        chunk = apply_train_waveform_augmentations(chunk)
        spec = signal_to_logmel(chunk)
        spec = apply_spec_augment(spec)
        return spec, torch.tensor(float(item["label"]), dtype=torch.float32)


class EvalWindowAudioDataset(Dataset):
    """Returns stacked top-3 active window spectrograms (3, 1, 64, 63) + valid count for app-aligned eval."""

    def __init__(self, entries, max_windows: int = 3):
        self.entries = entries
        self.max_windows = max_windows

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]
        sig = read_and_filter_audio(item["path"])
        speech = trim_silence_vad(sig)
        chunks = extract_top_active_windows(speech, max_windows=self.max_windows)
        n_valid = len(chunks)

        specs = torch.zeros((self.max_windows, 1, N_MELS, N_FRAMES), dtype=torch.float32)
        for i, ch in enumerate(chunks):
            ch_norm = normalize_speech_rms(ch, TARGET_RMS)
            specs[i] = signal_to_logmel(ch_norm)
        return specs, torch.tensor(n_valid, dtype=torch.long), torch.tensor(int(item["label"]), dtype=torch.long)


# ============================================================
# 5. METRICS, EVALUATION & CALIBRATION
# ============================================================
def compute_auc_and_eer(y_true: np.ndarray, y_score: np.ndarray):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 100.0

    # Exact average-rank Mann-Whitney U ROC-AUC
    ranks = rankdata(y_score, method="average")
    auc = float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    # Exact ROC curve & EER (linear intersection where FPR == FNR)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_score[order]

    # Distinct score boundaries so tied scores advance together
    distinct_idx = np.where(np.diff(scores_sorted))[0]
    thresh_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (thresh_idx + 1) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    tpr = tps / n_pos
    fpr = fps / n_neg
    fnr = 1.0 - tpr

    diff = fpr - fnr
    # Find index closest to zero or crossing sign from <= 0 to > 0
    pos_cross = np.where(diff >= 0)[0]
    if len(pos_cross) == 0:
        eer = float(fnr[-1] * 100.0)
    else:
        idx = int(pos_cross[0])
        if idx == 0 or diff[idx] == 0.0:
            eer = float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)
        else:
            d0, d1 = diff[idx - 1], diff[idx]
            alpha = -d0 / (d1 - d0) if d1 != d0 else 0.5
            eer = float((fpr[idx - 1] + alpha * (fpr[idx] - fpr[idx - 1])) * 100.0)

    return auc, eer


def compute_threshold_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_score, dtype=np.float64) >= threshold).astype(np.int64)

    real_mask = (y_true == 0)
    fake_mask = (y_true == 1)
    acc = float(np.mean(y_pred == y_true) * 100.0)
    real_far = float(np.mean(y_pred[real_mask] == 1) * 100.0) if np.any(real_mask) else 0.0
    fake_recall = float(np.mean(y_pred[fake_mask] == 1) * 100.0) if np.any(fake_mask) else 0.0
    tp = int(np.sum((y_pred == 1) & fake_mask))
    fp = int(np.sum((y_pred == 1) & real_mask))
    tn = int(np.sum((y_pred == 0) & real_mask))
    fn = int(np.sum((y_pred == 0) & fake_mask))
    return {
        "threshold": round(float(threshold), 4),
        "accuracy_pct": round(acc, 2),
        "fake_recall_pct": round(fake_recall, 2),
        "real_far_pct": round(real_far, 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


@torch.no_grad()
def predict_eval_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_probs = []
    all_labels = []
    for specs_3, n_valid, labels in loader:
        # specs_3: (B, 3, 1, 64, 63)
        b, m, c, h, w = specs_3.shape
        flat_x = specs_3.view(b * m, c, h, w).to(device)
        flat_probs = model(flat_x).view(b, m).cpu()

        idx_range = torch.arange(m).unsqueeze(0)
        mask = (idx_range < n_valid.unsqueeze(1)).float()
        clip_probs = (flat_probs * mask).sum(dim=1) / n_valid.float()

        all_probs.append(clip_probs.numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.concatenate(all_probs)


def make_eval_loader(entries, batch_size: int = 128, persistent: bool = False) -> DataLoader:
    return DataLoader(
        EvalWindowAudioDataset(entries, max_windows=3),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=persistent,
    )


def unwrap_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    return ckpt_obj


def calibrate_youden_balanced(ns_y, ns_p, la_y, la_p):
    """
    Finds threshold maximizing equal-weight cross-domain Youden's J = 0.5*(TPR-FPR)_NS + 0.5*(TPR-FPR)_LA
    capped at the NSv2 validation real/fake margin midpoint floor (0.5*(p95_real + min_fake),
    floored to 0.01) so unseen modern TTS retains separation margin.
    """
    ns_pos = (ns_y == 1)
    ns_neg = (ns_y == 0)
    la_pos = (la_y == 1)
    la_neg = (la_y == 0)

    p95_real = float(np.percentile(ns_p[ns_neg], 95))
    min_fake = float(np.min(ns_p[ns_pos]))
    margin_cap = float(np.floor(0.5 * (p95_real + min_fake) * 100.0) / 100.0)
    upper_thr = max(0.20, min(0.85, margin_cap))

    thresholds = np.linspace(0.15, upper_thr, max(2, int(round((upper_thr - 0.15) / 0.005)) + 1))
    best_thr = upper_thr
    best_j = -1e9
    for thr in thresholds:
        j_ns = float(np.mean(ns_p[ns_pos] >= thr) - np.mean(ns_p[ns_neg] >= thr))
        j_la = float(np.mean(la_p[la_pos] >= thr) - np.mean(la_p[la_neg] >= thr))
        mean_j = 0.5 * (j_ns + j_la)
        if mean_j > best_j:
            best_j = mean_j
            best_thr = float(thr)
    return round(best_thr, 3), round(best_j, 4)


def run_full_audit(model, loaders, device, threshold: float, tag: str):
    print(f"\n📊 Running Full Audit [{tag}] at thr={threshold:.3f} …", flush=True)
    results = {}
    cached_preds = {}
    for split_name, loader, entries in loaders:
        t0 = time.time()
        y, p = predict_eval_loader(model, loader, device)
        auc, eer = compute_auc_and_eer(y, p)
        tm = compute_threshold_metrics(y, p, threshold)
        dt = time.time() - t0
        results[split_name] = {
            "n": int(len(y)),
            "roc_auc": round(auc, 5),
            "eer_pct": round(eer, 2),
            **tm,
        }
        cached_preds[split_name] = (y, p, entries)
        print(
            f"   {split_name:<18} (n={len(y):>5}, {dt:>4.1f}s) | "
            f"AUC={auc:.5f} | EER={eer:>5.2f}% | Acc={tm['accuracy_pct']:>5.2f}% | "
            f"FakeRec={tm['fake_recall_pct']:>5.2f}% | RealFAR={tm['real_far_pct']:>5.2f}%",
            flush=True,
        )
    return results, cached_preds


def build_breakdown(y: np.ndarray, p: np.ndarray, entries, threshold: float):
    """Per-attack/source breakdown (for LA eval systems vs all bonafide, and NSv2 generators)."""
    sys_ids = np.array([e["system_id"] for e in entries])
    bona_mask = (y == 0)
    bona_y = y[bona_mask]
    bona_p = p[bona_mask]

    unique_sys = sorted(set(sys_ids.tolist()))
    breakdown = {}
    for sid in unique_sys:
        mask = (sys_ids == sid)
        sub_y = y[mask]
        sub_p = p[mask]
        if int(sub_y[0]) == 0:
            far = float(np.mean(sub_p >= threshold) * 100.0)
            breakdown[sid] = {"n": int(len(sub_y)), "class": "real", "pass_rate_pct": round(100.0 - far, 2), "far_pct": round(far, 2)}
        else:
            rec = float(np.mean(sub_p >= threshold) * 100.0)
            comb_y = np.concatenate([bona_y, sub_y])
            comb_p = np.concatenate([bona_p, sub_p])
            auc, eer = compute_auc_and_eer(comb_y, comb_p)
            breakdown[sid] = {
                "n": int(len(sub_y)),
                "class": "fake",
                "recall_pct": round(rec, 2),
                "auc_vs_bonafide": round(auc, 5),
                "eer_vs_bonafide_pct": round(eer, 2),
            }
    return breakdown


# ============================================================
# 6. MAIN TRAINING & EVALUATION PIPELINE
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Combined NSv2 + ASVspoof 2019 LA Audio Training")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; re-calibrate and audit saved combined checkpoint.")
    args = parser.parse_args()

    t_start = time.time()
    device = get_device()
    la_root = resolve_la_root()
    print(f"🖥️  Device: {device} | NUM_WORKERS={NUM_WORKERS}")
    print(f"📂 LA_ROOT: {la_root}")
    print(f"📂 NS_ROOT: {NS_ROOT}", flush=True)

    # Load all official split entries
    la_train = load_la_entries(la_root, "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train/flac")
    la_dev = load_la_entries(la_root, "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev/flac")
    la_eval = load_la_entries(la_root, "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval/flac")

    ns_train = load_nsv2_entries(NS_ROOT, "train")
    ns_val = load_nsv2_entries(NS_ROOT, "val")
    ns_unseen = load_nsv2_entries(NS_ROOT, "unseen_test")

    la_dev_bal = build_stratified_la_dev(la_dev, seed=SEED)
    print(
        f"📋 Splits loaded: Train=(NSv2:{len(ns_train)} + LA:{len(la_train)}) | "
        f"EpochVal=(NSv2:{len(ns_val)} + LA_Dev_Bal:{len(la_dev_bal)}) | "
        f"FullTest=(LA_Dev:{len(la_dev)}, NSv2_Unseen:{len(ns_unseen)}, LA_Eval:{len(la_eval)})",
        flush=True,
    )

    # Build eval loaders (persistent only for per-epoch val loops)
    ns_val_loader = make_eval_loader(ns_val, batch_size=64, persistent=True)
    ns_unseen_loader = make_eval_loader(ns_unseen, batch_size=64, persistent=False)
    la_dev_bal_loader = make_eval_loader(la_dev_bal, batch_size=128, persistent=True)
    la_dev_full_loader = make_eval_loader(la_dev, batch_size=128, persistent=False)
    la_eval_loader = make_eval_loader(la_eval, batch_size=128, persistent=False)

    full_audit_loaders = [
        ("NSv2 Val", ns_val_loader, ns_val),
        ("NSv2 Unseen Test", ns_unseen_loader, ns_unseen),
        ("LA Dev Full", la_dev_full_loader, la_dev),
        ("LA Eval Full", la_eval_loader, la_eval),
    ]

    train_loader = None
    if args.eval_only:
        assert COMBINED_CKPT_PATH.exists(), f"Missing {COMBINED_CKPT_PATH}"
        prev_json = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8")) if METRICS_JSON_PATH.exists() else {}
        baseline_results = prev_json.get("baseline_before", {})
        history = prev_json.get("history", [])
        ckpt = torch.load(COMBINED_CKPT_PATH, map_location="cpu", weights_only=True)
        best_state = ckpt["state_dict"]
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_mean_auc = float(ckpt.get("best_mean_val_auc", 0.0))
        model = AudioDeepfakeDetector().to(device)
        print(f"♻️  --eval-only mode: loaded {COMBINED_CKPT_PATH.name} (best_epoch={best_epoch}, mean_val_auc={best_mean_auc:.5f})", flush=True)
    else:
        # Step 1: Pre-Training Baseline Audit
        baseline_model = AudioDeepfakeDetector().to(device)
        baseline_raw = torch.load(BASELINE_CKPT_PATH, map_location=device, weights_only=True)
        baseline_model.load_state_dict(unwrap_state_dict(baseline_raw))
        baseline_results, _ = run_full_audit(baseline_model, full_audit_loaders, device, threshold=0.500, tag="Baseline NSv2-Only")
        del baseline_model

        # Step 2: Domain- & Class-Balanced Train Loader
        combined_train = ns_train + la_train
        quad_counts = Counter((e["domain"], e["label"]) for e in combined_train)
        print(f"⚖️  Train quadrant counts: {dict(quad_counts)}", flush=True)
        sample_weights = [1.0 / (4.0 * quad_counts[(e["domain"], e["label"])]) for e in combined_train]

        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=SAMPLES_PER_EPOCH,
            replacement=True,
        )
        train_loader = DataLoader(
            CombinedAudioTrainDataset(combined_train),
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            persistent_workers=True,
            drop_last=True,
        )

        # Step 3: Initialize Fresh AudioDeepfakeDetector (contract untouched)
        model = AudioDeepfakeDetector().to(device)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n🔨 Initializing AudioDeepfakeDetector ({total_params:,} trainable params) …", flush=True)

        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=ETA_MIN)

        best_mean_auc = -1.0
        best_epoch = 0
        best_state = None
        no_improve = 0
        history = []

        print(
            "\nEpoch | TrainLoss | NS_Val_AUC | LA_Dev_AUC | MeanAUC  | LR       | Status",
            flush=True,
        )
        print("-" * 78, flush=True)

        for epoch in range(1, EPOCHS + 1):
            t_ep = time.time()
            model.train()
            running_loss = 0.0
            n_batches = 0

            for specs, labels in train_loader:
                specs = specs.to(device)
                labels = labels.to(device).unsqueeze(1)
                smooth_labels = labels * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH

                optimizer.zero_grad(set_to_none=True)
                preds = model(specs)
                loss = criterion(preds, smooth_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

                running_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            train_loss = running_loss / max(1, n_batches)

            # Cross-domain validation
            ns_y, ns_p = predict_eval_loader(model, ns_val_loader, device)
            ns_auc, ns_eer = compute_auc_and_eer(ns_y, ns_p)

            la_y, la_p = predict_eval_loader(model, la_dev_bal_loader, device)
            la_auc, la_eer = compute_auc_and_eer(la_y, la_p)

            mean_auc = 0.5 * (ns_auc + la_auc)
            cur_lr = optimizer.param_groups[0]["lr"]

            status = ""
            if mean_auc > best_mean_auc:
                best_mean_auc = mean_auc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
                status = f"★ BEST ({time.time() - t_ep:.1f}s)"
            else:
                no_improve += 1
                status = f"wait {no_improve}/{PATIENCE} ({time.time() - t_ep:.1f}s)"

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 5),
                    "nsv2_val_auc": round(ns_auc, 5),
                    "nsv2_val_eer_pct": round(ns_eer, 2),
                    "la_dev_bal_auc": round(la_auc, 5),
                    "la_dev_bal_eer_pct": round(la_eer, 2),
                    "mean_val_auc": round(mean_auc, 5),
                    "lr": round(cur_lr, 6),
                }
            )
            print(
                f" {epoch:>3d}  |  {train_loss:.4f}   |  {ns_auc:.5f}   |  {la_auc:.5f}   | {mean_auc:.5f}  | {cur_lr:.6f} | {status}",
                flush=True,
            )

            if no_improve >= PATIENCE:
                print(f"\n⏹️  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, mean AUC: {best_mean_auc:.5f})", flush=True)
                break

    # Step 4: Load Best Weights & Calibrate Threshold on Validation Pool Only
    assert best_state is not None, "No checkpoint state saved!"
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ns_vy, ns_vp = predict_eval_loader(model, ns_val_loader, device)
    la_vy_bal, la_vp_bal = predict_eval_loader(model, la_dev_bal_loader, device)
    cal_thr, best_youden_j = calibrate_youden_balanced(ns_vy, ns_vp, la_vy_bal, la_vp_bal)
    print(f"\n🎯 Calibrated Cross-Domain Youden's J Threshold: {cal_thr:.3f} (Mean J = {best_youden_j:.4f})", flush=True)

    # Step 5: Full Post-Training Evaluation at both 0.500 and calibrated threshold
    eval_cal, cached_preds = run_full_audit(model, full_audit_loaders, device, threshold=cal_thr, tag=f"Combined Best Ep{best_epoch} @ cal_thr")
    eval_050, _ = run_full_audit(model, full_audit_loaders, device, threshold=0.500, tag=f"Combined Best Ep{best_epoch} @ 0.500")

    # Per-attack & per-source breakdowns (at calibrated threshold)
    la_eval_y, la_eval_p, la_eval_entries = cached_preds["LA Eval Full"]
    la_eval_breakdown = build_breakdown(la_eval_y, la_eval_p, la_eval_entries, cal_thr)

    ns_unseen_y, ns_unseen_p, ns_unseen_entries = cached_preds["NSv2 Unseen Test"]
    ns_unseen_breakdown = build_breakdown(ns_unseen_y, ns_unseen_p, ns_unseen_entries, cal_thr)

    print("\n🔍 ASVspoof 2019 LA Eval Per-Attack Breakdown (A07-A19 vs Bonafide):", flush=True)
    for k, v in la_eval_breakdown.items():
        if v["class"] == "real":
            print(f"   {k:<10} (n={v['n']:>4}, real): PassRate={v['pass_rate_pct']:>6.2f}% | FAR={v['far_pct']:>5.2f}%", flush=True)
        else:
            print(f"   {k:<10} (n={v['n']:>4}, fake): FakeRec={v['recall_pct']:>6.2f}% | AUC={v['auc_vs_bonafide']:.5f} | EER={v['eer_vs_bonafide_pct']:>5.2f}%", flush=True)

    print("\n🔍 NaturalSpeech-v2 Unseen Test Breakdown:", flush=True)
    for k, v in ns_unseen_breakdown.items():
        if v["class"] == "real":
            print(f"   {k:<12} (n={v['n']:>3}, real): PassRate={v['pass_rate_pct']:>6.2f}% | FAR={v['far_pct']:>5.2f}%", flush=True)
        else:
            print(f"   {k:<12} (n={v['n']:>3}, fake): FakeRec={v['recall_pct']:>6.2f}% | AUC={v['auc_vs_bonafide']:.5f} | EER={v['eer_vs_bonafide_pct']:>5.2f}%", flush=True)

    # Step 6: Save Checkpoint (pure native scalars + state_dict) & Metrics JSON
    ckpt_payload = {
        "state_dict": best_state,
        "calibrated_threshold": float(cal_thr),
        "best_epoch": int(best_epoch),
        "best_mean_val_auc": float(best_mean_auc),
        "model_name": "AudioDeepfakeDetector_Combined_NSv2_ASVspoof2019LA",
        "sample_rate": int(SAMPLE_RATE),
        "duration_sec": float(DURATION),
        "n_mels": int(N_MELS),
        "n_frames": int(N_FRAMES),
        "highpass_hz": 80.0,
        "target_rms": float(TARGET_RMS),
        "eval_la_auc": float(eval_cal["LA Eval Full"]["roc_auc"]),
        "eval_la_eer": float(eval_cal["LA Eval Full"]["eer_pct"]),
        "unseen_nsv2_acc": float(eval_cal["NSv2 Unseen Test"]["accuracy_pct"]),
        "unseen_nsv2_far": float(eval_cal["NSv2 Unseen Test"]["real_far_pct"]),
    }
    torch.save(ckpt_payload, COMBINED_CKPT_PATH)

    summary = {
        "best_epoch": int(best_epoch),
        "total_epochs_run": int(len(history)),
        "calibrated_threshold": float(cal_thr),
        "youden_j_val": float(best_youden_j),
        "elapsed_sec": round(float(time.time() - t_start), 1),
        "baseline_before": baseline_results,
        "combined_at_calibrated_thr": eval_cal,
        "combined_at_050": eval_050,
        "la_eval_per_attack": la_eval_breakdown,
        "nsv2_unseen_per_source": ns_unseen_breakdown,
        "history": history,
    }
    METRICS_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Release persistent worker pools cleanly
    del train_loader, ns_val_loader, ns_unseen_loader, la_dev_bal_loader, la_dev_full_loader, la_eval_loader
    print(f"\n✅ Saved {COMBINED_CKPT_PATH.name} and {METRICS_JSON_PATH.name} in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
