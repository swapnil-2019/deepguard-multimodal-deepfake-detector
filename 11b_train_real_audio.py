#!/usr/bin/env python3
"""
11b_train_real_audio.py — 30-Epoch Fake-Mamba Audio Training with Real Mic Augmentations
═══════════════════════════════════════════════════════════════════════════════════════
Implements robust waveform-level microphone & codec augmentations on raw 16kHz WAVs:
  1. Speech RMS Loudness Normalization (levels studio vs. laptop mics)
  2. Random Gain Jitter (0.4x - 1.4x)
  3. Random Gentle Room Noise (SNR 18 - 35 dB)
  4. Random Mild Bandpass EQ (100 Hz - 7200 Hz for AAC/laptop mic simulation)
  5. SpecAugment (Frequency & Time Masking on Log-Mel Spectrograms)
  6. Label Smoothing (0.05) with AdamW + CosineAnnealingLR(T_max=30)
  7. Optimal Youden's J Threshold Calibration -> audio_threshold.json & best_audio_detector.pth
"""

import os
import sys
import time
import json
import wave
import random
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ── Device & Reproducibility ─────────────────────────────────────────────────
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🖥️  Audio Training Device: {device}")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Audio Parameters ─────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
DURATION    = 2.0
N_SAMPLES   = int(SAMPLE_RATE * DURATION)  # 32000
N_MELS      = 64
N_FRAMES    = 63
N_FFT       = 1024
HOP_LENGTH  = N_SAMPLES // N_FRAMES
WIN_LENGTH  = N_FFT
TARGET_RMS  = 0.08

BATCH_SIZE  = 64
EPOCHS      = 30
LR          = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.05
MODEL_PATH  = Path("best_audio_detector.pth")
THRESH_PATH = Path("audio_threshold.json")

# ── Load Audio Model ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("audio_detector", "10_audio_detector.py")
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
AudioDeepfakeDetector = _mod.AudioDeepfakeDetector


# ── Mel Filterbank ───────────────────────────────────────────────────────────
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def build_mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    low_mel  = hz_to_mel(0)
    high_mel = hz_to_mel(sr / 2)
    mel_pts  = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts   = mel_to_hz(mel_pts)
    bin_pts  = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_m_minus = bin_pts[m - 1]
        f_m       = bin_pts[m]
        f_m_plus  = bin_pts[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                fb[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                fb[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return fb

MEL_FB = build_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS)
HANN_WIN = 0.5 * (1 - np.cos(2 * np.pi * np.arange(WIN_LENGTH) / (WIN_LENGTH - 1))).astype(np.float32)


# ── Signal Processing & Augmentations ─────────────────────────────────────────

def load_raw_wav(path: Path) -> np.ndarray:
    """Loads 16kHz mono audio padded/cropped to exactly 32,000 samples."""
    try:
        with wave.open(str(path), "rb") as wf:
            sr    = wf.getframerate()
            n_ch  = wf.getnchannels()
            n_frm = wf.getnframes()
            raw   = wf.readframes(n_frm)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch == 2:
            samples = samples.reshape(-1, 2).mean(axis=1)
        if sr != SAMPLE_RATE:
            ratio = SAMPLE_RATE / sr
            new_len = int(len(samples) * ratio)
            samples = np.interp(
                np.linspace(0, len(samples) - 1, new_len),
                np.arange(len(samples)),
                samples
            )
        if len(samples) < N_SAMPLES:
            samples = np.pad(samples, (0, N_SAMPLES - len(samples)))
        else:
            samples = samples[:N_SAMPLES]
        return samples
    except Exception:
        return np.zeros(N_SAMPLES, dtype=np.float32)


def normalize_speech_rms(signal: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    """RMS loudness normalization: levels quiet laptop microphones with loud studio audio."""
    current_rms = np.sqrt(np.mean(signal ** 2))
    if current_rms > 1e-4:
        signal = signal * (target_rms / current_rms)
    return np.clip(signal, -1.0, 1.0)


def apply_waveform_augmentations(signal: np.ndarray) -> np.ndarray:
    """
    Applies realistic microphone & indoor acoustic augmentations:
      1. RMS Loudness Normalization
      2. Gain jitter (0.4x - 1.4x)
      3. Mild Room Noise (SNR 18 - 35 dB)
      4. Bandpass EQ filter (100 Hz - 7200 Hz) simulating MacBook mic & AAC compression
    """
    # 1. Normalize RMS first
    signal = normalize_speech_rms(signal, TARGET_RMS)

    # 2. Gain Jitter (70% probability)
    if random.random() < 0.70:
        gain = random.uniform(0.4, 1.4)
        signal = np.clip(signal * gain, -1.0, 1.0)

    # 3. Room Noise Simulation (50% probability)
    if random.random() < 0.50:
        snr_db = random.uniform(18.0, 35.0)
        sig_pwr = np.mean(signal ** 2)
        if sig_pwr > 1e-5:
            noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
            noise = np.random.normal(0, np.sqrt(noise_pwr), size=len(signal)).astype(np.float32)
            signal = np.clip(signal + noise, -1.0, 1.0)

    # 4. Bandpass EQ (MacBook Mic & Codec Simulation, 50% probability)
    if random.random() < 0.50:
        fft = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / SAMPLE_RATE)
        low_cut = random.uniform(80.0, 150.0)
        high_cut = random.uniform(6000.0, 7500.0)
        mask = np.ones_like(freqs)
        mask[freqs < low_cut] *= np.linspace(0.1, 1.0, np.sum(freqs < low_cut))
        mask[freqs > high_cut] *= np.linspace(1.0, 0.1, np.sum(freqs > high_cut))
        signal = np.fft.irfft(fft * mask, n=len(signal)).astype(np.float32)
        signal = np.clip(signal, -1.0, 1.0)

    return signal


def signal_to_logmel(signal: np.ndarray) -> torch.Tensor:
    """Converts 1D audio waveform to (1, 64, 63) normalized Log-Mel Spectrogram."""
    n_frames = 1 + (len(signal) - WIN_LENGTH) // HOP_LENGTH
    frames = np.stack([
        signal[i * HOP_LENGTH: i * HOP_LENGTH + WIN_LENGTH] * HANN_WIN
        for i in range(n_frames)
    ])
    spec = np.abs(np.fft.rfft(frames, n=N_FFT)).T
    mel  = MEL_FB @ spec
    mel  = np.maximum(mel, 1e-10)
    logm = np.log(mel)
    logm = (logm - logm.mean()) / (logm.std() + 1e-8)
    
    t_dim = logm.shape[1]
    if t_dim >= N_FRAMES:
        logm = logm[:, :N_FRAMES]
    else:
        logm = np.pad(logm, ((0, 0), (0, N_FRAMES - t_dim)))
    return torch.tensor(logm, dtype=torch.float32).unsqueeze(0)


def apply_spec_augment(spec: torch.Tensor) -> torch.Tensor:
    """SpecAugment: random frequency and time masking."""
    spec = spec.clone()
    if random.random() < 0.5:
        f_len = random.randint(4, 10)
        f_start = random.randint(0, max(1, N_MELS - f_len))
        spec[:, f_start : f_start + f_len, :] = 0.0
    if random.random() < 0.5:
        t_len = random.randint(4, 10)
        t_start = random.randint(0, max(1, N_FRAMES - t_len))
        spec[:, :, t_start : t_start + t_len] = 0.0
    return spec


# ── In-Memory Waveform Dataset ───────────────────────────────────────────────

class RealAudioWaveformDataset(Dataset):
    def __init__(self, file_list, augment: bool = True):
        self.augment = augment
        self.raw_signals = []
        self.labels = []
        print(f"  Preloading {len(file_list)} raw 16kHz WAVs into RAM …", end="", flush=True)
        t0 = time.time()
        for wpath, label in file_list:
            sig = load_raw_wav(wpath)
            self.raw_signals.append(sig)
            self.labels.append(label)
        print(f" done in {time.time()-t0:.1f}s ✓")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sig = self.raw_signals[idx].copy()
        if self.augment:
            sig = apply_waveform_augmentations(sig)
        else:
            sig = normalize_speech_rms(sig, TARGET_RMS)

        logmel = signal_to_logmel(sig)
        if self.augment:
            logmel = apply_spec_augment(logmel)

        return logmel, torch.tensor(self.labels[idx], dtype=torch.float32)


# ── Training & Calibration Routine ──────────────────────────────────────────

def train_audio_model():
    print(f"\n📦  Loading raw audio datasets from real_audio_dataset / raw_audio_echoguard …")
    base_data = Path("raw_audio_echoguard/NaturalSpeech-v2")
    if not base_data.exists():
        base_data = Path("real_audio_dataset")

    train_files = []
    val_files = []

    for sp, flist in [("train", train_files), ("val", val_files)]:
        for cat, label in [("real", 0.0), ("fake", 1.0)]:
            cat_dir = base_data / sp / cat
            if cat_dir.exists():
                for w in sorted(cat_dir.glob("*.wav")):
                    flist.append((w, label))

    print(f"  Found {len(train_files)} train WAVs and {len(val_files)} val WAVs.")

    train_ds = RealAudioWaveformDataset(train_files, augment=True)
    val_ds   = RealAudioWaveformDataset(val_files, augment=False)

    train_labels = [int(l) for l in train_ds.labels]
    class_counts = [max(1, train_labels.count(0)), max(1, train_labels.count(1))]
    weights = [1.0 / class_counts[l] for l in train_labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,   num_workers=0)

    model = AudioDeepfakeDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.BCELoss()

    best_val_acc = 0.0
    best_opt_thresh = 0.50

    print(f"\n🏋️  Training AudioDeepfakeDetector for {EPOCHS} epochs (with Label Smoothing={LABEL_SMOOTH}) …")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        tr_loss = tr_correct = tr_total = 0

        for specs, labels in train_loader:
            specs, labels = specs.to(device), labels.to(device)
            # Label smoothing
            smooth_labels = labels * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH

            optimizer.zero_grad()
            preds = model(specs).squeeze(1)
            loss = criterion(preds, smooth_labels)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * len(labels)
            tr_correct += ((preds >= 0.5).float() == labels).sum().item()
            tr_total += len(labels)

        scheduler.step()
        tr_loss /= max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        # Validation
        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for specs, labels in val_loader:
                specs = specs.to(device)
                probs = model(specs).squeeze(1)
                val_probs.extend(probs.cpu().numpy().tolist())
                val_labels.extend(labels.numpy().tolist())

        val_probs = np.array(val_probs)
        val_labels = np.array(val_labels)
        raw_val_acc = ((val_probs >= 0.5).astype(int) == val_labels.astype(int)).mean() * 100.0

        elapsed = time.time() - t0
        print(f"    Epoch {epoch:02d}/{EPOCHS} | TrLoss: {tr_loss:.4f} | TrAcc: {tr_acc * 100:.1f}% | ValAcc (0.50): {raw_val_acc:.1f}% ({elapsed:.1f}s)")

        if raw_val_acc >= best_val_acc:
            best_val_acc = raw_val_acc
            torch.save(model.state_dict(), MODEL_PATH)

    # ── Post-Training Youden's J Calibration ──────────────────────────────────
    print(f"\n🎯  Calibrating Optimal Youden's J Threshold on Validation Set …")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    val_probs, val_labels = [], []
    with torch.no_grad():
        for specs, labels in val_loader:
            specs = specs.to(device)
            probs = model(specs).squeeze(1)
            val_probs.extend(probs.cpu().numpy().tolist())
            val_labels.extend(labels.numpy().tolist())

    val_probs = np.array(val_probs)
    val_labels = np.array(val_labels)

    best_j = -999.0
    opt_thr = 0.50
    opt_acc = 0.0
    opt_far = 0.0
    opt_tpr = 0.0

    for thr in np.linspace(0.15, 0.85, 71):
        preds = (val_probs >= thr).astype(int)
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
            opt_thr = thr
            opt_acc = acc
            opt_far = far
            opt_tpr = tpr * 100.0

    print(f"   Optimal Youden Threshold tau_A : {opt_thr:.3f}")
    print(f"   Validation Accuracy           : {opt_acc:.2f}%")
    print(f"   Fake Recall (TPR)             : {opt_tpr:.2f}%")
    print(f"   Real False-Alarm Rate (FAR)   : {opt_far:.2f}%")

    thresh_data = {
        "audio_threshold": round(float(opt_thr), 3),
        "val_accuracy": round(float(opt_acc), 2),
        "real_far": round(float(opt_far), 2),
        "recall": round(float(opt_tpr), 2),
        "target_speech_rms": TARGET_RMS,
        "epochs": EPOCHS,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(THRESH_PATH, "w") as f:
        json.dump(thresh_data, f, indent=2)
    with open("audio_config.json", "w") as f:
        json.dump(thresh_data, f, indent=2)

    print(f"✅  Saved {MODEL_PATH.name} and {THRESH_PATH.name} successfully!")


if __name__ == "__main__":
    train_audio_model()
