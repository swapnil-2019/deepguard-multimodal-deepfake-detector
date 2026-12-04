"""
app.py — DeepGuard — Multimodal Audio–Video Deepfake Detector
══════════════════════════════════════════════════════════════
Next-Generation State Space Architecture for Real-Time Multimodal Deepfake Forensics

Capabilities:
1. 32-Frame Visual Spatiotemporal Analysis:
   - Fine-tuned ResNet-18 (layer3+4) robust to webcam, compression, & low-res frames
   - MTCNN (device="cpu") with fast 720px scaling for 1080p/Photo Booth .mov recordings
   - 2-layer Bidirectional Mamba (Paper [1] Fake-Mamba S6) + BiLSTM Hybrid
   - 32-frame suspicion timeline, velocity rates (|ΔP_t|), and Early Warning Lead Time
2. Vocal Acoustic Analysis:
   - Multi-window 16kHz audio scanning (picks top speech windows by RMS energy)
   - Real-time speech silence detection (RMS < 0.005 -> "SILENT / NO SPEECH")
   - 64-band Log-Mel Spectrogram + 2D CNN + BiMamba-BiGRU sequence model
3. Real Audio-Visual Lip-Sync & Consistency Analyzer (sync_analyzer.py):
   - 32-step visual lip-motion energy curve L_t (normalized optical motion in mouth ROI)
   - 32-step acoustic speech envelope A_t (short-time vocal energy)
   - Lag-tolerant cross-correlation r_sync in [-2, +2] & Disagreement D_AV = |P_A - P_V|
4. 3-Way Audio-Visual Fusion (Synopsis Eq. 2.1-2.3):
   - Mode 1: Early Fusion (Shared Token BiMamba)
   - Mode 2: Adaptive Late Fusion with Disagreement Metric D_AV = |P_A - P_V|
   - Mode 3: Proposed Intermediate BiCrossMamba Fusion (F_A || F_V || F_cross || D_AV)
5. 4 Unmistakable Top-Level Verdict Cards:
   - Card 1: Overall Multimodal Verdict + Diagnostic Reason
   - Card 2: Visual Face Check + Timeline
   - Card 3: Audio Voice Check + Multi-Window Status
   - Card 4: Audio-Visual Sync Check + Dual-Curve Sync Chart
"""

import os
import sys
from pathlib import Path

# Auto-switch to workspace virtualenv if running outside .venv or missing torch
_BASE_DIR = Path(__file__).resolve().parent
_VENV_PY = _BASE_DIR / ".venv" / "bin" / "python"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    try:
        import torch
    except ImportError:
        os.execv(str(_VENV_PY), [str(_VENV_PY), str(Path(__file__).resolve())] + sys.argv[1:])

import json
import uuid
import tempfile
import shutil
import io
import wave
import subprocess
import email
import email.parser
import email.policy
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from importlib.util import spec_from_file_location, module_from_spec

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights
from PIL import Image
from facenet_pytorch import MTCNN
import imageio_ffmpeg

# Import sync analyzer
import sync_analyzer

# ── Paths & Device ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "uploads"
BENCHMARK_JSON = BASE_DIR / "synopsis_metrics.json"

FINETUNED_BACKBONE_PATH = BASE_DIR / "resnet18_finetuned.pth"
VIDEO_MODEL_PATH = BASE_DIR / "best_video_detector.pth"
VIDEO_CONFIG_PATH = BASE_DIR / "video_config.json"
AUDIO_MODEL_PATH = BASE_DIR / "best_audio_detector.pth"
MULTIMODAL_MODEL_PATH = BASE_DIR / "best_multimodal_mamba.pth"

SAMPLE_FILES = {
    "real_video": BASE_DIR / "sample_real_video.mp4",
    "fake_video": BASE_DIR / "sample_fake_video.mp4",
}

UPLOADS_DIR.mkdir(exist_ok=True)
PORT = int(os.environ.get("PORT", 8080))
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🖥️   Compute device : {device}")
print(f"🎬  Bundled FFmpeg : {FFMPEG_EXE}")

# Dynamic module loaders
def _load_module(name, filename):
    spec = spec_from_file_location(name, BASE_DIR / filename)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_vid_mod = _load_module("_04_video_detector", "04_video_detector.py")
_aud_mod = _load_module("_10_audio_detector", "10_audio_detector.py")
_mm_mod  = _load_module("_12_multimodal_detector", "12_multimodal_detector.py")

VideoDeepfakeDetector = _vid_mod.VideoDeepfakeDetector
AudioDeepfakeDetector = _aud_mod.AudioDeepfakeDetector
MultimodalMambaFusion = _mm_mod.MultimodalMambaFusion

# ── Singleton Model Instances ────────────────────────────────────────────────
print("🔨  Loading ResNet-18 visual backbone …")
_backbone = models.resnet18()
_backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
if FINETUNED_BACKBONE_PATH.exists():
    try:
        _backbone.load_state_dict(torch.load(FINETUNED_BACKBONE_PATH, map_location=device, weights_only=True))
        print(f"    ✅  Fine-tuned ResNet-18 backbone loaded ({FINETUNED_BACKBONE_PATH.name})")
    except Exception as e:
        print(f"    ⚠️  Backbone notice: {e}")
else:
    _backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)

_backbone.fc = nn.Identity()
_backbone = _backbone.to(device).eval()
for p in _backbone.parameters():
    p.requires_grad_(False)

print("🔨  Loading MTCNN face extractor (CPU, min_face_size=20) …")
_mtcnn = MTCNN(keep_all=True, min_face_size=20, device="cpu", post_process=False)

print("🔨  Loading 32-Frame Visual BiMamba-BiLSTM Detector …")
_video_model = VideoDeepfakeDetector().to(device)
_ckpt_threshold = None
if VIDEO_MODEL_PATH.exists():
    try:
        _v_ckpt = torch.load(VIDEO_MODEL_PATH, map_location=device, weights_only=True)
        if isinstance(_v_ckpt, dict) and "state_dict" in _v_ckpt:
            _video_model.load_state_dict(_v_ckpt["state_dict"])
            if "calibrated_threshold" in _v_ckpt:
                _ckpt_threshold = float(_v_ckpt["calibrated_threshold"])
        else:
            _video_model.load_state_dict(_v_ckpt)
        print(f"    ✅  Visual BiMamba weights loaded ({VIDEO_MODEL_PATH.name})")
    except Exception as e:
        print(f"    ⚠️  Visual weights notice: {e}")
_video_model.eval()

# Calibrated visual threshold (prefer checkpoint metadata, then video_config.json)
VISUAL_THRESHOLD = 0.75
if _ckpt_threshold is not None:
    VISUAL_THRESHOLD = _ckpt_threshold
    print(f"    ✅  Visual decision threshold calibrated (checkpoint): {VISUAL_THRESHOLD:.3f}")
elif VIDEO_CONFIG_PATH.exists():
    try:
        with open(VIDEO_CONFIG_PATH) as f:
            v_cfg = json.load(f)
            VISUAL_THRESHOLD = float(v_cfg.get("visual_threshold", 0.75))
            print(f"    ✅  Visual decision threshold calibrated: {VISUAL_THRESHOLD:.3f}")
    except Exception:
        pass

AUDIO_THRESHOLD_PATH = BASE_DIR / "audio_threshold.json"
AUDIO_CONFIG_PATH = BASE_DIR / "audio_config.json"

print("🔨  Loading Fake-Mamba Audio Deepfake Detector …")
_audio_model = AudioDeepfakeDetector().to(device)
_a_ckpt_threshold = None
if AUDIO_MODEL_PATH.exists():
    try:
        _a_ckpt = torch.load(AUDIO_MODEL_PATH, map_location=device, weights_only=True)
        if isinstance(_a_ckpt, dict) and "state_dict" in _a_ckpt:
            _audio_model.load_state_dict(_a_ckpt["state_dict"])
            if "calibrated_threshold" in _a_ckpt:
                _a_ckpt_threshold = float(_a_ckpt["calibrated_threshold"])
        else:
            _audio_model.load_state_dict(_a_ckpt)
        print(f"    ✅  Audio Fake-Mamba weights loaded ({AUDIO_MODEL_PATH.name})")
    except Exception as e:
        print(f"    ⚠️  Audio weights notice: {e}")
_audio_model.eval()

AUDIO_THRESHOLD = 0.50
if _a_ckpt_threshold is not None:
    AUDIO_THRESHOLD = _a_ckpt_threshold
    print(f"    ✅  Audio decision threshold calibrated (checkpoint): {AUDIO_THRESHOLD:.3f}")
else:
    for a_path in [AUDIO_THRESHOLD_PATH, AUDIO_CONFIG_PATH]:
        if a_path.exists():
            try:
                with open(a_path) as f:
                    a_cfg = json.load(f)
                    AUDIO_THRESHOLD = float(a_cfg.get("audio_threshold", 0.50))
                    print(f"    ✅  Audio decision threshold calibrated: {AUDIO_THRESHOLD:.3f}")
                    break
            except Exception:
                pass

print("🔨  Loading Multimodal BiCrossMamba Fusion Engine …")
_multimodal_model = MultimodalMambaFusion().to(device)
if MULTIMODAL_MODEL_PATH.exists():
    try:
        _multimodal_model.load_state_dict(torch.load(MULTIMODAL_MODEL_PATH, map_location=device, weights_only=True))
        print(f"    ✅  Multimodal Mamba weights loaded ({MULTIMODAL_MODEL_PATH.name})")
    except Exception:
        pass
_multimodal_model.eval()

# ── Mel Spectrogram Filters ──────────────────────────────────────────────────
_HAN_WIN = np.hanning(1024)
def _build_mel_fb():
    low, high, n_mels, sr = 0.0, 8000.0, 64, 16000
    m_low = 2595.0 * np.log10(1.0 + low / 700.0)
    m_high = 2595.0 * np.log10(1.0 + high / 700.0)
    m_pts = np.linspace(m_low, m_high, n_mels + 2)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    b = np.floor((1024 + 1) * f_pts / sr).astype(int)
    fb = np.zeros((n_mels, 513), dtype=np.float32)
    for m in range(1, n_mels + 1):
        for k in range(b[m - 1], b[m]):
            fb[m - 1, k] = (k - b[m - 1]) / max(b[m] - b[m - 1], 1)
        for k in range(b[m], b[m + 1]):
            fb[m - 1, k] = (b[m + 1] - k) / max(b[m + 1] - b[m], 1)
    return fb

_MEL_FB = _build_mel_fb()
_lock = threading.Lock()
FPS = 16.0
MS_PER_FRAME = 1000.0 / FPS  # 62.5 ms


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO PROCESSING PIPELINE (32 FRAMES, MTCNN CPU, 720p FAST-SCALING)
# ─────────────────────────────────────────────────────────────────────────────

def extract_video_frames(video_path: str, n_frames: int = 32):
    """Samples n_frames evenly spaced from the video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return [], 0
    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, bgr = cap.read()
        if ret and bgr is not None:
            frames.append(bgr)
        elif frames:
            frames.append(frames[-1].copy())
        else:
            frames.append(np.zeros((320, 320, 3), np.uint8))
    cap.release()
    return frames, total


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

def center_crop_tensor(bgr, size: int = 224):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).float()


def run_visual_pipeline_32(video_path: str):
    """
    Extracts 32-frame sequence with high-res fast-scaling, 20% margin expansion,
    landmarks extraction, ResNet-18 spatial features, and Visual BiMamba-BiLSTM.
    """
    frames, total_frames = extract_video_frames(video_path, n_frames=32)
    if not frames:
        return None, [], [], 0, 0, None, [], [], [], {"is_blank": True, "reason": "No frames decoded"}

    # ── Upfront Blank / Pitch-Black / Static Video Check ──
    frame_means = [float(np.mean(f)) for f in frames]
    mean_brightness = float(np.mean(frame_means))
    pixel_stds = [float(np.std(f)) for f in frames]
    mean_pixel_std = float(np.mean(pixel_stds))
    is_blank = (mean_brightness < 8.0) or (mean_pixel_std < 3.0)

    v_meta = {
        "is_blank": is_blank,
        "mean_brightness": round(mean_brightness, 2),
        "pixel_std": round(mean_pixel_std, 2)
    }

    if is_blank:
        return None, [], [], len(frames), 0, None, frames, [], [], v_meta

    tensors = []
    faces_found = 0
    landmarks_list = []
    boxes_list = []

    for bgr in frames:
        h, w = bgr.shape[:2]
        
        # High-res optimization: detect faces on 720px copy for 1080p/Photo Booth frames
        if w > 720:
            scale = 720.0 / w
            small_bgr = cv2.resize(bgr, (720, int(h * scale)), interpolation=cv2.INTER_LINEAR)
            rgb_pil = Image.fromarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))
            boxes, probs, landmarks = _mtcnn.detect(rgb_pil, landmarks=True)
            if boxes is not None and len(boxes) > 0:
                boxes = boxes / scale
                landmarks = landmarks / scale
        else:
            rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            boxes, probs, landmarks = _mtcnn.detect(rgb_pil, landmarks=True)

        if boxes is not None and len(boxes) > 0 and probs[0] is not None and probs[0] > 0.45:
            # Pick largest detected face
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
            best_idx = int(np.argmax(areas))
            b = boxes[best_idx]
            lm = landmarks[best_idx] if landmarks is not None else None

            bw = b[2] - b[0]
            bh = b[3] - b[1]
            box_area = bw * bh
            frame_area = w * h
            area_ratio = box_area / max(frame_area, 1)

            # ANTI-DOUBLE-CROP CHECK (if already a tightly cropped face)
            if area_ratio >= 0.45 or (min(w, h) <= 280 and 0.75 <= w / h <= 1.33):
                face_t = center_crop_tensor(bgr, size=224)
            else:
                # Square 20% margin expansion centered on face (preserves aspect ratio)
                cx = (b[0] + b[2]) / 2.0
                cy = (b[1] + b[3]) / 2.0
                side = max(bw, bh) * 1.20
                nx1 = max(0, int(cx - side / 2.0))
                ny1 = max(0, int(cy - side / 2.0))
                nx2 = min(w, int(cx + side / 2.0))
                ny2 = min(h, int(cy + side / 2.0))
                crop = bgr[ny1:ny2, nx1:nx2]
                face_t = center_crop_tensor(crop, size=224)

            faces_found += 1
            landmarks_list.append(lm)
            boxes_list.append(b)
        else:
            face_t = center_crop_tensor(bgr, size=224)
            if min(w, h) <= 280 and 0.75 <= w / h <= 1.33:
                faces_found += 1
            landmarks_list.append(None)
            boxes_list.append(None)

        tensors.append(face_t)

    sequence = torch.stack(tensors, dim=0).to(device)  # (32, 3, 224, 224)
    with torch.no_grad():
        features = _backbone(sequence)                  # (32, 512)
        v_in = features.unsqueeze(0)                    # (1, 32, 512)
        video_prob, frame_probs, delta_rates, f_v, f_v_seq = _video_model.forward_full(v_in)

    p_seq = float(video_prob.cpu().item())
    f_arr = frame_probs.squeeze(0).cpu().numpy()
    top8_mean = float(np.mean(np.sort(f_arr)[-8:]))
    v_score = 0.60 * p_seq + 0.40 * top8_mean

    delt_arr = delta_rates.squeeze(0).cpu().numpy()
    f_scores = [round(float(p), 4) for p in f_arr]
    f_deltas = [round(float(d), 4) for d in delt_arr]

    return v_score, f_scores, f_deltas, len(frames), faces_found, (v_in, f_v, f_v_seq), frames, landmarks_list, boxes_list, v_meta


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO PROCESSING PIPELINE (16kHz, VAD, RMS NORMALIZATION, MULTI-WINDOW)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_speech_rms(signal: np.ndarray, target_rms: float = 0.08) -> np.ndarray:
    """RMS loudness normalization: levels quiet laptop microphones with loud studio audio."""
    current_rms = np.sqrt(np.mean(signal ** 2))
    if current_rms > 1e-4:
        signal = signal * (target_rms / current_rms)
    return np.clip(signal, -1.0, 1.0)


def extract_and_analyze_audio(video_path: str, tmp_dir: str):
    """
    Extracts 16kHz audio track via FFmpeg.
    Performs Voice Activity Detection (VAD) via short-time RMS (0.25s).
    If no audio or max RMS < 0.005 -> returns (None, None, "NO AUDIO / SILENT TRACK", samples, 0.0).
    Otherwise:
      - Strips leading & trailing silence
      - Normalizes active speech RMS to TARGET_RMS (0.08) matching training
      - Slides 2.0s windows and averages top active windows using AUDIO_THRESHOLD
    """
    audio_wav = os.path.join(tmp_dir, "extracted_soundtrack.wav")
    cmd = [
        FFMPEG_EXE, "-i", video_path,
        "-vn", "-af", "highpass=f=80", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_wav, "-y"
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not os.path.exists(audio_wav) or os.path.getsize(audio_wav) < 1000:
        return None, None, "NO AUDIO / SILENT TRACK", np.zeros(0, dtype=np.float32), 0.0, 0

    try:
        with wave.open(audio_wav, "rb") as w:
            raw = w.readframes(w.getnframes())
            sr = w.getframerate()
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None, None, "NO AUDIO / SILENT TRACK", np.zeros(0, dtype=np.float32), 0.0, 0

    total_samples = len(samples)
    if total_samples < int(sr * 0.3):
        return None, None, "NO AUDIO / SILENT TRACK", samples, 0.0, 0

    # Short-time RMS analysis across 0.25s frames (4000 samples)
    frame_sz = int(sr * 0.25)
    n_short_frames = total_samples // frame_sz
    if n_short_frames == 0:
        short_rms = [float(np.sqrt(np.mean(samples ** 2)))]
    else:
        short_rms = [
            float(np.sqrt(np.mean(samples[i * frame_sz : (i + 1) * frame_sz] ** 2)))
            for i in range(n_short_frames)
        ]
    max_speech_rms = float(np.max(short_rms)) if short_rms else 0.0

    # Pure silence / background room hum guard (< 0.005)
    if max_speech_rms < 0.005:
        return None, None, "NO AUDIO / SILENT TRACK", samples, max_speech_rms, 0

    # Silence Trimming: find first and last frame with RMS >= 0.003
    active_indices = [i for i, r in enumerate(short_rms) if r >= 0.003]
    if active_indices:
        start_samp = active_indices[0] * frame_sz
        end_samp = min(total_samples, (active_indices[-1] + 1) * frame_sz)
        speech_signal = samples[start_samp:end_samp]
    else:
        speech_signal = samples

    win_samples = sr * 2  # 2.0s = 32000 samples
    stride = sr * 1       # 1.0s stride

    # Slide 2.0-second windows over active speech
    windows = []
    if len(speech_signal) <= win_samples:
        padded = np.pad(speech_signal, (0, max(0, win_samples - len(speech_signal))))
        w_rms = float(np.sqrt(np.mean(padded[:win_samples] ** 2)))
        windows.append((padded[:win_samples], w_rms))
    else:
        for start in range(0, len(speech_signal) - win_samples + 1, stride):
            chunk = speech_signal[start : start + win_samples]
            w_rms = float(np.sqrt(np.mean(chunk ** 2)))
            if w_rms >= 0.004:
                windows.append((chunk, w_rms))
        if not windows:
            windows.append((speech_signal[:win_samples], max_speech_rms))

    # Rank by speech energy and select up to top 3 active windows
    windows.sort(key=lambda x: x[1], reverse=True)
    top_windows = windows[:3]

    window_scores = []
    tensors_list = []

    for chunk, _ in top_windows:
        # RMS loudness normalization to 0.08 (exact match with 11b_train_real_audio.py!)
        chunk_norm = normalize_speech_rms(chunk, target_rms=0.08)

        n_frames = 1 + (len(chunk_norm) - 1024) // 507
        frames_stft = np.stack([chunk_norm[i*507 : i*507+1024] * _HAN_WIN for i in range(n_frames)])
        spec = np.abs(np.fft.rfft(frames_stft, n=1024)).T
        mel = np.maximum(_MEL_FB @ spec, 1e-10)
        logm = np.log(mel)
        norm = (logm - logm.mean()) / (logm.std() + 1e-8)
        if norm.shape[1] < 63:
            norm = np.pad(norm, ((0, 0), (0, 63 - norm.shape[1])))
        else:
            norm = norm[:, :63]
        mel_tensor = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            sc_t, f_a, f_a_seq = _audio_model.forward_full(mel_tensor)
        window_scores.append(float(sc_t.cpu().item()))
        tensors_list.append((mel_tensor, f_a, f_a_seq))

    avg_audio_score = float(np.mean(window_scores))
    audio_status = "FAKE" if avg_audio_score >= AUDIO_THRESHOLD else "REAL"
    primary_tensors = tensors_list[0]

    return avg_audio_score, primary_tensors, audio_status, samples, max_speech_rms, len(top_windows)


# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED VIDEO ANALYSIS CONTROLLER (4 TOP-LEVEL VERDICT CARDS)
# ─────────────────────────────────────────────────────────────────────────────

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}

def analyze_media(file_path: str, filename: str, tmp_dir: str):
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        return {"error": f"Unsupported media format '{ext}'. Please upload video files (.mp4, .mov, .avi, .webm)."}

    with _lock:
        v_res = run_visual_pipeline_32(file_path)
        v_score, frame_scores, frame_deltas, frames_analyzed, faces_detected, v_tensors, frames, landmarks_list, boxes_list, v_meta = v_res
        audio_score, a_tensors, audio_status, audio_samples, max_speech_rms, active_windows_analyzed = extract_and_analyze_audio(file_path, tmp_dir)

    is_blank = v_meta.get("is_blank", False) if v_meta else False
    has_audio = (audio_score is not None and a_tensors is not None)
    is_audio_fake = (audio_score is not None and audio_score >= AUDIO_THRESHOLD)

    # ── CASE 1: BLANK / PITCH-BLACK VIDEO GUARD ──
    if is_blank:
        if not has_audio:
            verdict = "UNVERIFIABLE"
            status_color = "warning"
            diag = "UNVERIFIABLE — Blank / Pitch-Black Video & No Audio Track Detected"
        else:
            verdict = "UNVERIFIABLE"
            status_color = "warning"
            diag = f"UNVERIFIABLE — Pitch-Black Video Frames (Audio: {audio_status})"

        return {
            "overall_card": {
                "verdict": verdict,
                "status_color": status_color,
                "score": 0.0,
                "confidence_pct": 0.0,
                "diagnostic_reason": diag
            },
            "visual_card": {
                "status": "BLANK VIDEO",
                "score": 0.0,
                "score_pct": 0.0,
                "calibrated_threshold": round(VISUAL_THRESHOLD, 3),
                "faces_detected": 0,
                "frames_analyzed": frames_analyzed,
                "insufficient_faces": True,
                "quality_warning": f"Video frames are pitch-black/blank (Brightness: {v_meta.get('mean_brightness', 0.0)} < 8.0, Std: {v_meta.get('pixel_std', 0.0)} < 3.0).",
                "warning_lead_time_ms": 0.0,
                "risk_localization_window": "None (Blank Frames)",
                "frame_scores": [0.0] * 32,
                "frame_deltas": [0.0] * 31,
            },
            "audio_card": {
                "status": audio_status,
                "has_speech": has_audio,
                "score": round(audio_score, 4) if has_audio else None,
                "score_pct": round(audio_score * 100, 1) if has_audio else None,
                "rms_energy": round(float(max_speech_rms), 5),
                "active_windows_analyzed": active_windows_analyzed if has_audio else 0,
            },
            "sync_card": {
                "verdict": "N/A (BLANK VIDEO)",
                "status": "N/A",
                "sync_score": 0.0,
                "sync_correlation": 0.0,
                "dav_disagreement": 0.0,
                "lip_motion_curve": [0.0] * 32,
                "audio_energy_curve": [0.0] * 32,
                "diagnostic_note": "Lip-sync analysis bypassed due to blank video frames."
            },
            "fusion_comparison": None,
            "filename": filename,
            "device": str(device)
        }

    # ── CASE 2: NO FACE DETECTED (< 16/32 frames) GUARD ──
    if faces_detected < 16:
        if not has_audio:
            verdict = "UNVERIFIABLE"
            status_color = "warning"
            diag = f"UNVERIFIABLE — Insufficient Face Quality ({faces_detected}/32 frames) & Silent/No Audio Track"
        else:
            verdict = "DEEPFAKE" if is_audio_fake else "AUTHENTIC"
            status_color = "fake" if is_audio_fake else "real"
            diag = f"No Face in Video ({faces_detected}/32) — Audio Analysis Alone: {audio_status} Voice"

        return {
            "overall_card": {
                "verdict": verdict,
                "status_color": status_color,
                "score": round(audio_score, 4) if has_audio else 0.0,
                "confidence_pct": round(audio_score * 100, 1) if has_audio else 0.0,
                "diagnostic_reason": diag
            },
            "visual_card": {
                "status": "NO FACE DETECTED",
                "score": round(v_score, 4) if v_score is not None else 0.0,
                "score_pct": round(v_score * 100, 1) if v_score is not None else 0.0,
                "calibrated_threshold": round(VISUAL_THRESHOLD, 3),
                "faces_detected": faces_detected,
                "frames_analyzed": frames_analyzed,
                "insufficient_faces": True,
                "quality_warning": f"Face detected in only {faces_detected}/32 frames (< 50%). Subject must face camera directly.",
                "warning_lead_time_ms": 0.0,
                "risk_localization_window": "None (No Clear Face)",
                "frame_scores": frame_scores if frame_scores else [0.0] * 32,
                "frame_deltas": frame_deltas if frame_deltas else [0.0] * 31,
            },
            "audio_card": {
                "status": audio_status,
                "has_speech": has_audio,
                "score": round(audio_score, 4) if has_audio else None,
                "score_pct": round(audio_score * 100, 1) if has_audio else None,
                "rms_energy": round(float(max_speech_rms), 5),
                "active_windows_analyzed": active_windows_analyzed if has_audio else 0,
            },
            "sync_card": {
                "verdict": "N/A (NO FACE)",
                "status": "N/A",
                "sync_score": 0.0,
                "sync_correlation": 0.0,
                "dav_disagreement": 0.0,
                "lip_motion_curve": [0.0] * 32,
                "audio_energy_curve": [0.0] * 32,
                "diagnostic_note": "Lip-sync bypassed because face was not detected in >= 50% of frames."
            },
            "fusion_comparison": None,
            "filename": filename,
            "device": str(device)
        }

    # ── CASE 3: STANDARD VALID AUDIO-VIDEO ANALYSIS ──
    is_visual_fake = (v_score >= VISUAL_THRESHOLD)
    visual_status = "FAKE" if is_visual_fake else "REAL"

    # Multimodal Fusion & Disagreement
    if has_audio and v_tensors is not None:
        v_in, f_v, f_v_seq = v_tensors
        a_mel, f_a, f_a_seq = a_tensors

        with torch.no_grad():
            out = _multimodal_model(v_in, a_mel)

        fused_score = out["fused_score"]
        early_score = out["early_score"]
        intermediate_score = out["intermediate_score"]
        late_score = out["late_score"]
        dav = out["dav_disagreement"]

        if isinstance(fused_score, list):
            fused_score = fused_score[0]
            early_score = early_score[0] if isinstance(early_score, list) else early_score
            intermediate_score = intermediate_score[0] if isinstance(intermediate_score, list) else intermediate_score
            late_score = late_score[0] if isinstance(late_score, list) else late_score
            dav = dav[0] if isinstance(dav, list) else dav

        fusion_comparison = {
            "early_score": round(float(early_score), 4),
            "intermediate_score": round(float(intermediate_score), 4),
            "late_score": round(float(late_score), 4),
            "selected_mode": "Intermediate BiCrossMamba (F_A ⊕ F_V)"
        }
        dav_disagreement = round(float(dav), 4)
        final_score = float(fused_score)
    else:
        final_score = v_score
        fusion_comparison = None
        dav_disagreement = 0.0

    # Lip-Sync Consistency Analysis (sync_analyzer.py)
    if has_audio:
        sync_results = sync_analyzer.analyze_lip_sync(
            frames=frames,
            landmarks_list=landmarks_list,
            boxes_list=boxes_list,
            audio_samples=audio_samples,
            sample_rate=16000,
            video_duration=max(frames_analyzed / FPS, 2.0),
            p_v=v_score,
            p_a=audio_score
        )
    else:
        sync_results = {
            "sync_verdict": "N/A (NO SPEECH)",
            "sync_status": "N/A",
            "sync_score": 0.0,
            "sync_correlation": 0.0,
            "lip_motion_curve": [0.0] * 32,
            "audio_energy_curve": [0.0] * 32,
            "diagnostic_note": f"Lip-sync skipped: {audio_status}"
        }

    # Overall Multimodal Verdict & Diagnostic Reason
    if has_audio:
        if is_visual_fake and is_audio_fake:
            overall_verdict = "DEEPFAKE"
            diagnostic_reason = "Full Audio-Visual Deepfake (Manipulated Face & Synthetic AI Voice)"
        elif is_visual_fake and not is_audio_fake:
            overall_verdict = "DEEPFAKE"
            diagnostic_reason = "Manipulated Face with Authentic Voice (Visual Deepfake / Face Swap)"
        elif not is_visual_fake and is_audio_fake:
            overall_verdict = "DEEPFAKE"
            diagnostic_reason = "Authentic Face with Cloned Voice (Audio Deepfake / Voice Clone)"
        else:
            overall_verdict = "AUTHENTIC"
            diagnostic_reason = "Both Visual & Audio Authentic (Human Facial Dynamics & Vocal Acoustics Confirmed)"
    else:
        if is_visual_fake:
            overall_verdict = "DEEPFAKE"
            diagnostic_reason = f"Manipulated Face Detected ({audio_status.title()})"
        else:
            overall_verdict = "AUTHENTIC"
            diagnostic_reason = f"Authentic Facial Continuity Confirmed ({audio_status.title()})"

    # Calculate Early Warning Lead Time & Risk Localization Window
    f_arr = np.array(frame_scores)
    fake_indices = np.where(f_arr >= VISUAL_THRESHOLD)[0]
    if len(fake_indices) > 0 and is_visual_fake:
        first_det = int(fake_indices[0])
        peak_det  = int(np.argmax(f_arr))
        lead_frames = max(0, peak_det - first_det)
        warning_lead_time_ms = round(lead_frames * MS_PER_FRAME, 1)
        start_f = first_det + 1
        end_f   = int(fake_indices[-1]) + 1
        risk_window = f"Frames {start_f:02d}–{end_f:02d} (Peak: Frame {peak_det+1:02d})"
    else:
        warning_lead_time_ms = 0.0
        risk_window = "None (Clean Temporal Continuity)"

    return {
        "overall_card": {
            "verdict": overall_verdict,
            "status_color": "fake" if overall_verdict == "DEEPFAKE" else "real",
            "score": round(final_score, 4),
            "confidence_pct": round((final_score if overall_verdict == "DEEPFAKE" else (1.0 - final_score)) * 100, 1),
            "diagnostic_reason": diagnostic_reason,
        },
        "visual_card": {
            "status": visual_status,
            "score": round(v_score, 4),
            "score_pct": round(v_score * 100, 1),
            "calibrated_threshold": round(VISUAL_THRESHOLD, 3),
            "faces_detected": faces_detected,
            "frames_analyzed": frames_analyzed,
            "insufficient_faces": False,
            "quality_warning": None,
            "warning_lead_time_ms": warning_lead_time_ms,
            "risk_localization_window": risk_window,
            "frame_scores": frame_scores,
            "frame_deltas": frame_deltas,
        },
        "audio_card": {
            "status": audio_status,
            "has_speech": has_audio,
            "score": round(audio_score, 4) if has_audio else None,
            "score_pct": round(audio_score * 100, 1) if has_audio else None,
            "rms_energy": round(float(max_speech_rms if has_audio else sync_results.get("rms_energy", 0.0)), 5),
            "active_windows_analyzed": active_windows_analyzed if has_audio else 0,
        },
        "sync_card": {
            "verdict": sync_results.get("sync_verdict"),
            "status": sync_results.get("sync_status"),
            "sync_score": sync_results.get("sync_score"),
            "sync_correlation": sync_results.get("sync_correlation"),
            "dav_disagreement": round(dav_disagreement, 4),
            "lip_motion_curve": sync_results.get("lip_motion_curve"),
            "audio_energy_curve": sync_results.get("audio_energy_curve"),
            "diagnostic_note": sync_results.get("diagnostic_note"),
        },
        "fusion_comparison": fusion_comparison,
        "filename": filename,
        "device": str(device)
    }


# ─────────────────────────────────────────────────────────────────────────────
# HTTP REQUEST HANDLER
# ─────────────────────────────────────────────────────────────────────────────

class DeepGuardHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{self.log_date_time_string()}] {args[0]} {args[1]} -> {args[2]}\n")

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path in ("/", "/index.html"):
            index_path = STATIC_DIR / "index.html"
            if index_path.exists():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                with open(index_path, "rb") as f:
                    content = f.read()
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self._send_json({"error": "UI index.html not found."}, 404)
            return

        self._send_json({"error": "Not Found"}, 404)

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/sample-test":
            ctype = self.headers.get("Content-Type", "")
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length).decode("utf-8")
            try:
                body = json.loads(raw_body)
            except Exception:
                body = {}

            sample_key = body.get("sample", "real_video")
            sample_path = SAMPLE_FILES.get(sample_key)

            if not sample_path or not sample_path.exists():
                self._send_json({"error": f"Sample '{sample_key}' not found."}, 404)
                return

            tmp_dir = tempfile.mkdtemp()
            try:
                res = analyze_media(str(sample_path), sample_path.name, tmp_dir)
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": f"Sample evaluation failed: {str(e)}"}, 500)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            return

        elif parsed.path == "/analyze":
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data"):
                self._send_json({"error": "Expected multipart/form-data"}, 400)
                return

            length = int(self.headers.get("Content-Length", 0))
            if length > 200 * 1024 * 1024:  # 200MB limit
                self._send_json({"error": "File size exceeds 200MB limit."}, 413)
                return

            body_bytes = self.rfile.read(length)
            msg_data = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body_bytes
            msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(msg_data)

            uploaded_filename = None
            uploaded_bytes = None

            for part in msg.iter_parts():
                cd = part.get("Content-Disposition", "")
                if "filename=" in cd:
                    uploaded_filename = part.get_filename()
                    uploaded_bytes = part.get_payload(decode=True)
                    break

            if not uploaded_filename or not uploaded_bytes:
                self._send_json({"error": "No file uploaded in form-data."}, 400)
                return

            tmp_dir = tempfile.mkdtemp()
            tmp_file = os.path.join(tmp_dir, uploaded_filename)
            with open(tmp_file, "wb") as f:
                f.write(uploaded_bytes)

            try:
                res = analyze_media(tmp_file, uploaded_filename, tmp_dir)
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": f"Forensic analysis failed: {str(e)}"}, 500)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            return

        self._send_json({"error": "Unknown POST route"}, 404)


def run_server(start_port=PORT):
    server = None
    actual_port = start_port
    for p in range(start_port, start_port + 20):
        try:
            server = HTTPServer(("0.0.0.0", p), DeepGuardHandler)
            actual_port = p
            break
        except OSError as e:
            if e.errno == 48:  # Address already in use
                continue
            raise
    if server is None:
        raise RuntimeError(f"Could not bind to any port in range {start_port}–{start_port + 19}")

    print(f"\n🚀  DeepGuard Mamba Defense Studio live at http://localhost:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑  Server stopped.")


if __name__ == "__main__":
    run_server()
