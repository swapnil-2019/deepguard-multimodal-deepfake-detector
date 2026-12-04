"""
sync_analyzer.py — Audio-Visual Lip-Sync & Consistency Analyzer
══════════════════════════════════════════════════════════════
Evaluates whether visual lip motion matches spoken audio across 32 frames:
1. Facial Landmarks: Extracts 5 facial landmarks per frame via MTCNN.
2. Visual Lip Motion Curve (L_t): Frame-to-frame pixel motion within mouth ROI
   normalized by mouth/face bounding size.
3. Acoustic Speech Envelope (A_t): Synchronized short-time vocal-band RMS energy
   aligned to the exact frame timestamps.
4. Temporal Cross-Correlation & Disagreement (D_AV):
   - Computes r_sync in [-1, 1] with +/- 2 frame lag tolerance.
   - Evaluates D_AV = |P_A - P_V| (Synopsis Eq. 2.3).
   - Generates Sync Verdict:
       * "IN-SYNC (MATCHES)"
       * "DESYNC / MISMATCH DETECTED"
       * "N/A (NO SPEECH)" (if silent)
"""

import numpy as np
import cv2


def extract_mouth_roi(frame: np.ndarray, landmarks: np.ndarray, box: np.ndarray = None) -> np.ndarray:
    """
    Crops mouth ROI given landmarks [[x, y], ...].
    landmarks: 5 points: 0=left_eye, 1=right_eye, 2=nose, 3=mouth_left, 4=mouth_right.
    Returns 48x48 grayscale ROI and mouth width W.
    """
    h_img, w_img = frame.shape[:2]
    
    if landmarks is not None and len(landmarks) >= 5:
        m_l = np.array(landmarks[3], dtype=np.float32)
        m_r = np.array(landmarks[4], dtype=np.float32)
        m_center = (m_l + m_r) / 2.0
        w_mouth = max(float(np.linalg.norm(m_r - m_l)), 12.0)
        
        # Bounding box around mouth
        x1 = int(max(0, m_center[0] - 0.75 * w_mouth))
        x2 = int(min(w_img, m_center[0] + 0.75 * w_mouth))
        y1 = int(max(0, m_center[1] - 0.45 * w_mouth))
        y2 = int(min(h_img, m_center[1] + 0.65 * w_mouth))
    elif box is not None and len(box) >= 4:
        # Fallback to lower-third of face box
        bx1, by1, bx2, by2 = box[:4]
        bw = bx2 - bx1
        bh = by2 - by1
        x1 = int(max(0, bx1 + 0.20 * bw))
        x2 = int(min(w_img, bx2 - 0.20 * bw))
        y1 = int(max(0, by1 + 0.65 * bh))
        y2 = int(min(h_img, by2 - 0.05 * bh))
        w_mouth = max(float(bw * 0.5), 12.0)
    else:
        # Fallback to lower center of frame
        x1, x2 = int(w_img * 0.35), int(w_img * 0.65)
        y1, y2 = int(h_img * 0.60), int(h_img * 0.85)
        w_mouth = max(float(x2 - x1), 12.0)

    if x2 <= x1 or y2 <= y1:
        roi = np.zeros((48, 48), dtype=np.uint8)
        return roi, 15.0

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((48, 48), dtype=np.uint8), 15.0

    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop

    gray_resized = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_LINEAR)
    return gray_resized, w_mouth


def compute_lip_motion_curve(frames: list, landmarks_list: list, boxes_list: list = None) -> np.ndarray:
    """
    Computes a 32-step Visual Lip-Motion Energy Curve L_t in [0, 1].
    Normalizes optical pixel motion by face/mouth width so head distance does not skew it.
    """
    n_frames = len(frames)
    if n_frames == 0:
        return np.zeros(32, dtype=np.float32)

    rois = []
    mouth_widths = []

    for i in range(n_frames):
        lm = landmarks_list[i] if (landmarks_list is not None and i < len(landmarks_list)) else None
        bx = boxes_list[i] if (boxes_list is not None and i < len(boxes_list)) else None
        roi, w_m = extract_mouth_roi(frames[i], lm, bx)
        rois.append(roi.astype(np.float32))
        mouth_widths.append(w_m)

    motion_energies = np.zeros(n_frames, dtype=np.float32)

    for i in range(1, n_frames):
        diff = np.abs(rois[i] - rois[i - 1])
        # Mean absolute pixel difference normalized by mouth width
        motion_energies[i] = float(np.mean(diff)) / max(mouth_widths[i], 10.0)

    motion_energies[0] = motion_energies[1] if n_frames > 1 else 0.0

    # Smooth curve with moving average window = 3
    if n_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        motion_smoothed = np.convolve(motion_energies, kernel, mode="same")
    else:
        motion_smoothed = motion_energies

    # Normalize to [0, 1]
    denom = np.max(motion_smoothed) - np.min(motion_smoothed)
    if denom > 1e-6:
        lip_curve = (motion_smoothed - np.min(motion_smoothed)) / denom
    else:
        lip_curve = np.zeros_like(motion_smoothed)

    # Ensure length is exactly 32
    if len(lip_curve) != 32:
        x_old = np.linspace(0, 1, len(lip_curve))
        x_new = np.linspace(0, 1, 32)
        lip_curve = np.interp(x_new, x_old, lip_curve)

    return lip_curve.astype(np.float32)


def compute_audio_energy_curve(audio_samples: np.ndarray, sample_rate: int = 16000,
                               num_frames: int = 32, video_duration: float = 2.0):
    """
    Computes a synchronized 32-step Acoustic Speech Energy Curve A_t in [0, 1].
    Also checks if the audio is silent (RMS < 0.005).
    """
    if audio_samples is None or len(audio_samples) == 0:
        return np.zeros(num_frames, dtype=np.float32), True, 0.0

    total_samples = len(audio_samples)
    global_rms = float(np.sqrt(np.mean(audio_samples ** 2)))
    is_silent = (global_rms < 0.005)

    if is_silent:
        return np.zeros(num_frames, dtype=np.float32), True, global_rms

    duration = max(video_duration, total_samples / sample_rate, 0.1)
    frame_interval = duration / num_frames
    win_len = int(sample_rate * 0.08)  # 80ms window around each frame
    half_win = win_len // 2

    audio_curve = np.zeros(num_frames, dtype=np.float32)

    for t in range(num_frames):
        center_sec = (t + 0.5) * frame_interval
        center_idx = int(center_sec * sample_rate)
        start_idx = max(0, center_idx - half_win)
        end_idx = min(total_samples, center_idx + half_win)

        if end_idx > start_idx:
            chunk = audio_samples[start_idx:end_idx]
            rms = np.sqrt(np.mean(chunk ** 2))
            audio_curve[t] = float(rms)
        else:
            audio_curve[t] = 0.0

    # Moving average smooth
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    audio_smoothed = np.convolve(audio_curve, kernel, mode="same")

    denom = np.max(audio_smoothed) - np.min(audio_smoothed)
    if denom > 1e-6:
        audio_norm = (audio_smoothed - np.min(audio_smoothed)) / denom
    else:
        audio_norm = np.zeros_like(audio_smoothed)

    return audio_norm.astype(np.float32), False, global_rms


def analyze_lip_sync(frames: list, landmarks_list: list, boxes_list: list,
                     audio_samples: np.ndarray, sample_rate: int = 16000,
                     video_duration: float = 2.0, p_v: float = None, p_a: float = None) -> dict:
    """
    Executes complete Lip-to-Speech sync & consistency analysis:
      - 32-step visual lip motion curve
      - 32-step acoustic speech energy curve
      - Lag-tolerant cross-correlation r_sync in [-2, +2]
      - Disagreement metric D_AV = |P_A - P_V|
      - Clear Verdict: IN-SYNC, DESYNC / MISMATCH DETECTED, or N/A (NO SPEECH)
    """
    # 1. Visual Lip Motion Curve (32 steps)
    lip_curve = compute_lip_motion_curve(frames, landmarks_list, boxes_list)

    # 2. Acoustic Speech Envelope (32 steps)
    audio_curve, is_silent, global_rms = compute_audio_energy_curve(
        audio_samples, sample_rate, num_frames=32, video_duration=video_duration
    )

    # 3. Audio-Visual Disagreement D_AV
    if p_v is not None and p_a is not None:
        d_av = float(abs(p_a - p_v))
    else:
        d_av = 0.0

    if is_silent:
        return {
            "sync_score": 0.0,
            "sync_verdict": "N/A (NO SPEECH)",
            "sync_status": "silent",
            "sync_correlation": 0.0,
            "lip_motion_curve": [round(float(x), 4) for x in lip_curve],
            "audio_energy_curve": [round(float(x), 4) for x in audio_curve],
            "dav_disagreement": round(d_av, 4),
            "rms_energy": round(global_rms, 5),
            "diagnostic_note": "Audio track is silent or contains only background room hum."
        }

    # 4. Lag-Tolerant Cross-Correlation (shifts in -2, -1, 0, 1, 2)
    l_zero = lip_curve - np.mean(lip_curve)
    a_zero = audio_curve - np.mean(audio_curve)
    norm_l = np.linalg.norm(l_zero)
    norm_a = np.linalg.norm(a_zero)

    if norm_l > 1e-6 and norm_a > 1e-6:
        l_normed = l_zero / norm_l
        a_normed = a_zero / norm_a
        best_r = -1.0
        best_lag = 0

        for lag in [-2, -1, 0, 1, 2]:
            if lag < 0:
                corr = np.sum(l_normed[-lag:] * a_normed[:lag])
            elif lag > 0:
                corr = np.sum(l_normed[:-lag] * a_normed[lag:])
            else:
                corr = np.sum(l_normed * a_normed)

            if corr > best_r:
                best_r = float(corr)
                best_lag = lag
    else:
        best_r = 0.0
        best_lag = 0

    # 5. Composite Sync Score %
    # Scale correlation from [-0.2, 0.8] -> [0%, 100%], penalized if D_AV is high
    base_score = np.clip((best_r + 0.2) / 1.0 * 100.0, 10.0, 95.0)
    if d_av >= 0.40:
        base_score = max(5.0, base_score - (d_av * 40.0))
    elif d_av < 0.20 and best_r > 0.15:
        base_score = min(99.0, base_score + 10.0)

    sync_score = float(np.clip(base_score, 0.0, 100.0))

    # 6. Verdict Assignment
    if d_av >= 0.40:
        sync_verdict = "DESYNC / MISMATCH DETECTED"
        note = f"Severe prediction disagreement (D_AV = {d_av:.2f} >= 0.40) reveals single-modality manipulation."
    elif best_r < 0.05 and np.mean(lip_curve) > 0.15:
        sync_verdict = "DESYNC / MISMATCH DETECTED"
        note = "Facial lips move actively while speech acoustics do not match temporal cadence."
    elif best_r < 0.05 and np.mean(lip_curve) < 0.08:
        sync_verdict = "DESYNC / MISMATCH DETECTED"
        note = "Continuous voice audio detected while lips remain stationary (dubbing/voice clone anomaly)."
    else:
        sync_verdict = "IN-SYNC (MATCHES)"
        note = f"Visual lip-movement cadence aligns with speech acoustic envelope (lag: {best_lag} frames, r = {best_r:.2f})."

    return {
        "sync_score": round(sync_score, 1),
        "sync_verdict": sync_verdict,
        "sync_status": "in_sync" if sync_verdict == "IN-SYNC (MATCHES)" else "desync",
        "sync_correlation": round(best_r, 4),
        "sync_lag_frames": best_lag,
        "lip_motion_curve": [round(float(x), 4) for x in lip_curve],
        "audio_energy_curve": [round(float(x), 4) for x in audio_curve],
        "dav_disagreement": round(d_av, 4),
        "rms_energy": round(global_rms, 5),
        "diagnostic_note": note
    }
