"""
04_video_detector.py — Stage 4: 32-Frame Visual BiMamba-BiLSTM Spatiotemporal Detector
═════════════════════════════════════════════════════════════════════════════════════
Implements the Visual Pipeline from B.Tech Project Synopsis:
"Deepfake Detection Using Mamba for Audio-Video Analysis"
Team ID MP2026CSE114, Graphic Era Deemed to be University

Features:
- Dual Input Resolution: Native 32-frame processing OR 16-to-32 frame temporal interpolation
  with learned micro-motion refinement.
- TemporalChangeAnalyzer: Fuses first-order velocity (ΔF_t) and second-order acceleration (Δ^2F_t)
  to capture inter-frame jitter, boundary flickering, and manipulation development rate.
- 2-Layer Bidirectional Mamba (BiMambaBlock, Paper [1] Fake-Mamba) + BiLSTM Hybrid Encoder (256-d).
- Frame-Level Scoring Head: 32 per-frame deepfake probabilities (B, 32).
- Per-Frame Rate of Change: 32 velocity norms (B, 32).
- Temporal Attention Pooling: Outputs sequence video_prob (B, 1), latent visual vector F_V (B, 256),
  and temporal sequence tokens F_V_seq (B, 32, 256) for Intermediate BiCrossMamba Fusion.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from mamba_core import BiMambaBlock, TemporalChangeAnalyzer

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class VideoDeepfakeDetector(nn.Module):
    """
    32-Frame Visual Spatiotemporal Deepfake Detector using Hybrid BiMamba-BiLSTM.

    Inputs:
      x : (B, 16, 512) or (B, 32, 512) feature sequence
    Outputs:
      forward(x)             -> video_prob (B, 1)
      forward_with_frames(x) -> (video_prob (B, 1), frame_probs (B, 32))
      forward_full(x)        -> (video_prob, frame_probs, frame_deltas, F_V, F_V_seq)
    """

    def __init__(self,
                 input_size: int = 512,
                 hidden_size: int = 256,
                 target_frames: int = 32,
                 d_state: int = 8,
                 dropout: float = 0.25):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.target_frames = target_frames

        # ── 1. Temporal Interpolation Refinement (for 16-frame cached inputs) ─
        self.temporal_interp_refine = nn.Sequential(
            nn.Linear(input_size, input_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(input_size, input_size)
        )

        # ── 2. Temporal Change Analyzer (Velocity & Acceleration) ───────────
        self.change_analyzer = TemporalChangeAnalyzer(d_model=input_size, dropout=0.1)

        # ── 3. Feature Projection & BiMamba-BiLSTM Hybrid Sequence Encoder ──
        self.in_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout)
        )

        # 2-Layer Bidirectional Mamba (Paper [1] Fake-Mamba S6)
        self.mamba1 = BiMambaBlock(d_model=hidden_size, d_state=d_state, d_conv=4, expand=1, dropout=dropout)
        self.mamba2 = BiMambaBlock(d_model=hidden_size, d_state=d_state, d_conv=4, expand=1, dropout=dropout)

        # Complementary BiLSTM Layer (hidden=128 per dir -> 256 total)
        self.bilstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.hybrid_norm = nn.LayerNorm(hidden_size)

        # ── 4. Frame-Level Scoring Head (32 Frames) ─────────────────────────
        self.frame_classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # ── 5. Temporal Attention Pooling Head ──────────────────────────────
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # ── 6. Sequence-Level Video Classifier ──────────────────────────────
        self.video_classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def _prepare_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Interpolates 16 frames to 32 frames if needed, or preserves native 32 frames."""
        B, T, D = x.shape
        if T == self.target_frames:
            return x

        # Interpolate along temporal dimension (B, D, T) -> (B, D, 32)
        x_perm = x.permute(0, 2, 1)
        x_interp = F.interpolate(x_perm, size=self.target_frames, mode='linear', align_corners=True).permute(0, 2, 1)
        # Add learned micro-motion refinement
        x_refined = x_interp + 0.1 * self.temporal_interp_refine(x_interp)
        return x_refined

    def _extract_sequence(self, x: torch.Tensor):
        # 1. Normalize temporal frame length to 32 frames
        x_32 = self._prepare_sequence(x)

        # 2. Analyze velocity and acceleration
        x_fused, _, _, delta_rates = self.change_analyzer(x_32)

        # 3. Hybrid BiMamba + BiLSTM sequence modeling
        h = self.in_proj(x_fused)            # (B, 32, 256)
        m1 = self.mamba1(h)                  # (B, 32, 256)
        m2 = self.mamba2(m1)                 # (B, 32, 256)
        lstm_out, _ = self.bilstm(m2)        # (B, 32, 256)
        hybrid_seq = self.hybrid_norm(m2 + lstm_out)  # (B, 32, 256)

        # 4. Per-frame classification (B, 32)
        frame_probs = self.frame_classifier(hybrid_seq).squeeze(-1)

        # 5. Temporal attention pooling over 32 frames -> F_V (B, 256)
        attn_scores = self.attention(hybrid_seq)                    # (B, 32, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)            # (B, 32, 1)
        f_v = torch.sum(attn_weights * hybrid_seq, dim=1)          # (B, 256)

        # 6. Overall video probability (B, 1)
        video_prob = self.video_classifier(f_v)

        return video_prob, frame_probs, delta_rates, f_v, hybrid_seq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        video_prob, _, _, _, _ = self._extract_sequence(x)
        return video_prob

    def forward_with_frames(self, x: torch.Tensor):
        video_prob, frame_probs, _, _, _ = self._extract_sequence(x)
        return video_prob, frame_probs

    def forward_full(self, x: torch.Tensor):
        """
        Returns full diagnostics:
          video_prob   : (B, 1)
          frame_probs  : (B, 32)
          delta_rates  : (B, 32) temporal rate of change
          f_v          : (B, 256) latent visual vector
          f_v_seq      : (B, 32, 256) temporal sequence tokens
        """
        return self._extract_sequence(x)


def main():
    print(f"🖥️   Device : {device}\n")
    model = VideoDeepfakeDetector().to(device)
    model.eval()

    # Test with 16-frame tensor (backward compatible)
    d16 = torch.randn(2, 16, 512, device=device)
    v_p16, f_p16 = model.forward_with_frames(d16)
    print(f"✅ 16-frame input -> video_prob: {tuple(v_p16.shape)}, frame_probs (interpolated to 32): {tuple(f_p16.shape)}")

    # Test with native 32-frame tensor
    d32 = torch.randn(2, 32, 512, device=device)
    v_p, f_p, d_r, f_v, f_v_seq = model.forward_full(d32)
    print(f"✅ 32-frame input -> video_prob: {tuple(v_p.shape)}")
    print(f"✅ 32 per-frame probabilities  : {tuple(f_p.shape)}")
    print(f"✅ 32 per-frame velocity rates : {tuple(d_r.shape)}")
    print(f"✅ Latent visual vector F_V    : {tuple(f_v.shape)}")
    print(f"✅ Visual sequence tokens F_V_seq: {tuple(f_v_seq.shape)}")
    print("🎉 04_video_detector.py completely functional!")


if __name__ == "__main__":
    main()
