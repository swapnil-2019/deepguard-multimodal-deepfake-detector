"""
10_audio_detector.py — Stage 4: Fake-Mamba Audio Spectrogram CNN + BiMamba-BiGRU Detector
══════════════════════════════════════════════════════════════════════════════════════════
Implements the Audio Pipeline from B.Tech Project Synopsis:
"Deepfake Detection Using Mamba for Audio-Video Analysis"
Team ID MP2026CSE114, Graphic Era Deemed to be University

Architecture (Paper [1] Fake-Mamba):
  1. 2D Spectrogram CNN: Extracts spectral formants & vocoder artifacts from 64-band Log-Mel.
  2. Bidirectional Mamba (BiMambaBlock, Paper [1] S6): Selectively tracks long-range acoustic
     trajectories across time with linear complexity.
  3. Complementary BiGRU: Captures local pitch jitter and voice transitions.
  4. Temporal Token Alignment: Standardizes to 32 temporal acoustic tokens F_{A,seq} (B, 32, 128)
     and pooled acoustic vector F_A (B, 128) for Intermediate BiCrossMamba Fusion.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from mamba_core import BiMambaBlock

FEATURES_PATH = "audio_features.pt"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class AudioDeepfakeDetector(nn.Module):
    """
    Acoustic Spectrogram CNN + BiMamba-BiGRU Audio Deepfake Detector.
    Input  : (batch, 1, 64, T) or (batch, 64, T) Log-Mel Spectrogram
    Output : forward(x)      -> (batch, 1) Sigmoid probability (0.0 = Real, 1.0 = Fake)
             forward_full(x) -> (audio_prob, F_A, F_{A,seq})
    """
    def __init__(self,
                 in_channels: int = 1,
                 n_mels: int = 64,
                 d_model: int = 128,
                 d_state: int = 16,
                 dropout: float = 0.25):
        super().__init__()
        self.d_model = d_model

        # ── 1. Spectrogram Acoustic Feature Extractor (2D CNN) ───────────────
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),   # 64 -> 32 mel bands, keep time

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),   # 32 -> 16 mel bands, keep time

            nn.Conv2d(64, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None)),    # pool frequency bands -> (B, 128, 1, T)
        )

        # ── 2. Fake-Mamba BiMamba Sequence Modeling ───────────────────────────
        self.mamba = BiMambaBlock(
            d_model=d_model,
            d_state=8,
            d_conv=4,
            expand=1,
            dropout=dropout
        )

        # ── 3. Complementary BiGRU (hidden_size=64 per dir -> 128) ────────────
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.hybrid_norm = nn.LayerNorm(d_model)

        # ── 4. Classification Head ───────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def extract_sequence(self, x: torch.Tensor):
        """
        Extracts temporal acoustic tokens and pooled representation.
        Returns:
          h_seq : (B, T, 128)
          f_a   : (B, 128) pooled representation
          f_a_32: (B, 32, 128) standardized 32 acoustic tokens for cross-mamba fusion
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)                  # (B, 1, 64, T)
        c = self.conv_block(x)                  # (B, 128, 1, T)
        seq = c.squeeze(2).permute(0, 2, 1)     # (B, T, 128)

        # BiMamba scan
        mamba_out = self.mamba(seq)             # (B, T, 128)
        # BiGRU scan
        gru_out, _ = self.bigru(mamba_out)      # (B, T, 128)
        h_seq = self.hybrid_norm(mamba_out + gru_out)

        # Pooled latent audio vector F_A
        f_a = h_seq.mean(dim=1)                 # (B, 128)

        # Standardize to 32 temporal acoustic tokens for Cross-Mamba fusion
        # (B, T, 128) -> (B, 128, T) -> interpolate to 32 -> (B, 32, 128)
        if h_seq.shape[1] != 32:
            f_a_32 = F.interpolate(h_seq.permute(0, 2, 1), size=32, mode='linear', align_corners=True).permute(0, 2, 1)
        else:
            f_a_32 = h_seq

        return h_seq, f_a, f_a_32

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns pooled 128-dim acoustic vector F_A."""
        _, f_a, _ = self.extract_sequence(x)
        return f_a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1) fake probability score."""
        _, f_a, _ = self.extract_sequence(x)
        score = self.classifier(f_a)
        return score

    def forward_full(self, x: torch.Tensor):
        """Returns (score, F_A, F_{A,seq})."""
        _, f_a, f_a_32 = self.extract_sequence(x)
        score = self.classifier(f_a)
        return score, f_a, f_a_32


def main():
    print(f"🖥️   Device : {device}\n")

    # Load test audio features
    mel = torch.load(FEATURES_PATH, weights_only=True)
    if mel.dim() == 3:
        mel = mel.unsqueeze(0)  # (1, 1, 64, 63)
    mel = mel.to(device)
    print(f"📂  Loaded audio_features.pt   shape : {tuple(mel.shape)}")

    model = AudioDeepfakeDetector().to(device)
    model.eval()

    with torch.no_grad():
        score, f_a, f_a_32 = model.forward_full(mel)

    print(f"✅  Audio Deepfake Score (Fake-Mamba): {score.item():.4f}")
    print(f"✅  Latent Audio Vector F_A          : {tuple(f_a.shape)}")
    print(f"✅  32-token Acoustic Sequence F_A_seq: {tuple(f_a_32.shape)}")
    print("🎉 10_audio_detector.py (Fake-Mamba) functional!")


if __name__ == "__main__":
    main()
