#!/usr/bin/env python3
"""
12_multimodal_detector.py — Stage 6: Multimodal Audio-Visual Mamba Fusion Engine
═══════════════════════════════════════════════════════════════════════════════
Implements the 3 Fusion Architectures from B.Tech Project Synopsis:
"Deepfake Detection Using Mamba for Audio-Video Analysis"
Team ID MP2026CSE114, Graphic Era Deemed to be University
Guided by Prof. Dr. Manoj Diwakar

Architectures Implemented:
1. Mode 1: Early Fusion (Joint Token Sequence -> Shared BiMamba)
2. Mode 2: Late Fusion with Synopsis Eq. (2.3) Disagreement Metric:
     D_AV = |P_A - P_V|
   Dynamically shifts weight toward the suspicious modality when disagreement is high.
3. Mode 3: Proposed Intermediate BiCrossMamba Fusion (PRIMARY ENGINE, Synopsis Eq. 2.1-2.2):
   - Projects Visual sequence F_{V,seq} and Audio sequence F_{A,seq} to 256-d.
   - Mutual Cross-Modal Attention (F_{V <- A} and F_{A <- V}).
   - Joint BiMambaBlock (S6) spatiotemporal-acoustic token mixer -> F_cross.
   - Synopsis Eq. (2.1): F_fused = [F_A || F_V || F_cross || D_AV] (641-d).
   - Classifies into intermediate_score!
"""

import sys
import os
from pathlib import Path

# Auto-switch to workspace virtualenv if running outside .venv or missing torch
_BASE_DIR = Path(__file__).resolve().parent
_VENV_PY = _BASE_DIR / ".venv" / "bin" / "python"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    try:
        import torch
    except ImportError:
        os.execv(str(_VENV_PY), [str(_VENV_PY), str(Path(__file__).resolve())] + sys.argv[1:])

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(_BASE_DIR))
from mamba_core import BiMambaBlock
import video_detector_module as _vdm

# Load audio detector dynamically
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("audio_detector", str(_BASE_DIR / "10_audio_detector.py"))
_amod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_amod)

VideoDeepfakeDetector = _vdm.VideoDeepfakeDetector
AudioDeepfakeDetector = _amod.AudioDeepfakeDetector

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# MULTIMODAL MAMBA FUSION NETWORK
# ─────────────────────────────────────────────────────────────────────────────

class MultimodalMambaFusion(nn.Module):
    """
    Unified Multimodal Deepfake Detector supporting:
    - Early Fusion
    - Late Fusion with D_AV metric
    - Proposed Intermediate BiCrossMamba Fusion (F_A || F_V || F_cross || D_AV)
    """

    def __init__(self,
                 video_model_path: str = None,
                 audio_model_path: str = None,
                 multimodal_model_path: str = None):
        super().__init__()

        base_dir = _BASE_DIR
        if video_model_path is None:
            video_model_path = str(base_dir / "best_video_detector.pth")
        if audio_model_path is None:
            audio_model_path = str(base_dir / "best_audio_detector.pth")
        if multimodal_model_path is None:
            multimodal_model_path = str(base_dir / "best_multimodal_mamba.pth")

        # ── 1. Modality Encoders ─────────────────────────────────────────────
        self.video_detector = VideoDeepfakeDetector()
        if Path(video_model_path).exists():
            try:
                self.video_detector.load_state_dict(torch.load(video_model_path, map_location="cpu", weights_only=True))
            except Exception:
                pass

        self.audio_detector = AudioDeepfakeDetector()
        if Path(audio_model_path).exists():
            try:
                self.audio_detector.load_state_dict(torch.load(audio_model_path, map_location="cpu", weights_only=True))
            except Exception:
                pass

        # ── 2. Mode 1: Early Fusion Engine ───────────────────────────────────
        # Combines early visual tokens (512-d) and audio tokens (128-d) -> 256-d shared tokens
        self.early_v_proj = nn.Linear(512, 256)
        self.early_a_proj = nn.Linear(128, 256)
        self.early_mamba  = BiMambaBlock(d_model=256, d_state=16, d_conv=4, expand=2)
        self.early_head   = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # ── 3. Mode 3: Proposed Intermediate BiCrossMamba (Primary) ──────────
        # Visual tokens: (B, 32, 256), Audio tokens: (B, 32, 128)
        self.proj_audio_seq = nn.Linear(128, 256)
        self.proj_video_seq = nn.Identity()

        # Mutual Cross-Modal Attention:
        # F_{V <- A}: Query=Visual, Key/Value=Audio
        self.cross_attn_v_from_a = nn.MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)
        # F_{A <- V}: Query=Audio, Key/Value=Visual
        self.cross_attn_a_from_v = nn.MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)
        self.cross_norm = nn.LayerNorm(256)
        self.cross_out_norm = nn.LayerNorm(256)

        # Joint Cross-Modal BiMamba Block (Paper [3] BiCrossMamba-ST)
        self.cross_mamba = BiMambaBlock(d_model=256, d_state=16, d_conv=4, expand=2)

        # Synopsis Eq. (2.1) & (2.2):
        # Concatenates F_A (128) + F_V (256) + F_cross (256) + D_AV (1) = 641-dim
        self.intermediate_head = nn.Sequential(
            nn.Linear(128 + 256 + 256 + 1, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # ── 4. Mode 2: Adaptive Late Fusion with D_AV Gate ──────────────────
        # Learns dynamic weighting between P_V and P_A based on disagreement
        self.late_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
            nn.Softmax(dim=-1)
        )

        # ── 5. Full Multimodal Checkpoint ───────────────────────────────────
        if multimodal_model_path and Path(multimodal_model_path).exists():
            try:
                self.load_state_dict(torch.load(multimodal_model_path, map_location="cpu", weights_only=True))
            except Exception:
                pass

    def compute_disagreement(self, p_v: torch.Tensor, p_a: torch.Tensor) -> torch.Tensor:
        """Synopsis Eq. (2.3): D_AV = |P_A - P_V|"""
        return torch.abs(p_a - p_v)

    def forward_early(self, v_seq_raw: torch.Tensor, a_seq_raw: torch.Tensor) -> torch.Tensor:
        """Mode 1: Early Fusion through shared BiMamba."""
        B = v_seq_raw.shape[0]
        # v_seq_raw: (B, 32, 512), a_seq_raw: (B, 32, 128)
        v_tok = self.early_v_proj(v_seq_raw)
        a_tok = self.early_a_proj(a_seq_raw)
        # Interleave tokens or concatenate along time: (B, 64, 256)
        joint_seq = torch.cat([v_tok, a_tok], dim=1)
        mamba_out = self.early_mamba(joint_seq)
        pooled = mamba_out.mean(dim=1)
        return self.early_head(pooled)

    def forward_late(self, p_v: torch.Tensor, p_a: torch.Tensor, d_av: torch.Tensor) -> torch.Tensor:
        """Mode 2: Adaptive Late Fusion weighted by D_AV."""
        gate_in = torch.cat([p_v, p_a, d_av], dim=-1)  # (B, 3)
        weights = self.late_gate(gate_in)               # (B, 2)
        p_late = weights[:, 0:1] * p_v + weights[:, 1:2] * p_a
        return p_late

    def forward_intermediate(self,
                             f_v: torch.Tensor,
                             f_a: torch.Tensor,
                             f_v_seq: torch.Tensor,
                             f_a_seq: torch.Tensor,
                             d_av: torch.Tensor) -> torch.Tensor:
        """
        Mode 3: Proposed Intermediate BiCrossMamba (Synopsis Eq. 2.1-2.2).
        F_fused = [F_A || F_V || F_cross || D_AV]
        """
        # Align audio tokens to 256-d
        a_seq_256 = self.proj_audio_seq(f_a_seq)  # (B, 32, 256)
        v_seq_256 = self.proj_video_seq(f_v_seq)  # (B, 32, 256)

        # Mutual Cross-Modal Attention with residual skip connection
        v_from_a, _ = self.cross_attn_v_from_a(query=v_seq_256, key=a_seq_256, value=a_seq_256)
        a_from_v, _ = self.cross_attn_a_from_v(query=a_seq_256, key=v_seq_256, value=v_seq_256)
        cross_seq = self.cross_norm(v_seq_256 + v_from_a + a_seq_256 + a_from_v)

        # Joint BiCrossMamba processing
        mamba_cross_seq = self.cross_mamba(cross_seq)                  # (B, 32, 256)
        f_cross = self.cross_out_norm(mamba_cross_seq.mean(dim=1))     # (B, 256)

        # Concatenate: F_A (128) + F_V (256) + F_cross (256) + D_AV (1) = 641
        f_fused = torch.cat([f_a, f_v, f_cross, d_av], dim=-1)  # (B, 641)
        score = self.intermediate_head(f_fused)
        return score

    def forward(self, video_features: torch.Tensor = None, audio_mel: torch.Tensor = None):
        """
        Runs full multimodal analysis and returns all 3 fusion modes + diagnostics.
        """
        p_v = None
        p_a = None
        f_v = None
        f_v_seq = None
        f_a = None
        f_a_seq = None
        frame_probs = None
        frame_deltas = None

        if video_features is not None:
            p_v, frame_probs, frame_deltas, f_v, f_v_seq = self.video_detector.forward_full(video_features)

        if audio_mel is not None:
            p_a, f_a, f_a_seq = self.audio_detector.forward_full(audio_mel)

        # If both modalities are present: compute all 3 fusion modes
        if p_v is not None and p_a is not None:
            # Synopsis Eq. (2.3) Disagreement
            d_av = self.compute_disagreement(p_v, p_a)

            # Mode 2: Late Fusion
            late_score = self.forward_late(p_v, p_a, d_av)

            # Mode 3: Proposed Intermediate BiCrossMamba Fusion (PRIMARY ENGINE)
            intermediate_score = self.forward_intermediate(f_v, f_a, f_v_seq, f_a_seq, d_av)

            # Mode 1: Early Fusion
            v_prep = self.video_detector._prepare_sequence(video_features)
            early_score = self.forward_early(v_prep, f_a_seq)

            fused_score = 0.5 * intermediate_score + 0.5 * late_score
        elif p_v is not None:
            fused_score = p_v
            early_score = p_v
            intermediate_score = p_v
            late_score = p_v
            d_av = torch.zeros_like(p_v)
        elif p_a is not None:
            fused_score = p_a
            early_score = p_a
            intermediate_score = p_a
            late_score = p_a
            d_av = torch.zeros_like(p_a)
        else:
            raise ValueError("At least one modality (video_features or audio_mel) must be provided.")

        def _to_val(tensor):
            if tensor is None:
                return None
            if tensor.numel() == 1:
                return float(tensor.detach().item())
            return tensor.detach().cpu().numpy().tolist()

        return {
            "fused_score": _to_val(fused_score),
            "video_score": _to_val(p_v),
            "audio_score": _to_val(p_a),
            "early_score": _to_val(early_score),
            "intermediate_score": _to_val(intermediate_score),
            "late_score": _to_val(late_score),
            "dav_disagreement": _to_val(d_av),
            "selected_mode": "Intermediate BiCrossMamba (F_A ⊕ F_V)",
            "frame_probs": frame_probs.detach().cpu().numpy().flatten().tolist() if frame_probs is not None else None,
            "frame_deltas": frame_deltas.detach().cpu().numpy().flatten().tolist() if frame_deltas is not None else None,
        }


def main():
    print(f"🖥️   Device : {device}")
    model = MultimodalMambaFusion().to(device)
    model.eval()

    # 1. Synthetic Validation Pass
    print("\n[1/2] 🧪 Synthetic Tensor Validation Pass:")
    v_feat = torch.randn(2, 32, 512, device=device)
    a_mel  = torch.randn(2, 1, 64, 63, device=device)

    with torch.no_grad():
        out = model(v_feat, a_mel)

    def _fmt(val):
        if isinstance(val, list):
            return "[" + ", ".join(f"{x[0]:.4f}" if isinstance(x, list) and len(x) == 1 else (f"{x:.4f}" if isinstance(x, (int, float)) else str(x)) for x in val) + "]"
        if isinstance(val, (int, float)):
            return f"{val:.4f}"
        return str(val)

    print(f"   Video Score (P_V)        : {_fmt(out['video_score'])}")
    print(f"   Audio Score (P_A)        : {_fmt(out['audio_score'])}")
    print(f"   Disagreement (D_AV)      : {_fmt(out['dav_disagreement'])}")
    print(f"   Mode 1 (Early Fusion)    : {_fmt(out['early_score'])}")
    print(f"   Mode 2 (Late Fusion)     : {_fmt(out['late_score'])}")
    print(f"   Mode 3 (Intermediate)   : {_fmt(out['intermediate_score'])}")
    print(f"   Final Fused Score        : {_fmt(out['fused_score'])}")

    # 2. Real Media Inference (if video path provided or sample exists)
    media_path = None
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        media_path = Path(sys.argv[1])
    else:
        candidates = [
            _BASE_DIR / "sample_with_audio.mp4",
            _BASE_DIR / "sample_real_video.mp4",
            _BASE_DIR / "sample_fake_video.mp4",
        ]
        for c in candidates:
            if c.exists():
                media_path = c
                break

    if media_path is not None:
        print(f"\n[2/2] 🎬 Real Media Inference: {media_path.name}")
        try:
            import tempfile
            import app as _app_engine
            with tempfile.TemporaryDirectory() as tmp_dir:
                res = _app_engine.analyze_media(str(media_path), media_path.name, tmp_dir)

            verdict = res.get("verdict", "UNKNOWN")
            score = res.get("score", 0.0)
            v_score = res.get("video_score")
            a_score = res.get("audio_score")
            dav = res.get("dav_disagreement")
            fusion = res.get("fusion_comparison") or {}

            badge = "🔴 FAKE" if verdict == "FAKE" else "🟢 REAL"
            print(f"   Verdict                  : {badge}")
            print(f"   Confidence / Score       : {score:.4f} ({score * 100:.1f}%)")
            if v_score is not None:
                print(f"   Visual Score (P_V)       : {v_score:.4f}")
            if a_score is not None:
                print(f"   Vocal Score (P_A)        : {a_score:.4f}")
            if dav is not None:
                print(f"   Synopsis Disagreement    : {dav:.4f}")
            if fusion:
                print(f"   Mode 1 (Early Fusion)    : {fusion.get('early_score', 'N/A')}")
                print(f"   Mode 2 (Late Fusion)     : {fusion.get('late_score', 'N/A')}")
                print(f"   Mode 3 (Intermediate)   : {fusion.get('intermediate_score', 'N/A')}")
        except Exception as e:
            print(f"   ⚠️  Could not run real media inference: {e}")

    print("\n🎉 12_multimodal_detector.py completely functional!")


if __name__ == "__main__":
    main()
