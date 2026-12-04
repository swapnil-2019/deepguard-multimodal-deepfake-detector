"""
mamba_core.py — Pure-PyTorch Bidirectional Mamba (S6) & 2D Haar Wavelet Engine
═══════════════════════════════════════════════════════════════════════════════
Core foundational components implementing the 3 research papers cited in the
B.Tech Project Synopsis ("Deepfake Detection Using Mamba for Audio-Video Analysis"):
  1. Paper [1] Fake-Mamba (arXiv:2508.09294): Selective SSM & PN-BiMamba Block
  2. Paper [2] WMamba (arXiv:2501.09617): 2D Haar Discrete Wavelet Transform
  3. Synopsis Eq. & Page 6: TemporalChangeAnalyzer (Velocity & Acceleration)

100% Native Pure-PyTorch — Zero CUDA/nvcc dependency — Runs seamlessly on MPS/CPU.
"""

import io
import math
import base64
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1. SELECTIVE STATE SPACE MODEL (S6) & BIDIRECTIONAL MAMBA (Paper [1])
# ─────────────────────────────────────────────────────────────────────────────

class SelectiveSSM(nn.Module):
    """
    Selective State Space Model (S6) core scan.
    Implements continuous-to-discrete zero-order hold (ZOH) state transitions:
      h_t = exp(Δ_t * A) * h_{t-1} + (Δ_t * B_t) * x_t
      y_t = C_t * h_t + D * x_t
    """
    def __init__(self, d_inner: int, d_state: int = 16, dt_rank: int = None):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank if dt_rank is not None else max(1, math.ceil(d_inner / 16))

        # Learnable log of transition matrix A: (d_inner, d_state)
        # S4 initialization: A_{i,n} = -(n + 1)
        A_init = torch.repeat_interleave(
            torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0),
            d_inner,
            dim=0
        )
        self.A_log = nn.Parameter(torch.log(A_init))

        # Learnable skip parameter D: (d_inner,)
        self.D = nn.Parameter(torch.ones(d_inner))

        # Input-dependent projections: x_t -> (Δ_t, B_t, C_t)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # Initialize dt bias for softplus to produce reasonable initial step sizes (~0.001 - 0.1)
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        # Initialize bias so softplus(bias) ≈ 0.01
        nn.init.constant_(self.dt_proj.bias, math.log(math.exp(0.01) - 1.0))

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """
        x: (B, T, d_inner)
        reverse: if True, runs scan backward in time (T-1 down to 0)
        Returns: y of shape (B, T, d_inner)
        """
        B, T, D_in = x.shape
        A = -torch.exp(self.A_log.float())  # (D_in, d_state), strictly negative

        if reverse:
            x_seq = torch.flip(x, dims=[1])
        else:
            x_seq = x

        # Input-dependent projection
        x_proj_out = self.x_proj(x_seq)  # (B, T, dt_rank + 2 * d_state)
        dt_raw = x_proj_out[:, :, :self.dt_rank]
        B_t = x_proj_out[:, :, self.dt_rank : self.dt_rank + self.d_state]          # (B, T, d_state)
        C_t = x_proj_out[:, :, self.dt_rank + self.d_state :]                       # (B, T, d_state)

        # Step size Δ_t = softplus(dt_proj(dt_raw))
        delta = F.softplus(self.dt_proj(dt_raw))  # (B, T, D_in)

        # Vectorized pre-computation across all T time steps
        # delta: (B, T, D_in)
        # A: (D_in, d_state) -> (1, 1, D_in, d_state)
        A_bar_all = torch.exp(delta.unsqueeze(-1) * A.view(1, 1, D_in, self.d_state))  # (B, T, D_in, d_state)
        # B_t: (B, T, d_state) -> (B, T, 1, d_state)
        # x_seq: (B, T, D_in) -> (B, T, D_in, 1)
        B_bar_x_all = (delta.unsqueeze(-1) * B_t.unsqueeze(2)) * x_seq.unsqueeze(-1)   # (B, T, D_in, d_state)

        # Fast recurrence scan over T
        h = torch.zeros(B, D_in, self.d_state, device=x.device, dtype=x.dtype)
        y_list = []

        for t in range(T):
            h = A_bar_all[:, t] * h + B_bar_x_all[:, t]
            y_t = torch.sum(h * C_t[:, t].unsqueeze(1), dim=-1) + self.D * x_seq[:, t]
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)  # (B, T, D_in)

        if reverse:
            y = torch.flip(y, dims=[1])

        return y


class BiMambaBlock(nn.Module):
    """
    PN-BiMamba Block (Paper [1] Fake-Mamba).
    Processes sequence in both Forward (1..T) and Backward (T..1) directions,
    gated by Swish/SiLU non-linearity, with Depthwise Conv1d local feature modeling.
    """
    def __init__(self,
                 d_model: int,
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.norm = nn.LayerNorm(d_model)

        # Dual projection splitting into x_branch and z_gate
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # 1D Depthwise Conv for capturing local temporal context
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True
        )

        # Dual Selective SSMs (Forward and Backward scans)
        self.ssm_fwd = SelectiveSSM(self.d_inner, d_state=d_state)
        self.ssm_bwd = SelectiveSSM(self.d_inner, d_state=d_state)

        # Out projection & regularization
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, d_model)
        Returns: (B, T, d_model) with residual connection
        """
        residual = x
        B, T, D = x.shape

        x_norm = self.norm(x)
        # Dual projection -> split
        projected = self.in_proj(x_norm)  # (B, T, 2 * d_inner)
        x_branch, z_gate = projected.chunk(2, dim=-1)

        # Depthwise Conv1d on x_branch
        # Permute (B, T, d_inner) -> (B, d_inner, T)
        x_conv = self.conv1d(x_branch.permute(0, 2, 1))[:, :, :T].permute(0, 2, 1)
        x_act = F.silu(x_conv)

        # Bidirectional Selective SSM
        y_fwd = self.ssm_fwd(x_act, reverse=False)
        y_bwd = self.ssm_bwd(x_act, reverse=True)
        y_ssm = 0.5 * (y_fwd + y_bwd)

        # Gated by z_gate (SiLU)
        y_gated = y_ssm * F.silu(z_gate)

        # Out projection & residual
        out = self.out_proj(y_gated)
        out = residual + self.dropout(out)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. 2D HAAR WAVELET DISCRETE TRANSFORM (Paper [2] WMamba)
# ─────────────────────────────────────────────────────────────────────────────

def haar_wavelet_2d_tensor(img_tensor: torch.Tensor):
    """
    Pure PyTorch 2D Haar Wavelet Decomposition.
    Decomposes (B, C, H, W) into 4 sub-bands:
      LL: Low-frequency approximation
      LH: Horizontal high-frequency edges
      HL: Vertical high-frequency edges
      HH: Diagonal high-frequency detail
    Returns:
      LL, LH, HL, HH, and combined_high ( |LH| + |HL| + |HH| )
    """
    # Downsample by 2 along H and W
    top_left     = img_tensor[:, :, 0::2, 0::2]
    top_right    = img_tensor[:, :, 0::2, 1::2]
    bottom_left  = img_tensor[:, :, 1::2, 0::2]
    bottom_right = img_tensor[:, :, 1::2, 1::2]

    # Ensure equal dimensions if odd
    min_h = min(top_left.shape[2], bottom_left.shape[2])
    min_w = min(top_left.shape[3], top_right.shape[3])

    tl = top_left[:, :, :min_h, :min_w]
    tr = top_right[:, :, :min_h, :min_w]
    bl = bottom_left[:, :, :min_h, :min_w]
    br = bottom_right[:, :, :min_h, :min_w]

    LL = 0.5 * (tl + tr + bl + br)
    LH = 0.5 * (tl + tr - bl - br)
    HL = 0.5 * (tl - tr + bl - br)
    HH = 0.5 * (tl - tr - bl + br)

    high_energy = torch.abs(LH) + torch.abs(HL) + torch.abs(HH)
    return LL, LH, HL, HH, high_energy


def generate_wavelet_preview(bgr_or_rgb_img, target_size: int = 224) -> str:
    """
    Computes the 2D Haar Wavelet high-frequency energy map and encodes it
    as a colorized Base64 PNG data URI for the Web UI.
    Highlights subtle blending boundaries and GAN frequency leakage.
    """
    if isinstance(bgr_or_rgb_img, np.ndarray):
        if len(bgr_or_rgb_img.shape) == 3:
            gray = cv2.cvtColor(bgr_or_rgb_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = bgr_or_rgb_img.copy()
    else:
        gray = np.array(bgr_or_rgb_img.convert("L"))

    gray = cv2.resize(gray, (target_size, target_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # 2D Haar transform via 2x2 blocks
    tl = gray[0::2, 0::2]
    tr = gray[0::2, 1::2]
    bl = gray[1::2, 0::2]
    br = gray[1::2, 1::2]

    lh = 0.5 * (tl + tr - bl - br)
    hl = 0.5 * (tl - tr + bl - br)
    hh = 0.5 * (tl - tr - bl + br)

    high = np.abs(lh) + np.abs(hl) + np.abs(hh)
    # Resize back to target_size
    high_full = cv2.resize(high, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    # Normalize to 0-255 with robust percentiles
    p99 = np.percentile(high_full, 99.0)
    p01 = np.percentile(high_full, 1.0)
    norm = np.clip((high_full - p01) / (p99 - p01 + 1e-6) * 255.0, 0, 255).astype(np.uint8)

    # Colorize using INFERNO colormap
    colorized = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)

    # Encode to base64
    _, buf = cv2.imencode(".png", colorized)
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. TEMPORAL CHANGE ANALYZER (Synopsis Page 6)
# ─────────────────────────────────────────────────────────────────────────────

class TemporalChangeAnalyzer(nn.Module):
    """
    Temporal Change Analyzer from Synopsis Page 6:
    Computes first-order velocity:
      ΔF_t = F_t - F_{t-1}
    and second-order acceleration:
      Δ^2F_t = ΔF_t - ΔF_{t-1}
    Captures:
      "not only the current global value but also where the change occurs
       and how rapidly it develops over time."
    """
    def __init__(self, d_model: int = 512, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model)

        # Fuses [F_t, ΔF_t, Δ^2F_t] -> d_model
        self.fusion = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor):
        """
        x: (B, T, d_model)
        Returns:
          fused_features: (B, T, d_model)
          velocity: (B, T, d_model)
          acceleration: (B, T, d_model)
          delta_rates: (B, T) L2 norm of velocity representing per-frame change rates
        """
        B, T, D = x.shape
        x_norm = self.norm(x)

        # First-order velocity ΔF_t
        velocity = torch.zeros_like(x_norm)
        if T > 1:
            velocity[:, 1:, :] = x_norm[:, 1:, :] - x_norm[:, :-1, :]

        # Second-order acceleration Δ^2F_t
        acceleration = torch.zeros_like(velocity)
        if T > 2:
            acceleration[:, 1:, :] = velocity[:, 1:, :] - velocity[:, :-1, :]

        # Concatenate [F_t, ΔF_t, Δ^2F_t]
        stacked = torch.cat([x_norm, velocity, acceleration], dim=-1)  # (B, T, 3 * D)
        delta_fused = self.fusion(stacked)
        out = x_norm + delta_fused  # Residual connection

        # Per-frame velocity rate (B, T)
        delta_rates = torch.norm(velocity, p=2, dim=-1)  # (B, T)

        return out, velocity, acceleration, delta_rates


# ─────────────────────────────────────────────────────────────────────────────
# 4. QUICK VERIFICATION SELF-TEST
# ─────────────────────────────────────────────────────────────────────────────

def test_mamba_core():
    print(f"🖥️   mamba_core running on device: {device}")

    # 1. Test BiMambaBlock
    B, T, D = 2, 32, 256
    x = torch.randn(B, T, D, device=device)
    bimamba = BiMambaBlock(d_model=D, d_state=16).to(device)
    y = bimamba(x)
    assert y.shape == (B, T, D), f"BiMamba output shape mismatch: {y.shape}"
    print(f"✅ BiMambaBlock: Input (B={B}, T={T}, D={D}) -> Output {tuple(y.shape)} verified!")

    # 2. Test Haar Wavelet 2D
    img = torch.randn(2, 3, 224, 224, device=device)
    LL, LH, HL, HH, high_energy = haar_wavelet_2d_tensor(img)
    assert LL.shape == (2, 3, 112, 112)
    assert high_energy.shape == (2, 3, 112, 112)
    print(f"✅ Haar Wavelet 2D: (2, 3, 224, 224) -> 4 sub-bands {tuple(LL.shape)} verified!")

    # Test Wavelet Preview Base64
    dummy_face = (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    w_b64 = generate_wavelet_preview(dummy_face)
    assert w_b64.startswith("data:image/png;base64,")
    print("✅ Haar Wavelet Base64 Preview generated successfully!")

    # 3. Test TemporalChangeAnalyzer
    tca = TemporalChangeAnalyzer(d_model=512).to(device)
    v_in = torch.randn(2, 32, 512, device=device)
    fused, vel, acc, rates = tca(v_in)
    assert fused.shape == (2, 32, 512)
    assert rates.shape == (2, 32)
    print(f"✅ TemporalChangeAnalyzer: velocity {tuple(vel.shape)}, change rates {tuple(rates.shape)} verified!")
    print("🎉 STEP 1 PASSED: Pure-PyTorch Bidirectional Mamba & Wavelet Core completely functional!")


if __name__ == "__main__":
    test_mamba_core()
