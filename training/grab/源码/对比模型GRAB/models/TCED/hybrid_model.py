import csv
import math
import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from thtformer.model import THTFormerForecast


def get_dct_matrix(n: int, device=None, dtype=None) -> Tuple[torch.Tensor, torch.Tensor]:
    dct = torch.eye(n, device=device, dtype=dtype)
    for k in range(n):
        for i in range(n):
            w = math.sqrt(2.0 / n)
            if k == 0:
                w = math.sqrt(1.0 / n)
            dct[k, i] = w * math.cos(math.pi * (i + 0.5) * k / n)
    idct = torch.inverse(dct)
    return dct, idct


class SpatialLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1, dim, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.alpha + self.beta


class TemporalFC(nn.Module):
    def __init__(self, seq_len: int):
        super().__init__()
        self.fc = nn.Linear(seq_len, seq_len)
        nn.init.xavier_uniform_(self.fc.weight, gain=1e-8)
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class SiMLPeBlock(nn.Module):
    def __init__(self, dim: int = 66, seq_len: int = 50):
        super().__init__()
        self.fc = TemporalFC(seq_len)
        self.norm = SpatialLayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.norm(self.fc(x))


class SiMLPeCore(nn.Module):
    """siMLPe core aligned to the reference baseline_h36m/model.py defaults."""

    def __init__(self, dim: int = 66, seq_len: int = 50, num_layers: int = 48):
        super().__init__()
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, seq_len, dim))
        self.output_residual_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.motion_fc_in = nn.Linear(dim, dim)
        self.motion_mlp = nn.Sequential(*[SiMLPeBlock(dim, seq_len) for _ in range(num_layers)])
        self.motion_fc_out = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-8)
        nn.init.constant_(self.motion_fc_out.bias, 0.0)

    def forward(self, motion_input: torch.Tensor) -> torch.Tensor:
        # motion_input: (B, T, 66)
        motion_input = motion_input + self.temporal_pos_embed[:, :motion_input.size(1), :]
        x = self.motion_fc_in(motion_input)
        x = x.permute(0, 2, 1).contiguous()
        x = self.motion_mlp(x)
        x = x.permute(0, 2, 1).contiguous()
        return self.motion_fc_out(x) * self.output_residual_scale


class SiMLPeShortBranch(nn.Module):
    """Autoregressive 10-frame siMLPe branch, producing 100 future frames."""

    def __init__(
        self,
        in_frames: int = 50,
        out_frames: int = 100,
        step: int = 10,
        joints: int = 22,
        coord_dim: int = 3,
        num_layers: int = 48,
    ):
        super().__init__()
        self.in_frames = int(in_frames)
        self.out_frames = int(out_frames)
        self.step = int(step)
        self.joints = int(joints)
        self.coord_dim = int(coord_dim)
        self.dim = self.joints * self.coord_dim
        self.core = SiMLPeCore(dim=self.dim, seq_len=self.in_frames, num_layers=num_layers)
        dct, idct = get_dct_matrix(self.in_frames, dtype=torch.float32)
        self.register_buffer("dct", dct.unsqueeze(0))
        self.register_buffer("idct", idct.unsqueeze(0))

    def _dct_project(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dct = self.dct.to(device=x.device, dtype=x.dtype)
        idct = self.idct.to(device=x.device, dtype=x.dtype)
        return torch.matmul(dct[:, :, : self.in_frames], x), idct

    def forward(self, past_seq: torch.Tensor, out_frames: Optional[int] = None) -> torch.Tensor:
        # past_seq: (B, 3, 50, 22), output: (B, 100, 3, 22)
        if past_seq.ndim != 4:
            raise ValueError(f"past_seq must be (B,C,T,N), got {past_seq.shape}")
        b, c, t, n = past_seq.shape
        if (c, t, n) != (self.coord_dim, self.in_frames, self.joints):
            raise ValueError(f"expected (C,T,N)=({self.coord_dim},{self.in_frames},{self.joints}), got {(c,t,n)}")

        target_frames = self.out_frames if out_frames is None else int(out_frames)
        if not (1 <= target_frames <= self.out_frames):
            raise ValueError(f"out_frames must be in [1,{self.out_frames}], got {target_frames}")

        motion_input = past_seq.permute(0, 2, 3, 1).contiguous().view(b, t, self.dim)
        outputs = []
        while len(outputs) * self.step < target_frames:
            dct_input, idct = self._dct_project(motion_input)
            pred_dct = self.core(dct_input)
            pred = torch.matmul(idct[:, : self.in_frames, :], pred_dct)[:, : self.step, :]
            pred = pred + motion_input[:, -1:, :]
            outputs.append(pred)
            motion_input = torch.cat([motion_input[:, self.step :, :], pred], dim=1)

        out = torch.cat(outputs, dim=1)[:, :target_frames, :]
        return out.view(b, target_frames, self.joints, self.coord_dim).permute(0, 1, 3, 2).contiguous()


class ExponentialTimeGate(nn.Module):
    """Fixed gate: final = gate * short + (1 - gate) * long."""

    def __init__(self, out_frames: int = 100, tau: float = 25.0, hold: int = 10):
        super().__init__()
        values = []
        for t in range(int(out_frames)):
            if t < int(hold):
                values.append(1.0)
            else:
                values.append(math.exp(-float(t - int(hold)) / float(tau)))
        self.register_buffer("gate", torch.tensor(values, dtype=torch.float32).view(1, out_frames, 1, 1))

    def forward(self, short_pred: torch.Tensor, long_pred: torch.Tensor) -> torch.Tensor:
        gate = self.gate.to(device=short_pred.device, dtype=short_pred.dtype)
        return gate * short_pred + (1.0 - gate) * long_pred


class HardCutTimeGate(nn.Module):
    """Legacy 1.2s hard cut. Kept only for checkpoint compatibility and ablation."""

    def __init__(self, out_frames: int = 100, cut: int = 30):
        super().__init__()
        gate = torch.zeros(int(out_frames), dtype=torch.float32)
        gate[: int(cut)] = 1.0
        self.register_buffer("gate", gate.view(1, int(out_frames), 1, 1))
        self.register_buffer("short_weight_vector", gate.clone())
        self.register_buffer("long_weight_vector", 1.0 - gate.clone())

    def forward(self, short_pred: torch.Tensor, long_pred: torch.Tensor) -> torch.Tensor:
        gate = self.gate.to(device=short_pred.device, dtype=short_pred.dtype)
        return gate * short_pred + (1.0 - gate) * long_pred


class StandardizedErrorDiffSigmoidGate(nn.Module):
    """V-TES smooth gate: w_SMCE(t)=sigmoid(alpha * z(e_LMME(t)-e_SMCE(t))).

    The default error curves are loaded from vtes_weights/all_methods_weights.csv, which is
    stored next to this training package. The CSV was generated from the validation-error
    analysis used in the paper draft. If the CSV is absent, a conservative analytic fallback
    is used so the model remains runnable.
    """

    def __init__(self, out_frames: int = 100, alpha: float = 3.0, csv_path: Optional[str] = None):
        super().__init__()
        weights = self._load_or_build_weights(int(out_frames), float(alpha), csv_path)
        weights_t = torch.tensor(weights, dtype=torch.float32)
        self.alpha = float(alpha)
        self.register_buffer("short_weight_vector", weights_t)
        self.register_buffer("long_weight_vector", 1.0 - weights_t)
        self.register_buffer("gate", weights_t.view(1, int(out_frames), 1, 1))

    @staticmethod
    def _interpolate(values, out_frames: int):
        if len(values) == out_frames:
            return values
        src_x = torch.linspace(0.0, 1.0, steps=len(values), dtype=torch.float32)
        dst_x = torch.linspace(0.0, 1.0, steps=out_frames, dtype=torch.float32)
        src = torch.tensor(values, dtype=torch.float32)
        idx = torch.searchsorted(src_x, dst_x).clamp(1, len(values) - 1)
        x0 = src_x[idx - 1]
        x1 = src_x[idx]
        y0 = src[idx - 1]
        y1 = src[idx]
        ratio = (dst_x - x0) / torch.clamp(x1 - x0, min=1e-8)
        return (y0 + ratio * (y1 - y0)).tolist()

    @classmethod
    def _load_or_build_weights(cls, out_frames: int, alpha: float, csv_path: Optional[str]):
        if csv_path is None:
            csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vtes_weights", "all_methods_weights.csv")
        values = []
        if os.path.exists(csv_path):
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if "std_diff_sigmoid_alpha3_smce_weight" in row:
                        values.append(float(row["std_diff_sigmoid_alpha3_smce_weight"]))
                    elif "smce_error_mm" in row and "lmme_error_mm" in row:
                        pass
            if values:
                return cls._interpolate(values, out_frames)

        # Fallback: smooth transition centered near 1.2s at 25 FPS.
        # This is only used if the packaged V-TES CSV is missing.
        t = torch.arange(out_frames, dtype=torch.float32)
        center = 30.0
        scale = max(1.0, 8.0 / max(alpha, 1e-6))
        return torch.sigmoid(-(t - center) / scale).tolist()

    def forward(self, short_pred: torch.Tensor, long_pred: torch.Tensor) -> torch.Tensor:
        gate = self.gate.to(device=short_pred.device, dtype=short_pred.dtype)
        return gate * short_pred + (1.0 - gate) * long_pred


class HybridSiMLPeHCMLP(nn.Module):
    """Direct predictor for unknown inputs: siMLPe short branch + HCMLP long branch."""

    def __init__(
        self,
        in_frames: int = 50,
        out_frames: int = 100,
        joints: int = 22,
        coord_dim: int = 3,
        simlpe_layers: int = 48,
        hcmlp_channels: int = 16,
        hcmlp_edges: int = 6,
        hcmlp_layers: int = 8,
        gate_tau: float = 25.0,
        gate_hold: int = 10,
    ):
        super().__init__()
        self.short_branch = SiMLPeShortBranch(
            in_frames=in_frames,
            out_frames=out_frames,
            joints=joints,
            coord_dim=coord_dim,
            num_layers=simlpe_layers,
        )
        self.long_branch = THTFormerForecast(
            in_c=coord_dim,
            c=hcmlp_channels,
            N=joints,
            T_in=in_frames,
            T_out=out_frames,
            E_edges=hcmlp_edges,
            ahmpl_layers=hcmlp_layers,
            term_lengths=(10, 15, 25, 50),
            residual_scale_init=1.0,
            learnable_residual_scale=True,
        )
        self.gate = StandardizedErrorDiffSigmoidGate(out_frames=out_frames, alpha=3.0)
        self.register_buffer("data_mean", torch.empty(0), persistent=False)
        self.register_buffer("data_std", torch.empty(0), persistent=False)

    def set_normalization_stats(self, mean, std) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32).view(1, 1, self.short_branch.joints, self.short_branch.coord_dim)
        std_t = torch.as_tensor(std, dtype=torch.float32).view(1, 1, self.short_branch.joints, self.short_branch.coord_dim)
        self.data_mean = mean_t
        self.data_std = torch.clamp(std_t, min=1e-6)

    def _has_stats(self) -> bool:
        return self.data_mean.numel() > 0 and self.data_std.numel() > 0

    def _denorm_bctn(self, x: torch.Tensor) -> torch.Tensor:
        if not self._has_stats():
            return x
        mean = self.data_mean.to(device=x.device, dtype=x.dtype).permute(0, 3, 1, 2)
        std = self.data_std.to(device=x.device, dtype=x.dtype).permute(0, 3, 1, 2)
        return x * std + mean

    def _norm_btdn(self, x: torch.Tensor) -> torch.Tensor:
        if not self._has_stats():
            return x
        mean = self.data_mean.to(device=x.device, dtype=x.dtype).permute(0, 1, 3, 2)
        std = self.data_std.to(device=x.device, dtype=x.dtype).permute(0, 1, 3, 2)
        return (x - mean) / std

    def forward(
        self,
        past_seq: torch.Tensor,
        return_branches: bool = False,
        return_terms: bool = False,
    ):
        short_input = self._denorm_bctn(past_seq)
        short_pred_real = self.short_branch(short_input)
        short_pred = self._norm_btdn(short_pred_real)
        if return_terms:
            long_pred, terms = self.long_branch(past_seq, return_terms=True)
        else:
            long_pred = self.long_branch(past_seq)
            terms = None
        fused = self.gate(short_pred, long_pred)
        if return_branches:
            out: Dict[str, torch.Tensor] = {
                "pred": fused,
                "short": short_pred,
                "long": long_pred,
            }
            if terms is not None:
                out["terms"] = terms
            return out
        return fused

    def forward_teacher_hard_cut(self, past_seq: torch.Tensor, cut: int = 30) -> torch.Tensor:
        """Legacy alias. The current teacher uses the smooth V-TES Sigmoid gate."""
        return self.forward(past_seq)


def load_pretrained_branches(
    model: HybridSiMLPeHCMLP,
    short_pth: Optional[str] = None,
    long_pth: Optional[str] = None,
    map_location: str = "cpu",
) -> None:
    def _unwrap_state(obj):
        if isinstance(obj, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in obj and isinstance(obj[key], dict):
                    return obj[key]
        return obj

    def _strip_prefix(key: str) -> str:
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        return key

    def _loaded_ratio(module: nn.Module, state_dict: dict) -> float:
        own = module.state_dict()
        loaded = 0
        total = sum(v.numel() for v in own.values())
        for key, value in state_dict.items():
            if key in own and tuple(own[key].shape) == tuple(value.shape):
                loaded += value.numel()
        return float(loaded) / float(max(total, 1))

    if short_pth:
        state = _unwrap_state(torch.load(short_pth, map_location=map_location))
        mapped = {}
        for key, value in state.items():
            new_key = _strip_prefix(key)
            new_key = new_key.replace("motion_mlp.mlps.", "motion_mlp.")
            new_key = new_key.replace("motion_transformer.transformer.", "motion_mlp.")
            new_key = new_key.replace(".fc0.fc.", ".fc.fc.")
            new_key = new_key.replace(".norm0.", ".norm.")
            mapped[new_key] = value
        state = mapped
        ratio = _loaded_ratio(model.short_branch.core, state)
        missing, unexpected = model.short_branch.core.load_state_dict(state, strict=False)
        print(f"Loaded short branch from {short_pth} | ratio={ratio:.3f} missing={len(missing)} unexpected={len(unexpected)}")
        if ratio < 0.95:
            raise RuntimeError(f"Short branch checkpoint loaded only {ratio:.1%} of parameters. Check --short-pth.")

    if long_pth:
        state = _unwrap_state(torch.load(long_pth, map_location=map_location))
        state = {_strip_prefix(k): v for k, v in state.items()}
        ratio = _loaded_ratio(model.long_branch, state)
        missing, unexpected = model.long_branch.load_state_dict(state, strict=False)
        print(f"Loaded long branch from {long_pth} | ratio={ratio:.3f} missing={len(missing)} unexpected={len(unexpected)}")
        if ratio < 0.95:
            raise RuntimeError(f"Long branch checkpoint loaded only {ratio:.1%} of parameters. Check --long-pth.")


