"""Dimension-preserving adapters around the copied reference model implementations."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    __setattr__ = dict.__setitem__


def node(**kwargs):
    return AttrDict(kwargs)

def dct_pair(length: int, device=None, dtype=torch.float32):
    values = torch.empty(length, length, dtype=dtype, device=device)
    for k in range(length):
        for i in range(length):
            scale = math.sqrt(1.0 / length) if k == 0 else math.sqrt(2.0 / length)
            values[k, i] = scale * math.cos(math.pi * (i + 0.5) * k / length)
    return values, torch.linalg.inv(values)


def scaled_terms(output_frames: int) -> tuple[int, ...]:
    """Scale LMME's four 10/25/50/100-frame stages to a chosen horizon."""
    if output_frames < 4:
        return (int(output_frames),)
    ends = [max(1, round(output_frames * ratio)) for ratio in (0.10, 0.25, 0.50)] + [int(output_frames)]
    ends = [min(int(output_frames), value) for value in ends]
    for idx in range(1, len(ends)):
        ends[idx] = max(ends[idx], ends[idx - 1] + 1)
    ends[-1] = int(output_frames)
    if len(set(ends)) != len(ends):
        return (int(output_frames),)
    return tuple(ends[0:1] + [ends[idx] - ends[idx - 1] for idx in range(1, len(ends))])


def _load_module(unique_name: str, file_path: Path):
    source_dir = str(file_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    spec = importlib.util.spec_from_file_location(unique_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


def _load_tced_components():
    source = ROOT / "models" / "TCED"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    hybrid = _load_module("grab_tced_hybrid", source / "hybrid_model.py")
    from thtformer.model import THTFormerForecast
    return hybrid.SiMLPeShortBranch, THTFormerForecast


class SMCEAdapter(nn.Module):
    def __init__(self, joints: int, input_frames: int, output_frames: int, layers: int = 48):
        super().__init__()
        short, _ = _load_tced_components()
        self.core = short(in_frames=input_frames, out_frames=output_frames, joints=joints, num_layers=layers)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        output = self.core(past.permute(0, 3, 1, 2).contiguous())
        return output.permute(0, 1, 3, 2).contiguous()


class LMMEAdapter(nn.Module):
    def __init__(self, joints: int, input_frames: int, output_frames: int, channels: int = 16, layers: int = 8):
        super().__init__()
        _, long_model = _load_tced_components()
        self.core = long_model(
            in_c=3, c=channels, N=joints, T_in=input_frames, T_out=output_frames,
            E_edges=6, ahmpl_layers=layers, term_lengths=scaled_terms(output_frames),
            residual_scale_init=1.0, learnable_residual_scale=True,
        )

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        output = self.core(past.permute(0, 3, 1, 2).contiguous())
        return output.permute(0, 1, 3, 2).contiguous()


class TCEDStudentAdapter(nn.Module):
    """Student architecture with the same SMCE/LMME paths and a supplied V-TES weight vector."""
    def __init__(self, joints: int, input_frames: int, output_frames: int, weights: torch.Tensor):
        super().__init__()
        if weights.ndim != 1 or len(weights) != output_frames:
            raise ValueError(f"V-TES weights must have length {output_frames}, got {tuple(weights.shape)}")
        self.short = SMCEAdapter(joints, input_frames, output_frames)
        self.long = LMMEAdapter(joints, input_frames, output_frames)
        self.register_buffer("short_weights", weights.float().view(1, output_frames, 1, 1))

    def forward(self, past: torch.Tensor, return_branches: bool = False):
        short = self.short(past)
        long = self.long(past)
        prediction = self.short_weights * short + (1.0 - self.short_weights) * long
        return {"pred": prediction, "short": short, "long": long} if return_branches else prediction


class SiMLPeAdapter(nn.Module):
    def __init__(self, joints: int, input_frames: int, output_frames: int, layers: int = 48):
        super().__init__()
        source = ROOT / "models" / "siMLPe" / "exps" / "baseline_h36m"
        module = _load_module("grab_simlpe_model", source / "model.py")
        dim = int(joints) * 3
        total = int(input_frames) + int(output_frames)
        cfg = node(
            motion=node(dim=dim, h36m_input_length_dct=total),
            motion_mlp=node(hidden_dim=dim, seq_len=total, num_layers=layers, with_normalization=True, spatial_fc_only=False, norm_axis="spatial"),
            motion_fc_in=node(temporal_fc=True),
            motion_fc_out=node(temporal_fc=True),
        )
        self.core = module.siMLPe(cfg)
        dct, idct = dct_pair(total)
        self.register_buffer("dct", dct)
        self.register_buffer("idct", idct)
        self.input_frames = int(input_frames)
        self.output_frames = int(output_frames)
        self.joints = int(joints)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        batch, _, joints, coords = past.shape
        if (joints, coords) != (self.joints, 3):
            raise ValueError(f"Expected (*,*,{self.joints},3), got {tuple(past.shape)}")
        flat = past.reshape(batch, self.input_frames, -1)
        padded = torch.cat([flat, flat[:, -1:].expand(-1, self.output_frames, -1)], dim=1)
        encoded = torch.matmul(self.dct.to(past), padded)
        decoded = torch.matmul(self.idct.to(past), self.core(encoded))
        return decoded[:, self.input_frames:].view(batch, self.output_frames, self.joints, 3)


class MotionMixerAdapter(nn.Module):
    def __init__(self, joints: int, input_frames: int, output_frames: int):
        super().__init__()
        source = ROOT / "models" / "MotionMixer" / "h36m" / "mlp_mixer.py"
        module = _load_module("grab_motionmixer", source)
        dim = int(joints) * 3
        self.core = module.MlpMixer(
            num_classes=dim, num_blocks=4, hidden_dim=128, tokens_mlp_dim=max(32, input_frames),
            channels_mlp_dim=128, seq_len=input_frames, pred_len=output_frames,
            activation="mish", regularization=0.1, input_size=dim, r_se=8, use_se=True,
        )
        self.joints = int(joints)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        batch = past.shape[0]
        output = self.core(past.reshape(batch, past.shape[1], -1))
        return output.view(batch, output.shape[1], self.joints, 3)


class ResRNNAdapter(nn.Module):
    def __init__(self, joints: int, input_frames: int, output_frames: int):
        super().__init__()
        source = ROOT / "models" / "Res-RNN" / "src" / "seq2seq_model.py"
        module = _load_module("grab_resrnn", source)
        self.core = module.Seq2SeqModel(
            architecture="tied", source_seq_len=input_frames, target_seq_len=output_frames,
            rnn_size=1024, num_layers=1, max_gradient_norm=5.0, batch_size=1,
            learning_rate=0.005, learning_rate_decay_factor=0.95, loss_to_use="sampling_based",
            number_of_actions=1, one_hot=False, residual_velocities=True, human_size=int(joints) * 3,
        )
        self.joints = int(joints)

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        batch = past.shape[0]
        flat = past.reshape(batch, past.shape[1], -1)
        decoder_seed = flat[:, -1:].expand(-1, self.core.target_seq_len, -1)
        output = self.core(flat[:, :-1], decoder_seed)
        return output.view(batch, output.shape[1], self.joints, 3)


class LTDAdapter(nn.Module):
    def __init__(self, joints: int, input_frames: int, output_frames: int):
        super().__init__()
        source = ROOT / "models" / "LTD" / "utils" / "model.py"
        module = _load_module("grab_ltd", source)
        self.total = int(input_frames) + int(output_frames)
        self.input_frames = int(input_frames)
        self.joints = int(joints)
        self.dct_n = min(self.total, 35)
        self.core = module.GCN(self.dct_n, 256, 0.5, num_stage=12, node_n=int(joints) * 3)
        dct, idct = dct_pair(self.total)
        self.register_buffer("dct", dct[:self.dct_n])
        self.register_buffer("idct", idct[:, :self.dct_n])

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        batch = past.shape[0]
        flat = past.reshape(batch, self.input_frames, -1)
        padded = torch.cat([flat, flat[:, -1:].expand(-1, self.total - self.input_frames, -1)], dim=1)
        encoded = torch.matmul(self.dct.to(past), padded).transpose(1, 2)
        decoded = torch.matmul(self.idct.to(past), self.core(encoded).transpose(1, 2))
        return decoded[:, self.input_frames:].view(batch, self.total - self.input_frames, self.joints, 3)


def build_model(name: str, joints: int, input_frames: int, output_frames: int) -> nn.Module:
    key = name.lower().replace("_", "-")
    if key == "smce": return SMCEAdapter(joints, input_frames, output_frames)
    if key == "lmme": return LMMEAdapter(joints, input_frames, output_frames)
    if key == "simlpe": return SiMLPeAdapter(joints, input_frames, output_frames)
    if key == "motionmixer": return MotionMixerAdapter(joints, input_frames, output_frames)
    if key in {"res-rnn", "resrnn"}: return ResRNNAdapter(joints, input_frames, output_frames)
    if key == "ltd": return LTDAdapter(joints, input_frames, output_frames)
    raise ValueError(f"Unsupported model: {name}")