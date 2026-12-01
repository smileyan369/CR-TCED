from typing import Dict, Iterable, List

import numpy as np
import torch


H36M_JOINT_TO_IGNORE = [16, 20, 23, 24, 28, 31]
H36M_JOINT_EQUAL = [13, 19, 22, 13, 27, 30]
EVAL_TIMESTAMPS = {
    "t80": 1,
    "t400": 9,
    "t560": 13,
    "t1000": 24,
    "t1400": 34,
    "t2000": 49,
    "t3000": 74,
    "t4000": 99,
}


def denormalize_pose(x: torch.Tensor, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    # x: (B, 3, T, 22)
    b, c, t, n = x.shape
    flat = x.permute(0, 2, 3, 1).contiguous().view(b, t, n * c)
    mean_t = torch.from_numpy(mean).to(device=x.device, dtype=x.dtype)
    std_t = torch.from_numpy(std).to(device=x.device, dtype=x.dtype)
    real = flat * std_t + mean_t
    return real.view(b, t, n, c).permute(0, 3, 1, 2).contiguous()


def expand_22_to_32(x22: torch.Tensor, joint_used_32: List[int]) -> torch.Tensor:
    b, c, t, n = x22.shape
    if n != len(joint_used_32):
        raise ValueError(f"expected {len(joint_used_32)} joints, got {n}")
    x32 = torch.zeros((b, c, t, 32), device=x22.device, dtype=x22.dtype)
    x32[:, :, :, joint_used_32] = x22
    return x32


def apply_h36m_joint_rule(x32: torch.Tensor) -> torch.Tensor:
    y = x32.clone()
    y[:, :, :, H36M_JOINT_TO_IGNORE] = y[:, :, :, H36M_JOINT_EQUAL]
    return y


def per_frame_mpjpe_h36m(pred22: torch.Tensor, gt22: torch.Tensor, joint_used_32: List[int]) -> torch.Tensor:
    pred32 = apply_h36m_joint_rule(expand_22_to_32(pred22, joint_used_32))
    gt32 = apply_h36m_joint_rule(expand_22_to_32(gt22, joint_used_32))
    dist = torch.linalg.norm(pred32 - gt32, dim=1)  # (B,T,32)
    return dist.mean(dim=(0, 2))


def mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(pred - gt, dim=1).mean()


def velocity_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred_v = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gt_v = gt[:, :, 1:, :] - gt[:, :, :-1, :]
    return torch.linalg.norm(pred_v - gt_v, dim=1).mean()


def selected_metrics_from_per_frame(per_frame_m: torch.Tensor) -> Dict[str, float]:
    per = per_frame_m.detach().cpu().numpy().astype(np.float64) * 1000.0
    out = {"overall": float(per.mean())}
    for name, idx in EVAL_TIMESTAMPS.items():
        out[name] = float(per[idx])
    out["st"] = float(per[:10].mean())
    out["lt"] = float(per[10:25].mean())
    out["elt"] = float(per[25:50].mean())
    out["eelt"] = float(per[50:].mean())
    out["per_frame"] = per.tolist()
    return out


def format_metrics(prefix: str, m: Dict[str, float]) -> str:
    return (
        f"{prefix}MPJPE {m['overall']:.2f}mm | "
        f"@80 {m['t80']:.2f} | @400 {m['t400']:.2f} | @560 {m['t560']:.2f} | "
        f"@1000 {m['t1000']:.2f} | @1400 {m['t1400']:.2f} | @2000 {m['t2000']:.2f} | "
        f"@3000 {m['t3000']:.2f} | @4000 {m['t4000']:.2f} | "
        f"ST/LT/ELT/EELT {m['st']:.2f}/{m['lt']:.2f}/{m['elt']:.2f}/{m['eelt']:.2f}"
    )
