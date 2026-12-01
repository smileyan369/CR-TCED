"""Checkpoint and S11 validation helpers for balanced distillation."""
import os

import torch

def save_pt(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp); os.replace(tmp, path)


@torch.inference_mode()
def validate(models, batches, stats, device, limit=None):
    from metrics_utils import denormalize_pose, expand_22_to_32, apply_h36m_joint_rule
    from thtformer.config import Config
    sums = {k: torch.zeros(100, dtype=torch.float64, device=device) for k in models}
    from cr_tced_model import 骨长一致性损失
    dynamic = {k: torch.zeros(4, dtype=torch.float64, device=device) for k in models}
    count = 0
    for m in models.values(): m.eval()
    for bi, (past, future) in enumerate(batches):
        if limit is not None and bi >= limit: break
        past, future = past.to(device, non_blocking=True), future.to(device, non_blocking=True)
        real = lambda x: denormalize_pose(x, stats['mean'], stats['std'])
        truth = real(future)
        truth32 = apply_h36m_joint_rule(expand_22_to_32(truth, list(Config.JOINTS_USE)))
        for k, m in models.items():
            pred = real(m(past).permute(0, 2, 1, 3).contiguous())
            pred32 = apply_h36m_joint_rule(expand_22_to_32(pred, list(Config.JOINTS_USE)))
            error = torch.linalg.vector_norm(pred32-truth32, dim=1).mean(dim=2) * 1000
            if not torch.isfinite(error).all(): raise RuntimeError('Nonfinite validation')
            sums[k] += error.double().sum(dim=0)
            dv = torch.diff(pred-truth, dim=2)
            da = torch.diff(dv, dim=2)
            dynamic[k] += torch.stack((torch.linalg.vector_norm(dv, dim=1).mean(),
                torch.linalg.vector_norm(da, dim=1).mean(),
                torch.linalg.vector_norm(dv[:, :, 24], dim=1).mean(),
                骨长一致性损失(pred, real(past)))).double() * len(past) * 1000
        count += len(past)
    if not count: raise RuntimeError('Empty validation')
    result = {}
    for k in models:
        p = (sums[k]/count).cpu().numpy(); d = (dynamic[k]/count).cpu().tolist()
        result[k] = {'short_mm': float(p[:25].mean()), 'long_mm': float(p[25:].mean()),
                     'overall_mm': float(p.mean()), 'first400_mm': float(p[:10].mean()),
                     'one_to_two_seconds_mm': float(p[25:50].mean()),
                     'two_to_four_seconds_mm': float(p[50:].mean()), 'per_frame_mm': p.tolist(),
                     'velocity_error_mm_per_frame': d[0], 'acceleration_error_mm_per_frame2': d[1],
                     'boundary25_26_velocity_error_mm': d[2], 'bone_history_deviation_mm':d[3], 'samples': count}
    return result
