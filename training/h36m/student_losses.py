"""四种学生蒸馏改进与原目标续训对照；所有方案共用原学生结构和冻结教师。"""
from __future__ import annotations
import torch

GROUPS = [
    ("control", "01_原目标继续训练", "原目标继续训练"),
    ("balanced_kd", "02_短长期平衡蒸馏", "短长期平衡蒸馏"),
    ("short_velocity", "03_短期位置速度蒸馏", "短期位置速度蒸馏"),
    ("advantage_kd", "04_教师优势感知蒸馏", "教师优势感知蒸馏"),
    ("short_heads", "05_仅短期预测头蒸馏", "仅短期预测头蒸馏"),
]


def setup_trainable(student, variant):
    if variant not in {x[0] for x in GROUPS}:
        raise ValueError(variant)
    student.requires_grad_(variant != "short_heads")
    if variant == "short_heads":
        for head in student.model.mtup.term_linears[:2]:
            head.requires_grad_(True)
    # 共享残差缩放、后两个预测头和共享AHMP在short_heads中均冻结。
    return [name for name, p in student.named_parameters() if p.requires_grad]


def kd_terms(pred, truth, target, past, variant, short_frames=25, velocity_weight=.1, advantage_weight=1.):
    """输入全为真实米坐标(B,3,T,J)。教师预测已按相同增强后的输入计算并detach。"""
    if pred.shape != truth.shape or pred.shape != target.shape:
        raise ValueError("学生、真值与教师预测形状必须一致")
    if target.requires_grad:
        raise ValueError("教师目标必须冻结")
    if not 0 < short_frames < pred.shape[2]:
        raise ValueError("短期长度必须位于完整预测时域内")
    if variant not in {x[0] for x in GROUPS}:
        raise ValueError(variant)
    d = torch.linalg.vector_norm(pred - target, dim=1).mean(dim=2)
    zero = d.new_zeros(())
    terms = {"kd_position": d.mean(), "kd_short_velocity": zero, "kd_teacher_advantage": zero}
    if variant == "balanced_kd":
        terms["kd_position"] = .5 * d[:, :short_frames].mean() + .5 * d[:, short_frames:].mean()
    elif variant == "short_velocity":
        last = past[:, :, -1:]
        pv = torch.diff(torch.cat((last, pred[:, :, :short_frames]), dim=2), dim=2)
        tv = torch.diff(torch.cat((last, target[:, :, :short_frames]), dim=2), dim=2)
        terms["kd_short_velocity"] = velocity_weight * torch.linalg.vector_norm(pv - tv, dim=1).mean()
    elif variant == "advantage_kd":
        with torch.no_grad():
            es = torch.linalg.vector_norm(pred[:, :, :short_frames] - truth[:, :, :short_frames], dim=1).mean(dim=2)
            et = torch.linalg.vector_norm(target[:, :, :short_frames] - truth[:, :, :short_frames], dim=1).mean(dim=2)
            gain = ((es - et) / es.clamp_min(1e-6)).clamp(0., 1.)
        terms["kd_teacher_advantage"] = advantage_weight * (gain * d[:, :short_frames]).mean()
    return terms


def student_loss(pred, truth, target, past, cfg):
    from metrics_utils import mpjpe, velocity_loss
    from cr_tced_model import 加速度一致性损失, 骨长一致性损失
    terms = {
        "gt": cfg["gt_weight"] * mpjpe(pred, truth),
        "velocity_gt": cfg["velocity_weight"] * velocity_loss(pred, truth),
        "acceleration_gt": cfg["acc_weight"] * 加速度一致性损失(pred, truth),
        "bone_history": cfg["bone_weight"] * 骨长一致性损失(pred, past),
    }
    kd = kd_terms(pred, truth, target, past, cfg["variant"], cfg["short_frames"],
                  cfg["teacher_velocity_weight"], cfg["teacher_advantage_weight"])
    terms.update({k: cfg["kd_weight"] * value for k, value in kd.items()})
    return sum(terms.values()), terms
