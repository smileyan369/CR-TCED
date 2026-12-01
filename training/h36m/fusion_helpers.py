"""二改模型的正式严格训练实现，直接使用 CleanExpert 教师。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from clean_models import CleanExpert  # noqa: E402
from cr_tced_model import 改造后TCED, 加速度一致性损失, 骨长一致性损失  # noqa: E402
from metrics_utils import mpjpe, per_frame_mpjpe_h36m, selected_metrics_from_per_frame, velocity_loss  # noqa: E402
from thtformer.config import Config  # noqa: E402
from train_teacher_strict import TrainValData, atomic_json, atomic_torch, seed_everything  # noqa: E402


def 转真实(模型, x):
    return 模型._denorm_bctn(x.permute(0, 2, 1, 3).contiguous())


def 加权MPJPE(预测, 目标, 权重):
    d = torch.linalg.vector_norm(预测 - 目标, dim=1).mean(dim=2)
    return (d * 权重.view(1, -1)).sum() / (权重.sum() * 预测.size(0)).clamp_min(1e-8)


def 加载教师(分支, 路径, mean, std, device, 统计路径=None):
    state = torch.load(路径, map_location=device, weights_only=False)
    if state.get("args", {}).get("branch") != 分支:
        raise RuntimeError(f"教师分支不匹配: {路径}")
    if 统计路径 and Path(统计路径).is_file():
        stats = np.load(统计路径)
        mean, std = stats["mean"], stats["std"]
    模型 = CleanExpert(分支, mean, std).to(device)
    模型.load_state_dict(state["model_state_dict"], strict=True)
    模型.eval()
    for p in 模型.parameters():
        p.requires_grad_(False)
    return 模型


def 教师转真实(教师, x):
    return 教师._denorm_bctn(x.permute(0, 2, 1, 3).contiguous())


@torch.inference_mode()
def 验证(模型, loader, device):
    模型.eval(); 累计, n = None, 0
    for 历史, 未来 in loader:
        历史, 未来 = 历史.to(device, non_blocking=True), 未来.to(device, non_blocking=True)
        per = per_frame_mpjpe_h36m(转真实(模型, 模型(历史)), 模型._denorm_bctn(未来), list(Config.JOINTS_USE))
        累计 = per * 历史.size(0) if 累计 is None else 累计 + per * 历史.size(0); n += 历史.size(0)
    r = selected_metrics_from_per_frame(累计 / n)
    return {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in r.items()}


def 主函数():
    p = argparse.ArgumentParser(); p.add_argument("--配置", required=True); args = p.parse_args()
    配置 = json.loads(Path(args.配置).read_text(encoding="utf-8"))
    if 配置["权重策略"] == "Oracle":
        raise RuntimeError("Oracle 不可训练或测试。")
    保存目录 = Path(配置["保存目录"]); 保存目录.mkdir(parents=True, exist_ok=True)
    seed_everything(int(配置["随机种子"])); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = TrainValData(argparse.Namespace(data_root=配置["数据集目录"], batch_size=int(配置["batch_size"]), eval_batch_size=int(配置["验证batch_size"]), train_workers=int(配置["训练workers"]), val_workers=int(配置["验证workers"]), train_subjects=配置.get("训练受试者") or list(Config.H36M_SUBJECTS_TRAIN), val_subjects=配置.get("验证受试者") or list(Config.H36M_SUBJECTS_VAL)), 保存目录)
    短教师 = 加载教师("short", 配置["短期教师"], data.mean, data.std, device, 配置.get("教师短期统计"))
    长教师 = 加载教师("long", 配置["长期教师"], data.mean, data.std, device, 配置.get("教师长期统计"))
    模型 = 改造后TCED(in_frames=Config.T_IN, out_frames=Config.T_OUT, joints=Config.N_JOINTS, coord_dim=Config.COORD_DIM, hcmlp_channels=Config.C, hcmlp_edges=Config.E_EDGES, hcmlp_layers=Config.AHMP_LAYERS, 权重名称=配置["权重策略"], s11权重路径=配置.get("权重先验", 配置["S11权重"])).to(device)
    模型.set_normalization_stats(data.mean, data.std)
    opt = torch.optim.Adam(模型.parameters(), lr=float(配置["学习率"])); lr = torch.optim.lr_scheduler.StepLR(opt, step_size=int(Config.LR_STEP_SIZE), gamma=float(Config.LR_GAMMA))
    最佳, 最后, 历史文件 = 保存目录 / "最佳模型.pth", 保存目录 / "最后检查点.pth", 保存目录 / "训练指标.json"
    best, bad, 历史 = float("inf"), 0, []
    训练受试者 = list(配置.get("训练受试者") or Config.H36M_SUBJECTS_TRAIN); 验证受试者 = list(配置.get("验证受试者") or Config.H36M_SUBJECTS_VAL)
    清单 = {"状态": "训练中", "实验名称": 配置["实验名称"], "数据集": "Human3.6M", "训练受试者": 训练受试者, "验证受试者": 验证受试者, "测试受试者已加载": [], "权重策略": 配置["权重策略"], "专业化": 配置["专业化"], "配置": 配置}
    atomic_json(保存目录 / "实验清单.json", 清单)
    t = torch.linspace(0, 1, Config.T_OUT, device=device)
    w短 = 1 - .8 * t if 配置["专业化"]["SMCE"] else torch.ones_like(t)
    w长 = .2 + .8 * t if 配置["专业化"]["LMME"] else torch.ones_like(t)
    for epoch in range(1, int(配置["epochs"]) + 1):
        模型.train(); 总损失, 总数 = 0., 0
        for i, (历史输入, 未来) in enumerate(data.train_loader, 1):
            历史输入, 未来 = 历史输入.to(device, non_blocking=True), 未来.to(device, non_blocking=True)
            with torch.inference_mode():
                教师短, 教师长 = 短教师(历史输入), 长教师(历史输入)
            输出 = 模型(历史输入, return_branches=True); 历史真实, 未来真实 = 模型._denorm_bctn(历史输入), 模型._denorm_bctn(未来)
            预测真实, 学生短, 学生长 = 转真实(模型, 输出["pred"]), 转真实(模型, 输出["short"]), 转真实(模型, 输出["long"])
            with torch.no_grad():
                教师短真实, 教师长真实 = 教师转真实(短教师, 教师短), 教师转真实(长教师, 教师长)
                w教师, _ = 模型.路由策略.权重(历史真实, 未来真实, 教师短真实, 教师长真实)
                教师融合 = w教师[:, None, :, None] * 教师短真实 + (1 - w教师[:, None, :, None]) * 教师长真实
            L = float(配置["真实权重"]) * mpjpe(预测真实, 未来真实) + float(配置["教师权重"]) * mpjpe(预测真实, 教师融合)
            L = L + float(配置["分支权重"]) * (加权MPJPE(学生短, 教师短真实, w短) + 加权MPJPE(学生长, 教师长真实, w长))
            L = L + float(配置["速度权重"]) * velocity_loss(预测真实, 未来真实) + float(配置["加速度权重"]) * 加速度一致性损失(预测真实, 未来真实) + float(配置["骨长权重"]) * 骨长一致性损失(预测真实, 历史真实)
            if 模型.路由策略.需要路由训练:
                真风险 = torch.stack((torch.linalg.vector_norm(教师短真实 - 未来真实, dim=1).mean(dim=2), torch.linalg.vector_norm(教师长真实 - 未来真实, dim=1).mean(dim=2)), dim=-1) * 1000
                # Risk head is expressed in millimetres; keep its contribution in metre-scale.
                L = L + float(配置["路由风险权重"]) * nn.functional.smooth_l1_loss(输出["risk"], 真风险) * 1e-3
            opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(模型.parameters(), 1.); opt.step()
            总损失 += L.item() * 历史输入.size(0); 总数 += 历史输入.size(0)
            if i == 1 or i % 50 == 0: print(f"{配置['实验名称']} epoch={epoch} batch={i}/{len(data.train_loader)} loss={L.item():.6f}", flush=True)
        lr.step(); 指标 = 验证(模型, data.val_loader, device); score = float(指标["overall"]); improved = score < best; best, bad = (score, 0) if improved else (best, bad + 1)
        历史.append({"epoch": epoch, "train_loss": 总损失/max(1, 总数), "验证指标": 指标, "+".join(验证受试者): 指标, "is_best": improved})
        state = {"epoch": epoch, "model_state_dict": 模型.state_dict(), "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": lr.state_dict(), "best_val": best, "bad_epochs": bad, "配置": 配置}
        atomic_torch(最后, state)
        if improved: atomic_torch(最佳, state)
        atomic_json(历史文件, 历史); print(f"{配置['实验名称']} epoch={epoch} train={历史[-1]['train_loss']:.6f} 验证={score:.4f} best={best:.4f}", flush=True)
        if bad >= int(配置["patience"]): break
    清单.update({"状态": "完成", "最佳S11": best, "完成轮次": 历史[-1]["epoch"]}); atomic_json(保存目录 / "实验清单.json", 清单)


if __name__ == "__main__":
    主函数()
