"""高速独立学生蒸馏：冻结最新 CR-TCED 条件教师，仅训练单分支学生。"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from cr_tced_model import 改造后TCED, 加速度一致性损失, 骨长一致性损失
from metrics_utils import mpjpe, per_frame_mpjpe_h36m, selected_metrics_from_per_frame, velocity_loss
from thtformer.config import Config
from train_teacher_strict import TrainValData, atomic_json, atomic_torch, seed_everything
from single_student_model import SingleHCMLPStudent


def real(model, x):
    return model._denorm_bctn(x.permute(0, 2, 1, 3).contiguous())


def select_teacher_prediction(outputs, expert_mode: str):
    if expert_mode == "SMCE-only":
        return outputs["short"]
    if expert_mode == "LMME-only":
        return outputs["long"]
    if expert_mode == "双专家":
        return outputs["pred"]
    raise ValueError(f"未知教师专家模式: {expert_mode}")


@torch.inference_mode()
def validate(student, loader, device, ref):
    student.eval(); total = None; n = 0
    for past, future in loader:
        past, future = past.to(device, non_blocking=True), future.to(device, non_blocking=True)
        pred = real(ref, student(past)); truth = ref._denorm_bctn(future)
        cur = per_frame_mpjpe_h36m(pred, truth, list(Config.JOINTS_USE))
        total = cur * past.size(0) if total is None else total + cur * past.size(0); n += past.size(0)
    out = selected_metrics_from_per_frame(total / n)
    return {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--配置", "--config", required=True); args = ap.parse_args()
    cfg = json.loads(Path(args.配置).read_text(encoding="utf-8")); out = Path(cfg["保存目录"]); out.mkdir(parents=True, exist_ok=True)
    seed_everything(int(cfg["随机种子"])); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    data = TrainValData(argparse.Namespace(data_root=cfg["数据集目录"], batch_size=int(cfg["batch_size"]), eval_batch_size=int(cfg["验证batch_size"]), train_workers=int(cfg["训练workers"]), val_workers=int(cfg["验证workers"]), train_subjects=list(Config.H36M_SUBJECTS_TRAIN), val_subjects=list(Config.H36M_SUBJECTS_VAL)), out)
    teacher_strategy = cfg.get("教师权重策略", "CR-TES")
    teacher_expert_mode = cfg.get("教师专家模式", "双专家")
    teacher = 改造后TCED(in_frames=Config.T_IN, out_frames=Config.T_OUT, joints=Config.N_JOINTS, coord_dim=Config.COORD_DIM, hcmlp_channels=Config.C, hcmlp_edges=Config.E_EDGES, hcmlp_layers=Config.AHMP_LAYERS, 权重名称=teacher_strategy, s11权重路径=cfg["S11权重"]).to(device)
    teacher.set_normalization_stats(data.mean, data.std)
    state = torch.load(cfg["教师检查点"], map_location=device, weights_only=False); teacher.load_state_dict(state["model_state_dict"], strict=True); teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    student = SingleHCMLPStudent(in_frames=Config.T_IN, out_frames=Config.T_OUT, joints=Config.N_JOINTS, coord_dim=Config.COORD_DIM, hcmlp_channels=Config.C, hcmlp_edges=Config.E_EDGES, hcmlp_layers=Config.AHMP_LAYERS).to(device)
    # Transfer compatible long-branch weights for a fast, stable warm start.
    src = state["model_state_dict"]; mapped = {k.removeprefix("long_branch."): v for k, v in src.items() if k.startswith("long_branch.")}
    own = student.state_dict(); own.update({k: v for k, v in mapped.items() if k in own and own[k].shape == v.shape}); student.load_state_dict(own, strict=True)
    student_initialization = cfg.get("学生初始化检查点")
    if student_initialization:
        initial_state = torch.load(student_initialization, map_location=device, weights_only=False)
        student.load_state_dict(initial_state["model_state_dict"], strict=True)
        print(f"{cfg['实验名称']} 从既有独立学生权重初始化：{student_initialization}", flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=float(cfg["学习率"])); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=int(Config.LR_STEP_SIZE), gamma=float(Config.LR_GAMMA))
    best, bad, history, start_epoch = float("inf"), 0, [], 1; latest = out / "最后检查点.pt"; best_path = out / "最佳学生模型.pt"
    history_path = out / "训练指标.json"
    if latest.exists():
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        student.load_state_dict(checkpoint["model_state_dict"], strict=True)
        opt.load_state_dict(checkpoint["optimizer_state_dict"])
        sched.load_state_dict(checkpoint["scheduler_state_dict"])
        if amp and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        best = float(checkpoint["best_val"])
        bad = int(checkpoint.get("bad_epochs", 0))
        start_epoch = int(checkpoint["epoch"]) + 1
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            history = [row for row in history if int(row["epoch"]) < start_epoch]
        print(f"{cfg['实验名称']} 从 epoch {start_epoch} 断点恢复，最佳 S11={best:.4f}", flush=True)
    if student_initialization and start_epoch == 1 and not history:
        initial_val = validate(student, data.val_loader, device, teacher)
        best = float(initial_val["overall"])
        history.append({"epoch": 0, "train_loss": None, "验证指标": initial_val, "is_best": True, "说明": "初始化模型，尚未执行本轮蒸馏"})
        initial_save = {
            "epoch": 0,
            "model_state_dict": student.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val": best,
            "bad_epochs": 0,
            "配置": cfg,
        }
        atomic_torch(latest, initial_save)
        atomic_torch(best_path, initial_save)
        atomic_json(history_path, history)
        print(f"{cfg['实验名称']} 初始化学生 S11={best:.4f}，已作为 epoch 0 候选保存。", flush=True)
    atomic_json(out / "实验清单.json", {"状态":"训练中", "实验名称":cfg["实验名称"], "数据集":"Human3.6M", "训练受试者":list(Config.H36M_SUBJECTS_TRAIN), "验证受试者":list(Config.H36M_SUBJECTS_VAL), "测试受试者已加载":[], "教师权重策略":teacher_strategy, "教师专家模式":teacher_expert_mode, "恢复起始轮次":start_epoch, "配置":cfg})
    for epoch in range(start_epoch, int(cfg["epochs"])+1):
        student.train(); total_loss = 0.; seen = 0
        for bi, (past, future) in enumerate(data.train_loader, 1):
            past, future = past.to(device, non_blocking=True), future.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                with torch.inference_mode():
                    teacher_outputs = teacher(past, return_branches=True)
                    teacher_pred = select_teacher_prediction(teacher_outputs, teacher_expert_mode)
                pred_real = real(teacher, student(past)); teacher_real = real(teacher, teacher_pred)
                future_real = teacher._denorm_bctn(future); history_real = teacher._denorm_bctn(past)
                loss = float(cfg["真实权重"]) * mpjpe(pred_real, future_real) + float(cfg["教师权重"]) * mpjpe(pred_real, teacher_real)
                loss = loss + float(cfg["速度权重"]) * velocity_loss(pred_real, future_real)
                loss = loss + float(cfg["加速度权重"]) * 加速度一致性损失(pred_real, future_real)
                loss = loss + float(cfg["骨长权重"]) * 骨长一致性损失(pred_real, history_real)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); scaler.step(opt); scaler.update()
            total_loss += float(loss.item()) * past.size(0); seen += past.size(0)
            if bi == 1 or bi % 50 == 0: print(f"{cfg['实验名称']} epoch={epoch} batch={bi}/{len(data.train_loader)} loss={loss.item():.6f}", flush=True)
            if cfg.get("每轮最大batch") and bi >= int(cfg["每轮最大batch"]): break
        sched.step(); val = validate(student, data.val_loader, device, teacher); score = float(val["overall"]); improved = score < best; best, bad = (score, 0) if improved else (best, bad+1)
        rec = {"epoch":epoch,"train_loss":total_loss/max(seen,1),"验证指标":val,"is_best":improved}; history.append(rec)
        save = {"epoch":epoch,"model_state_dict":student.state_dict(),"optimizer_state_dict":opt.state_dict(),"scheduler_state_dict":sched.state_dict(),"scaler_state_dict":scaler.state_dict(),"best_val":best,"bad_epochs":bad,"配置":cfg}
        atomic_torch(latest, save); atomic_json(out/"训练指标.json", history)
        if improved: atomic_torch(best_path, save)
        print(f"{cfg['实验名称']} epoch={epoch} train={rec['train_loss']:.6f} 验证={score:.4f} best={best:.4f}", flush=True)
        if bad >= int(cfg["patience"]): break
    atomic_json(out/"实验清单.json", {"状态":"完成","实验名称":cfg["实验名称"],"数据集":"Human3.6M","训练受试者":list(Config.H36M_SUBJECTS_TRAIN),"验证受试者":list(Config.H36M_SUBJECTS_VAL),"测试受试者已加载":[],"教师权重策略":teacher_strategy,"教师专家模式":teacher_expert_mode,"最佳S11":best,"完成轮次":history[-1]["epoch"],"配置":cfg})


if __name__ == "__main__": main()
