"""将最新版 GRAB 条件教师蒸馏为独立学生，并在冻结后仅测试一次 S10。"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parent / "源码"
sys.path[:0] = [str(SOURCE), str(SOURCE / "对比模型GRAB/common")]
import paper_metrics as 公共
from grab_teacher import 最新GRABCRTCED
from grab_data import GrabWindowDataset, read_dataset_metadata
from model_adapters import LMMEAdapter, SMCEAdapter
from training_data import make_loader


def 写JSON(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"); tmp.replace(path)


def 固定随机性(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--配置", "--config", required=True); args = parser.parse_args()
    config = json.loads(Path(args.配置).read_text(encoding="utf-8"))
    output = Path(config["保存目录"]); output.mkdir(parents=True, exist_ok=True)
    result_path = output / "S10最终测试结果.json"
    if result_path.is_file(): print("已有 S10 正式结果，拒绝覆盖。", flush=True); return

    固定随机性(int(config["随机种子"]))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("AMP", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.get("AMP精度", "bf16") == "bf16" else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    data_path = Path(config["数据路径"]); metadata = read_dataset_metadata(data_path)
    bone_edges = torch.as_tensor(metadata["bone_edges"], device=device, dtype=torch.long)
    scale = 1000.0 if str(metadata["unit"]).lower() in {"m", "meter", "meters"} else 1.0
    frames_in, frames_out, joints = int(config["输入帧"]), int(config["预测帧"]), int(config["关节数"])
    train_set = GrabWindowDataset(data_path, "train", frames_in, frames_out, int(config["训练步长"]), joints)
    val_set = GrabWindowDataset(data_path, "val", frames_in, frames_out, int(config["验证步长"]), joints)
    test_set = GrabWindowDataset(data_path, "test", frames_in, frames_out, int(config["测试步长"]), joints)
    train_loader = make_loader(train_set, int(config["batch_size"]), True, int(config["workers"]))
    val_loader = make_loader(val_set, int(config["验证batch_size"]), False, int(config.get("验证workers", 2)))
    test_loader = make_loader(test_set, int(config["测试batch_size"]), False, int(config.get("测试workers", 2)))

    teacher = 最新GRABCRTCED(
        SMCEAdapter(joints, frames_in, frames_out), LMMEAdapter(joints, frames_in, frames_out),
        frames_out, config["S1权重"], float(config.get("路由温度", 0.15)),
    ).to(device)
    payload = torch.load(config["条件教师检查点"], map_location="cpu", weights_only=False)
    teacher.load_state_dict(payload["model_state_dict"], strict=True); teacher.eval()
    for parameter in teacher.parameters(): parameter.requires_grad_(False)

    student_backbone = str(config.get("学生骨干", "LMME")).strip().upper()
    if student_backbone == "SMCE":
        student = SMCEAdapter(joints, frames_in, frames_out).to(device)
        student.load_state_dict(teacher.short.state_dict(), strict=True)
    elif student_backbone == "LMME":
        student = LMMEAdapter(joints, frames_in, frames_out).to(device)
        student.load_state_dict(teacher.long.state_dict(), strict=True)
    else:
        raise ValueError(f"不支持的学生骨干：{student_backbone}，可选 SMCE 或 LMME")
    optimizer = torch.optim.AdamW(student.parameters(), lr=float(config["学习率"]), weight_decay=float(config["权重衰减"]))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    checkpoint = output / "最后检查点.pt"; best_path = output / "最佳学生模型.pt"
    history_path = output / "训练指标.json"; manifest_path = output / "实验清单.json"
    history: list[dict] = []; best = float("inf"); bad = 0; start = 1
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        student.load_state_dict(state["model_state_dict"], strict=True); optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_scaler and state.get("scaler_state_dict"): scaler.load_state_dict(state["scaler_state_dict"])
        history = state.get("history", []); best = float(state["best_validation_mpjpe_mm"])
        bad = int(state["bad_epochs"]); start = int(state["epoch"]) + 1

    写JSON(manifest_path, {
        "状态": "训练中", "实验名称": config["实验名称"], "模型身份": "GRAB最新版独立学生",
        "数据集": "GRAB", "学生骨干": student_backbone,
        "训练受试者": "S2-S9", "验证受试者": "S1", "测试受试者": "S10",
        "测试集未参与训练": True, "条件教师": config["条件教师检查点"], "配置": config,
    })

    for epoch in range(start, int(config["epochs"]) + 1):
        student.train(); total = 0.0; samples = 0
        for batch_index, batch in enumerate(train_loader, 1):
            past = batch["past"].to(device, non_blocking=True); future = batch["future"].to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                teacher_prediction = teacher(past)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                prediction = student(past)
                loss = float(config["真实权重"]) * torch.linalg.vector_norm(prediction - future, dim=-1).mean()
                loss += float(config["教师权重"]) * torch.linalg.vector_norm(prediction - teacher_prediction, dim=-1).mean()
                loss += float(config["速度权重"]) * 公共.velocity_loss(prediction, future)
                loss += float(config["加速度权重"]) * 公共.acceleration_loss(prediction, future)
                loss += float(config["骨长权重"]) * 公共.bone_loss(prediction, past, bone_edges)
            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward(); nn.utils.clip_grad_norm_(student.parameters(), 1.0); optimizer.step()
            total += float(loss.detach()) * int(past.shape[0]); samples += int(past.shape[0])
            if batch_index == 1 or batch_index % 50 == 0:
                print(f"{config['实验名称']} epoch={epoch} batch={batch_index} loss={float(loss):.6f}", flush=True)
            if config.get("每轮最大batch") and batch_index >= int(config["每轮最大batch"]): break

        scheduler.step()
        metrics = 公共.evaluate_all(student, val_loader, lambda net, past: net(past), device, scale, bone_edges)
        score = float(metrics["mpjpe_avg_mm"]); improved = score < best
        best, bad = (score, 0) if improved else (best, bad + 1)
        history.append({"epoch": epoch, "train_loss": total / max(1, samples), "验证": metrics, "is_best": improved})
        state = {
            "epoch": epoch, "model_state_dict": student.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "history": history, "best_validation_mpjpe_mm": best, "bad_epochs": bad, "配置": config,
        }
        torch.save(state, checkpoint)
        if improved: torch.save(state, best_path)
        写JSON(history_path, history)
        print(json.dumps({"epoch": epoch, "S1验证MPJPE_mm": score, "best": best}, ensure_ascii=False), flush=True)
        if bad >= int(config["patience"]): break

    state = torch.load(best_path, map_location=device, weights_only=False); student.load_state_dict(state["model_state_dict"], strict=True)
    test = 公共.evaluate_all(student, test_loader, lambda net, past: net(past), device, scale, bone_edges)
    写JSON(result_path, {
        "状态": "完成", "数据集": "GRAB", "模型身份": "GRAB最新版独立学生", "测试样本数": len(test_set),
        "评测协议": "S2-S9训练；S1验证；S10冻结后测试；30 FPS；输入30帧；预测30帧；55关节",
        "指标": test, "最佳验证MPJPE_mm": best, "检查点": str(best_path),
    })
    写JSON(manifest_path, {
        "状态": "完成", "实验名称": config["实验名称"], "模型身份": "GRAB最新版独立学生",
        "数据集": "GRAB", "学生骨干": student_backbone,
        "训练受试者": "S2-S9", "验证受试者": "S1", "测试受试者": "S10",
        "测试集仅在模型冻结后评测一次": True, "最佳验证MPJPE_mm": best,
        "完成轮次": history[-1]["epoch"], "条件教师": config["条件教师检查点"], "配置": config,
    })


if __name__ == "__main__":
    main()
