"""在 GRAB 上训练与当前 Human3.6M 版本同步的 CR-TES 条件教师。"""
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
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def 固定随机性(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def 模型状态(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return payload
    return payload.get("model_state_dict", payload.get("state_dict", payload))


def 加载旧长期分支(model: 最新GRABCRTCED, path: str | Path | None) -> int:
    if not path or not Path(path).is_file():
        return 0
    state = 模型状态(path)
    branch = {key.removeprefix("long."): value for key, value in state.items() if key.startswith("long.")}
    if not branch:
        return 0
    model.long.load_state_dict(branch, strict=True)
    return len(branch)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--配置", "--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.配置).read_text(encoding="utf-8"))
    output = Path(config["保存目录"]); output.mkdir(parents=True, exist_ok=True)
    if (output / "实验清单.json").is_file():
        try:
            if json.loads((output / "实验清单.json").read_text(encoding="utf-8")).get("状态") == "完成":
                print("检测到已完成的最新版 GRAB 教师，跳过训练。", flush=True); return
        except json.JSONDecodeError:
            pass

    固定随机性(int(config["随机种子"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("AMP", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.get("AMP精度", "bf16") == "bf16" else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    data_path = Path(config["数据路径"])
    metadata = read_dataset_metadata(data_path)
    bone_edges = torch.as_tensor(metadata["bone_edges"], device=device, dtype=torch.long)
    scale = 1000.0 if str(metadata["unit"]).lower() in {"m", "meter", "meters"} else 1.0
    frames_in, frames_out, joints = int(config["输入帧"]), int(config["预测帧"]), int(config["关节数"])
    train_set = GrabWindowDataset(data_path, "train", frames_in, frames_out, int(config["训练步长"]), joints)
    val_set = GrabWindowDataset(data_path, "val", frames_in, frames_out, int(config["验证步长"]), joints)
    workers = int(config["workers"])
    train_loader = make_loader(train_set, int(config["batch_size"]), True, workers)
    val_loader = make_loader(val_set, int(config["验证batch_size"]), False, int(config.get("验证workers", workers)))

    fixed_short = SMCEAdapter(joints, frames_in, frames_out).to(device)
    fixed_long = LMMEAdapter(joints, frames_in, frames_out).to(device)
    fixed_short.load_state_dict(模型状态(config["短期教师"]), strict=True)
    fixed_long.load_state_dict(模型状态(config["长期教师"]), strict=True)
    for teacher in (fixed_short, fixed_long):
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

    model = 最新GRABCRTCED(
        SMCEAdapter(joints, frames_in, frames_out),
        LMMEAdapter(joints, frames_in, frames_out),
        frames_out, config["S1权重"], float(config.get("路由温度", 0.15)),
    ).to(device)
    model.long.load_state_dict(fixed_long.state_dict(), strict=True)
    loaded_long = 加载旧长期分支(model, config.get("初始化检查点"))
    # 与 Human3.6M 最新版一致：旧模型只提供长期分支热启动，短期分支由当前 S1 选定专家替换。
    model.short.load_state_dict(fixed_short.state_dict(), strict=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["学习率"]), weight_decay=float(config["权重衰减"]))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    checkpoint = output / "最后检查点.pt"; best_path = output / "最佳模型.pt"
    history_path = output / "训练指标.json"; manifest_path = output / "实验清单.json"
    history: list[dict] = []; best = float("inf"); bad = 0; start = 1
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_scaler and state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
        history = state.get("history", []); best = float(state["best_validation_mpjpe_mm"])
        bad = int(state["bad_epochs"]); start = int(state["epoch"]) + 1
        print(f"从 epoch {start} 恢复，当前最佳 S1={best:.4f} mm", flush=True)

    def 验证() -> dict:
        return 公共.evaluate_all(model, val_loader, lambda net, past: net(past), device, scale, bone_edges)

    if start == 1 and not history:
        initial = 验证(); best = float(initial["mpjpe_avg_mm"])
        history.append({"epoch": 0, "train_loss": None, "验证": initial, "is_best": True})
        initial_state = {
            "epoch": 0, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "history": history, "best_validation_mpjpe_mm": best, "bad_epochs": 0, "配置": config,
        }
        torch.save(initial_state, checkpoint); torch.save(initial_state, best_path); 写JSON(history_path, history)
        print(f"初始化 S1={best:.4f} mm，已保存为 epoch 0 候选。", flush=True)

    写JSON(manifest_path, {
        "状态": "训练中", "实验名称": config["实验名称"], "数据集": "GRAB",
        "训练受试者": "S2-S9", "验证受试者": "S1", "测试受试者": "S10",
        "测试集未参与训练": True, "复用GRAB长期教师": True,
        "初始化旧长期分支参数项": loaded_long, "配置": config,
    })
    t = torch.linspace(0.0, 1.0, frames_out, device=device)
    short_time = 1.0 - 0.8 * t; long_time = 0.2 + 0.8 * t

    for epoch in range(start, int(config["epochs"]) + 1):
        model.train(); total = 0.0; samples = 0
        for batch_index, batch in enumerate(train_loader, 1):
            past = batch["past"].to(device, non_blocking=True)
            future = batch["future"].to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                target_short = fixed_short(past); target_long = fixed_long(past)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = model(past, return_branches=True)
                route_weight = outputs["short_weight"].detach()[:, :, None, None]
                teacher_target = route_weight * target_short + (1.0 - route_weight) * target_long
                loss = float(config["真实权重"]) * torch.linalg.vector_norm(outputs["pred"] - future, dim=-1).mean()
                loss += float(config["教师权重"]) * torch.linalg.vector_norm(outputs["pred"] - teacher_target, dim=-1).mean()
                loss += float(config["分支权重"]) * (
                    公共.weighted_mpjpe(outputs["short"], target_short, short_time)
                    + 公共.weighted_mpjpe(outputs["long"], target_long, long_time)
                )
                loss += float(config["速度权重"]) * 公共.velocity_loss(outputs["pred"], future)
                loss += float(config["加速度权重"]) * 公共.acceleration_loss(outputs["pred"], future)
                loss += float(config["骨长权重"]) * 公共.bone_loss(outputs["pred"], past, bone_edges)
                true_risk = torch.stack((
                    torch.linalg.vector_norm(target_short - future, dim=-1).mean(dim=2),
                    torch.linalg.vector_norm(target_long - future, dim=-1).mean(dim=2),
                ), dim=-1) * scale
                loss += float(config["路由风险权重"]) * nn.functional.smooth_l1_loss(outputs["risk"], true_risk) * 1e-3
            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update()
            else:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += float(loss.detach()) * int(past.shape[0]); samples += int(past.shape[0])
            if batch_index == 1 or batch_index % 50 == 0:
                print(
                    f"{config['实验名称']} epoch={epoch} batch={batch_index} "
                    f"loss={float(loss.detach()):.6f}",
                    flush=True,
                )
            if config.get("每轮最大batch") and batch_index >= int(config["每轮最大batch"]):
                break

        scheduler.step(); metrics = 验证(); score = float(metrics["mpjpe_avg_mm"]); improved = score < best
        best, bad = (score, 0) if improved else (best, bad + 1)
        history.append({"epoch": epoch, "train_loss": total / max(1, samples), "验证": metrics, "is_best": improved})
        state = {
            "epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "history": history, "best_validation_mpjpe_mm": best, "bad_epochs": bad, "配置": config,
        }
        torch.save(state, checkpoint)
        if improved: torch.save(state, best_path)
        写JSON(history_path, history)
        print(json.dumps({"epoch": epoch, "S1验证MPJPE_mm": score, "best": best}, ensure_ascii=False), flush=True)
        if bad >= int(config["patience"]): break

    写JSON(manifest_path, {
        "状态": "完成", "实验名称": config["实验名称"], "数据集": "GRAB",
        "训练受试者": "S2-S9", "验证受试者": "S1", "测试受试者": "S10",
        "测试集未参与训练": True, "复用GRAB长期教师": True,
        "最佳验证MPJPE_mm": best, "完成轮次": history[-1]["epoch"], "配置": config,
    })


if __name__ == "__main__":
    main()
