"""Train the revised CR-TCED on BEHAVE or GRAB without test-set leakage."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConditionalRiskRouter(nn.Module):
    """Predict per-sample, per-horizon teacher risks from observed motion only."""
    def __init__(self, horizons: int):
        super().__init__()
        self.horizons = int(horizons)
        self.network = nn.Sequential(
            nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        velocity = history[:, 1:] - history[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        accel = torch.linalg.vector_norm(acceleration, dim=-1)
        displacement = torch.linalg.vector_norm(history[:, -1] - history[:, 0], dim=-1)
        base = torch.stack((
            speed.mean(dim=(1, 2)), speed.std(dim=(1, 2)),
            accel.mean(dim=(1, 2)), accel.std(dim=(1, 2)),
            displacement.mean(dim=1), displacement.std(dim=1),
        ), dim=-1)
        time = torch.linspace(0.0, 1.0, self.horizons, device=history.device, dtype=history.dtype)
        features = base[:, None, :].expand(-1, self.horizons, -1).clone()
        features[:, :, -1] = features[:, :, -1] + time[None, :]
        return self.network(features)


class CRTCED(nn.Module):
    def __init__(self, short, long, joints: int, input_frames: int, output_frames: int):
        super().__init__()
        self.short, self.long = short, long
        self.router = ConditionalRiskRouter(output_frames)
        self.joints = int(joints)
        self.input_frames = int(input_frames)
        self.output_frames = int(output_frames)

    def forward(self, history: torch.Tensor, return_branches: bool = False):
        short = self.short(history); long = self.long(history)
        risk = self.router(history)
        short_weight = torch.softmax(-risk, dim=-1)[..., 0].unsqueeze(-1).unsqueeze(-1)
        prediction = short_weight * short + (1.0 - short_weight) * long
        if return_branches:
            return {"pred": prediction, "short": short, "long": long, "risk": risk, "short_weight": short_weight}
        return prediction


def select_prediction(outputs: dict, expert_mode: str) -> torch.Tensor:
    if expert_mode == "SMCE-only":
        return outputs["short"]
    if expert_mode == "LMME-only":
        return outputs["long"]
    if expert_mode == "双专家":
        return outputs["pred"]
    raise ValueError(f"未知专家模式: {expert_mode}")


def temporal_weight(frames: int, short: bool, specialized: bool, device) -> torch.Tensor:
    if not specialized:
        return torch.ones(frames, device=device)
    t = torch.linspace(0.0, 1.0, frames, device=device)
    return 1.0 - 0.8 * t if short else 0.2 + 0.8 * t


def weighted_mpjpe(prediction: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    error = torch.linalg.vector_norm(prediction - target, dim=-1).mean(dim=2)
    return (error * weights[None, :]).sum() / (weights.sum() * prediction.shape[0]).clamp_min(1e-8)


def velocity_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm((prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1]), dim=-1).mean()


def acceleration_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(
        (prediction[:, 2:] - 2 * prediction[:, 1:-1] + prediction[:, :-2])
        - (target[:, 2:] - 2 * target[:, 1:-1] + target[:, :-2]), dim=-1,
    ).mean()


def bone_loss(prediction: torch.Tensor, history: torch.Tensor, bone_edges: torch.Tensor) -> torch.Tensor:
    parent, child = bone_edges[:, 0], bone_edges[:, 1]
    predicted_lengths = torch.linalg.vector_norm(prediction[:, :, child] - prediction[:, :, parent], dim=-1)
    reference_lengths = torch.linalg.vector_norm(history[:, -1:, child] - history[:, -1:, parent], dim=-1)
    return (predicted_lengths - reference_lengths).abs().mean()


def dynamic_metrics(prediction: torch.Tensor, target: torch.Tensor, bone_edges: torch.Tensor, scale: float) -> dict[str, torch.Tensor]:
    parent, child = bone_edges[:, 0], bone_edges[:, 1]
    velocity = prediction[:, 1:] - prediction[:, :-1] - (target[:, 1:] - target[:, :-1])
    acceleration = (prediction[:, 2:] - 2 * prediction[:, 1:-1] + prediction[:, :-2]) - (target[:, 2:] - 2 * target[:, 1:-1] + target[:, :-2])
    pred_lengths = torch.linalg.vector_norm(prediction[:, :, child] - prediction[:, :, parent], dim=-1)
    target_lengths = torch.linalg.vector_norm(target[:, :, child] - target[:, :, parent], dim=-1)
    return {
        "MPJVE_mm": torch.linalg.vector_norm(velocity, dim=-1).mean() * scale,
        "加速度误差_mm": torch.linalg.vector_norm(acceleration, dim=-1).mean() * scale,
        "骨长误差_mm": (pred_lengths - target_lengths).abs().mean() * scale,
    }


def evaluate_all(model, loader, predict_fn, device: torch.device, scale: float, bone_edges: torch.Tensor) -> dict:
    model.eval(); frame_sum = None; total = 0
    dynamic_sum = {"MPJVE_mm": 0.0, "加速度误差_mm": 0.0, "骨长误差_mm": 0.0}
    per_action: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for batch in loader:
            past = batch["past"].to(device, non_blocking=True); future = batch["future"].to(device, non_blocking=True)
            prediction = predict_fn(model, past)
            frame = torch.linalg.vector_norm(prediction - future, dim=-1).mean(dim=(0, 2)) * scale
            count = int(past.shape[0]); frame_sum = frame * count if frame_sum is None else frame_sum + frame * count; total += count
            values = dynamic_metrics(prediction, future, bone_edges, scale)
            for key, value in values.items(): dynamic_sum[key] += float(value) * count
            sample_mpjpe = torch.linalg.vector_norm(prediction - future, dim=-1).mean(dim=(1, 2)) * scale
            for action, value in zip(batch["action"], sample_mpjpe.detach().cpu().tolist()):
                row = per_action.setdefault(str(action), {"samples": 0, "mpjpe_avg_mm_sum": 0.0})
                row["samples"] += 1; row["mpjpe_avg_mm_sum"] += float(value)
    if not total: raise RuntimeError("Evaluation loader produced no samples")
    per_frame = (frame_sum / total).detach().cpu().tolist()
    return {
        "mpjpe_per_frame_mm": per_frame,
        "mpjpe_avg_mm": float(sum(per_frame) / len(per_frame)),
        "MPJVE_mm": dynamic_sum["MPJVE_mm"] / total,
        "加速度误差_mm": dynamic_sum["加速度误差_mm"] / total,
        "骨长误差_mm": dynamic_sum["骨长误差_mm"] / total,
        "per_action": [{"action": name, "samples": row["samples"], "mpjpe_avg_mm": row["mpjpe_avg_mm_sum"] / row["samples"]} for name, row in sorted(per_action.items())],
    }


def load_dataset_tools(config: dict):
    source_root = Path(config["源码目录"])
    sys.path.insert(0, str(source_root / "common"))
    if config["数据集"] == "BEHAVE":
        from behave_data import BehaveWindowDataset as Dataset, read_dataset_metadata
    elif config["数据集"] == "GRAB":
        from grab_data import GrabWindowDataset as Dataset, read_dataset_metadata
    else:
        raise ValueError(f"Unsupported dataset: {config['数据集']}")
    from engine import evaluate, make_loader
    from model_adapters import LMMEAdapter, SMCEAdapter
    return Dataset, read_dataset_metadata, evaluate, make_loader, SMCEAdapter, LMMEAdapter


def checkpoint_state(model, optimizer, scheduler, epoch, best, bad_epochs, history, config):
    return {
        "epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_validation_mpjpe_mm": best, "bad_epochs": bad_epochs, "history": history, "配置": config,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--配置", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.配置).read_text(encoding="utf-8"))
    expert_mode = config.get("专家模式", "双专家")
    if expert_mode not in {"SMCE-only", "LMME-only", "双专家"}:
        raise ValueError(f"未知专家模式: {expert_mode}")
    data_path = Path(config["数据路径"])
    if not data_path.is_file():
        raise FileNotFoundError(f"缺少正式处理数据，拒绝用烟雾测试数据替代：{data_path}")
    output = Path(config["保存目录"]); output.mkdir(parents=True, exist_ok=True)
    if (output / "测试结果.json").exists():
        print("Test result already exists; refusing to retrain a frozen experiment.", flush=True)
        return

    seed_everything(int(config["随机种子"]))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    Dataset, read_metadata, evaluate, make_loader, SMCEAdapter, LMMEAdapter = load_dataset_tools(config)
    metadata = read_metadata(str(data_path))
    bone_edges = torch.as_tensor(metadata["bone_edges"], device=device, dtype=torch.long)
    if bone_edges.ndim != 2 or bone_edges.shape[1] != 2 or bone_edges.numel() == 0:
        raise ValueError("Invalid verified bone_edges in processed dataset")
    frames_in, frames_out, joints = int(config["输入帧"]), int(config["预测帧"]), int(config["关节数"])
    train = Dataset(str(data_path), "train", frames_in, frames_out, int(config["训练步长"]), joints)
    validation = Dataset(str(data_path), "val", frames_in, frames_out, int(config["验证步长"]), joints)
    test = Dataset(str(data_path), "test", frames_in, frames_out, int(config["测试步长"]), joints)
    workers = int(config["workers"])
    train_loader = make_loader(train, int(config["batch_size"]), True, workers)
    validation_loader = make_loader(validation, int(config["验证batch_size"]), False, workers)
    test_loader = make_loader(test, int(config["验证batch_size"]), False, workers)

    teacher_short = SMCEAdapter(joints, frames_in, frames_out).to(device)
    teacher_long = LMMEAdapter(joints, frames_in, frames_out).to(device)
    for teacher, path in ((teacher_short, config["短期教师"]), (teacher_long, config["长期教师"])):
        state = torch.load(path, map_location="cpu", weights_only=False)
        teacher.load_state_dict(state.get("model_state_dict", state), strict=True)
        teacher.eval()
        for parameter in teacher.parameters(): parameter.requires_grad_(False)
    # 教师只产生蒸馏目标。学生必须是独立、可训练的双分支，否则 single-expert
    # 消融会退化为直接测试冻结教师，且损失没有可反向传播的参数。
    student_short = SMCEAdapter(joints, frames_in, frames_out).to(device)
    student_long = LMMEAdapter(joints, frames_in, frames_out).to(device)
    model = CRTCED(student_short, student_long, joints, frames_in, frames_out).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["学习率"]), weight_decay=float(config["权重衰减"]))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    checkpoint_path, best_path = output / "最后检查点.pt", output / "最佳模型.pt"
    history, best, bad_epochs, start = [], float("inf"), 0, 1
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True); optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        history = state.get("history", []); best = float(state["best_validation_mpjpe_mm"]); bad_epochs = int(state["bad_epochs"]); start = int(state["epoch"]) + 1

    manifest_path = output / "实验清单.json"
    manifest = {"状态": "训练中", "实验名称": config["实验名称"], "专家模式": expert_mode, "数据集": config["数据集"], "数据路径": str(data_path), "测试集未参与训练": True, "配置": config}
    write_json(manifest_path, manifest)
    unit = str(metadata["unit"]).lower()
    scale = 1000.0 if unit in {"m", "meter", "meters"} else 1.0
    short_weights = temporal_weight(frames_out, True, bool(config["专业化"]["SMCE"]), device)
    long_weights = temporal_weight(frames_out, False, bool(config["专业化"]["LMME"]), device)

    for epoch in range(start, int(config["epochs"]) + 1):
        model.train(); total, count = 0.0, 0
        for batch in train_loader:
            history_input = batch["past"].to(device, non_blocking=True); future = batch["future"].to(device, non_blocking=True)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                teacher_short_prediction = teacher_short(history_input)
                teacher_long_prediction = teacher_long(history_input)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(history_input, return_branches=True)
                selected = select_prediction(outputs, expert_mode)
            true_risk = torch.stack((
                torch.linalg.vector_norm(teacher_short_prediction - future, dim=-1).mean(dim=2),
                torch.linalg.vector_norm(teacher_long_prediction - future, dim=-1).mean(dim=2),
            ), dim=-1) * scale
            teacher_weight = torch.softmax(-true_risk, dim=-1)[..., 0].unsqueeze(-1).unsqueeze(-1)
            if expert_mode == "SMCE-only":
                teacher_target = teacher_short_prediction
                branch_distillation = weighted_mpjpe(outputs["short"], teacher_short_prediction, short_weights)
            elif expert_mode == "LMME-only":
                teacher_target = teacher_long_prediction
                branch_distillation = weighted_mpjpe(outputs["long"], teacher_long_prediction, long_weights)
            else:
                teacher_target = teacher_weight * teacher_short_prediction + (1 - teacher_weight) * teacher_long_prediction
                branch_distillation = weighted_mpjpe(outputs["short"], teacher_short_prediction, short_weights) + weighted_mpjpe(outputs["long"], teacher_long_prediction, long_weights)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = float(config.get("真实权重", 0.5)) * torch.linalg.vector_norm(selected - future, dim=-1).mean()
                loss = loss + float(config.get("教师权重", 1.0)) * torch.linalg.vector_norm(selected - teacher_target, dim=-1).mean()
                loss = loss + float(config.get("分支权重", 0.5)) * branch_distillation
                loss = loss + float(config.get("速度权重", 0.01)) * velocity_loss(selected, future)
                loss = loss + float(config.get("加速度权重", 0.02)) * acceleration_loss(selected, future)
                loss = loss + float(config.get("骨长权重", 0.02)) * bone_loss(selected, history_input, bone_edges)
                if expert_mode == "双专家":
                    loss = loss + float(config.get("路由风险权重", 0.05)) * nn.functional.smooth_l1_loss(outputs["risk"], true_risk) * 1e-3
            optimizer.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update()
            total += float(loss.detach()) * history_input.shape[0]; count += history_input.shape[0]
        validation_metrics = evaluate(model, validation_loader, lambda net, past: select_prediction(net(past, return_branches=True), expert_mode), device, scale)
        score = float(validation_metrics["mpjpe_avg_mm"]); improved = score < best
        best, bad_epochs = (score, 0) if improved else (best, bad_epochs + 1)
        row = {"epoch": epoch, "train_loss": total / max(1, count), "验证": validation_metrics, "is_best": improved}; history.append(row)
        state = checkpoint_state(model, optimizer, scheduler, epoch, best, bad_epochs, history, config)
        torch.save(state, checkpoint_path)
        if improved: torch.save(state, best_path)
        write_json(output / "训练指标.json", history)
        print(json.dumps({"实验": config["实验名称"], "epoch": epoch, "验证MPJPE_mm": score, "best": best}, ensure_ascii=False), flush=True)
        scheduler.step()
        if bad_epochs >= int(config["patience"]): break

    state = torch.load(best_path, map_location=device, weights_only=False); model.load_state_dict(state["model_state_dict"], strict=True)
    manifest.update({"状态": "训练完成", "最佳验证MPJPE_mm": best, "完成轮次": history[-1]["epoch"]}); write_json(manifest_path, manifest)
    test_metrics = evaluate_all(model, test_loader, lambda net, past: select_prediction(net(past, return_branches=True), expert_mode), device, scale, bone_edges)
    write_json(output / "测试结果.json", {"状态": "完成", "数据集": config["数据集"], "指标": test_metrics, "最佳验证MPJPE_mm": best})
    manifest["状态"] = "完成"; manifest["测试集仅在模型冻结后评测一次"] = True; write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
