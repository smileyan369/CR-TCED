"""Formal TCED variant trainer that safely resumes an interrupted run.

Only S1/S6/S7/S8/S9 and S11 are constructed here.  S5 remains exclusively
in the separate final-test entrypoint once this script writes a completed
manifest.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from torch import nn


HERE = Path(__file__).resolve().parent


def load_training_helpers():
    source = HERE / "fusion_helpers.py"
    spec = importlib.util.spec_from_file_location("strict_training_helpers", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load training helpers: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def select_prediction(outputs: dict, expert_mode: str) -> torch.Tensor:
    if expert_mode == "SMCE-only":
        return outputs["short"]
    if expert_mode == "LMME-only":
        return outputs["long"]
    if expert_mode == "双专家":
        return outputs["pred"]
    raise ValueError(f"未知专家模式: {expert_mode}")


@torch.inference_mode()
def validate_model(helpers, model, loader, device, expert_mode: str):
    model.eval()
    accumulated, sample_count = None, 0
    total_batches = len(loader)
    for batch_index, (history_input, future) in enumerate(loader, 1):
        history_input = history_input.to(device, non_blocking=True)
        future = future.to(device, non_blocking=True)
        outputs = model(history_input, return_branches=True)
        prediction = select_prediction(outputs, expert_mode)
        per_frame = helpers.per_frame_mpjpe_h36m(
            helpers.转真实(model, prediction),
            model._denorm_bctn(future),
            list(helpers.Config.JOINTS_USE),
        )
        accumulated = per_frame * history_input.size(0) if accumulated is None else accumulated + per_frame * history_input.size(0)
        sample_count += history_input.size(0)
        if batch_index == 1 or batch_index % 10 == 0 or batch_index == total_batches:
            print(
                f"{expert_mode} validation batch={batch_index}/{total_batches}",
                flush=True,
            )
    metrics = helpers.selected_metrics_from_per_frame(accumulated / sample_count)
    return {key: (value.tolist() if torch.is_tensor(value) else value) for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--配置", "--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.配置).read_text(encoding="utf-8"))
    if config["权重策略"] == "Oracle":
        raise RuntimeError("Oracle 仅用于 S11 验证上界，禁止训练或测试。")
    expert_mode = config.get("专家模式", "双专家")
    if expert_mode not in {"SMCE-only", "LMME-only", "双专家"}:
        raise ValueError(f"未知专家模式: {expert_mode}")

    helpers = load_training_helpers()
    output_dir = Path(config["保存目录"])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "实验清单.json"
    history_path = output_dir / "训练指标.json"
    best_path = output_dir / "最佳模型.pth"
    checkpoint_path = output_dir / "最后检查点.pth"

    # Do not alter a model after its one permitted S5 evaluation.
    if (output_dir / "S5最终测试结果.json").exists():
        raise RuntimeError("该实验已经完成 S5 最终测试，拒绝重新训练。")

    helpers.seed_everything(int(config["随机种子"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("AMP", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(config.get("AMP精度", "bf16")).lower() == "bf16" else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    data_args = argparse.Namespace(
        data_root=config["数据集目录"],
        batch_size=int(config["batch_size"]),
        eval_batch_size=int(config["验证batch_size"]),
        train_workers=int(config["训练workers"]),
        val_workers=int(config["验证workers"]),
        train_subjects=config.get("训练受试者") or list(helpers.Config.H36M_SUBJECTS_TRAIN),
        val_subjects=config.get("验证受试者") or list(helpers.Config.H36M_SUBJECTS_VAL),
    )
    data = helpers.TrainValData(data_args, output_dir)
    short_teacher = getattr(helpers, "加载教师")(
        "short", config["短期教师"], data.mean, data.std, device,
        config.get("教师短期统计"),
    )
    long_teacher = getattr(helpers, "加载教师")(
        "long", config["长期教师"], data.mean, data.std, device,
        config.get("教师长期统计"),
    )
    model_cls = getattr(helpers, "改造后TCED")
    model = model_cls(
        in_frames=helpers.Config.T_IN,
        out_frames=helpers.Config.T_OUT,
        joints=helpers.Config.N_JOINTS,
        coord_dim=helpers.Config.COORD_DIM,
        hcmlp_channels=helpers.Config.C,
        hcmlp_edges=helpers.Config.E_EDGES,
        hcmlp_layers=helpers.Config.AHMP_LAYERS,
        权重名称=config["权重策略"],
        s11权重路径=config.get("权重先验", config["S11权重"]),
    ).to(device)
    model.set_normalization_stats(data.mean, data.std)
    initialization = config.get("初始化检查点")
    if initialization and not checkpoint_path.exists():
        initialization_path = Path(initialization).resolve()
        initial_state = torch.load(initialization_path, map_location=device, weights_only=False)
        new_s11_prior = model.路由策略.s11短期先验.detach().clone()
        model.load_state_dict(initial_state["model_state_dict"], strict=True)
        model.路由策略.s11短期先验.copy_(new_s11_prior)
        short_initialization = config.get("初始化短期分支检查点")
        if short_initialization:
            short_state = torch.load(short_initialization, map_location=device, weights_only=False)["model_state_dict"]
            short_state = {
                key.removeprefix("branch."): value
                for key, value in short_state.items()
                if key.startswith("branch.")
            }
            model.short_branch.load_state_dict(short_state, strict=True)
        print(f"{config['实验名称']} 从既有 CR-TES 权重初始化：{initialization_path}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["学习率"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(helpers.Config.LR_STEP_SIZE),
        gamma=float(helpers.Config.LR_GAMMA),
    )

    history = load_json(history_path, [])
    best, bad_epochs, start_epoch = float("inf"), 0, 1
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if use_amp and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        best = float(checkpoint["best_val"])
        bad_epochs = int(checkpoint["bad_epochs"])
        start_epoch = int(checkpoint["epoch"]) + 1
        history = [entry for entry in history if int(entry["epoch"]) <= start_epoch - 1]
        print(f"{config['实验名称']} resumes from epoch {start_epoch} (best S11={best:.4f}).", flush=True)

    manifest = load_json(manifest_path, {})
    manifest.update({
        "状态": "训练中",
        "实验名称": config["实验名称"],
        "数据集": "Human3.6M",
        "训练受试者": list(config.get("训练受试者") or helpers.Config.H36M_SUBJECTS_TRAIN),
        "验证受试者": list(config.get("验证受试者") or helpers.Config.H36M_SUBJECTS_VAL),
        "测试受试者已加载": [],
        "权重策略": config["权重策略"],
        "专家模式": expert_mode,
        "专业化": config["专业化"],
        "配置": config,
        "初始化检查点": config.get("初始化检查点"),
        "恢复起始轮次": start_epoch,
    })
    helpers.atomic_json(manifest_path, manifest)

    if initialization and start_epoch == 1 and not history:
        initial_metrics = validate_model(helpers, model, data.val_loader, device, expert_mode)
        best = float(initial_metrics["overall"])
        history.append({
            "epoch": 0,
            "train_loss": None,
            "验证指标": initial_metrics,
            "+".join(config.get("验证受试者") or helpers.Config.H36M_SUBJECTS_VAL): initial_metrics,
            "is_best": True,
            "说明": "初始化模型，尚未执行本轮微调",
        })
        initial_checkpoint = {
            "epoch": 0,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "best_val": best,
            "bad_epochs": 0,
            "配置": config,
        }
        helpers.atomic_torch(checkpoint_path, initial_checkpoint)
        helpers.atomic_torch(best_path, initial_checkpoint)
        helpers.atomic_json(history_path, history)
        print(f"{config['实验名称']} 初始化模型 S11={best:.4f}，已作为 epoch 0 候选保存。", flush=True)

    time_weights = torch.linspace(0, 1, helpers.Config.T_OUT, device=device)
    short_weights = 1 - 0.8 * time_weights if config["专业化"]["SMCE"] else torch.ones_like(time_weights)
    long_weights = 0.2 + 0.8 * time_weights if config["专业化"]["LMME"] else torch.ones_like(time_weights)
    to_real = getattr(helpers, "转真实")
    weighted_mpjpe = getattr(helpers, "加权MPJPE")
    acceleration_loss = getattr(helpers, "加速度一致性损失")
    bone_loss = getattr(helpers, "骨长一致性损失")

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        model.train()
        total_loss, total_samples = 0.0, 0
        for batch_index, (history_input, future) in enumerate(data.train_loader, 1):
            history_input = history_input.to(device, non_blocking=True)
            future = future.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                with torch.inference_mode():
                    teacher_short = short_teacher(history_input)
                    teacher_long = long_teacher(history_input)
                outputs = model(history_input, return_branches=True)
                history_real = model._denorm_bctn(history_input)
                future_real = model._denorm_bctn(future)
                selected_prediction = select_prediction(outputs, expert_mode)
                pred_real = to_real(model, selected_prediction)
                student_short = to_real(model, outputs["short"])
                student_long = to_real(model, outputs["long"])
                with torch.no_grad():
                    teacher_to_real = getattr(helpers, "教师转真实", to_real)
                    teacher_short_real = teacher_to_real(short_teacher, teacher_short)
                    teacher_long_real = teacher_to_real(long_teacher, teacher_long)
                    teacher_weight, _ = model.路由策略.权重(
                        history_real, future_real, teacher_short_real, teacher_long_real
                    )
                    if expert_mode == "SMCE-only":
                        teacher_fused = teacher_short_real
                    elif expert_mode == "LMME-only":
                        teacher_fused = teacher_long_real
                    else:
                        teacher_fused = (
                            teacher_weight[:, None, :, None] * teacher_short_real
                            + (1 - teacher_weight[:, None, :, None]) * teacher_long_real
                        )
                loss = float(config["真实权重"]) * helpers.mpjpe(pred_real, future_real)
                loss = loss + float(config["教师权重"]) * helpers.mpjpe(pred_real, teacher_fused)
                if expert_mode == "SMCE-only":
                    branch_distillation = weighted_mpjpe(student_short, teacher_short_real, short_weights)
                elif expert_mode == "LMME-only":
                    branch_distillation = weighted_mpjpe(student_long, teacher_long_real, long_weights)
                else:
                    branch_distillation = (
                        weighted_mpjpe(student_short, teacher_short_real, short_weights)
                        + weighted_mpjpe(student_long, teacher_long_real, long_weights)
                    )
                loss = loss + float(config["分支权重"]) * branch_distillation
                loss = loss + float(config["速度权重"]) * helpers.velocity_loss(pred_real, future_real)
                loss = loss + float(config["加速度权重"]) * acceleration_loss(pred_real, future_real)
                loss = loss + float(config["骨长权重"]) * bone_loss(pred_real, history_real)
                if expert_mode == "双专家" and model.路由策略.需要路由训练:
                    true_risk = torch.stack((
                        torch.linalg.vector_norm(teacher_short_real - future_real, dim=1).mean(dim=2),
                        torch.linalg.vector_norm(teacher_long_real - future_real, dim=1).mean(dim=2),
                    ), dim=-1) * 1000
                    loss = loss + float(config["路由风险权重"]) * nn.functional.smooth_l1_loss(outputs["risk"], true_risk) * 1e-3
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * history_input.size(0)
            total_samples += history_input.size(0)
            if batch_index == 1 or batch_index % 50 == 0:
                print(f"{config['实验名称']} epoch={epoch} batch={batch_index}/{len(data.train_loader)} loss={loss.item():.6f}", flush=True)
            max_batches = config.get("每轮最大batch")
            if max_batches is not None and batch_index >= int(max_batches):
                print(f"{config['实验名称']} epoch={epoch} 达到每轮最大batch={max_batches}，提前进入验证。", flush=True)
                break

        scheduler.step()
        metrics = validate_model(helpers, model, data.val_loader, device, expert_mode)
        score = float(metrics["overall"])
        improved = score < best
        best, bad_epochs = (score, 0) if improved else (best, bad_epochs + 1)
        entry = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, total_samples),
            "验证指标": metrics,
            "+".join(config.get("验证受试者") or helpers.Config.H36M_SUBJECTS_VAL): metrics,
            "is_best": improved,
        }
        history.append(entry)
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "best_val": best,
            "bad_epochs": bad_epochs,
            "配置": config,
        }
        helpers.atomic_torch(checkpoint_path, state)
        if improved:
            helpers.atomic_torch(best_path, state)
        helpers.atomic_json(history_path, history)
        print(f"{config['实验名称']} epoch={epoch} train={entry['train_loss']:.6f} 验证={score:.4f} best={best:.4f}", flush=True)
        if bad_epochs >= int(config["patience"]):
            break

    manifest.update({"状态": "完成", "最佳S11": best, "完成轮次": history[-1]["epoch"]})
    helpers.atomic_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
