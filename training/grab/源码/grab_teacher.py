"""GRAB 版最新 CR-TES：8维运动状态、4维时间编码和 S1 逐时刻先验。"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch import nn


def 读取S1先验(路径: str | Path, 帧数: int) -> torch.Tensor:
    values: list[float] = []
    with Path(路径).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            values.append(float(row["SMCE权重"]))
    if len(values) != int(帧数):
        raise ValueError(f"S1先验应有{帧数}帧，实际为{len(values)}帧")
    return torch.tensor(values, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)


class 条件风险路由器(nn.Module):
    def __init__(self, 帧数: int, 隐层维度: int = 64):
        super().__init__()
        self.帧数 = int(帧数)
        self.运动编码 = nn.Sequential(
            nn.Linear(8, 隐层维度), nn.ReLU(inplace=True),
            nn.Linear(隐层维度, 隐层维度), nn.ReLU(inplace=True),
        )
        self.时间编码 = nn.Sequential(nn.Linear(4, 隐层维度), nn.ReLU(inplace=True))
        self.风险头 = nn.Sequential(
            nn.Linear(隐层维度 * 2, 隐层维度), nn.ReLU(inplace=True),
            nn.Linear(隐层维度, 2), nn.Softplus(),
        )

    @staticmethod
    def 运动特征(历史: torch.Tensor) -> torch.Tensor:
        # 历史形状：(B,T,J,3)，单位为米。
        velocity = 历史[:, 1:] - 历史[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        accel = torch.linalg.vector_norm(acceleration, dim=-1)
        last_speed = speed[:, -1]
        return torch.stack((
            speed.mean(dim=(1, 2)), speed.std(dim=(1, 2)),
            speed.amax(dim=(1, 2)), last_speed.mean(dim=1),
            accel.mean(dim=(1, 2)), accel.std(dim=(1, 2)),
            accel.amax(dim=(1, 2)),
            torch.linalg.vector_norm(velocity.mean(dim=(1, 2)), dim=-1),
        ), dim=1)

    def forward(self, 历史: torch.Tensor) -> torch.Tensor:
        batch = 历史.shape[0]
        motion = self.运动编码(self.运动特征(历史)).unsqueeze(1).expand(-1, self.帧数, -1)
        t = torch.linspace(0.0, 1.0, self.帧数, device=历史.device, dtype=历史.dtype)
        time = torch.stack((t, t.square(), torch.sin(torch.pi * t), torch.cos(torch.pi * t)), dim=1)
        time = self.时间编码(time).unsqueeze(0).expand(batch, -1, -1)
        return self.风险头(torch.cat((motion, time), dim=-1))


class 最新GRABCRTCED(nn.Module):
    def __init__(self, 短期模型: nn.Module, 长期模型: nn.Module, 预测帧: int,
                 S1先验路径: str | Path, 温度: float = 0.15):
        super().__init__()
        self.short = 短期模型
        self.long = 长期模型
        self.router = 条件风险路由器(预测帧)
        self.温度 = float(温度)
        self.register_buffer("S1短期先验", 读取S1先验(S1先验路径, 预测帧))

    def forward(self, 历史: torch.Tensor, return_branches: bool = False):
        short = self.short(历史)
        long = self.long(历史)
        risk = self.router(历史)
        prior = torch.logit(self.S1短期先验).view(1, -1)
        logits = torch.stack((-risk[:, :, 0], -risk[:, :, 1]), dim=-1) * self.温度
        logits[:, :, 0] = logits[:, :, 0] + prior
        logits[:, :, 1] = logits[:, :, 1] - prior
        short_weight = torch.softmax(logits, dim=-1)[:, :, 0]
        pred = short_weight[:, :, None, None] * short + (1.0 - short_weight[:, :, None, None]) * long
        if return_branches:
            return {"pred": pred, "short": short, "long": long, "risk": risk, "short_weight": short_weight}
        return pred

