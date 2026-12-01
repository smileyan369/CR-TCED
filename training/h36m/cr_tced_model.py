"""二改 CR-TCED 母模型。

该文件只复用原 TCED 的 SMCE 与 LMME 网络定义；所有新的路由和结构约束
都集中在这里。权重对比和专业化消融通过配置调用它，因此基础模型更新时只需
维护这一处。
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn


from hybrid_model import HybridSiMLPeHCMLP  # noqa: E402


# 与原 TCED 骨架可视化保持完全相同的 22 关节点连接，不另行猜测关节拓扑。
骨架边 = (
    (0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7),
    (8, 9), (9, 10), (10, 11), (8, 0), (8, 4),
    (9, 12), (12, 13), (13, 14), (14, 15), (15, 16),
    (9, 17), (17, 18), (18, 19), (19, 20), (20, 21),
)


def 读取S11全局先验(csv路径: Optional[str], 帧数: int) -> torch.Tensor:
    """读取严格 S11 导出的 V-TES 权重；文件缺失时退化为线性先验。"""
    权重 = []
    if csv路径 and Path(csv路径).is_file():
        with Path(csv路径).open("r", encoding="utf-8-sig", newline="") as 文件:
            for 行 in csv.DictReader(文件):
                键 = "std_diff_sigmoid_alpha3_smce_weight"
                if 键 in 行:
                    权重.append(float(行[键]))
    if not 权重:
        权重 = torch.linspace(1.0, 0.0, 帧数).tolist()
    张量 = torch.tensor(权重, dtype=torch.float32)
    if 张量.numel() != 帧数:
        张量 = nn.functional.interpolate(
            张量.view(1, 1, -1), size=帧数, mode="linear", align_corners=True
        ).view(-1)
    return 张量.clamp(1e-4, 1.0 - 1e-4)


class 条件风险路由器(nn.Module):
    """从历史运动状态与预测时刻估计 SMCE/LMME 的条件 MPJPE 风险（mm）。"""

    def __init__(self, 帧数: int, 隐层维度: int = 64):
        super().__init__()
        self.帧数 = int(帧数)
        self.运动编码 = nn.Sequential(
            nn.Linear(8, 隐层维度), nn.ReLU(inplace=True),
            nn.Linear(隐层维度, 隐层维度), nn.ReLU(inplace=True),
        )
        self.时间编码 = nn.Sequential(
            nn.Linear(4, 隐层维度), nn.ReLU(inplace=True),
        )
        self.风险头 = nn.Sequential(
            nn.Linear(隐层维度 * 2, 隐层维度), nn.ReLU(inplace=True),
            nn.Linear(隐层维度, 2), nn.Softplus(),
        )

    @staticmethod
    def _运动特征(历史真实: torch.Tensor) -> torch.Tensor:
        # (B, 3, T, J) -> 每个样本的速度/加速度能量与运动幅度统计。
        速度 = 历史真实[:, :, 1:, :] - 历史真实[:, :, :-1, :]
        加速度 = 速度[:, :, 1:, :] - 速度[:, :, :-1, :]
        速度范数 = torch.linalg.vector_norm(速度, dim=1)
        加速度范数 = torch.linalg.vector_norm(加速度, dim=1)
        末帧速度 = 速度范数[:, -1]
        特征 = torch.stack((
            速度范数.mean(dim=(1, 2)), 速度范数.std(dim=(1, 2)),
            速度范数.amax(dim=(1, 2)), 末帧速度.mean(dim=1),
            加速度范数.mean(dim=(1, 2)), 加速度范数.std(dim=(1, 2)),
            加速度范数.amax(dim=(1, 2)),
            torch.linalg.vector_norm(速度.mean(dim=(2, 3)), dim=1),
        ), dim=1)
        return 特征

    def forward(self, 历史真实: torch.Tensor) -> torch.Tensor:
        批量 = 历史真实.size(0)
        运动 = self.运动编码(self._运动特征(历史真实)).unsqueeze(1).expand(-1, self.帧数, -1)
        t = torch.linspace(0.0, 1.0, self.帧数, device=历史真实.device, dtype=历史真实.dtype)
        时间 = torch.stack((t, t.square(), torch.sin(torch.pi * t), torch.cos(torch.pi * t)), dim=1)
        时间 = self.时间编码(时间).unsqueeze(0).expand(批量, -1, -1)
        # 输出采用毫米量纲，便于与教师逐帧 MPJPE 直接回归。
        return self.风险头(torch.cat((运动, 时间), dim=-1))


class 权重策略(nn.Module):
    """统一实现六种权重方案；Oracle 只允许验证上限分析，禁止 S5 测试。"""

    动态策略 = {"硬风险选择", "CR-TES"}

    def __init__(self, 名称: str, 帧数: int, s11权重路径: Optional[str] = None, 温度: float = 0.15):
        super().__init__()
        合法 = {"均匀", "线性", "原始V-TES", "硬风险选择", "CR-TES", "Oracle"}
        if 名称 not in 合法:
            raise ValueError(f"未知权重策略: {名称}")
        self.名称 = 名称
        self.帧数 = int(帧数)
        self.温度 = float(温度)
        self.路由器 = 条件风险路由器(帧数)
        self.register_buffer("s11短期先验", 读取S11全局先验(s11权重路径, 帧数))
        self.register_buffer("线性短期权重", torch.linspace(1.0, 0.0, 帧数))

    @property
    def 需要路由训练(self) -> bool:
        return self.名称 in self.动态策略

    def 权重(self, 历史真实: torch.Tensor, 真实未来: Optional[torch.Tensor] = None,
           短期预测: Optional[torch.Tensor] = None, 长期预测: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = 历史真实.size(0)
        if self.名称 == "均匀":
            return 历史真实.new_full((B, self.帧数), 0.5), None
        if self.名称 == "线性":
            return self.线性短期权重.view(1, -1).expand(B, -1), None
        if self.名称 == "原始V-TES":
            return self.s11短期先验.view(1, -1).expand(B, -1), None
        if self.名称 == "Oracle":
            if 真实未来 is None or 短期预测 is None or 长期预测 is None:
                raise RuntimeError("Oracle 只可在有真实未来标签的验证上限分析中使用。")
            短期误差 = torch.linalg.vector_norm(短期预测 - 真实未来, dim=1).mean(dim=2)
            长期误差 = torch.linalg.vector_norm(长期预测 - 真实未来, dim=1).mean(dim=2)
            return (短期误差 <= 长期误差).to(历史真实.dtype), torch.stack((短期误差, 长期误差), dim=-1) * 1000.0
        风险 = self.路由器(历史真实)
        if self.名称 == "硬风险选择":
            return (风险[:, :, 0] <= 风险[:, :, 1]).to(历史真实.dtype), 风险
        先验logit = torch.logit(self.s11短期先验).view(1, self.帧数, 1)
        logit = torch.stack((-风险[:, :, 0], -风险[:, :, 1]), dim=-1) * self.温度
        logit[:, :, 0] = logit[:, :, 0] + 先验logit[:, :, 0]
        logit[:, :, 1] = logit[:, :, 1] - 先验logit[:, :, 0]
        return torch.softmax(logit, dim=-1)[:, :, 0], 风险


class 改造后TCED(HybridSiMLPeHCMLP):
    """原 TCED 学生加上 CR-TES 融合。SMCE/LMME 主干保持原实现。"""

    def __init__(self, *args, 权重名称: str, s11权重路径: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.路由策略 = 权重策略(权重名称, self.short_branch.out_frames, s11权重路径)

    def forward(self, 历史: torch.Tensor, return_branches: bool = False):
        短期输入真实 = self._denorm_bctn(历史)
        短期预测真实 = self.short_branch(短期输入真实)
        短期预测 = self._norm_btdn(短期预测真实)
        长期预测 = self.long_branch(历史)
        短期权重, 风险 = self.路由策略.权重(短期输入真实)
        权重 = 短期权重[:, :, None, None]
        融合 = 权重 * 短期预测 + (1.0 - 权重) * 长期预测
        if return_branches:
            return {"pred": 融合, "short": 短期预测, "long": 长期预测, "short_weight": 短期权重, "risk": 风险}
        return 融合


def 加速度一致性损失(预测真实: torch.Tensor, 真实未来: torch.Tensor) -> torch.Tensor:
    预测加速度 = 预测真实[:, :, 2:, :] - 2.0 * 预测真实[:, :, 1:-1, :] + 预测真实[:, :, :-2, :]
    真实加速度 = 真实未来[:, :, 2:, :] - 2.0 * 真实未来[:, :, 1:-1, :] + 真实未来[:, :, :-2, :]
    return torch.linalg.vector_norm(预测加速度 - 真实加速度, dim=1).mean()


def 骨长一致性损失(预测真实: torch.Tensor, 历史真实: torch.Tensor) -> torch.Tensor:
    边 = torch.as_tensor(骨架边, device=预测真实.device)
    # (B, C, T, J) -> (B, T, E)，与历史最后一帧的骨长对齐。
    def 长度(x: torch.Tensor) -> torch.Tensor:
        关节 = x.permute(0, 2, 3, 1)
        return torch.linalg.vector_norm(关节[:, :, 边[:, 0]] - 关节[:, :, 边[:, 1]], dim=-1)
    预测骨长 = 长度(预测真实)
    历史骨长 = 长度(历史真实)[:, -1:, :]
    return (预测骨长 - 历史骨长).abs().mean()
