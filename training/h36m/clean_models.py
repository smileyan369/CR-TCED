"""单分支“干净”专家（CleanExpert）。

历史流程中本文件只保留在云端，未随项目迁移，此处按调用契约重建。

契约来源（均可核对）：
- 构造：``CleanExpert(分支, mean, std)``，分支取 ``"short"`` / ``"long"``；
- 状态字典：键全部位于 ``branch.*`` 之下；short 分支共 200 个键，
  已用真实检查点 ``二改模型/运行结果/S11短期选模SMCE/best_model.pth``
  以 ``strict=True`` 逐键核对通过；
- 归一化统计：``mean`` / ``std`` 为长度 66（22 关节 × 3 坐标）的数组，
  以 ``persistent=False`` 的 buffer 保存，因此不进入状态字典；
- 前向：输入 ``(B, C, T_in, N)`` 的**归一化**历史序列，输出 ``(B, T_out, C, N)``
  的**归一化**预测。short 分支内部按 ``反归一化 → 骨干 → 归一化`` 处理
  （与 ``HybridSiMLPeHCMLP.forward`` 一致）；long 分支直接使用归一化输入。

未核对项：long 分支的历史检查点已丢失（配置中引用的
``strict_runs/long_clean_seed42/best_model.pth`` 全盘不存在），
因此 long 分支按 short 的对称结构实现，尚未用真实权重验证。
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from hybrid_model import SiMLPeShortBranch
from thtformer.model import THTFormerForecast

分支集合 = ("short", "long")


class CleanExpert(nn.Module):
    """单分支专家封装：骨架网络 + 数据归一化统计。

    Args:
        分支: ``"short"`` 使用 siMLPe 滚动分支，``"long"`` 使用 THTFormer 多尺度分支。
        mean/std: 归一化统计量，长度 ``joints * coord_dim``。
    """

    def __init__(
        self,
        分支: str,
        mean,
        std,
        in_frames: int = 50,
        out_frames: int = 100,
        joints: int = 22,
        coord_dim: int = 3,
        simlpe_layers: int = 48,
        hcmlp_channels: int = 16,
        hcmlp_edges: int = 6,
        hcmlp_layers: int = 8,
    ):
        super().__init__()
        if 分支 not in 分支集合:
            raise ValueError(f"分支必须是 {分支集合} 之一，收到 {分支!r}")

        self.分支 = 分支
        self.in_frames = int(in_frames)
        self.out_frames = int(out_frames)
        self.joints = int(joints)
        self.coord_dim = int(coord_dim)

        if 分支 == "short":
            self.branch = SiMLPeShortBranch(
                in_frames=self.in_frames,
                out_frames=self.out_frames,
                joints=self.joints,
                coord_dim=self.coord_dim,
                num_layers=simlpe_layers,
            )
        else:
            self.branch = THTFormerForecast(
                in_c=self.coord_dim,
                c=hcmlp_channels,
                N=self.joints,
                T_in=self.in_frames,
                T_out=self.out_frames,
                E_edges=hcmlp_edges,
                ahmpl_layers=hcmlp_layers,
                term_lengths=(10, 15, 25, 50),
                residual_scale_init=1.0,
                learnable_residual_scale=True,
            )

        # 与 HybridSiMLPeHCMLP 一致：非持久 buffer，不进入状态字典。
        self.register_buffer("data_mean", torch.empty(0), persistent=False)
        self.register_buffer("data_std", torch.empty(0), persistent=False)
        self.set_normalization_stats(mean, std)

    def set_normalization_stats(self, mean, std) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32).view(1, 1, self.joints, self.coord_dim)
        std_t = torch.as_tensor(std, dtype=torch.float32).view(1, 1, self.joints, self.coord_dim)
        self.data_mean = mean_t
        self.data_std = torch.clamp(std_t, min=1e-6)

    def _has_stats(self) -> bool:
        return self.data_mean.numel() > 0 and self.data_std.numel() > 0

    def _denorm_bctn(self, x: torch.Tensor) -> torch.Tensor:
        """输入 ``(B, C, T, N)`` 的归一化坐标还原为真实坐标。"""
        if not self._has_stats():
            return x
        mean = self.data_mean.to(device=x.device, dtype=x.dtype).permute(0, 3, 1, 2)
        std = self.data_std.to(device=x.device, dtype=x.dtype).permute(0, 3, 1, 2)
        return x * std + mean

    def _norm_btdn(self, x: torch.Tensor) -> torch.Tensor:
        """输入 ``(B, T, C, N)`` 的真实坐标转为归一化坐标。"""
        if not self._has_stats():
            return x
        mean = self.data_mean.to(device=x.device, dtype=x.dtype).permute(0, 1, 3, 2)
        std = self.data_std.to(device=x.device, dtype=x.dtype).permute(0, 1, 3, 2)
        return (x - mean) / std

    def forward(self, past_seq: torch.Tensor, out_frames: Optional[int] = None) -> torch.Tensor:
        """
        Args:
            past_seq: ``(B, C, T_in, N)`` 归一化历史序列。
        Returns:
            ``(B, T_out, C, N)`` 归一化预测。
        """
        if self.分支 == "short":
            真实输入 = self._denorm_bctn(past_seq)
            真实预测 = self.branch(真实输入) if out_frames is None else self.branch(真实输入, out_frames)
            return self._norm_btdn(真实预测)
        return self.branch(past_seq)
