"""严格训练公共组件（TrainValData / Expert / 原子落盘 / 播种）。

历史流程中本文件只保留在云端，未随项目迁移，此处按调用契约重建。

契约来源（均可核对）：

- ``TrainValData(data_args, save_dir)``
  调用点：``二改模型/源码/训练CR-TES教师.py:114``、
  ``论文二改/原模型改造/公共训练代码/训练模型.py:101``、
  ``二改模型/源码/训练独立学生.py`` 同类入口。
  ``data_args`` 需提供 ``data_root`` / ``batch_size`` / ``eval_batch_size`` /
  ``train_workers`` / ``val_workers`` / ``train_subjects`` / ``val_subjects``；
  返回对象被访问 ``.mean`` / ``.std`` / ``.train_loader`` / ``.val_loader``。
  归一化统计沿用 ``thtformer.DataLoader.MotionDataModule`` 的口径：仅由训练受试者
  计算、单位米、逐 (关节×坐标) 66 维，落盘于 ``<save_dir>/data_stats.npz``。

- ``Expert(分支, 均值, 标准差)``
  调用点：``训练模型.py:61``、``权重上限分析.py:27``。
  历史默认实现已丢失；由于 ``运行严格训练.py:19`` 会显式把
  ``train_teacher_strict.Expert`` 覆盖为审计过的 ``CleanExpert``，
  此处直接以 ``CleanExpert`` 充当 ``Expert``（签名一致）。

- ``atomic_json`` / ``atomic_torch``
  原子落盘：先写同目录临时文件再 ``os.replace``，模式与
  ``二改模型/源码/按S11选择并转换SMCE.py`` 的 ``原子JSON`` 一致。

- ``seed_everything(seed)``
  ``random`` / ``numpy`` / ``torch`` / ``torch.cuda`` 四处播种。
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from clean_models import CleanExpert
from thtformer.DataLoader import MotionDataModule
from thtformer.config import Config

# 审计过的单分支专家；运行严格训练.py 会用同名符号覆盖它。
Expert = CleanExpert


def seed_everything(seed: int) -> None:
    """固定 random / numpy / torch 的随机源。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _原子写出(path, 写函数) -> None:
    目标 = Path(path)
    目标.parent.mkdir(parents=True, exist_ok=True)
    临时 = 目标.with_name(目标.name + ".tmp")
    写函数(临时)
    os.replace(临时, 目标)


def atomic_json(path, value: Any) -> None:
    """原子写 JSON，避免中断时留下半截文件。"""
    _原子写出(path, lambda 临时: 临时.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"))


def atomic_torch(path, value: Any) -> None:
    """原子写 torch 检查点。"""
    _原子写出(path, lambda 临时: torch.save(value, 临时))


class _运行配置(Config):
    """按 data_args 覆盖后的配置副本，避免改动全局 Config。"""


class TrainValData:
    """训练/验证数据装配，并暴露归一化统计与两个 DataLoader。

    属性：
        mean / std：形状 ``(1, 66)`` 的归一化统计（仅训练受试者、单位米）。
        train_loader / val_loader：训练与验证 DataLoader。
        train_set / val_set / test_set：底层数据集。
        config / module：实际使用的配置与 ``MotionDataModule``。
    """

    def __init__(self, data_args, save_dir):
        配置 = _运行配置()
        配置.DATA_ROOT = str(data_args.data_root)
        配置.BATCH_SIZE = int(data_args.batch_size)
        配置.EVAL_BATCH_SIZE = int(data_args.eval_batch_size)
        配置.H36M_SUBJECTS_TRAIN = list(data_args.train_subjects)
        配置.H36M_SUBJECTS_VAL = list(data_args.val_subjects)
        配置.TRAIN_SUBJECTS = 配置.H36M_SUBJECTS_TRAIN
        配置.VAL_SUBJECTS = 配置.H36M_SUBJECTS_VAL

        保存目录 = Path(save_dir)
        保存目录.mkdir(parents=True, exist_ok=True)
        配置.SAVE_DIR = str(保存目录)
        配置.STATS_PATH = str(保存目录 / "data_stats.npz")
        配置.NUM_WORKERS = int(data_args.train_workers)

        模块 = MotionDataModule(配置)
        模块.setup(include_test=False)

        self.config = 配置
        self.module = 模块
        self.train_set = 模块.train_set
        self.val_set = 模块.val_set
        self.test_set = 模块.test_set

        统计 = np.load(配置.STATS_PATH)
        self.mean = 统计["mean"]
        self.std = 统计["std"]

        self.train_loader = self._装配(self.train_set, int(data_args.train_workers), shuffle=True, drop_last=True)
        self.val_loader = self._装配(self.val_set, int(data_args.val_workers), shuffle=False, drop_last=False)
        self.test_loader = None  # 测试必须由独立的冻结权重评估入口执行。

    def _装配(self, 数据集, workers: int, shuffle: bool, drop_last: bool) -> DataLoader:
        workers = max(int(workers), 0)
        参数: Dict[str, Any] = {
            "batch_size": int(self.config.EVAL_BATCH_SIZE if not shuffle else self.config.BATCH_SIZE),
            "shuffle": shuffle,
            "drop_last": drop_last,
            "num_workers": workers,
            "pin_memory": str(getattr(self.config, "DEVICE", "cpu")).startswith("cuda"),
        }
        if workers > 0:
            参数["persistent_workers"] = True
            参数["prefetch_factor"] = int(getattr(self.config, "PREFETCH_FACTOR", 2))
        return DataLoader(数据集, **参数)
