"""Record the paper test-window indices."""
from pathlib import Path

from study_common import sha as 文件哈希
from train_teacher_strict import atomic_json

def 保存测试窗口(数据集, 数据根, 输出目录):
    """落盘真实采样索引，防止协议名字相同但窗口不同。"""
    数据根 = Path(数据根).resolve()
    记录, 动作计数 = [], {}
    for i, (seq, start) in enumerate(数据集.data_idx):
        动作 = 数据集.seq_actions[seq]
        动作计数[动作] = 动作计数.get(动作, 0) + 1
        记录.append({"样本序号": i, "序列": Path(数据集.seq_paths[seq]).resolve().relative_to(数据根).as_posix(),
                    "动作": 动作, "降采样后起始帧": int(start)})
    if len(记录) != 3840 or len(动作计数) != 15 or set(动作计数.values()) != {256}:
        raise RuntimeError(f"最终测试窗口不符合15动作各256要求：{动作计数}")
    路径 = Path(输出目录) / "S5测试窗口.json"
    atomic_json(路径, {"协议": "paper", "采样种子": 1234, "隔帧采样": 2, "动作计数": 动作计数, "窗口": 记录})
    return 文件哈希(路径)
