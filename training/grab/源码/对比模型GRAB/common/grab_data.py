"""Canonical GRAB pose-sequence reader used by every benchmark model.

Processed files must contain `sequences`: an object array of float32 arrays
with shape (T, J, 3), and parallel `splits`, `actions`, and `sequence_ids`
arrays. This module deliberately performs no hidden train/test split.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset


class GrabWindowDataset(Dataset):
    def __init__(
        self,
        data_path: str | Path,
        split: str,
        input_frames: int,
        output_frames: int,
        stride: int = 1,
        expected_joints: int = 55,
    ) -> None:
        self.data_path = Path(data_path)
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"Processed GRAB file not found: {self.data_path}. "
                "Run data/GRAB/preprocess_grab.py after obtaining the licensed GRAB and SMPL-X files."
            )
        if input_frames < 1 or output_frames < 1:
            raise ValueError("input_frames and output_frames must be positive")
        payload = np.load(self.data_path, allow_pickle=True)
        required = {"sequences", "splits", "actions", "sequence_ids"}
        missing = required.difference(payload.files)
        if missing:
            raise ValueError(f"{self.data_path} is missing required fields: {sorted(missing)}")
        self.sequences = list(payload["sequences"])
        self.splits = np.asarray(payload["splits"]).astype(str)
        self.actions = np.asarray(payload["actions"]).astype(str)
        self.sequence_ids = np.asarray(payload["sequence_ids"]).astype(str)
        self.unit = str(payload["unit"].item()) if "unit" in payload.files else "m"
        if not (len(self.sequences) == len(self.splits) == len(self.actions) == len(self.sequence_ids)):
            raise ValueError("GRAB sequence metadata lengths do not match")

        self.input_frames = int(input_frames)
        self.output_frames = int(output_frames)
        self.expected_joints = int(expected_joints)
        self.windows: list[tuple[int, int]] = []
        total = self.input_frames + self.output_frames
        for seq_idx, sequence in enumerate(self.sequences):
            sequence = np.asarray(sequence)
            if sequence.ndim != 3 or sequence.shape[-1] != 3:
                raise ValueError(f"sequence {seq_idx} must be (T,J,3), got {sequence.shape}")
            if sequence.shape[1] != self.expected_joints:
                raise ValueError(
                    f"sequence {seq_idx} has {sequence.shape[1]} joints, expected {self.expected_joints}. "
                    "Do not mix a different SMPL-X joint mapping into this benchmark."
                )
            if self.splits[seq_idx] != split:
                continue
            for start in range(0, sequence.shape[0] - total + 1, int(stride)):
                self.windows.append((seq_idx, start))
        if not self.windows:
            raise RuntimeError(
                f"No {split!r} windows of {total} frames in {self.data_path}. "
                "Check the split manifest, frame rate, and sequence lengths."
            )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seq_idx, start = self.windows[index]
        seq = np.asarray(self.sequences[seq_idx], dtype=np.float32)
        middle = start + self.input_frames
        return {
            "past": torch.from_numpy(seq[start:middle].copy()),
            "future": torch.from_numpy(seq[middle:middle + self.output_frames].copy()),
            "action": self.actions[seq_idx],
            "sequence_id": self.sequence_ids[seq_idx],
        }


def read_dataset_metadata(data_path: str | Path) -> dict[str, Any]:
    payload = np.load(Path(data_path), allow_pickle=True)
    metadata: dict[str, Any] = {
        "unit": str(payload["unit"].item()) if "unit" in payload.files else "m",
        "joint_mapping": str(payload["joint_mapping"].item()) if "joint_mapping" in payload.files else "unspecified",
        "protocol": str(payload["protocol"].item()) if "protocol" in payload.files else "unspecified",
    }
    if "bone_edges" not in payload.files:
        raise ValueError("GRAB processed archive has no verified bone_edges; refusing to evaluate bone-length error")
    metadata["bone_edges"] = np.asarray(payload["bone_edges"], dtype=np.int64).tolist()
    return metadata
