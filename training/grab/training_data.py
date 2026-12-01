"""Data loader for the GRAB teacher and student training stages."""

import torch
from torch.utils.data import DataLoader


def make_loader(dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=max(0, int(workers)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(workers),
        drop_last=bool(shuffle),
    )
