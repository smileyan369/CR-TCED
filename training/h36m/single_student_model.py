import torch
from torch import nn

from thtformer.model import THTFormerForecast


class SingleHCMLPStudent(nn.Module):
    """Single-branch student: one HCMLP-style network predicts all 100 frames."""

    def __init__(
        self,
        in_frames: int = 50,
        out_frames: int = 100,
        joints: int = 22,
        coord_dim: int = 3,
        hcmlp_channels: int = 16,
        hcmlp_edges: int = 6,
        hcmlp_layers: int = 8,
    ):
        super().__init__()
        self.model = THTFormerForecast(
            in_c=coord_dim,
            c=hcmlp_channels,
            N=joints,
            T_in=in_frames,
            T_out=out_frames,
            E_edges=hcmlp_edges,
            ahmpl_layers=hcmlp_layers,
            term_lengths=(10, 15, 25, 50),
        )

    def forward(self, past_seq: torch.Tensor) -> torch.Tensor:
        return self.model(past_seq)
