# input history sequence preprocessing and forecasting
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Union

from .ahmp import AHMP
from .mtup import MTUP


class THTFormerForecast(nn.Module):
    """Long-term human motion prediction model (T_in -> T_out).

    Flow:
        past_seq (B, 3, T_in, N)
          -> AHMP => Yp (B, 3, T_in, N)
          -> MTUP => pred (B, T_out, 3, N)
    """

    def __init__(
        self,
        in_c: int = 3,
        c: int = 16,
        N: int = 22,
        T_in: int = 50,
        T_out: int = 100,
        E_edges: int = 6,
        embed_dim: Optional[int] = None,
        # stacked AHMPL layers
        ahmpl_layers: int = 8,
        # MTUP term split
        term_lengths: tuple[int, ...] = (10, 15, 25, 50),
        residual_scale_init: float = 1.0,
        learnable_residual_scale: bool = True,
    ):
        super().__init__()
        self.coord_dim = in_c
        self.T_in = T_in
        self.T_out = T_out
        self.N = N
        self.C = c

        self.ahmp = AHMP(
            coord_dim=in_c,
            channels=c,
            T_in=T_in,
            N_joints=N,
            E_edges=E_edges,
            embed_dim=embed_dim,
            ahmpl_layers=ahmpl_layers,
        )

        self.mtup = MTUP(
            N_joints=N,
            T_in=T_in,
            T_out=T_out,
            coord_dim=in_c,
            term_lengths=term_lengths,
            residual_scale_init=residual_scale_init,
            learnable_residual_scale=learnable_residual_scale,
        )

    def forward(
        self,
        past_seq: torch.Tensor,
        future_seq=None,
        teacher_forcing: bool = True,
        return_terms: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Args:
            past_seq: (B, C, T_in, N)
            return_terms: if True, return (pred, term_preds) where term_preds includes
                          st/lt/elt/eelt cumulative predictions (paper protocol).

        Returns:
            pred: (B, T_out, C, N)
            optionally term_preds: dict[str, (B, L, C, N)]
        """
        if past_seq.ndim != 4:
            raise ValueError(f"past_seq must be 4D (B,C,T,N), got {past_seq.ndim}D")
        B, Cin, T, N = past_seq.shape
        if (Cin, T, N) != (self.coord_dim, self.T_in, self.N):
            raise ValueError(f"expected (Cin,T,N)=({self.coord_dim},{self.T_in},{self.N}), got {(Cin,T,N)}")

        y_p = self.ahmp(past_seq)  # (B, C, T_in, N)
        raw_last = past_seq[:, :, -1, :]  # (B,3,N)

        if return_terms:
            pred, term_preds = self.mtup(y_p, raw_last, return_terms=True)  # pred: (B,T_out,C,N)
            return pred, term_preds

        pred = self.mtup(y_p, raw_last, return_terms=False)
        return pred

