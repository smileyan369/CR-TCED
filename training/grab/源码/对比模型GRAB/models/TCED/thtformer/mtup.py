from __future__ import annotations

from typing import Tuple, List, Dict, Optional, Union

import torch
import torch.nn as nn


class MTUP(nn.Module):
    """
    MTUP (Multi-Term Update Predictor) aligned with the paper.

    Paper MTUP (per term):
        哦_term = W_term * Yp + repeat(x_-1, L)
    where W_term acts along the time dimension.

    In the 4-term / 100-frame setting (paper protocol):
        cumulative lengths: 10 / 25 / 50 / 100
        segment lengths:    10 / 15 / 25 / 50

    This implementation supports:
      - returning the final concatenated prediction (length T_out)
      - returning the 4 independent cumulative predictions (ST/LT/ELT/EELT)
        for per-term supervision.
    """

    def __init__(
        self,
        N_joints: int,
        T_in: int,
        T_out: int,
        coord_dim: int = 3,
        term_lengths: Optional[Tuple[int, ...]] = None,
        residual_scale_init: float = 1.0,
        learnable_residual_scale: bool = True,
    ):
        super().__init__()

        # Default to the paper's 4-term split when predicting 100 frames.
        if term_lengths is None:
            term_lengths = (10, 15, 25, 50) if int(T_out) == 100 else (int(T_out),)

        term_lengths = tuple(int(x) for x in term_lengths)

        if sum(term_lengths) != int(T_out):
            raise ValueError(f"sum(term_lengths) must equal T_out={T_out}, got {term_lengths}")

        # Hard constraint for the paper's 4-term / 100-frame protocol.
        if int(T_out) == 100 and term_lengths != (10, 15, 25, 50):
            raise ValueError(
                f"For T_out=100, term_lengths must be (10,15,25,50) per paper, got {term_lengths}"
            )

        self.N = int(N_joints)
        self.T_in = int(T_in)
        self.T_out = int(T_out)
        self.coord_dim = int(coord_dim)
        self.term_lengths = term_lengths

        # cumulative ends, e.g. (10,15,25,50) -> [10,25,50,100]
        cum_ends: List[int] = []
        s = 0
        for L in self.term_lengths:
            s += int(L)
            cum_ends.append(s)
        self.cum_ends = cum_ends

        # One linear per term: Linear(T_in -> L_cum)
        self.term_linears = nn.ModuleList([nn.Linear(self.T_in, L_cum) for L_cum in self.cum_ends])

        scale = torch.tensor(float(residual_scale_init), dtype=torch.float32)
        if bool(learnable_residual_scale):
            self.residual_delta_scale = nn.Parameter(scale)
        else:
            self.register_buffer("residual_delta_scale", scale)

    def forward(
        self,
        Yp: torch.Tensor,
        raw_last: torch.Tensor,   # 鏂板
        return_terms: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Args:
            Yp: (B, coord_dim, T_in, N)
            return_terms: if True, additionally return cumulative term predictions:
                st:   (B, 10,  coord_dim, N)
                lt:   (B, 25,  coord_dim, N)
                elt:  (B, 50,  coord_dim, N)
                eelt: (B, 100, coord_dim, N)

        Returns:
            pred: (B, T_out, coord_dim, N)
            term_preds (optional): dict[str, tensor] cumulative per-term preds
        """
        if Yp.ndim != 4:
            raise ValueError(f"MTUP expects 4D (B,D,T,N), got {Yp.ndim}D")
        B, D, T, N = Yp.shape
        if (D, T, N) != (self.coord_dim, self.T_in, self.N):
            raise ValueError(
                f"MTUP expects (D,T,N)=({self.coord_dim},{self.T_in},{self.N}), got {(D,T,N)}"
            )

        # last observed frame x_-1: (B,D,N)
        if raw_last.ndim != 3:
            raise ValueError(f"raw_last must be (B,D,N), got {raw_last.shape}")
        last_bdn = raw_last.contiguous()

        # reshape to apply Linear along time for each (b,n,d)
        # (B,D,T,N) -> (B,N,D,T) -> (B*N*D, T)
        y_bndt = Yp.permute(0, 3, 1, 2).contiguous()  # (B,N,D,T)
        y_flat = y_bndt.view(B * N * D, T)

        segments = []
        term_preds: Dict[str, torch.Tensor] = {}
        start = 0

        for lin, end in zip(self.term_linears, self.cum_ends):
            # (B*N*D, end)
            out = lin(y_flat)

            # residual: repeat last frame along predicted time length 'end'
            # last: (B,N,D) -> (B,N,D,end) -> (B*N*D,end)
            res = (
                last_bdn.permute(0, 2, 1)
                .contiguous()
                .unsqueeze(-1)
                .expand(B, N, D, end)
                .reshape(B * N * D, end)
            )
            out = out * self.residual_delta_scale + res

            # Store cumulative prediction for this term if needed.
            if return_terms:
                out_bndt = out.view(B, N, D, end)  # (B,N,D,end)
                out_bdtn = out_bndt.permute(0, 2, 3, 1)  # (B,D,end,N)
                out_btdn = out_bdtn.permute(0, 2, 1, 3).contiguous()  # (B,end,D,N)

                if end == 10:
                    term_preds["st"] = out_btdn
                elif end == 25:
                    term_preds["lt"] = out_btdn
                elif end == 50:
                    term_preds["elt"] = out_btdn
                elif end == 100:
                    term_preds["eelt"] = out_btdn
                else:
                    term_preds[f"term_{end}"] = out_btdn

            # slice the newly-added segment [start:end]
            seg = out[:, start:end]  # (B*N*D, seg_len)
            segments.append(seg)
            start = end

        # concat segments -> (B*N*D, T_out)
        pred_flat = torch.cat(segments, dim=-1)
        pred_bndt = pred_flat.view(B, N, D, self.T_out)  # (B,N,D,T_out)
        pred_bdtn = pred_bndt.permute(0, 2, 3, 1).contiguous()  # (B,D,T_out,N)
        pred_btdn = pred_bdtn.permute(0, 2, 1, 3).contiguous()  # (B,T_out,D,N)

        if return_terms:
            # Ensure all paper keys exist when using 100-frame protocol.
            if self.T_out == 100:
                for k in ("st", "lt", "elt", "eelt"):
                    if k not in term_preds:
                        raise RuntimeError(f"Missing term prediction '{k}' (check term_lengths / cum_ends)")
            return pred_btdn, term_preds

        return pred_btdn
