#后面再看，暂时不懂
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

def build_dct_matrix(T: int, device=None, dtype=torch.float32) -> torch.Tensor:
    n = torch.arange(T, device=device, dtype=dtype).unsqueeze(0)  # (1,T)
    k = torch.arange(T, device=device, dtype=dtype).unsqueeze(1)  # (T,1)
    D = torch.cos(math.pi / T * (n + 0.5) * k)  # (T,T)
    D[0, :] *= math.sqrt(1.0 / T)
    if T > 1:
        D[1:, :] *= math.sqrt(2.0 / T)
    return D


class ResidualMLP1D(nn.Module):
    """Residual MLP block on the last dimension (paper Eq.4, no dropout)."""
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = self.fc1(y)
        y = self.act(y)
        y = self.fc2(y)
        return x + y


class TMLP(nn.Module):
    """Temporal MLP mixer (mix on dim=T).

    Paper Eq.(6): single residual MLP block (LN-Linear-GELU-Linear + residual).
    """
    def __init__(self, T: int):
        super().__init__()
        self.T = T
        self.block = ResidualMLP1D(T)

    def forward(self, x_btnc: torch.Tensor) -> torch.Tensor:
        B, T, N, C = x_btnc.shape
        if T != self.T:
            raise ValueError(f"TMLP expects fixed T={self.T}, got T={T}")
        y = x_btnc.permute(0, 2, 3, 1).contiguous()  # (B,N,C,T)
        y = y.view(B * N * C, T)
        y = self.block(y)
        y = y.view(B, N, C, T).permute(0, 3, 1, 2).contiguous()  # (B,T,N,C)
        return y


class SMLP(nn.Module):
    """Spatial MLP mixer (mix on dim=N).

    Paper Eq.(5): single residual MLP block (LN-Linear-GELU-Linear + residual).
    """
    def __init__(self, N: int):
        super().__init__()
        self.N = N
        self.block = ResidualMLP1D(N)

    def forward(self, x_btnc: torch.Tensor) -> torch.Tensor:
        B, T, N, C = x_btnc.shape
        if N != self.N:
            raise ValueError(f"SMLP expects fixed N={self.N}, got N={N}")
        y = x_btnc.permute(0, 1, 3, 2).contiguous()  # (B,T,C,N)
        y = y.view(B * T * C, N)
        y = self.block(y)
        y = y.view(B, T, C, N).permute(0, 1, 3, 2).contiguous()  # (B,T,N,C)
        return y

class DynamicAggregation(nn.Module):
    """DA: dynamic aggregation between spatial and temporal streams (paper version)."""
    def __init__(self, C: int):
        super().__init__()
        # paper: concat [Ys, Yt] -> Linear(2C -> 2) to get two gates
        self.fc = nn.Linear(2 * C, 2)

    def forward(self, Ys: torch.Tensor, Yt: torch.Tensor) -> torch.Tensor:
        if Ys.shape != Yt.shape:
            raise ValueError(f"DA requires same shapes, got {Ys.shape} and {Yt.shape}")

        cat = torch.cat([Ys, Yt], dim=-1)  # (B,T,N,2C)
        gates = torch.sigmoid(self.fc(cat))  # (B,T,N,2)
        return gates[..., 0:1] * Ys + gates[..., 1:2] * Yt
    
class ChannelMLP(nn.Module):
    """CMLP: channel-wise MLP mixer (mix on dim=C), paper Eq.(9)."""
    def __init__(self, C: int):
        super().__init__()
        self.C = C
        self.block = ResidualMLP1D(C)

    def forward(self, x_btnc: torch.Tensor) -> torch.Tensor:
        # x: (B,T,N,C)
        B, T, N, C = x_btnc.shape
        if C != self.C:
            raise ValueError(f"ChannelMLP expects C={self.C}, got C={C}")
        y = x_btnc.reshape(B * T * N, C)
        y = self.block(y)  # residual inside
        return y.view(B, T, N, C)

class AHMPLBlock(nn.Module):
    """One AHMP layer (TMLP + SMLP + DA + CMLP) operating in feature space."""
    def __init__(
        self,
        channels: int,
        T_in: int,
        N_joints: int,
        E_edges: int,
        embed_dim: Optional[int] = None,
    ):
        super().__init__()
        self.C = channels
        self.T = T_in
        self.N = N_joints
        self.E = E_edges

        self.tmlp = TMLP(T_in)
        self.smlp = SMLP(N_joints)
        d = embed_dim or channels
        self.embed_dim = d
        self.da = DynamicAggregation(channels)
        self.cmlp = ChannelMLP(channels)

    def forward(self, X1: torch.Tensor) -> torch.Tensor:
        """(B,C,T,N) -> (B,C,T,N).

        修改点：输入 X1 表示 DCT + W0 线性投影后的特征；
        """
        if X1.ndim != 4:
            raise ValueError(f"AHMPLBlock expects 4D (B,C,T,N), got {X1.ndim}D")
        B, C, T, N = X1.shape
        if (C, T, N) != (self.C, self.T, self.N):
            raise ValueError(f"AHMPLBlock expects (C,T,N)=({self.C},{self.T},{self.N}), got {(C,T,N)}")

        x_btnc = X1.permute(0, 2, 3, 1).contiguous()  # (B,T,N,C)

        Yt = self.tmlp(x_btnc)                # (B,T,N,C)
        Ys = self.smlp(x_btnc)                # (B,T,N,C)
        Y_enh = self.da(Ys, Yt)                # (B,C,T,N)
        Y_enh = self.cmlp(Y_enh)               # (B,C,T,N)
        Y_enh = Y_enh.permute(0, 3, 1, 2).contiguous()  # (B,C,T,N)
        return Y_enh

class AHMP(nn.Module):
    """AHMP with DCT/iDCT and configurable stacked AHMPL layers.

    Input:
        X_raw: (B, 3, T_in, N)

    Output:
        Yp: (B, 3, T_in, N)   (time-domain refined sequence after iDCT)
    """
    def __init__(
        self,
        coord_dim: int = 3,
        channels: int = 16,
        T_in: int = 50,
        N_joints: int = 22,
        E_edges: int = 6,
        embed_dim: Optional[int] = None,
        ahmpl_layers: int = 8,
    ):
        super().__init__()
        self.coord_dim = coord_dim
        self.C = channels
        self.T = T_in
        self.N = N_joints

        # DCT matrix buffer (orthonormal); iDCT uses transpose
        D = build_dct_matrix(T_in, device=None, dtype=torch.float32)
        self.register_buffer("D", D)

        # Stage I: W0 (after DCT)
        self.in_proj = nn.Linear(coord_dim, channels)

        # Stacked AHMPL blocks (Stage II)
        self.layers = nn.ModuleList([
            AHMPLBlock(
                channels=channels,
                T_in=T_in,
                N_joints=N_joints,
                E_edges=E_edges,
                embed_dim=embed_dim,
            )
            for _ in range(max(1, int(ahmpl_layers)))
        ])

        # Stage III: LN + Wp (then iDCT)
        self.out_norm = nn.LayerNorm(channels)
        self.out_proj = nn.Linear(channels, coord_dim)

    def forward(self, X_raw: torch.Tensor) -> torch.Tensor:
        if X_raw.ndim != 4:
            raise ValueError(f"AHMP expects 4D (B,3,T,N), got {X_raw.ndim}D")
        B, D, T, N = X_raw.shape
        if D != self.coord_dim:
            raise ValueError(f"AHMP expects coord_dim={self.coord_dim}, got {D}")
        if T != self.T:
            raise ValueError(f"AHMP expects T_in={self.T}, got {T}")
        if N != self.N:
            raise ValueError(f"AHMP expects N={self.N}, got {N}")

        # Ensure D is on the right device/dtype
        Dmat = self.D.to(device=X_raw.device, dtype=X_raw.dtype)  # (T,T)

        # Stage I: DCT on time dimension: (B,D,T,N) -> (B,D,T,N)
        X_dct = torch.einsum("kt,bdtn->bdkn", Dmat, X_raw)

        # W0: (B,T,N,D) -> (B,T,N,C) -> (B,C,T,N)
        x_btnc = self.in_proj(X_dct.permute(0, 2, 3, 1).contiguous())
        X_feat = x_btnc.permute(0, 3, 1, 2).contiguous()  # (B,C,T,N)

        # Stage II: stacked AHMPL blocks
        for blk in self.layers:
            X_feat = blk(X_feat)

        # Stage III: LN + Wp in DCT domain: (B,C,T,N) -> (B,3,T,N)
        y_btnc = X_feat.permute(0, 2, 3, 1).contiguous()  # (B,T,N,C)
        y_btnc = self.out_norm(y_btnc)
        y_dct = self.out_proj(y_btnc).permute(0, 3, 1, 2).contiguous()  # (B,3,T,N)

        # iDCT: (B,3,T,N) -> (B,3,T,N)
        X_time = torch.einsum("tk,bdkn->bdtn", Dmat.transpose(0, 1), y_dct)
        return X_time