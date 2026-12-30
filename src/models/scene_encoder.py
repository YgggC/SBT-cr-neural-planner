"""V2 GPU model: candidate-level Transformer self-attention scorer.

Encodes each candidate trajectory feature vector, then runs Multihead Self-Attention
across all feasible candidates so complex multi-lane / intersection trade-offs can be
resolved jointly. Ready for CUDA GPU training once V1 pipeline is validated.
"""

from typing import Optional
import torch
import torch.nn as nn


class AttentionTrajectoryScorer(nn.Module):
    """
    Set-Transformer style scorer over K candidate trajectories.

    Input shape:  (batch, K, input_dim)
    Mask shape:   (batch, K) bool (True = feasible)
    Output shape: (batch, K) logits
    """

    def __init__(
        self,
        input_dim: int = 24,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        feasible_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.proj(features)
        key_padding_mask = (~feasible_mask) if feasible_mask is not None else None
        h = self.transformer(h, src_key_padding_mask=key_padding_mask)
        logits = self.head(h).squeeze(-1)
        if feasible_mask is not None:
            fill_val = -1e4 if logits.dtype == torch.float16 else -1e9
            logits = logits.masked_fill(~feasible_mask, fill_val)
        return logits
