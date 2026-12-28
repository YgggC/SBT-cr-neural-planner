"""V1 lightweight PyTorch MLP scorer for feasible lattice trajectories."""

from typing import Optional
import torch
import torch.nn as nn


class MLPTrajectoryScorer(nn.Module):
    """
    Scores each candidate trajectory independently from structured Frenet/interaction/map features.

    Input shape:  (batch, num_candidates, input_dim)
    Mask shape:   (batch, num_candidates) boolean tensor (True = feasible, False = filtered out)
    Output shape: (batch, num_candidates) scalar logits (higher = better)
    """

    def __init__(
        self,
        input_dim: int = 24,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        in_d = input_dim
        for _ in range(max(num_layers - 1, 1)):
            layers.extend([
                nn.Linear(in_d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            in_d = hidden_dim
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        features: torch.Tensor,
        feasible_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.net(features).squeeze(-1)
        if feasible_mask is not None:
            logits = logits.masked_fill(~feasible_mask, float("-inf"))
        return logits
