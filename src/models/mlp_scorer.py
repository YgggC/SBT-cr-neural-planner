"""V1 lightweight PyTorch scorer for feasible lattice trajectories."""

from typing import Optional
import torch
import torch.nn as nn


class MLPTrajectoryScorer(nn.Module):
    """
    Scores each candidate trajectory from structured Frenet/interaction/map features.

    When `use_context=True` (default), appends the masked feasible-set mean pooling
    so the scorer can compare candidates against each other (e.g., picking the better
    gap between left/right lanes) rather than scoring blindly in isolation.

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
        use_context: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_context = use_context

        in_d = input_dim
        enc_layers = []
        for _ in range(max(num_layers - 1, 1)):
            enc_layers.extend([
                nn.Linear(in_d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            in_d = hidden_dim
        self.encoder = nn.Sequential(*enc_layers)

        head_in = hidden_dim * 2 if use_context else hidden_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        feasible_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.encoder(features)  # (B, K, H)

        if self.use_context:
            if feasible_mask is not None:
                m = feasible_mask.unsqueeze(-1).to(h.dtype)  # (B, K, 1)
                denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
                ctx = (h * m).sum(dim=1, keepdim=True) / denom
            else:
                ctx = h.mean(dim=1, keepdim=True)
            ctx_exp = ctx.expand_as(h)
            h_cat = torch.cat([h, h - ctx_exp], dim=-1)
            logits = self.head(h_cat).squeeze(-1)
        else:
            logits = self.head(h).squeeze(-1)

        if feasible_mask is not None:
            fill_val = -1e4 if logits.dtype == torch.float16 else -1e9
            logits = logits.masked_fill(~feasible_mask, fill_val)
        return logits
