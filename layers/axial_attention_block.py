"""Transformer block for a 2-D grid of tokens with attention along one axis at a time.

Tokens (B, F, T, D): first every frequency row attends along time, then every time column
attends along frequency, then the usual MLP; pre-norm, residual. Two such steps connect any two
patches of the grid, at the cost of F * T * (F + T) attention pairs instead of (F * T) ** 2: for
the 64 x 180 fine patches of the song-ending crop that is 2.8 million pairs per layer instead of
133 million.
Origin: fine-patch transformer on the song ending (`model/ending_patch_transformer.py`),
2026-11-29.
"""

import torch.nn as nn


class AxialAttentionBlock(nn.Module):
    def __init__(self, dim, heads=4, mlp_ratio=2, drop=0.0):
        super().__init__()
        self.time_norm = nn.LayerNorm(dim)
        self.time_attention = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.freq_norm = nn.LayerNorm(dim)
        self.freq_attention = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_ratio * dim, dim),
        )

    def forward(self, tokens):
        """Token grid (B, F, T, D) -> (B, F, T, D)."""
        batch, n_rows, n_columns, dim = tokens.shape

        # --- along time: every frequency row is a sequence of T tokens
        rows = self.time_norm(tokens).reshape(batch * n_rows, n_columns, dim)
        attended = self.time_attention(rows, rows, rows, need_weights=False)[0]
        tokens = tokens + attended.reshape(batch, n_rows, n_columns, dim)

        # --- along frequency: every time column is a sequence of F tokens
        columns = self.freq_norm(tokens).transpose(1, 2).reshape(batch * n_columns, n_rows, dim)
        attended = self.freq_attention(columns, columns, columns, need_weights=False)[0]
        tokens = tokens + attended.reshape(batch, n_columns, n_rows, dim).transpose(1, 2)

        # --- every token on its own
        return tokens + self.mlp(self.mlp_norm(tokens))
