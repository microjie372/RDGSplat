"""Residual pose head on NAS3R: a translation of every frame on top of the frozen camera head's pose."""

import torch
import torch.nn as nn

from .adapter import Mlp


class ResidualPoseHead(nn.Module):
    """Residual translation of every frame from the aggregator's camera tokens.

    The camera token of every frame queries the camera tokens of the context frames. The query is detached and the
    output layer starts at zero, so the head starts from the frozen pose.

    Args:
        dim_in: Channels of the camera tokens.
        dim_qkv: Width of the attention.
        hidden_ratio: Hidden width of the output MLP relative to ``dim_qkv``.
    """

    def __init__(self, dim_in: int = 2048, dim_qkv: int = 256, hidden_ratio: float = 0.5) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim_in)
        self.kv_norm = nn.LayerNorm(dim_in)
        self.to_q = nn.Conv1d(dim_in, dim_qkv, 1)
        self.to_k = nn.Conv1d(dim_in, dim_qkv, 1)
        self.to_v = nn.Conv1d(dim_in, dim_qkv, 1)
        self.scale = dim_qkv ** -0.5
        self.mlp = Mlp(dim_qkv, int(dim_qkv * hidden_ratio), 3)
        nn.init.zeros_(self.mlp.fc2.weight)
        nn.init.zeros_(self.mlp.fc2.bias)

    def forward(self, tokens: list[torch.Tensor], n_context: int) -> torch.Tensor:
        """
        Args:
            tokens: Aggregated tokens, one [B, S + V, T, C] tensor per layer; token 0 of each frame is its camera
                token.
            n_context: Number of context frames S.

        Returns:
            [B, S + V, 3] residual translation of every frame.
        """
        t = tokens[-1][:, :, 0].float()
        q = self.q_norm(t.detach())
        kv = self.kv_norm(t[:, :n_context])
        q = self.to_q(q.transpose(1, 2)).transpose(1, 2)
        k = self.to_k(kv.transpose(1, 2)).transpose(1, 2)
        v = self.to_v(kv.transpose(1, 2)).transpose(1, 2)
        attn = torch.softmax(q @ k.transpose(1, 2) * self.scale, dim=-1)
        return self.mlp(q + attn @ v)


def add_pose_residual(c2w: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Adds a residual translation to every frame but the gauge frame 0 of gauge-fixed [B, S + V, 4, 4] cameras."""
    c2w = c2w.clone()
    c2w[:, 1:, :3, 3] = c2w[:, 1:, :3, 3] + residual[:, 1:]
    return c2w


def pose_residual_penalty(residual: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """Mean squared residual translation relative to the length of each frame's own translation ``anchor``,
    over every frame but the gauge frame 0."""
    scale = anchor[:, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (residual[:, 1:] / scale).pow(2).mean()
