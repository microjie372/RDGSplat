"""Target-pose conditioned adapter on NAS3R's frozen aggregator.

After each sampled global block and DINOv2 block, a copy of that block reads the tokens plus a projection of the
condition, and its output is added back through a LayerScale:

    x -> x + LayerScale(block_copy(x + cond_proj(C)))
"""

import contextlib
import copy

import torch
import torch.nn as nn


class Mlp(nn.Module):
    """Linear-GELU-Linear."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    """Learnable per-channel scale of a residual branch (CaiT).

    Args:
        dim: Channels.
        init: Initial scale.
    """

    def __init__(self, dim: int, init: float = 1e-3) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


class AdapterLayer(nn.Module):
    """x + LayerScale(block(x + proj(condition))), where ``block`` is a copy of the pretrained block it follows.

    Args:
        block: Copy of the global or DINOv2 block this layer follows.
        dim: Token channels.
        cond_dim: Condition channels.
        layerscale_init: Initial LayerScale.
        uses_pos: Whether the block takes rotary positions and an attention mask (global blocks do, DINOv2 blocks
            do not).
    """

    def __init__(self, block: nn.Module, dim: int, cond_dim: int, layerscale_init: float = 1e-3,
                 uses_pos: bool = True) -> None:
        super().__init__()
        self.block = block
        self.cond_proj = Mlp(cond_dim, dim * 4, dim)
        self.scale = LayerScale(dim, layerscale_init)
        self.uses_pos = uses_pos

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pos: torch.Tensor | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        cond_x = x + self.cond_proj(cond).to(x.dtype)
        out = self.block(cond_x, pos=pos, mask=mask) if self.uses_pos else self.block(cond_x)
        return x + self.scale(out)


class TargetAdapter(nn.Module):
    """An AdapterLayer after each sampled global block of the aggregator and each sampled DINOv2 block.

    The layers are applied by forward hooks inside ``conditioned``, so the aggregator is untouched outside it.

    Args:
        aggregator: The frozen aggregator, whose blocks the layers copy.
        cond_dim: Channels of the global-block condition.
        dinov2_cond_dim: Channels of the DINOv2 condition.
        layers: Global blocks to adapt.
        dinov2_layers: DINOv2 blocks to adapt, or None.
        layerscale_init: Initial LayerScale.
        embed_dim: Channels of the global blocks.
    """

    def __init__(self, aggregator: nn.Module, cond_dim: int, dinov2_cond_dim: int, layers: list[int],
                 dinov2_layers: list[int] | None = None, layerscale_init: float = 1e-3, embed_dim: int = 1024) -> None:
        super().__init__()
        self.layers = sorted(layers)
        self.adapters = nn.ModuleList([
            AdapterLayer(copy.deepcopy(aggregator.global_blocks[i]), embed_dim, cond_dim, layerscale_init)
            for i in self.layers])
        self.dinov2_layers = sorted(dinov2_layers) if dinov2_layers else []
        self.dinov2_adapters = nn.ModuleList()
        if self.dinov2_layers:
            blocks = aggregator.patch_embed.blocks
            self.dinov2_prefix = 1 + aggregator.patch_embed.num_register_tokens
            self.dinov2_adapters = nn.ModuleList([
                AdapterLayer(copy.deepcopy(blocks[i]), blocks[0].norm1.normalized_shape[0], dinov2_cond_dim,
                             layerscale_init, uses_pos=False)
                for i in self.dinov2_layers])

    @contextlib.contextmanager
    def conditioned(self, aggregator: nn.Module, condition: torch.Tensor, dinov2_condition: torch.Tensor | None,
                    n_context: int, patch_start_idx: int):
        """Within this context, every forward pass of ``aggregator`` is target-adapted.

        The condition covers the context frames; the target frames, which the aggregator also sees for their pose,
        get a zero condition, as do the tokens in front of each frame's patch tokens.

        Args:
            aggregator: The frozen aggregator.
            condition: [B, S*P, cond_dim] condition of the patch tokens of the context frames.
            dinov2_condition: [B, S*P, dinov2_cond_dim] condition of the DINOv2 blocks, or None without them.
            n_context: Number of context views S.
            patch_start_idx: Number of tokens in front of the patch tokens of each frame in the global blocks.
        """
        handles = [aggregator.global_blocks[i].register_forward_hook(
            self._global_hook(layer, condition, n_context, patch_start_idx), with_kwargs=True)
            for i, layer in zip(self.layers, self.adapters)]
        handles += [aggregator.patch_embed.blocks[i].register_forward_hook(
            self._dinov2_hook(layer, dinov2_condition, n_context), with_kwargs=True)
            for i, layer in zip(self.dinov2_layers, self.dinov2_adapters)]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @staticmethod
    def _global_hook(layer: AdapterLayer, cond: torch.Tensor, S: int, psi: int):
        def hook(module, args, kwargs, output):
            # The block output is [B, S_total * (psi + P), C].
            B, D = cond.shape[0], cond.shape[-1]
            P = cond.shape[1] // S
            T = psi + P
            if output.shape[1] % T != 0:
                raise ValueError(f"Block tokens {output.shape[1]} are not a multiple of {psi} + {P}.")
            S_total = output.shape[1] // T
            c = cond.reshape(B, S, P, D)
            c = torch.cat([c.new_zeros(B, S, psi, D), c], dim=2)
            if S_total > S:
                c = torch.cat([c, c.new_zeros(B, S_total - S, T, D)], dim=1)
            return layer(output, c.reshape(B, S_total * T, D), kwargs.get("pos"), kwargs.get("mask"))
        return hook

    def _dinov2_hook(self, layer: AdapterLayer, cond: torch.Tensor, S: int):
        prefix = self.dinov2_prefix

        def hook(module, args, kwargs, output):
            # The block output is [B * S_total, prefix + P, C], frames flattened into the batch, context first.
            B, D = cond.shape[0], cond.shape[-1]
            P = cond.shape[1] // S
            if output.shape[0] % B != 0:
                raise ValueError(f"Block batch {output.shape[0]} is not a multiple of {B} scenes.")
            S_total = output.shape[0] // B
            c = cond.reshape(B, S, P, D)
            if S_total > S:
                c = torch.cat([c, c.new_zeros(B, S_total - S, P, D)], dim=1)
            c = c.reshape(B * S_total, P, D)
            return layer(output, torch.cat([c.new_zeros(c.shape[0], prefix, D), c], dim=1))
        return hook
