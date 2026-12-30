"""RDGSplat on a frozen WorldMirror 2.0.

The backbone and all of its heads stay frozen. Each render runs two backbone passes:

    frozen pass    context and target views    -> the frozen model's predictions, the cameras of every frame
    adapted pass   context views only, with a  -> the tokens the render-dedicated heads read
                   TargetAdapter conditioned
                   on the target camera

The render-dedicated heads are copies of the frozen model's own: a GaussianHead (depth and Gaussian feature per
context pixel) and a splat head (Gaussian parameters from the feature). Cameras come from a frozen copy of the
camera head with the frozen model's rotation, gauge-fixed to context view 0, plus the translation of a
ResidualPoseHead.
"""

import contextlib
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyworld2.worldrecon.hyworldmirror.models.layers.mlp import Mlp
from hyworld2.worldrecon.hyworldmirror.models.utils import act_gs, sh_utils
from hyworld2.worldrecon.hyworldmirror.models.utils.camera_utils import vector_to_camera_matrices
from hyworld2.worldrecon.hyworldmirror.models.utils.geometry import depth_to_world_coords_points
from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

CONDITION_RAW_DIM = 6 + 3 + 8  # Plucker rays, image high frequency, target-view state
FRAME_CONDITION_RAW_DIM = 6 + 3  # the part a single frame defines


def load_worldmirror(pretrained: str, subfolder: str, ckpt_path: str | None = None):
    """Loads the frozen WorldMirror 2.0.

    Args:
        pretrained: Hugging Face repo id or local directory.
        subfolder: Subfolder of the model inside ``pretrained``.
        ckpt_path: Optional state dict loaded strictly on top of the pretrained weights.

    Returns:
        model: WorldMirror 2.0 in eval mode, with the raw per-pixel Gaussians kept (no internal voxel merge).
        device: Its device.
    """
    pipeline = WorldMirrorPipeline.from_pretrained(pretrained, subfolder=subfolder)
    model = getattr(pipeline.model, "module", pipeline.model)
    if ckpt_path is not None:
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
    model.eval()
    model.gs_renderer.enable_prune = False
    return model, pipeline.device


@torch.no_grad()
def frozen_depth(model: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    """Depth of the frozen WorldMirror 2.0 with every frame a context view.

    Args:
        model: The frozen WorldMirror 2.0.
        imgs: [1, S, 3, H, W] images in [0, 1].

    Returns:
        [S, H, W] depth.
    """
    if model.enable_bf16:
        imgs = imgs.to(torch.bfloat16)
    is_target = torch.zeros(1, imgs.shape[1], dtype=torch.bool, device=imgs.device)
    depth = model(views={"img": imgs, "is_target": is_target}, cond_flags=[0, 0, 0], is_inference=False)["depth"]
    depth = depth.float()
    return (depth[..., 0] if depth.dim() == 5 else depth)[0]


# ---------------------------------------------------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------------------------------------------------

class GaussianHead(nn.Module):
    """Render-dedicated depth and Gaussian feature of every context pixel.

    Args:
        depth_head: Copy of the frozen model's depth head (DPTHead); predicts depth along each pixel ray.
        feature_head: Copy of the frozen model's Gaussian feature head (DPTHead).
    """

    def __init__(self, depth_head: nn.Module, feature_head: nn.Module) -> None:
        super().__init__()
        self.depth_head = depth_head
        self.feature_head = feature_head

    def depth(self, tokens: list[torch.Tensor], imgs: torch.Tensor, patch_start_idx: int,
              n_context: int) -> torch.Tensor:
        """
        Args:
            tokens: Backbone tokens of the context views, one [B, S, T, C] tensor per layer the head reads.
            imgs: [B, S_total, 3, H, W] images, context views first.
            patch_start_idx: Index of the first patch token.
            n_context: Number of context views S.

        Returns:
            [B, S, H, W] depth.
        """
        B, _, _, H, W = imgs.shape
        fused = self.depth_head._extract_fused_features(tokens, B=B, S=n_context, H=H, W=W,
                                                        patch_start_idx=patch_start_idx, frame_start=0,
                                                        frame_end=n_context)
        raw = self.depth_head.scratch.output_conv2(fused.float().contiguous())
        depth = self.depth_head.activate_head(raw, activation=self.depth_head.activation)[0]
        return depth.reshape(B, n_context, H, W)

    def forward(self, tokens: list[torch.Tensor], imgs: torch.Tensor, patch_start_idx: int,
                n_context: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens: Backbone tokens of the context views, one [B, S, T, C] tensor per layer the heads read.
            imgs: [B, S_total, 3, H, W] images, context views first.
            patch_start_idx: Index of the first patch token.
            n_context: Number of context views S.

        Returns:
            depth: [B, S, H, W] depth.
            features: [B, S, C, H, W] Gaussian features.
        """
        depth = self.depth(tokens, imgs, patch_start_idx, n_context)
        features = self.feature_head._forward_impl(tokens, imgs, patch_start_idx, frame_start=0,
                                                   frame_end=n_context)[0]
        return depth, features


class ResidualPoseHead(nn.Module):
    """Residual translation of every frame on top of the frozen camera head's pose.

    The camera token of each frame in the frozen joint pass queries the camera tokens of the context views in the
    adapted pass. The output layer starts at zero, so the head starts from the frozen pose.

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
        self.mlp = Mlp(in_features=dim_qkv, hidden_features=int(dim_qkv * hidden_ratio), out_features=3, drop=0)
        nn.init.zeros_(self.mlp.fc2.weight)
        nn.init.zeros_(self.mlp.fc2.bias)

    def forward(self, joint_tokens: list[torch.Tensor], context_tokens: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            joint_tokens: Tokens of the frozen joint pass, one [B, S + V, T, C] tensor per layer.
            context_tokens: Tokens of the adapted pass, one [B, S, T, C] tensor per layer.

        Returns:
            [B, S + V, 3] residual translation of every frame.
        """
        q = self.q_norm(joint_tokens[-1][:, :, 0].float().detach())
        kv = self.kv_norm(context_tokens[-1][:, :, 0].float())
        q = self.to_q(q.transpose(1, 2)).transpose(1, 2)
        k = self.to_k(kv.transpose(1, 2)).transpose(1, 2)
        v = self.to_v(kv.transpose(1, 2)).transpose(1, 2)
        attn = torch.softmax(q @ k.transpose(1, 2) * self.scale, dim=-1)
        return self.mlp(q + attn @ v)


def pose_residual_penalty(residual: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """Mean squared residual translation relative to the length of each frame's own translation.

    Args:
        residual: [B, S + V, 3] residual translation.
        anchor: [B, S + V, 3] gauge-fixed translation the residual is added to.

    Returns:
        Scalar penalty over every frame but the gauge frame 0.
    """
    scale = anchor[:, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (residual[:, 1:] / scale).pow(2).mean()


# ---------------------------------------------------------------------------------------------------------------------
# Target condition
# ---------------------------------------------------------------------------------------------------------------------

def plucker_rays(c2w: torch.Tensor, K: torch.Tensor, H: int, W: int, grid: int) -> torch.Tensor:
    """Plucker coordinates (d, o x d) of the pixel rays of one camera, pooled to the token grid.

    Args:
        c2w: [4, 4] camera-to-world.
        K: [3, 3] intrinsics in pixels.
        H: Image height.
        W: Image width.
        grid: Token grid size.

    Returns:
        [1, grid^2, 6].
    """
    dev, dt = c2w.device, c2w.dtype
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=dt), torch.arange(W, device=dev, dtype=dt),
                            indexing="ij")
    x = (xs - K[0, 2]) / K[0, 0]
    y = (ys - K[1, 2]) / K[1, 1]
    d_cam = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    d = F.normalize(d_cam @ c2w[:3, :3].T, dim=-1, eps=1e-8)
    o = c2w[:3, 3].view(1, 1, 3).expand_as(d)
    m = torch.cross(o, d, dim=-1)
    pl = torch.cat([d, m], dim=-1).permute(2, 0, 1)[None]
    pl = F.adaptive_avg_pool2d(pl, (grid, grid))
    pl = torch.cat([F.normalize(pl[:, :3], dim=1, eps=1e-8), pl[:, 3:]], dim=1)
    return pl.flatten(2).transpose(1, 2)


def image_high_frequency(imgs: torch.Tensor, grid: int) -> torch.Tensor:
    """Absolute difference between the image and a blurred copy, pooled to the token grid.

    Args:
        imgs: [B, S, 3, H, W].
        grid: Token grid size.

    Returns:
        [B*S, grid^2, 3].
    """
    B, S, C, H, W = imgs.shape
    x = imgs.reshape(B * S, C, H, W)
    hf = (x - F.avg_pool2d(x, 5, stride=1, padding=2)).abs()
    hf = F.adaptive_avg_pool2d(hf, (grid, grid))
    return hf.flatten(2).transpose(1, 2)


def fourier(v: torch.Tensor, n_freq: int = 4) -> torch.Tensor:
    """[..., C] -> [..., C * (1 + 2 * n_freq)]: the input, then sin and cos at frequencies 2^0 .. 2^(n_freq - 1)."""
    out = [v]
    for i in range(n_freq):
        out += [torch.sin(2 ** i * v), torch.cos(2 ** i * v)]
    return torch.cat(out, dim=-1)


def target_view_state(points: torch.Tensor, target_c2w: torch.Tensor, target_K: torch.Tensor, H: int, W: int,
                      grid: int, context_c2w: torch.Tensor) -> torch.Tensor:
    """Where each context pixel's Gaussian lands in one target view, pooled to the token grid.

    Channels, each in [-1, 1]: projected (u, v), inside the frame, log depth relative to the median context
    depth, log ratio of target to context depth, cosine between the context and target viewing rays, z-buffer
    visibility, and the number of Gaussians that share its target pixel.

    Args:
        points: [S*H*W, 3] world position of every context pixel's Gaussian.
        target_c2w: [4, 4] target camera-to-world.
        target_K: [3, 3] target intrinsics in pixels.
        H: Image height.
        W: Image width.
        grid: Token grid size.
        context_c2w: [S, 4, 4] context camera-to-world.

    Returns:
        [S*grid^2, 8].
    """
    S = context_c2w.shape[0]
    P = H * W
    dev = points.device
    w2c = torch.inverse(target_c2w.float())
    cam = (points.float() @ w2c[:3, :3].T) + w2c[:3, 3]
    z = cam[:, 2].clamp_min(1e-6)
    uv = (cam[:, :2] / z[:, None]) @ target_K.float()[:2, :2].T + target_K.float()[:2, 2]
    u = uv[:, 0] / (W - 1) * 2 - 1
    v = uv[:, 1] / (H - 1) * 2 - 1
    inside = ((u.abs() <= 1) & (v.abs() <= 1)).float()
    u = u.clamp(-1, 1)
    v = v.clamp(-1, 1)

    context_w2c = torch.inverse(context_c2w.float())
    pv = points.float().reshape(S, P, 3)
    z_ctx = ((pv @ context_w2c[:, :3, :3].transpose(1, 2))
             + context_w2c[:, None, :3, 3])[..., 2].reshape(-1).clamp_min(1e-6)

    d_t = F.normalize(points.float() - target_c2w.float()[:3, 3], dim=-1)
    d_c = F.normalize(pv - context_c2w.float()[:, None, :3, 3], dim=-1).reshape(-1, 3)
    cos = (d_t * d_c).sum(-1)

    px = (((u + 1) / 2 * (W - 1)).round().clamp(0, W - 1).long()
          + ((v + 1) / 2 * (H - 1)).round().clamp(0, H - 1).long() * W)
    px = torch.where(inside > 0, px, torch.full_like(px, H * W))
    zbuf = torch.full((H * W + 1,), float("inf"), device=dev)
    zbuf.scatter_reduce_(0, px, z, reduce="amin", include_self=True)
    visible = (z <= zbuf[px] * 1.01).float() * inside
    count = torch.zeros((H * W + 1,), device=dev)
    count.scatter_add_(0, px, torch.ones_like(z))

    z_scale = z_ctx.median().clamp_min(1e-6)
    depth_norm = torch.tanh((z / z_scale).log())
    depth_ratio = torch.tanh((z / z_ctx).log())
    crowding = torch.tanh(count[px].log1p())

    feat = torch.stack([u, v, inside, depth_norm, depth_ratio, cos, visible, crowding], dim=-1)
    feat = feat.reshape(S, H, W, 8).permute(0, 3, 1, 2)
    feat = F.adaptive_avg_pool2d(feat, (grid, grid))
    return feat.flatten(2).transpose(1, 2).reshape(S * grid * grid, 8)


def frame_condition(imgs: torch.Tensor, context_c2w: torch.Tensor, context_K: torch.Tensor, grid: int,
                    n_freq: int = 4) -> torch.Tensor:
    """Per-patch-token condition each context frame defines on its own: Plucker rays and image high frequency.

    Args:
        imgs: [B, S_total, 3, H, W] images, context views first.
        context_c2w: [B, S, 4, 4] context camera-to-world.
        context_K: [B, S, 3, 3] context intrinsics in pixels.
        grid: Token grid size.
        n_freq: Fourier frequencies.

    Returns:
        [B, S*grid^2, FRAME_CONDITION_RAW_DIM * (1 + 2 * n_freq)].
    """
    B, S = context_c2w.shape[:2]
    H, W = imgs.shape[-2:]
    rays = torch.stack([torch.cat([plucker_rays(context_c2w[b, s], context_K[b, s], H, W, grid)
                                   for s in range(S)], dim=1).squeeze(0) for b in range(B)], 0)
    hf = image_high_frequency(imgs[:, :S], grid)
    hf = hf.reshape(B, -1, hf.shape[-1])
    return torch.cat([fourier(rays, n_freq), fourier(hf, n_freq)], dim=-1)


def target_condition(imgs: torch.Tensor, context_c2w: torch.Tensor, context_K: torch.Tensor,
                     target_c2w: torch.Tensor, target_K: torch.Tensor, points: torch.Tensor, grid: int,
                     n_freq: int = 4) -> torch.Tensor:
    """Per-patch-token condition of the backbone blocks: the frame condition and the target-view state.

    The target-view state is averaged over the given targets.

    Args:
        imgs: [B, S_total, 3, H, W] images, context views first.
        context_c2w: [B, S, 4, 4] context camera-to-world.
        context_K: [B, S, 3, 3] context intrinsics in pixels.
        target_c2w: [B, V, 4, 4] target camera-to-world.
        target_K: [B, V, 3, 3] target intrinsics in pixels.
        points: [B*S*H*W, 3] world position of every context pixel's Gaussian.
        grid: Token grid size.
        n_freq: Fourier frequencies.

    Returns:
        [B, S*grid^2, CONDITION_RAW_DIM * (1 + 2 * n_freq)].
    """
    B, S = context_c2w.shape[:2]
    H, W = imgs.shape[-2:]
    points = points.reshape(B, S * H * W, 3)
    state = torch.stack([torch.stack([target_view_state(points[b], target_c2w[b, v], target_K[b, v], H, W, grid,
                                                        context_c2w[b])
                                      for v in range(target_c2w.shape[1])], 0).mean(0) for b in range(B)], 0)
    return torch.cat([frame_condition(imgs, context_c2w, context_K, grid, n_freq), fourier(state, n_freq)], dim=-1)


# ---------------------------------------------------------------------------------------------------------------------
# Target adapter
# ---------------------------------------------------------------------------------------------------------------------

class LayerScale(nn.Module):
    """Learnable per-channel scale of a residual branch (CaiT).

    Args:
        dim: Channels.
        init: Initial scale.
    """

    def __init__(self, dim: int, init: float = 1e-3) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


class AdapterLayer(nn.Module):
    """x + LayerScale(block(x + proj(condition))), where ``block`` is a copy of the pretrained block it follows.

    Args:
        block: Copy of the backbone or patch-encoder block this layer follows.
        dim: Token channels.
        cond_dim: Condition channels.
        layerscale_init: Initial LayerScale.
        uses_pos: Whether the block takes rotary positions (backbone blocks do, patch-encoder blocks do not).
    """

    def __init__(self, block: nn.Module, dim: int, cond_dim: int, layerscale_init: float = 1e-3,
                 uses_pos: bool = True) -> None:
        super().__init__()
        self.block = block
        self.cond_proj = Mlp(cond_dim, hidden_features=dim * 4, out_features=dim)
        self.scale = LayerScale(dim, init=layerscale_init)
        self.uses_pos = uses_pos

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        cond_x = x + self.cond_proj(cond).to(x.dtype)
        out = self.block(cond_x, pos=pos) if self.uses_pos else self.block(cond_x)
        return x + self.scale(out)


class TargetAdapter(nn.Module):
    """Target-conditioned adapter: an AdapterLayer after each sampled backbone block and patch-encoder block.

    The layers are applied by forward hooks inside ``conditioned``, so the backbone is untouched outside it.

    Args:
        model: The frozen WorldMirror 2.0, whose blocks the layers copy.
        condition_freq: Fourier frequencies of the condition.
        layers: Global blocks of the backbone to adapt (default: the blocks the dense heads read).
        dinov2_layers: Blocks of the DINOv2 patch encoder to adapt with the frame condition, or None.
        layerscale_init: Initial LayerScale.
    """

    def __init__(self, model: nn.Module, condition_freq: int = 4, layers: list[int] | None = None,
                 dinov2_layers: list[int] | None = None, layerscale_init: float = 1e-3) -> None:
        super().__init__()
        vgt = model.visual_geometry_transformer
        self.layers = sorted(layers if layers is not None else vgt.intermediate_idxs)
        self.cond_dim = CONDITION_RAW_DIM * (1 + 2 * condition_freq)
        self.adapters = nn.ModuleList([
            AdapterLayer(copy.deepcopy(vgt.global_blocks[i]), model.embed_dim, self.cond_dim, layerscale_init)
            for i in self.layers])

        self.dinov2_layers = sorted(dinov2_layers) if dinov2_layers else []
        self.dinov2_cond_dim = FRAME_CONDITION_RAW_DIM * (1 + 2 * condition_freq)
        self.dinov2_prefix = 1 + getattr(vgt.patch_embed, "num_register_tokens", 0)
        self.dinov2_adapters = nn.ModuleList()
        if self.dinov2_layers:
            blocks = vgt.patch_embed.blocks
            dim = blocks[0].norm1.normalized_shape[0]
            self.dinov2_adapters = nn.ModuleList([
                AdapterLayer(copy.deepcopy(blocks[i]), dim, self.dinov2_cond_dim, layerscale_init, uses_pos=False)
                for i in self.dinov2_layers])

    @contextlib.contextmanager
    def conditioned(self, vgt: nn.Module, condition: torch.Tensor, dinov2_condition: torch.Tensor | None,
                    n_context: int, patch_start_idx: int):
        """Within this context, every forward pass of ``vgt`` over the context views is target-adapted.

        Args:
            vgt: The frozen backbone (``model.visual_geometry_transformer``).
            condition: [B, S*P, cond_dim] condition of every patch token of the backbone blocks.
            dinov2_condition: [B, S*P, dinov2_cond_dim] condition of the patch encoder, or None without its layers.
            n_context: Number of context views S.
            patch_start_idx: Number of tokens in front of the patch tokens of each frame in the backbone blocks.
        """
        # Zero condition on the tokens in front of each frame's patch tokens.
        B, D = condition.shape[0], condition.shape[-1]
        cond = condition.reshape(B, n_context, -1, D)
        cond = torch.cat([cond.new_zeros(B, n_context, patch_start_idx, D), cond], dim=2).reshape(B, -1, D)
        handles = [vgt.global_blocks[i].register_forward_hook(self._hook(layer, cond), with_kwargs=True)
                   for i, layer in zip(self.layers, self.adapters)]
        if self.dinov2_layers:
            D = dinov2_condition.shape[-1]
            frame_cond = dinov2_condition.reshape(B * n_context, -1, D)
            frame_cond = torch.cat([frame_cond.new_zeros(B * n_context, self.dinov2_prefix, D), frame_cond], dim=1)
            handles += [vgt.patch_embed.blocks[i].register_forward_hook(self._hook(layer, frame_cond),
                                                                        with_kwargs=True)
                        for i, layer in zip(self.dinov2_layers, self.dinov2_adapters)]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @staticmethod
    def _hook(layer: AdapterLayer, cond: torch.Tensor):
        def hook(module, args, kwargs, output):
            if cond.shape[:2] != output.shape[:2]:
                raise ValueError(f"Block output {tuple(output.shape[:2])} does not match the condition "
                                 f"{tuple(cond.shape[:2])}.")
            return layer(output, cond, kwargs.get("pos"))
        return hook

    def new_params(self) -> list[nn.Parameter]:
        """Parameters initialized from scratch: every condition projection and LayerScale."""
        blocks = {id(p) for layer in list(self.adapters) + list(self.dinov2_adapters) for p in layer.block.parameters()}
        return [p for p in self.parameters() if id(p) not in blocks]

    def pretrained_params(self) -> list[nn.Parameter]:
        """Parameters of the copied pretrained blocks."""
        return [p for layer in list(self.adapters) + list(self.dinov2_adapters) for p in layer.block.parameters()]


# ---------------------------------------------------------------------------------------------------------------------
# Cameras and Gaussians
# ---------------------------------------------------------------------------------------------------------------------

def render_cameras(camera_head: nn.Module, joint_tokens: list[torch.Tensor], frozen_c2w: torch.Tensor, H: int,
                   W: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cameras of every frame, gauge-fixed to context view 0.

    Translation and intrinsics come from ``camera_head`` on the joint tokens, rotation from the frozen model.

    Args:
        camera_head: Camera head on the joint tokens.
        joint_tokens: Tokens of the frozen joint pass, one [B, S + V, T, C] tensor per layer.
        frozen_c2w: [B, S + V, 4, 4] the frozen model's camera-to-world.
        H: Image height.
        W: Image width.

    Returns:
        c2w: [B, S + V, 4, 4] camera-to-world.
        K: [B, S + V, 3, 3] intrinsics in pixels.
    """
    w2c, K = vector_to_camera_matrices(camera_head(joint_tokens, steps=4)[-1], image_hw=(H, W))
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=w2c.device, dtype=w2c.dtype).view(1, 1, 1, 4)
    c2w = torch.linalg.inv(torch.cat([w2c, bottom.expand(w2c.shape[0], w2c.shape[1], 1, 4)], dim=2))
    c2w = c2w.clone()
    c2w[..., :3, :3] = frozen_c2w.detach()[..., :3, :3]
    return torch.inverse(c2w[:, 0])[:, None] @ c2w, K


def add_pose_residual(c2w: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Adds a residual translation to every frame but the gauge frame 0.

    Args:
        c2w: [B, S + V, 4, 4] gauge-fixed camera-to-world.
        residual: [B, S + V, 3] residual translation.

    Returns:
        [B, S + V, 4, 4] camera-to-world.
    """
    c2w = c2w.clone()
    c2w[:, 1:, :3, 3] = c2w[:, 1:, :3, 3] + residual[:, 1:]
    return c2w


def unproject(depth: torch.Tensor, c2w: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """World position of every pixel.

    Args:
        depth: [B, S, H, W] depth.
        c2w: [B, S, 4, 4] camera-to-world.
        K: [B, S, 3, 3] intrinsics in pixels.

    Returns:
        [B, S*H*W, 3].
    """
    B, S, H, W = depth.shape
    points, _, _ = depth_to_world_coords_points(depth.reshape(B * S, H, W), c2w.reshape(B * S, 4, 4),
                                                K.reshape(B * S, 3, 3))
    return points.reshape(B, S * H * W, 3)


def decode_gaussians(model: nn.Module, splat_head: nn.Module, means: torch.Tensor, features: torch.Tensor,
                     imgs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Gaussians of the context pixels from their features, with the activations of the frozen renderer.

    The zeroth SH band starts from the pixel colour; the splat head predicts the residual.

    Args:
        model: The frozen WorldMirror 2.0.
        splat_head: Copy of the frozen model's Gaussian parameter head.
        means: [B, S*H*W, 3] Gaussian positions.
        features: [B, S, C, H, W] Gaussian features.
        imgs: [B, S_total, 3, H, W] images, context views first.

    Returns:
        dict of [B, S*H*W, ...] means, quats, scales, opacities, sh and weights.
    """
    B, S, C, H, W = features.shape
    N = S * H * W
    nums_sh = model.gs_renderer.nums_sh
    params = splat_head(features.reshape(B * S, C, H, W)).permute(0, 2, 3, 1).reshape(B, N, -1)
    quats, scales, opacities, sh, weights = torch.split(params, [4, 3, 1, nums_sh * 3, 1], dim=-1)
    residual_sh = act_gs.reg_dense_sh(sh.reshape(B, N, nums_sh * 3))
    base_sh = torch.zeros_like(residual_sh)
    base_sh[..., 0, :] = sh_utils.RGB2SH(imgs[:, :S].permute(0, 1, 3, 4, 2).reshape(B, N, 3))
    return {
        "means": means,
        "quats": act_gs.reg_dense_rotation(quats.reshape(B, N, 4)),
        "scales": act_gs.reg_dense_scales(scales.reshape(B, N, 3)).clamp_max(0.3),
        "opacities": act_gs.reg_dense_opacities(opacities.reshape(B, N)),
        "sh": base_sh + residual_sh,
        "weights": act_gs.reg_dense_weights(weights.reshape(B, N)),
    }


def rasterize(model: nn.Module, gaussians: dict[str, torch.Tensor], c2w: torch.Tensor, K: torch.Tensor,
              baseline: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, float]:
    """Merges the Gaussians in the frozen renderer's voxels and renders them.

    Positions, scales and camera translations are rescaled by the context baseline before rasterization, which
    preserves the image and keeps every scene at the same numerical scale.

    Args:
        model: The frozen WorldMirror 2.0.
        gaussians: dict of [B, N, ...] Gaussian parameters.
        c2w: [B, V, 4, 4] camera-to-world of the views to render.
        K: [B, V, 3, 3] their intrinsics in pixels.
        baseline: [B] distance between the first and last context camera.
        H: Image height.
        W: Image width.

    Returns:
        colors: [B, V, H, W, 3] renders.
        n_points: Mean number of Gaussians per scene after the merge.
    """
    renderer = model.gs_renderer
    merged = renderer.prune_gs(gaussians, voxel_size=renderer.voxel_size)
    B = len(merged["means"])
    near = 0.1 / baseline.clamp(min=1e-6)
    scale = 1 / near
    viewmats = c2w.clone()
    viewmats[..., :3, 3] = viewmats[..., :3, 3] * scale[:, None, None]
    colors, _, _ = renderer.rasterizer.rasterize_batches(
        [merged["means"][b] * scale[b] for b in range(B)], merged["quats"],
        [merged["scales"][b] * scale[b] for b in range(B)], merged["opacities"], merged["sh"],
        viewmats, K, width=W, height=H, sh_degree=renderer.sh_degree)
    n_points = sum(m.shape[0] for m in merged["means"]) / B
    return colors, n_points


# ---------------------------------------------------------------------------------------------------------------------
# RDGSplat
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class FrozenPass:
    """Outputs of the frozen pass over a batch of scenes, shared by every target render.

    Attributes:
        predictions: Outputs of the frozen model.
        joint_tokens: Backbone tokens of the context and target views, one [B, S + V, T, C] tensor per layer.
        c2w: [B, S + V, 4, 4] gauge-fixed camera-to-world of every frame, before the residual translation.
        K: [B, S + V, 3, 3] intrinsics in pixels.
        points: [B*S*H*W, 3] Gaussian positions from the frozen context tokens, for the target condition.
    """

    predictions: dict
    joint_tokens: list[torch.Tensor]
    c2w: torch.Tensor
    K: torch.Tensor
    points: torch.Tensor


@dataclass
class RenderOutput:
    """A render of the target views.

    Attributes:
        colors: [B, V, H, W, 3] renders.
        c2w: [B, S + V, 4, 4] camera-to-world the render used.
        pose_residual: [B, S + V, 3] residual translation, or None without the residual pose head.
        anchor: [B, S + V, 3] translation the residual is added to, or None.
        n_points: Mean number of Gaussians per scene after the voxel merge.
    """

    colors: torch.Tensor
    c2w: torch.Tensor
    pose_residual: torch.Tensor | None
    anchor: torch.Tensor | None
    n_points: float


class RDGSplat(nn.Module):
    """Render-dedicated Gaussians and a target-conditioned adapter on a frozen WorldMirror 2.0.

    Args:
        backbone: The frozen WorldMirror 2.0 (``load_worldmirror``). It stays in eval mode, and ``checkpoint``
            saves only the modules this class adds.
        condition_freq: Fourier frequencies of the target condition.
        adapter_layers: Global blocks of the backbone to adapt (default: the blocks the dense heads read).
        dinov2_layers: Blocks of the DINOv2 patch encoder to adapt, or None.
        layerscale_init: Initial LayerScale of the adapter layers.
        residual_pose: Whether to add the residual pose head.
    """

    def __init__(self, backbone: nn.Module, condition_freq: int = 4, adapter_layers: list[int] | None = None,
                 dinov2_layers: list[int] | None = None, layerscale_init: float = 1e-3,
                 residual_pose: bool = True) -> None:
        super().__init__()
        backbone.requires_grad_(False)
        self.backbone = backbone
        self.condition_freq = condition_freq
        self.gaussian_head = GaussianHead(copy.deepcopy(backbone.depth_head), copy.deepcopy(backbone.gs_head))
        self.camera_head = copy.deepcopy(backbone.cam_head)
        self.splat_head = copy.deepcopy(backbone.gs_renderer.gs_head)
        self.residual_pose_head = None
        if residual_pose:
            self.residual_pose_head = ResidualPoseHead(dim_in=backbone.cam_head.token_norm.normalized_shape[0])
        self.target_adapter = TargetAdapter(backbone, condition_freq, adapter_layers, dinov2_layers, layerscale_init)
        for module in (self.gaussian_head, self.splat_head, self.residual_pose_head, self.target_adapter):
            if module is not None:
                module.requires_grad_(True)

        self._joint_tokens = None
        self._joint_frames = 0
        backbone.register_forward_pre_hook(self._reset_joint_tokens)
        backbone.visual_geometry_transformer.register_forward_hook(self._keep_joint_tokens)

    def _reset_joint_tokens(self, module, args):
        self._joint_tokens, self._joint_frames = None, 0

    def _keep_joint_tokens(self, module, args, output):
        # Within one model call the joint pass has the most frames.
        if args[0].shape[1] >= self._joint_frames:
            self._joint_tokens, self._joint_frames = output[0], args[0].shape[1]

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self.camera_head.eval()
        return self

    def config(self) -> dict:
        """Settings that rebuild this module around a backbone."""
        return {
            "condition_freq": self.condition_freq,
            "adapter_layers": self.target_adapter.layers,
            "dinov2_layers": self.target_adapter.dinov2_layers,
            "residual_pose": self.residual_pose_head is not None,
        }

    def checkpoint(self) -> dict:
        """The trained modules and the settings that rebuild them (not the backbone)."""
        return {
            "gaussian_head": self.gaussian_head.state_dict(),
            "camera_head": self.camera_head.state_dict(),
            "splat_head": self.splat_head.state_dict(),
            "target_adapter": self.target_adapter.state_dict(),
            "residual_pose_head": None if self.residual_pose_head is None else self.residual_pose_head.state_dict(),
            **self.config(),
        }

    def load_checkpoint(self, ckpt: dict) -> None:
        """Loads the trained modules of ``checkpoint()``."""
        self.gaussian_head.load_state_dict(ckpt["gaussian_head"])
        self.camera_head.load_state_dict(ckpt["camera_head"])
        self.splat_head.load_state_dict(ckpt["splat_head"])
        self.target_adapter.load_state_dict(ckpt["target_adapter"])
        if self.residual_pose_head is not None:
            self.residual_pose_head.load_state_dict(ckpt["residual_pose_head"])

    @classmethod
    def from_checkpoint(cls, backbone: nn.Module, path: str) -> "RDGSplat":
        """Builds the modules a checkpoint holds around ``backbone`` and loads them."""
        ckpt = torch.load(path, map_location="cpu")
        rdgsplat = cls(backbone, condition_freq=ckpt["condition_freq"], adapter_layers=ckpt["adapter_layers"],
                       dinov2_layers=ckpt["dinov2_layers"], residual_pose=ckpt["residual_pose"])
        rdgsplat.load_checkpoint(ckpt)
        return rdgsplat

    @torch.no_grad()
    def frozen_pass(self, imgs: torch.Tensor, n_context: int) -> FrozenPass:
        """Runs the frozen model over the context and target views.

        Args:
            imgs: [B, S + V, 3, H, W] images in [0, 1], context views first.
            n_context: Number of context views S.

        Returns:
            FrozenPass.
        """
        B, S_total, _, H, W = imgs.shape
        is_target = torch.zeros(B, S_total, dtype=torch.bool, device=imgs.device)
        is_target[:, n_context:] = True
        predictions = self.backbone(views={"img": imgs, "is_target": is_target}, cond_flags=[0, 0, 0],
                                    is_inference=False)
        joint_tokens = self._joint_tokens
        c2w, K = render_cameras(self.camera_head, joint_tokens, predictions["camera_poses"], H, W)
        depth = self.gaussian_head.depth(predictions["aggregator_tokens"], imgs,
                                         predictions["aggregator_patch_start_idx"], n_context)
        points = unproject(depth, c2w[:, :n_context], K[:, :n_context]).reshape(-1, 3)
        return FrozenPass(predictions, joint_tokens, c2w, K, points)

    def adapted_tokens(self, frozen: FrozenPass, imgs: torch.Tensor, n_context: int,
                       target: int | None = None) -> list[torch.Tensor]:
        """Backbone tokens of the context views, adapted to the target cameras.

        Args:
            frozen: The frozen pass of these images.
            imgs: [B, S + V, 3, H, W] images in [0, 1], context views first.
            n_context: Number of context views S.
            target: Index of the one target to condition on, or None for all targets.

        Returns:
            One [B, S, T, C] tensor per backbone layer the heads read.
        """
        S = n_context
        p = frozen.predictions
        targets = slice(S, None) if target is None else slice(S + target, S + target + 1)
        grid = imgs.shape[-2] // self.backbone.patch_size
        context_c2w = p["context_camera_poses"][:, :S].detach()
        context_K = p["context_camera_intrs"][:, :S].detach()
        condition = target_condition(imgs, context_c2w, context_K, p["rendered_extrinsics"][:, targets].detach(),
                                     p["rendered_intrinsics"][:, targets].detach(), frozen.points, grid,
                                     self.condition_freq)
        dinov2_condition = None
        if self.target_adapter.dinov2_layers:
            dinov2_condition = frame_condition(imgs, context_c2w, context_K, grid, self.condition_freq)
        context_imgs = imgs[:, :S].to(torch.bfloat16) if self.backbone.enable_bf16 else imgs[:, :S]
        vgt = self.backbone.visual_geometry_transformer
        with self.target_adapter.conditioned(vgt, condition, dinov2_condition, S, p["aggregator_patch_start_idx"]):
            tokens, _ = vgt(context_imgs, enable_bf16=self.backbone.enable_bf16)
        return tokens

    def render(self, frozen: FrozenPass, imgs: torch.Tensor, n_context: int, baseline: torch.Tensor,
               target: int | None = None) -> RenderOutput:
        """Renders the target views from the context views.

        Args:
            frozen: The frozen pass of these images.
            imgs: [B, S + V, 3, H, W] images in [0, 1], context views first.
            n_context: Number of context views S.
            baseline: [B] distance between the first and last context camera.
            target: Index of the one target to condition on and render, or None for all targets.

        Returns:
            RenderOutput.
        """
        S = n_context
        H, W = imgs.shape[-2:]
        targets = slice(S, None) if target is None else slice(S + target, S + target + 1)
        tokens = self.adapted_tokens(frozen, imgs, S, target)
        c2w, residual, anchor = frozen.c2w, None, None
        if self.residual_pose_head is not None:
            residual = self.residual_pose_head(frozen.joint_tokens, tokens)
            anchor = c2w[..., :3, 3]
            c2w = add_pose_residual(c2w, residual)
        depth, features = self.gaussian_head(tokens, imgs, frozen.predictions["aggregator_patch_start_idx"], S)
        gaussians = decode_gaussians(self.backbone, self.splat_head, unproject(depth, c2w[:, :S], frozen.K[:, :S]),
                                     features, imgs)
        colors, n_points = rasterize(self.backbone, gaussians, c2w[:, targets], frozen.K[:, targets], baseline, H, W)
        return RenderOutput(colors, c2w, residual, anchor, n_points)
