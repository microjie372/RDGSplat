"""Per-patch-token condition of the target adapter on NAS3R.

Context-ray Plucker coordinates (6), image high frequency (3) and where each context pixel's Gaussian lands in the
target view (8). NAS3R's intrinsics are normalized by the image size, so pixel grids are built in [0, 1].
"""

import torch
import torch.nn.functional as F

CONDITION_RAW_DIM = 6 + 3 + 8  # Plucker rays, image high frequency, target-view state
FRAME_CONDITION_RAW_DIM = 6 + 3  # the part a single frame defines


def plucker_rays(c2w: torch.Tensor, K: torch.Tensor, H: int, W: int, grid: int) -> torch.Tensor:
    """Plucker coordinates (d, o x d) of the pixel rays of one camera, pooled to the token grid.

    Args:
        c2w: [4, 4] camera-to-world.
        K: [3, 3] normalized intrinsics.
        H: Image height.
        W: Image width.
        grid: Token grid size.

    Returns:
        [1, grid^2, 6].
    """
    dev, dt = c2w.device, c2w.dtype
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=dt) / H, torch.arange(W, device=dev, dtype=dt) / W,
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
        target_K: [3, 3] normalized target intrinsics.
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
    u = uv[:, 0] * 2 - 1
    v = uv[:, 1] * 2 - 1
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
        imgs: [B, S, 3, H, W] context images.
        context_c2w: [B, S, 4, 4] context camera-to-world.
        context_K: [B, S, 3, 3] normalized context intrinsics.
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
    """Per-patch-token condition of the global blocks: the frame condition and the target-view state.

    The target-view state is averaged over the given targets.

    Args:
        imgs: [B, S, 3, H, W] context images.
        context_c2w: [B, S, 4, 4] context camera-to-world.
        context_K: [B, S, 3, 3] normalized context intrinsics.
        target_c2w: [B, V, 4, 4] target camera-to-world.
        target_K: [B, V, 3, 3] normalized target intrinsics.
        points: [B, S, H, W, 3] world position of every context pixel's Gaussian.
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
