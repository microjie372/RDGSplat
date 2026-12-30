"""Image and pose metrics of the evaluation scripts, following NAS3R's definitions, and their summaries."""

import json
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F

POSE_THRESHOLDS = [5, 10, 20]


def load_lpips(device: torch.device) -> lpips.LPIPS:
    """LPIPS with VGG features, in eval mode."""
    return lpips.LPIPS(net="vgg").to(device).eval()


def compute_psnr(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """[V, 3, H, W] images in [0, 1] -> [V] PSNR."""
    mse = (gt - pred).pow(2).flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp(min=1e-10))


def compute_ssim(gt: torch.Tensor, pred: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """[V, 3, H, W] images in [0, 1] -> [V] single-scale SSIM with a Gaussian window."""
    coords = torch.arange(window_size, device=gt.device, dtype=gt.dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g.outer(g).expand(gt.shape[1], 1, window_size, window_size)

    def blur(x):
        return F.conv2d(x, window, padding=window_size // 2, groups=x.shape[1])

    mu_gt, mu_pred = blur(gt), blur(pred)
    mu_gt_sq, mu_pred_sq, mu_gt_pred = mu_gt ** 2, mu_pred ** 2, mu_gt * mu_pred
    sigma_gt_sq = blur(gt * gt) - mu_gt_sq
    sigma_pred_sq = blur(pred * pred) - mu_pred_sq
    sigma_gt_pred = blur(gt * pred) - mu_gt_pred
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_gt_pred + c1) * (2 * sigma_gt_pred + c2)) / (
        (mu_gt_sq + mu_pred_sq + c1) * (sigma_gt_sq + sigma_pred_sq + c2))
    return ssim_map.flatten(1).mean(1)


def overlap_tag(overlap: float | None) -> str:
    """NAS3R's overlap bucket of an evaluation-index scene: small, medium, large or ignore."""
    if overlap is None:
        return "ignore"
    if 0.05 <= overlap <= 0.3:
        return "small"
    if overlap <= 0.55:
        return "medium"
    if overlap <= 0.8:
        return "large"
    return "ignore"


def pose_error(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """Translation-direction and rotation error in degrees of two [4, 4] relative camera-to-world poses.

    The translation error is the angle between the translations, folded to [0, 90] since their sign is ambiguous.
    """
    t, t_gt = pred[:3, 3], gt[:3, 3]
    cos_t = np.clip(np.dot(t, t_gt) / (np.linalg.norm(t) * np.linalg.norm(t_gt) + 1e-9), -1.0, 1.0)
    error_t = np.degrees(np.arccos(cos_t))
    error_t = min(error_t, 180 - error_t)
    cos_R = np.clip((np.trace(pred[:3, :3].T @ gt[:3, :3]) - 1) / 2, -1.0, 1.0)
    error_R = np.degrees(np.abs(np.arccos(cos_R)))
    return error_t, error_R


def scene_pose_errors(pred_c2w: np.ndarray, context_c2w: np.ndarray,
                      target_c2w: np.ndarray) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Pose errors of a scene, every pose taken relative to context view 0.

    Args:
        pred_c2w: [S + V, 4, 4] predicted camera-to-world, context views first.
        context_c2w: [S, 4, 4] ground-truth context camera-to-world.
        target_c2w: [V, 4, 4] ground-truth target camera-to-world.

    Returns:
        context: (t, R) error of the last context view.
        targets: (t, R) error of every target view.
    """
    S = context_c2w.shape[0]
    pred_ref, gt_ref = np.linalg.inv(pred_c2w[0]), np.linalg.inv(context_c2w[0])
    context = pose_error(gt_ref @ context_c2w[-1], pred_ref @ pred_c2w[S - 1])
    targets = [pose_error(gt_ref @ target_c2w[v], pred_ref @ pred_c2w[S + v]) for v in range(target_c2w.shape[0])]
    return context, targets


_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def pose_auc(errors: list[float], thresholds: list[int]) -> list[float]:
    """Area under the recall curve of the pose errors up to each threshold, divided by the threshold."""
    errors = np.sort(np.asarray(errors, dtype=np.float64))
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    aucs = []
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        aucs.append(float(_trapezoid(r, x=e) / t))
    return aucs


def summarize_pose(rows: list[dict], prefixes: tuple[str, ...] = ("cxt", "tgt")) -> dict:
    """AUC and median of the pose errors ``{prefix}_e_t``, ``{prefix}_e_R`` and ``{prefix}_e_pose`` of the scenes.

    A field may hold one value per scene or a list per scene; lists are pooled.
    """
    summary = {"n_scenes": len(rows), "thresholds": POSE_THRESHOLDS}
    for prefix in prefixes:
        for kind in ("t", "R", "pose"):
            values = []
            for r in rows:
                v = r[f"{prefix}_e_{kind}"]
                values += v if isinstance(v, list) else [v]
            summary[f"{prefix}_{kind}_auc"] = pose_auc(values, POSE_THRESHOLDS)
            summary[f"{prefix}_e_{kind}_median"] = float(np.median(values))
    return summary


def print_pose(summary: dict, prefixes: tuple[str, ...] = ("cxt", "tgt")) -> None:
    print(f"Pose AUC @ {summary['thresholds']} deg, %  (n={summary['n_scenes']})")
    for prefix in prefixes:
        for kind in ("R", "t", "pose"):
            aucs = ", ".join(f"{x * 100:.1f}" for x in summary[f"{prefix}_{kind}_auc"])
            print(f"  {prefix} {kind:<4} [{aucs}]   median {summary[f'{prefix}_e_{kind}_median']:.2f}")


def summarize_nvs(rows: list[dict], output_dir: Path, name: str) -> None:
    """Writes the per-scene results and prints the mean PSNR, SSIM and LPIPS, overall and per overlap bucket.

    Args:
        rows: One dict per scene with psnr, ssim, lpips (or None) and overlap_tag.
        output_dir: Directory of ``{name}.json``.
        name: File stem, e.g. ``re10k_nvs_scores``.
    """
    path = output_dir / f"{name}.json"
    path.write_text(json.dumps(rows, indent=2))
    if not rows:
        print("No scene produced a result.")
        return

    def means(subset):
        out = [np.mean([r[k] for r in subset]) for k in ("psnr", "ssim")]
        lp = [r["lpips"] for r in subset if r["lpips"] is not None]
        return out + [np.mean(lp) if lp else None]

    psnr, ssim, lp = means(rows)
    print(f"\n{name}  n_scenes={len(rows)}")
    print(f"  PSNR {psnr:.4f}  SSIM {ssim:.4f}  LPIPS " + (f"{lp:.4f}" if lp is not None else "not measured"))
    for tag in ("small", "medium", "large"):
        subset = [r for r in rows if r["overlap_tag"] == tag]
        if subset:
            psnr, ssim, lp = means(subset)
            print(f"  overlap {tag:<6} n={len(subset):<5} PSNR {psnr:.3f}  SSIM {ssim:.3f}  LPIPS "
                  + (f"{lp:.3f}" if lp is not None else "not measured"))
    print(f"  per-scene results -> {path}")
