"""Novel view synthesis of the frozen WorldMirror 2.0 under NAS3R's protocol.

The context and target views go through one forward pass, so the model predicts the target cameras; the Gaussians
come from the context views alone and are rendered at the predicted target cameras. Their positions come from the
depth head on the context-only tokens (``--means depth_head``) or from the Gaussian head's own depth
(``--means gs_depth``); everything else is the frozen model's own.

Usage:
    python eval/nvs/launch_baseline.py --chunks_dir ./datasets/re10k/test \\
        --eval_index ./assets/evaluation_index_re10k.json --output_dir outputs/eval/re10k_wm2
"""

import argparse
from pathlib import Path

import torch

from rdgsplat.data import eval_scenes
from rdgsplat.metrics import compute_psnr, compute_ssim, load_lpips, overlap_tag, summarize_nvs
from rdgsplat.modules import load_worldmirror, unproject


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunks_dir", required=True, help="Test split of NAS3R's .torch chunks.")
    p.add_argument("--eval_index", required=True, help="An evaluation_index_*.json.")
    p.add_argument("--means", choices=("depth_head", "gs_depth"), default="depth_head",
                   help="Source of the Gaussian positions.")
    p.add_argument("--output_dir", default="outputs/eval")
    p.add_argument("--fraction", type=float, default=1.0, help="Share of the index to evaluate, as NAS3R's.")
    p.add_argument("--num_context_views", type=int, default=2)
    p.add_argument("--view_expansion_seed", type=int, default=0)
    p.add_argument("--original_h", type=int, default=360)
    p.add_argument("--original_w", type=int, default=640)
    p.add_argument("--crop_size", type=int, default=224)
    p.add_argument("--model_pretrained", default="tencent/HY-World-2.0")
    p.add_argument("--model_subfolder", default="HY-WorldMirror-2.0")
    p.add_argument("--model_ckpt_path", default=None)
    p.add_argument("--skip_lpips", action="store_true")
    return p.parse_args()


def render_frozen(model: torch.nn.Module, predictions: dict, imgs: torch.Tensor, n_context: int,
                  means: str) -> torch.Tensor:
    """Renders the frozen model's per-pixel Gaussians of the context views at its predicted target cameras.

    Args:
        model: The frozen WorldMirror 2.0.
        predictions: Its outputs on the context and target views.
        imgs: [B, S + V, 3, H, W] images, context views first.
        n_context: Number of context views S.
        means: "depth_head" or "gs_depth".

    Returns:
        [B, V, H, W, 3] renders.
    """
    S = n_context
    gaussians = dict(predictions["splats"])
    if means == "depth_head":
        depth = model.depth_head(predictions["aggregator_tokens"], images=imgs[:, :S],
                                 patch_start_idx=predictions["aggregator_patch_start_idx"])[0][:, :S].squeeze(-1)
        gaussians["means"] = unproject(depth, predictions["camera_poses"][:, :S], predictions["camera_intrs"][:, :S])
    renderer = model.gs_renderer
    merged = renderer.prune_gs(gaussians, voxel_size=renderer.voxel_size)
    colors, _, _ = renderer.rasterizer.rasterize_batches(
        merged["means"], merged["quats"], merged["scales"], merged["opacities"], merged["sh"],
        predictions["rendered_extrinsics"][:, S:], predictions["rendered_intrinsics"][:, S:],
        width=imgs.shape[-1], height=imgs.shape[-2], sh_degree=min(renderer.sh_degree, 0))
    return colors


@torch.no_grad()
def main() -> None:
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = Path(args.eval_index).stem.replace("evaluation_index_", "")

    model, device = load_worldmirror(args.model_pretrained, args.model_subfolder, args.model_ckpt_path)
    lpips_model = None if args.skip_lpips else load_lpips(device)

    rows = []
    for key, entry, imgs, context_c2w, target_c2w in eval_scenes(
            args.chunks_dir, args.eval_index, args.fraction, args.num_context_views, args.view_expansion_seed,
            args.original_h, args.original_w, args.crop_size):
        imgs = imgs.to(device)
        S, V = context_c2w.shape[0], target_c2w.shape[0]
        is_target = torch.zeros(1, S + V, dtype=torch.bool, device=device)
        is_target[:, S:] = True
        predictions = model(views={"img": imgs, "is_target": is_target}, cond_flags=[0, 0, 0], is_inference=False)
        rendered = render_frozen(model, predictions, imgs, S, args.means)[0].permute(0, 3, 1, 2).clamp(0, 1)
        gt = imgs[0, S:]
        rows.append({"scene": key, "n_context": S, "n_target": V,
                     "psnr": compute_psnr(gt, rendered).mean().item(),
                     "ssim": compute_ssim(gt, rendered).mean().item(),
                     "lpips": None if lpips_model is None else lpips_model(gt * 2 - 1, rendered * 2 - 1).mean().item(),
                     "overlap": entry.get("overlap"), "overlap_tag": overlap_tag(entry.get("overlap"))})
        print(f"[{len(rows)}] {key} psnr={rows[-1]['psnr']:.2f} ssim={rows[-1]['ssim']:.4f}"
              + ("" if rows[-1]["lpips"] is None else f" lpips={rows[-1]['lpips']:.4f}"))

    summarize_nvs(rows, output_dir, f"{dataset}_nvs_scores")


if __name__ == "__main__":
    main()
