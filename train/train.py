"""Trains RDGSplat on a frozen WorldMirror 2.0 with photometric supervision of one target view per scene.

Usage:
    python train/train.py --config config/rdgsplat.yaml --chunks_dir ./datasets/re10k/train \\
        --output_dir outputs/rdgsplat_re10k
"""

import argparse
import math
import multiprocessing
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from rdgsplat.data import SceneStreamDataset, list_chunks
from rdgsplat.metrics import compute_psnr, load_lpips
from rdgsplat.modules import RDGSplat, load_worldmirror, pose_residual_penalty


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line on top of ``--config`` and ``base_dataset.yaml`` beside it.

    Precedence is base_dataset.yaml < the config < the command line. ``warmup_steps`` (the view schedule) is half
    of ``num_steps`` unless given on the command line.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="YAML of option defaults, read on top of base_dataset.yaml.")
    # Data
    p.add_argument("--chunks_dir", required=True, help="Training split of NAS3R's .torch chunks.")
    p.add_argument("--original_h", type=int, default=360)
    p.add_argument("--original_w", type=int, default=640)
    p.add_argument("--crop_size", type=int, default=224)
    p.add_argument("--num_context_views", type=int, default=2)
    p.add_argument("--num_target_views", type=int, default=1)
    p.add_argument("--warmup_steps", type=int, default=15000,
                   help="Steps over which the distance between the context views grows.")
    p.add_argument("--initial_min_distance_between_context_views", type=int, default=25)
    p.add_argument("--initial_max_distance_between_context_views", type=int, default=25)
    p.add_argument("--min_distance_between_context_views", type=int, default=45)
    p.add_argument("--max_distance_between_context_views", type=int, default=150)
    p.add_argument("--min_distance_to_context_views", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    # Model
    p.add_argument("--model_pretrained", default="tencent/HY-World-2.0")
    p.add_argument("--model_subfolder", default="HY-WorldMirror-2.0")
    p.add_argument("--model_ckpt_path", default=None, help="Optional backbone state dict on top of the pretrained.")
    p.add_argument("--condition_freq", type=int, default=4)
    p.add_argument("--adapter_layers", type=int, nargs="+", default=None,
                   help="Backbone global blocks to adapt (default: the blocks the dense heads read).")
    p.add_argument("--no_dinov2_adapter", dest="dinov2_adapter", action="store_false", default=True,
                   help="Adapt the backbone blocks only, not the DINOv2 patch encoder.")
    p.add_argument("--dinov2_layers", type=int, nargs="+", default=None,
                   help="DINOv2 blocks to adapt (default: the same indices as --adapter_layers).")
    p.add_argument("--layerscale_init", type=float, default=1e-3)
    p.add_argument("--no_residual_pose", dest="residual_pose", action="store_false", default=True,
                   help="Drop the residual pose head, keeping the frozen camera head's translation.")
    p.add_argument("--resume_ckpt", default=None, help="Checkpoint whose weights the run starts from.")
    # Optimization
    p.add_argument("--num_steps", type=int, default=30000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr_warmup_steps", type=int, default=2000)
    p.add_argument("--min_lr_multiplier", type=float, default=0.01)
    p.add_argument("--clip_grad_norm", type=float, default=0.5)
    p.add_argument("--skip_grad_above", type=float, default=20.0,
                   help="Skip the update when a gradient is NaN or one of its elements exceeds this.")
    p.add_argument("--mse_weight", type=float, default=1.0)
    p.add_argument("--lpips_weight", type=float, default=0.05)
    p.add_argument("--residual_pose_reg", type=float, default=1.0,
                   help="Weight of the squared residual translation relative to each frame's own translation.")
    # Output
    p.add_argument("--output_dir", default="outputs/rdgsplat")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=250)

    argv = sys.argv[1:] if argv is None else argv
    config = p.parse_known_args(argv)[0].config
    if config is not None:
        defaults = {}
        for path in (Path(config).parent / "base_dataset.yaml", Path(config)):
            if path.exists():
                defaults.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        unknown = sorted(set(defaults) - {a.dest for a in p._actions})
        if unknown:
            raise ValueError(f"{config}: unknown options {unknown}.")
        p.set_defaults(**defaults)
    args = p.parse_args(argv)
    if not any(a == "--warmup_steps" or a.startswith("--warmup_steps=") for a in argv):
        args.warmup_steps = args.num_steps // 2
    return args


def build_optimizer(rdgsplat: RDGSplat, lr: float, num_steps: int, warmup_steps: int, min_lr_multiplier: float):
    """AdamW over every trained module at one learning rate: linear warmup, then cosine decay to
    ``lr * min_lr_multiplier``."""
    groups = [rdgsplat.target_adapter.new_params(), rdgsplat.target_adapter.pretrained_params(),
              list(rdgsplat.gaussian_head.parameters()), list(rdgsplat.splat_head.parameters())]
    if rdgsplat.residual_pose_head is not None:
        groups.append(list(rdgsplat.residual_pose_head.parameters()))
    optimizer = torch.optim.AdamW([{"params": g, "lr": lr} for g in groups], weight_decay=0.05, betas=(0.9, 0.95))
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, 1 / warmup_steps, 1, total_iters=warmup_steps)
    T = max(1, num_steps - warmup_steps)

    def cosine(step):
        step = min(step, T)
        return min_lr_multiplier + (1 - min_lr_multiplier) * 0.5 * (1 + math.cos(math.pi * step / T))

    decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_steps])
    return optimizer, scheduler


def gradients_ok(params: list[torch.nn.Parameter], bound: float) -> bool:
    """False when a gradient holds a NaN or an element larger than ``bound``."""
    for p in params:
        if p.grad is not None and (torch.isnan(p.grad).any() or p.grad.abs().max().item() > bound):
            return False
    return True


def main() -> None:
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    model, device = load_worldmirror(args.model_pretrained, args.model_subfolder, args.model_ckpt_path)
    adapter_layers = args.adapter_layers or list(model.visual_geometry_transformer.intermediate_idxs)
    dinov2_layers = (args.dinov2_layers or adapter_layers) if args.dinov2_adapter else None
    rdgsplat = RDGSplat(model, condition_freq=args.condition_freq, adapter_layers=adapter_layers,
                        dinov2_layers=dinov2_layers, layerscale_init=args.layerscale_init,
                        residual_pose=args.residual_pose).to(device)
    if args.resume_ckpt:
        rdgsplat.load_checkpoint(torch.load(args.resume_ckpt, map_location="cpu"))
    rdgsplat.train()
    for name in ("gaussian_head", "splat_head", "residual_pose_head", "target_adapter"):
        module = getattr(rdgsplat, name)
        if module is not None:
            print(f"{name:<20}{sum(p.numel() for p in module.parameters()):>14,} trainable")
    print(f"adapter layers {rdgsplat.target_adapter.layers}, DINOv2 layers {rdgsplat.target_adapter.dinov2_layers}")

    lpips_model = load_lpips(device)
    shared_step = multiprocessing.Value("i", 0)
    dataset = SceneStreamDataset(
        list_chunks(args.chunks_dir), shared_step, args.seed, args.crop_size, args.original_h, args.original_w,
        args.warmup_steps, num_context_views=args.num_context_views, num_target_views=args.num_target_views,
        min_distance_between_context_views=args.min_distance_between_context_views,
        max_distance_between_context_views=args.max_distance_between_context_views,
        min_distance_to_context_views=args.min_distance_to_context_views,
        initial_min_distance_between_context_views=args.initial_min_distance_between_context_views,
        initial_max_distance_between_context_views=args.initial_max_distance_between_context_views)
    data = iter(DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                           persistent_workers=args.num_workers > 0, pin_memory=True))

    optimizer, scheduler = build_optimizer(rdgsplat, args.lr, args.num_steps, args.lr_warmup_steps,
                                           args.min_lr_multiplier)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    S = args.num_context_views
    print(f"num_steps={args.num_steps} warmup_steps={args.warmup_steps} lr={args.lr:.1e} "
          f"lr_warmup_steps={args.lr_warmup_steps}")

    running = {"loss": 0.0, "psnr": 0.0, "mse": 0.0, "lpips": 0.0}
    n_running = 0
    t0 = time.time()
    for step in tqdm(range(args.num_steps), desc="train", dynamic_ncols=True):
        shared_step.value = step
        imgs, baseline = next(data)
        imgs = imgs.to(device, non_blocking=True)
        baseline = baseline.to(device, non_blocking=True)
        H, W = imgs.shape[-2:]

        frozen = rdgsplat.frozen_pass(imgs, S)
        out = rdgsplat.render(frozen, imgs, S, baseline)
        rendered = out.colors.permute(0, 1, 4, 2, 3)
        gt = imgs[:, S:]
        mse = F.mse_loss(rendered, gt)
        rendered_flat = rendered.reshape(-1, 3, H, W)
        gt_flat = gt.reshape(-1, 3, H, W)
        lpips_loss = lpips_model(gt_flat * 2 - 1, rendered_flat.clamp(0, 1) * 2 - 1).mean()
        pose_reg = rendered.new_zeros(())
        if out.pose_residual is not None:
            pose_reg = pose_residual_penalty(out.pose_residual, out.anchor)
        loss = args.mse_weight * mse + args.lpips_weight * lpips_loss + args.residual_pose_reg * pose_reg
        loss.backward()

        if gradients_ok(params, args.skip_grad_above):
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, args.clip_grad_norm)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                psnr = compute_psnr(gt_flat, rendered_flat.clamp(0, 1)).mean().item()
            for k, v in (("loss", args.mse_weight * mse.item() + args.lpips_weight * lpips_loss.item()),
                         ("psnr", psnr), ("mse", mse.item()), ("lpips", lpips_loss.item())):
                running[k] += v
            n_running += 1
        else:
            tqdm.write(f"[{step}] update skipped: NaN or large gradient")
        optimizer.zero_grad()

        if (step + 1) % args.log_every == 0 and n_running > 0:
            tqdm.write(f"[{step + 1}/{args.num_steps}] " + " ".join(f"{k}={v / n_running:.4f}"
                                                                    for k, v in running.items())
                       + f" lr={optimizer.param_groups[0]['lr']:.2e} {(time.time() - t0) / (step + 1):.2f}s/step")
            running = dict.fromkeys(running, 0.0)
            n_running = 0
        if (step + 1) % args.save_every == 0 or step + 1 == args.num_steps:
            torch.save(rdgsplat.checkpoint(), output_dir / "rdgsplat_latest.pt")

    print(f"Done: {args.num_steps} steps in {time.time() - t0:.0f}s -> {output_dir / 'rdgsplat_latest.pt'}")


if __name__ == "__main__":
    main()
