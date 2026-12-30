"""Novel view synthesis of an RDGSplat checkpoint under NAS3R's protocol, and the pose of its render cameras.

Each target is rendered from the adapted pass conditioned on that target alone, as in training.

Usage:
    python eval/nvs/launch.py --chunks_dir ./datasets/re10k/test \\
        --eval_index ./assets/evaluation_index_re10k.json \\
        --ckpt checkpoints/rdgsplat_wm2_re10k.pt --output_dir outputs/eval/re10k
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rdgsplat.data import eval_scenes
from rdgsplat.metrics import (compute_psnr, compute_ssim, load_lpips, overlap_tag, print_pose, scene_pose_errors,
                              summarize_nvs, summarize_pose)
from rdgsplat.modules import RDGSplat, load_worldmirror


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunks_dir", required=True, help="Test split of NAS3R's .torch chunks.")
    p.add_argument("--eval_index", required=True, help="An evaluation_index_*.json.")
    p.add_argument("--ckpt", required=True, help="An RDGSplat checkpoint.")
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


@torch.no_grad()
def main() -> None:
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = Path(args.eval_index).stem.replace("evaluation_index_", "")

    model, device = load_worldmirror(args.model_pretrained, args.model_subfolder, args.model_ckpt_path)
    rdgsplat = RDGSplat.from_checkpoint(model, args.ckpt).to(device).eval()
    lpips_model = None if args.skip_lpips else load_lpips(device)

    rows = []
    for key, entry, imgs, context_c2w, target_c2w in eval_scenes(
            args.chunks_dir, args.eval_index, args.fraction, args.num_context_views, args.view_expansion_seed,
            args.original_h, args.original_w, args.crop_size):
        imgs = imgs.to(device)
        S, V = context_c2w.shape[0], target_c2w.shape[0]
        baseline = (context_c2w[0, :3, 3] - context_c2w[-1, :3, 3]).norm().unsqueeze(0).to(device)

        frozen = rdgsplat.frozen_pass(imgs, S)
        renders, poses = [], []
        for t in range(V):
            out = rdgsplat.render(frozen, imgs, S, baseline, target=t)
            renders.append(out.colors[0, 0])
            if t == 0:
                poses.append(out.c2w[0, :S])
            poses.append(out.c2w[0, S + t:S + t + 1])
        rendered = torch.stack(renders).permute(0, 3, 1, 2).clamp(0, 1)
        gt = imgs[0, S:]

        row = {"scene": key, "n_context": S, "n_target": V, "n_points": out.n_points,
               "psnr": compute_psnr(gt, rendered).mean().item(), "ssim": compute_ssim(gt, rendered).mean().item(),
               "lpips": None if lpips_model is None else lpips_model(gt * 2 - 1, rendered * 2 - 1).mean().item(),
               "overlap": entry.get("overlap"), "overlap_tag": overlap_tag(entry.get("overlap"))}
        (cxt_t, cxt_R), targets = scene_pose_errors(torch.cat(poses).cpu().double().numpy(),
                                                    context_c2w.double().numpy(), target_c2w.double().numpy())
        tgt_t, tgt_R = float(np.mean([e[0] for e in targets])), float(np.mean([e[1] for e in targets]))
        row.update(cxt_e_t=cxt_t, cxt_e_R=cxt_R, cxt_e_pose=max(cxt_t, cxt_R),
                   tgt_e_t=tgt_t, tgt_e_R=tgt_R, tgt_e_pose=max(tgt_t, tgt_R))
        rows.append(row)
        print(f"[{len(rows)}] {key} psnr={row['psnr']:.2f} ssim={row['ssim']:.4f}"
              + ("" if row["lpips"] is None else f" lpips={row['lpips']:.4f}"))

    summarize_nvs(rows, output_dir, f"{dataset}_nvs_scores")
    if rows:
        pose = {"dataset": dataset, **summarize_pose(rows)}
        (output_dir / f"{dataset}_pose_scores.json").write_text(json.dumps(pose, indent=2))
        print_pose(pose)


if __name__ == "__main__":
    main()
