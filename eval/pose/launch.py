"""Camera pose of the frozen WorldMirror 2.0 under NAS3R's protocol, optionally with RDGSplat attached.

Scores the frozen model's own cameras (``predictions["camera_poses"]``). With ``--ckpt`` the modules of an RDGSplat
checkpoint are built around the backbone and left idle, which must not change any number.

Usage:
    python eval/pose/launch.py --chunks_dir ./datasets/re10k/test \\
        --eval_index ./assets/evaluation_index_re10k.json \\
        --ckpt checkpoints/rdgsplat_wm2_re10k.pt --output_dir outputs/eval/pose
"""

import argparse
import json
from pathlib import Path

import torch

from rdgsplat.data import eval_scenes
from rdgsplat.metrics import print_pose, scene_pose_errors, summarize_pose
from rdgsplat.modules import RDGSplat, load_worldmirror


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunks_dir", required=True, help="Test split of NAS3R's .torch chunks.")
    p.add_argument("--eval_index", required=True, help="An evaluation_index_*.json.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--ckpt", default=None, help="RDGSplat checkpoint to attach; omit to score the backbone alone.")
    p.add_argument("--fraction", type=float, default=1.0, help="Share of the index to evaluate, as NAS3R's.")
    p.add_argument("--num_context_views", type=int, default=2)
    p.add_argument("--view_expansion_seed", type=int, default=0)
    p.add_argument("--original_h", type=int, default=360)
    p.add_argument("--original_w", type=int, default=640)
    p.add_argument("--crop_size", type=int, default=224)
    p.add_argument("--model_pretrained", default="tencent/HY-World-2.0")
    p.add_argument("--model_subfolder", default="HY-WorldMirror-2.0")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = Path(args.eval_index).stem.replace("evaluation_index_", "")

    model, device = load_worldmirror(args.model_pretrained, args.model_subfolder)
    attached = RDGSplat.from_checkpoint(model, args.ckpt).to(device).eval() if args.ckpt else None

    rows = []
    for key, entry, imgs, context_c2w, target_c2w in eval_scenes(
            args.chunks_dir, args.eval_index, args.fraction, args.num_context_views, args.view_expansion_seed,
            args.original_h, args.original_w, args.crop_size):
        imgs = imgs.to(device)
        S, V = context_c2w.shape[0], target_c2w.shape[0]
        is_target = torch.zeros(1, S + V, dtype=torch.bool, device=device)
        is_target[:, S:] = True
        predictions = model(views={"img": imgs, "is_target": is_target}, cond_flags=[0, 0, 0], is_inference=False)
        (cxt_t, cxt_R), targets = scene_pose_errors(predictions["camera_poses"][0].cpu().double().numpy(),
                                                    context_c2w.double().numpy(), target_c2w.double().numpy())
        rows.append({"scene": key, "overlap": entry.get("overlap"),
                     "cxt_e_t": cxt_t, "cxt_e_R": cxt_R, "cxt_e_pose": max(cxt_t, cxt_R),
                     "tgt_e_t": [e[0] for e in targets], "tgt_e_R": [e[1] for e in targets],
                     "tgt_e_pose": [max(e) for e in targets]})
        print(f"[{len(rows)}] {key} t={cxt_t:.4f} R={cxt_R:.4f}")

    if not rows:
        raise SystemExit("No scene produced a pose.")
    tag = "frozen" if attached is None else "rdgsplat"
    summary = {"dataset": dataset, "attached": attached is not None, **summarize_pose(rows), "per_scene": rows}
    path = output_dir / f"{dataset}_pose_scores_{tag}.json"
    path.write_text(json.dumps(summary, indent=2))
    print_pose(summary)
    print(f"  -> {path}")


if __name__ == "__main__":
    main()
