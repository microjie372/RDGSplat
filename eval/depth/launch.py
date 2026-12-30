"""Video depth of the frozen WorldMirror 2.0 on CUT3R's benchmarks, optionally with RDGSplat attached.

One forward pass per sequence; writes ``{output_dir}/{seq}/frame_{i:04d}.npy``, which CUT3R's ``eval_depth.py``
scores. With ``--ckpt`` the modules of an RDGSplat checkpoint are built around the backbone and left idle, which
must not change any number.

Usage:
    python eval/depth/launch.py --eval_dataset sintel --output_dir outputs/eval/depth/sintel \\
        --ckpt checkpoints/rdgsplat_wm2_re10k.pt
    python eval/depth/eval_depth.py --eval_dataset sintel --output_dir outputs/eval/depth/sintel --align scale
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from metadata import dataset_metadata
from tqdm import tqdm

from rdgsplat.data import load_frames
from rdgsplat.modules import RDGSplat, frozen_depth, load_worldmirror


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dataset", required=True, choices=list(dataset_metadata.keys()))
    p.add_argument("--output_dir", required=True)
    p.add_argument("--ckpt", default=None, help="RDGSplat checkpoint to attach; omit to run the backbone alone.")
    p.add_argument("--size", type=int, default=518, help="Long side before cropping to a multiple of the patch.")
    p.add_argument("--max_frames", type=int, default=0,
                   help="Frames per forward pass; 0 runs the whole sequence at once.")
    p.add_argument("--pose_eval_stride", type=int, default=1, help="Take every n-th frame, as CUT3R does.")
    p.add_argument("--seq_list", nargs="*", default=None, help="Restrict to these sequences.")
    p.add_argument("--model_pretrained", default="tencent/HY-World-2.0")
    p.add_argument("--model_subfolder", default="HY-WorldMirror-2.0")
    p.add_argument("--model_ckpt_path", default=None)
    return p.parse_args()


def sequence_depth(model: torch.nn.Module, files: list[str], size: int, chunk: int, device) -> np.ndarray:
    """[N, H, W] depth of a sequence, ``chunk`` frames per forward pass."""
    parts = [frozen_depth(model, load_frames(files[i:i + chunk], size, model.patch_size).to(device)).cpu().numpy()
             for i in range(0, len(files), chunk)]
    return np.concatenate(parts, 0)


def main() -> None:
    args = get_args()
    meta = dataset_metadata[args.eval_dataset]
    img_path = meta["img_path"]
    dir_path_func = meta.get("dir_path_func", lambda p, s: os.path.join(p, s))
    seqs = sorted(args.seq_list or meta.get("seq_list") or
                  [d for d in os.listdir(img_path) if os.path.isdir(os.path.join(img_path, d))])

    model, device = load_worldmirror(args.model_pretrained, args.model_subfolder, args.model_ckpt_path)
    attached = RDGSplat.from_checkpoint(model, args.ckpt).to(device).eval() if args.ckpt else None
    print(f"{len(seqs)} sequences under {img_path}; RDGSplat {'attached' if attached is not None else 'not attached'}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chunked = []
    for seq in tqdm(seqs, desc=args.eval_dataset):
        d = dir_path_func(img_path, seq)
        files = sorted(os.path.join(d, f) for f in os.listdir(d))[::args.pose_eval_stride]
        if not files:
            continue
        # A sequence that does not fit in memory is split into halving chunks; frames across a seam do not
        # attend to each other.
        chunk, depth = args.max_frames or len(files), None
        while True:
            try:
                depth = sequence_depth(model, files, args.size, chunk, device)
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                chunk //= 2
                if chunk < 4:
                    break
        if depth is None:
            print(f"{seq}: out of memory even at chunks of 4 frames, skipped")
            continue
        if chunk < (args.max_frames or len(files)):
            chunked.append((seq, chunk))
        (output_dir / seq).mkdir(parents=True, exist_ok=True)
        for i in range(depth.shape[0]):
            np.save(output_dir / seq / f"frame_{i:04d}.npy", depth[i])

    for seq, chunk in chunked:
        print(f"{seq}: split into chunks of {chunk} frames to fit in memory")
    print(f"Done -> {output_dir}. Score with eval/depth/eval_depth.py --eval_dataset {args.eval_dataset} "
          f"--output_dir {output_dir} --align scale")


if __name__ == "__main__":
    main()
