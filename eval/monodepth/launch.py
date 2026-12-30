"""Single-image depth of the frozen WorldMirror 2.0 on CUT3R's benchmarks.

Writes one ``{stem}depth.npy`` per image, which CUT3R's ``eval_metrics.py`` scores; it pairs predictions and ground
truth by their sorted order.

Usage:
    python eval/monodepth/launch.py --eval_dataset sintel --output_dir outputs/eval/monodepth/sintel
    python eval/monodepth/eval_metrics.py --eval_dataset sintel --output_dir outputs/eval/monodepth/sintel
"""

import argparse
import os
from pathlib import Path

import numpy as np
from metadata import dataset_metadata
from tqdm import tqdm

from rdgsplat.data import load_frames
from rdgsplat.modules import frozen_depth, load_worldmirror


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dataset", required=True, choices=list(dataset_metadata.keys()))
    p.add_argument("--output_dir", required=True)
    p.add_argument("--size", type=int, default=518, help="Long side before cropping to a multiple of the patch.")
    p.add_argument("--model_pretrained", default="tencent/HY-World-2.0")
    p.add_argument("--model_subfolder", default="HY-WorldMirror-2.0")
    p.add_argument("--model_ckpt_path", default=None)
    # Read by CUT3R's process_func in metadata.py
    p.add_argument("--full_seq", action="store_true")
    p.add_argument("--seq_list", default=None)
    return p.parse_args()


def main() -> None:
    args = get_args()
    meta = dataset_metadata[args.eval_dataset]
    if meta["process_func"] is None:
        raise ValueError(f"{args.eval_dataset} is not a single-image depth benchmark.")
    model, device = load_worldmirror(args.model_pretrained, args.model_subfolder, args.model_ckpt_path)
    n = 0
    for files, save_dir in meta["process_func"](args, meta["img_path"]):
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        for file in tqdm(files, desc=Path(save_dir).name):
            depth = frozen_depth(model, load_frames([file], args.size, model.patch_size).to(device))[0]
            stem = os.path.splitext(os.path.basename(str(file)))[0]
            np.save(os.path.join(save_dir, stem + "depth.npy"), depth.cpu().numpy())
            n += 1
    print(f"Done: {n} depth maps -> {args.output_dir}. Score with eval/monodepth/eval_metrics.py "
          f"--eval_dataset {args.eval_dataset} --output_dir {args.output_dir}")


if __name__ == "__main__":
    main()
