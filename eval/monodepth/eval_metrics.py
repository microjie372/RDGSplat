import os
import sys

# tools.py and metadata.py sit beside this file.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import depth_evaluation
import numpy as np
import json
from tqdm import tqdm
import glob
import cv2
from metadata import dataset_metadata
import argparse
from PIL import Image

# Dataset root. Override with  DATA_ROOT=/path/to/data  if the data lives
# elsewhere; defaults to the CUT3R checkout it was ported from.
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")

TAG_FLOAT = 202021.25


def depth_read_sintel(filename):
    """Read depth data from file, return as numpy array."""
    f = open(filename, "rb")
    check = np.fromfile(f, dtype=np.float32, count=1)[0]
    assert (
        check == TAG_FLOAT
    ), " depth_read:: Wrong tag in flow file (should be: {0}, is: {1}). Big-endian machine? ".format(
        TAG_FLOAT, check
    )
    width = np.fromfile(f, dtype=np.int32, count=1)[0]
    height = np.fromfile(f, dtype=np.int32, count=1)[0]
    size = width * height
    assert (
        width > 0 and height > 0 and size > 1 and size < 100000000
    ), " depth_read:: Wrong input size (width = {0}, height = {1}).".format(
        width, height
    )
    depth = np.fromfile(f, dtype=np.float32, count=-1).reshape((height, width))
    return depth


def depth_read_bonn(filename):
    # loads depth map D from png file
    # and returns it as a numpy array
    depth_png = np.asarray(Image.open(filename))
    # make sure we have a proper 16bit depth map here.. not 8bit!
    assert np.max(depth_png) > 255
    depth = depth_png.astype(np.float64) / 5000.0
    depth[depth_png == 0] = -1.0
    return depth


def depth_read_kitti(filename):
    # loads depth map D from png file
    # and returns it as a numpy array,
    # for details see readme.txt
    img_pil = Image.open(filename)
    depth_png = np.array(img_pil, dtype=int)
    # make sure we have a proper 16bit depth map here.. not 8bit!
    assert np.max(depth_png) > 255

    depth = depth_png.astype(float) / 256.0
    depth[depth_png == 0] = -1.0
    return depth


def get_gt_depth(filename, dataset):
    if dataset == "sintel":
        return depth_read_sintel(filename)
    elif dataset == "bonn":
        return depth_read_bonn(filename)
    elif dataset == "kitti":
        return depth_read_kitti(filename)
    elif dataset == "nyu":
        return np.load(filename)
    else:
        raise NotImplementedError


def get_args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="value for outdir",
    )
    parser.add_argument(
        "--eval_dataset", type=str, default="nyu", choices=list(dataset_metadata.keys())
    )
    # Alignment. The literature reports three regimes and they are not
    # comparable with each other, so the choice is explicit and lands in the
    # output filename.
    parser.add_argument("--align", default="per_frame_median",
                        choices=("per_frame_median", "per_sequence_scale", "metric"),
                        help="per_frame_median is CUT3R's monocular protocol and "
                             "the default. per_sequence_scale fits one scale per "
                             "sequence, as eval/depth/eval_depth.py --align scale "
                             "does. metric applies no alignment.")
    return parser


def alignment_tag(args):
    return "metric_scale" if args.align == "metric" else args.align


def sequence_of(path, dataset):
    """Which sequence a ground-truth file belongs to. Per-sequence alignment
    needs this to group frames; the directory one level up is the sequence in
    every layout these datasets use."""
    return os.path.basename(os.path.dirname(path))


def main(args):
    if args.eval_dataset == "nyu":
        depth_pathes = glob.glob(f"{DATA_ROOT}/nyu-v2/val/nyu_depths/*.npy")
        depth_pathes = sorted(depth_pathes)
        pred_pathes = glob.glob(
            f"{args.output_dir}/*.npy"
        )  # TODO: update the path to your prediction
        pred_pathes = sorted(pred_pathes)
    elif args.eval_dataset == "sintel":
        pred_pathes = glob.glob(
            f"{args.output_dir}/*/*.npy"
        )  # TODO: update the path to your prediction
        pred_pathes = sorted(pred_pathes)
        full = len(pred_pathes) > 643
        if full:
            depth_pathes = glob.glob(f"{DATA_ROOT}/sintel/training/depth/*/*.dpt")
            depth_pathes = sorted(depth_pathes)
        else:
            seq_list = [
                "alley_2",
                "ambush_4",
                "ambush_5",
                "ambush_6",
                "cave_2",
                "cave_4",
                "market_2",
                "market_5",
                "market_6",
                "shaman_3",
                "sleeping_1",
                "sleeping_2",
                "temple_2",
                "temple_3",
            ]
            depth_pathes_folder = [
                f"{DATA_ROOT}/sintel/training/depth/{seq}" for seq in seq_list
            ]
            depth_pathes = []
            for depth_pathes_folder_i in depth_pathes_folder:
                depth_pathes += glob.glob(depth_pathes_folder_i + "/*.dpt")
            depth_pathes = sorted(depth_pathes)
    elif args.eval_dataset == "bonn":
        seq_list = ["balloon2", "crowd2", "crowd3", "person_tracking2", "synchronous"]
        img_pathes_folder = [
            f"{DATA_ROOT}/bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}/rgb_110/*.png"
            for seq in seq_list
        ]
        img_pathes = []
        for img_pathes_folder_i in img_pathes_folder:
            img_pathes += glob.glob(img_pathes_folder_i)
        img_pathes = sorted(img_pathes)
        depth_pathes_folder = [
            f"{DATA_ROOT}/bonn/rgbd_bonn_dataset/rgbd_bonn_{seq}/depth_110/*.png"
            for seq in seq_list
        ]
        depth_pathes = []
        for depth_pathes_folder_i in depth_pathes_folder:
            depth_pathes += glob.glob(depth_pathes_folder_i)
        depth_pathes = sorted(depth_pathes)
        pred_pathes = glob.glob(
            f"{args.output_dir}/*/*.npy"
        )  # TODO: update the path to your prediction
        pred_pathes = sorted(pred_pathes)
    elif args.eval_dataset == "kitti":
        depth_pathes = glob.glob(
            f"{DATA_ROOT}/kitti/depth_selection/val_selection_cropped/groundtruth_depth_gathered/*/*.png"
        )
        depth_pathes = sorted(depth_pathes)
        pred_pathes = glob.glob(
            f"{args.output_dir}/*/*depth.npy"
        )  # TODO: update the path to your prediction
        pred_pathes = sorted(pred_pathes)
    else:
        raise NotImplementedError

    # Pairing is POSITIONAL: pred_pathes[idx] against depth_pathes[idx] after
    # sorting, with no filename check. A count mismatch therefore misaligns the
    # whole table silently, so fail loudly instead.
    if len(pred_pathes) != len(depth_pathes):
        raise SystemExit(
            "count mismatch: {} predictions vs {} ground-truth depths.\n"
            "  predictions globbed from : {}\n"
            "  first pred : {}\n"
            "  first gt   : {}\n"
            "Pairing is positional, so these must match exactly before the "
            "metrics mean anything.".format(
                len(pred_pathes), len(depth_pathes), args.output_dir,
                pred_pathes[0] if pred_pathes else "(none)",
                depth_pathes[0] if depth_pathes else "(none)"))

    # Per-sequence alignment needs one scale fitted over a whole sequence before
    # any frame is scored, so it takes a preliminary pass. The scale is the
    # ratio of medians accumulated across every valid pixel of the sequence --
    # the sequence-level analogue of the per-frame median that tools.py applies
    # by default.
    seq_scale = {}
    if args.align == "per_sequence_scale":
        acc = {}
        for idx in tqdm(range(len(depth_pathes)), desc="fitting per-sequence scale"):
            seq = sequence_of(depth_pathes[idx], args.eval_dataset)
            pred = np.load(pred_pathes[idx])
            gt = get_gt_depth(depth_pathes[idx], args.eval_dataset)
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]),
                              interpolation=cv2.INTER_CUBIC)
            m = (gt > 0) & np.isfinite(gt) & np.isfinite(pred) & (pred > 0)
            if not m.any():
                continue
            a, b = acc.setdefault(seq, ([], []))
            a.append(gt[m]); b.append(pred[m])
        for seq, (gts, preds) in acc.items():
            seq_scale[seq] = float(np.median(np.concatenate(gts)) /
                                   np.median(np.concatenate(preds)))
        print(f"[align] per-sequence scale fitted for {len(seq_scale)} sequences")

    gathered_depth_metrics = []
    for idx in tqdm(range(len(depth_pathes))):
        pred_depth = np.load(pred_pathes[idx])
        gt_depth = get_gt_depth(depth_pathes[idx], args.eval_dataset)
        pred_depth = cv2.resize(
            pred_depth,
            (gt_depth.shape[1], gt_depth.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )
        # Apply the sequence scale here, then tell depth_evaluation to leave
        # the values alone -- metric_scale=True is its "no alignment" path.
        if args.align == "per_sequence_scale":
            seq = sequence_of(depth_pathes[idx], args.eval_dataset)
            pred_depth = pred_depth * seq_scale.get(seq, 1.0)
        no_align = args.align in ("metric", "per_sequence_scale")

        if args.eval_dataset == "nyu":
            depth_results, error_map, depth_predict, depth_gt = depth_evaluation(
                pred_depth, gt_depth, max_depth=None, lr=1e-3,
                metric_scale=no_align
            )
        elif args.eval_dataset == "sintel":
            depth_results, error_map, depth_predict, depth_gt = depth_evaluation(
                pred_depth, gt_depth, max_depth=70, use_gpu=True, post_clip_max=70,
                metric_scale=no_align
            )
        elif args.eval_dataset == "bonn":
            depth_results, error_map, depth_predict, depth_gt = depth_evaluation(
                pred_depth, gt_depth, max_depth=70, use_gpu=True,
                metric_scale=no_align
            )
        elif args.eval_dataset == "kitti":
            depth_results, error_map, depth_predict, depth_gt = depth_evaluation(
                pred_depth, gt_depth, max_depth=None, use_gpu=True,
                metric_scale=no_align
            )
        gathered_depth_metrics.append(depth_results)

    # Tag the filename with the alignment: three regimes, three files, no
    # silent overwrite between runs.
    tag = alignment_tag(args)
    depth_log_path = os.path.join(args.output_dir, f"metric_{tag}.json")
    average_metrics = {
        key: np.average(
            [metrics[key] for metrics in gathered_depth_metrics],
            weights=[metrics["valid_pixels"] for metrics in gathered_depth_metrics],
        )
        for key in gathered_depth_metrics[0].keys()
        if key != "valid_pixels"
    }
    print(f"{args.eval_dataset} [{tag}] - Average depth evaluation metrics:",
          average_metrics)
    with open(depth_log_path, "w") as f:
        f.write(json.dumps({"dataset": args.eval_dataset, "alignment": tag,
                            "n_frames": len(gathered_depth_metrics),
                            **average_metrics}))
    print(f"  -> {depth_log_path}")


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    main(args)
