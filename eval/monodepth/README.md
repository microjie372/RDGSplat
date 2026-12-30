# Monocular Depth Evaluation

Measures HY-World 2.0's own depth head on the standard benchmarks, establishing
the backbone's metric geometry. Nothing here touches the render-dedicated
decoders (RDGD) or the Target-Pose Conditioned Adapter (TCA); this is the
unmodified pretrained model.

Ported from CUT3R (`eval/monodepth`), so the metrics and the alignment are
theirs. Three of the four files are adapted from CUT3R and licensed under
CC BY-NC-SA 4.0; their changes are listed in `NOTICE`.

| file | origin |
|---|---|
| `tools.py` | CUT3R: alignment and metric functions |
| `metadata.py` | CUT3R: dataset paths and per-dataset file walking |
| `eval_metrics.py` | CUT3R: scoring |
| `launch.py` | this repository: the HY-World 2.0 depth predictions |

## Usage

Two phases. The first writes `.npy` depth maps, the second scores them.

```bash
# 1. dump predictions
python eval/monodepth/launch.py \
    --eval_dataset sintel \
    --output_dir outputs/monodepth/sintel_wm2

# 2. score them
python eval/monodepth/eval_metrics.py \
    --eval_dataset sintel \
    --output_dir outputs/monodepth/sintel_wm2
```

Datasets: `sintel`, `bonn`, `kitti`, `nyu`. `eval_metrics.py` pairs each prediction with the ground truth at the same position in the two sorted file lists, and stops if their counts differ.

## Datasets

Both files resolve from `$DATA_ROOT`, which defaults to `./data`:

```bash
export DATA_ROOT=/path/to/cut3r/data
```

`metadata.py` holds the image paths and `eval_metrics.py` the ground-truth
globs, so the two are separate lists rooted at the same variable:

```
nyu     $DATA_ROOT/nyu-v2/val/nyu_depths/*.npy
sintel  $DATA_ROOT/sintel/training/depth/*/*.dpt
bonn    $DATA_ROOT/bonn/rgbd_bonn_dataset/rgbd_bonn_<seq>/depth_110/*.png
kitti   $DATA_ROOT/kitti/depth_selection/val_selection_cropped/groundtruth_depth_gathered/*/*.png
```

## Alignment

Depth is predicted up to scale, so `tools.py::depth_evaluation` aligns before
scoring. Default is median scaling; `align_with_lstsq` (scale+shift),
`align_with_lad`, and `align_with_scale` are also available. Per-dataset
`max_depth` follows CUT3R: Sintel 70, Bonn 70, KITTI and NYU unbounded.

Reported metrics: AbsRel, SqRel, RMSE, LogRMSE, δ<1.25, δ<1.25², δ<1.25³.
