# Evaluation

## Novel View Synthesis

```bash
# RE10K
python eval/nvs/launch.py \
    --chunks_dir ./datasets/re10k/test \
    --eval_index ./assets/evaluation_index_re10k.json \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --output_dir outputs/eval/re10k

# ACID
python eval/nvs/launch.py \
    --chunks_dir ./datasets/acid/test \
    --eval_index ./assets/evaluation_index_acid.json \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --output_dir outputs/eval/acid

# DL3DV
python eval/nvs/launch.py \
    --chunks_dir ./datasets/dl3dv/test \
    --eval_index ./assets/evaluation_index_dl3dv.json \
    --original_h 270 --original_w 480 \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --output_dir outputs/eval/dl3dv

# DTU
python eval/nvs/launch.py \
    --chunks_dir ./datasets/dtu/test \
    --eval_index ./assets/evaluation_index_dtu.json \
    --original_h 512 --original_w 640 \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --output_dir outputs/eval/dtu
```

The model is trained on RE10K alone; ACID, DL3DV and DTU are zero-shot.
`--original_h` and `--original_w` give each dataset's source resolution and
default to RE10K's 360x640, so only DL3DV and DTU need them.

`--fraction` scores a subset of the evaluation index, e.g. `--fraction 0.05`
for a quick check.

The frozen backbone on its own is scored by `eval/nvs/launch_baseline.py`,
which takes the same dataset arguments and no checkpoint. `--means depth_head`
(the default) places its Gaussians at the depth head's depth, `--means gs_depth`
at the Gaussian head's own.

## Metric Geometry

RDGSplat preserves the backbone's metric predictions. Each script scores
the backbone's own predictions with the trained modules attached:

```bash
# two-view pose
python eval/pose/launch.py \
    --chunks_dir ./datasets/re10k/test \
    --eval_index ./assets/evaluation_index_re10k.json \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --output_dir outputs/eval/pose

# video depth
python eval/depth/launch.py --eval_dataset sintel \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --output_dir outputs/eval/depth/sintel
python eval/depth/eval_depth.py --eval_dataset sintel \
    --output_dir outputs/eval/depth/sintel --align scale
```

Without `--ckpt`, both scripts score the frozen backbone alone; the results
are identical with and without it. The pose script scores the relative pose
of the last context view and of every target view, each against context
view 0.
