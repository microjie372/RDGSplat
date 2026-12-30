# Training

RDGSplat is trained on RE10K with WorldMirror 2.0 frozen. The render-dedicated heads, the target-pose conditioned
adapter and the residual pose head are optimized with an MSE and LPIPS loss on one target view per scene.

## 1. Prerequisites

1. Install the repository as a package: `pip install -e .`
2. Prepare the RE10K training chunks as described in [Setup](setup.md).

## 2. Configuration

Settings are read from `config/base_dataset.yaml` (data, backbone, optimization) and `config/rdgsplat.yaml` (the
method), and any of them can be overridden on the command line:

- `--chunks_dir`: the RE10K training split
- `--output_dir`: where the checkpoint is written
- `--num_steps`: the number of training steps

## 3. Training on RE10K

To train the released configuration, run:

```bash
python train/train.py --config config/rdgsplat.yaml \
    --chunks_dir ./datasets/re10k/train \
    --output_dir outputs/rdgsplat_re10k \
    --num_steps 200000
```

The released model was trained for 200k steps. A checkpoint `<output_dir>/rdgsplat_latest.pt` is written every
`save_every` steps; it holds the trained modules and the settings the evaluation scripts rebuild them from.
