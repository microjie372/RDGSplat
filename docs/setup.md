# Setup

## 1. Installation

```bash
git clone https://github.com/microjie372/RDGSplat.git
cd RDGSplat
```

Each backbone brings its own environment, including its own rasterizer build.
Set up the backbone first, then add this repository's extras on top.

### HY-World 2.0

Follow
[HY-World 2.0's installation](https://github.com/Tencent-Hunyuan/HY-World-2.0#installation),
which covers torch, `gsplat` and a FlashAttention backend. Only its
`worldrecon` component is used here, so its own simpler `gsplat` path applies:

```bash
pip install git+https://github.com/nerfstudio-project/gsplat.git
```

Then install this repository, which adds what it needs beyond the backbone:

```bash
pip install -e .
```

The released results were produced with Python 3.11, torch 2.7.1+cu126 and
flash-attn 2.8.3.post1.

`gsplat` compiles its CUDA kernels on first use rather than at install, so a
CUDA toolkit with `nvcc` must be present and the first run stalls for several
minutes. Without `nvcc` it disables itself with a printed warning instead of
raising, which surfaces later as a confusing error.

### NAS3R

A separate environment, built from
[NAS3R's own instructions](https://github.com/ranrhuang/NAS3R#installation).
It needs Lightning, Hydra and wandb, which this repository does not install.
See [Generalization to NAS3R](nas3r.md).

## 2. Pretrained Weights

HY-World 2.0 is not redistributed here. It downloads itself from Hugging Face
on first run, so no action is needed beyond network access. Using it means
accepting Tencent's own license terms:

> https://github.com/Tencent-Hunyuan/HY-World-2.0
> https://huggingface.co/tencent/HY-World-2.0

For NAS3R, take a trained checkpoint from that project and point its config at
it, as described in [Generalization to NAS3R](nas3r.md).

## 3. Datasets

### Novel View Synthesis and Pose

These read NAS3R's `.torch` chunk format, and the evaluation indices under
`assets/` are NAS3R's own. Follow
[NAS3R's DATASETS.md](https://github.com/ranrhuang/NAS3R/blob/main/DATASETS.md)
to obtain and convert them; nothing here changes its procedure.

| Dataset | Used for | Resolution |
|---|---|---|
| RealEstate10K | training, NVS, pose | 360x640 |
| ACID | NVS, zero-shot | 360x640 |
| DL3DV | NVS, zero-shot | 270x480 |
| DTU | NVS, zero-shot | 512x640 |

RealEstate10K and ACID come from
[pixelSplat's processed 360p release](https://github.com/dcharatan/pixelsplat?tab=readme-ov-file#acquiring-datasets);
DL3DV from [DL3DV-480p](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P),
converted with NAS3R's own scripts. Only the test split is needed for the
zero-shot datasets.

Expected layout, matching NAS3R's:

```
datasets/
├── re10k/{train,test}/*.torch
├── acid/test/*.torch
├── dl3dv/test/*.torch
└── dtu/test/*.torch
```

`--chunks_dir` takes a split directory, so the layout can live anywhere. Only
the `.torch` chunks are read; NAS3R's `index.json` may sit beside them but is
not used here, since scenes are selected by the evaluation index instead.

### Depth

The depth benchmarks are CUT3R's, preprocessed by
[CUT3R's own instructions](https://github.com/CUT3R/CUT3R/blob/main/docs/preprocess.md).
Sintel, Bonn and KITTI are used.

Paths resolve from `$DATA_ROOT`, which defaults to `./data`:

```bash
export DATA_ROOT=/path/to/cut3r/data
```

Two long-sequence variants have their own roots, `$BONN_LONG_ROOT` and
`$KITTI_LONG_ROOT`, used only by the long-sequence rows.
