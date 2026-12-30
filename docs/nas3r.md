# Generalization to NAS3R

`rdgsplat/nas3r/` applies RDGSplat to a trained [NAS3R](https://github.com/ranrhuang/NAS3R) checkpoint, inside a
NAS3R checkout and with NAS3R's own environment and entry point.

## 1. Prerequisites

1. Install NAS3R and prepare its datasets following [its instructions](https://github.com/ranrhuang/NAS3R#installation).
2. In the NAS3R checkout, link the package and copy its configs:

```bash
ln -s /path/to/RDGSplat/rdgsplat rdgsplat
cp -r rdgsplat/nas3r/config/* config/
```

## 2. Integration

Add two lines to NAS3R's `src/main.py`: the import above `from src.config import load_typed_root_config`,

```python
import rdgsplat.nas3r
```

and the call as the first statement of `train()`:

```python
rdgsplat.nas3r.install()
```

## 3. Training

`checkpointing.load` is the trained NAS3R checkpoint RDGSplat is attached to. Both configurations train for 50k steps.

```bash
# NAS3R, random initialization
python -m src.main +experiment=nas3r/rdgsplat/re10k checkpointing.load=/path/to/re10k_nas3r.ckpt

# NAS3R, VGGT initialization
python -m src.main +experiment=nas3r/rdgsplat/re10k_vggt checkpointing.load=/path/to/re10k_nas3r_pretrained.ckpt
```

## 4. Evaluation

```bash
# RE10K
python -m src.main +experiment=nas3r/rdgsplat/re10k mode=test \
    checkpointing.load=/path/to/rdgsplat_nas3r_re10k.ckpt \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_re10k.json \
    test.output_path=outputs/rdgsplat_nas3r/eval_re10k

# ACID
python -m src.main +experiment=nas3r/rdgsplat/re10k mode=test \
    checkpointing.load=/path/to/rdgsplat_nas3r_re10k.ckpt \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_acid.json \
    dataset.re10k.roots=[datasets/acid] dataset.re10k.original_image_shape=[360,640] \
    test.output_path=outputs/rdgsplat_nas3r/eval_acid

# DTU
python -m src.main +experiment=nas3r/rdgsplat/re10k mode=test \
    checkpointing.load=/path/to/rdgsplat_nas3r_re10k.ckpt \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_dtu.json \
    dataset.re10k.roots=[datasets/dtu] dataset.re10k.original_image_shape=[512,640] \
    test.output_path=outputs/rdgsplat_nas3r/eval_dtu

# DL3DV
python -m src.main +experiment=nas3r/rdgsplat/re10k mode=test \
    checkpointing.load=/path/to/rdgsplat_nas3r_re10k.ckpt \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_dl3dv.json \
    dataset.re10k.roots=[datasets/dl3dv] dataset.re10k.original_image_shape=[270,480] \
    test.output_path=outputs/rdgsplat_nas3r/eval_dl3dv
```

This part builds only on NAS3R, which is MIT licensed, and uses no HY-World 2.0 code or weights.
