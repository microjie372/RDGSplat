<div align="center">

# RDGSplat: Render-Dedicated Geometry for Novel View Synthesis

[![arXiv](https://img.shields.io/badge/arXiv-2610.09173-b31b1b.svg)](https://arxiv.org/abs/2610.09173)

</div>

Recent 3D foundation models extend to novel view synthesis by carrying a Gaussian head on the representation they already use for reconstruction. However, their rendering quality lags far behind their reconstruction accuracy, because the renderer reads a geometry and a representation that are both optimized for metric reconstruction. Prior methods alleviate this by updating the backbone weights, but they thereby sacrifice the metric predictions the model was built for. To this end, we propose RDGSplat, which decodes a geometry dedicated to rendering from a frozen 3D foundation model while keeping its metric predictions exact. In particular, we devise Render-Dedicated Geometry Decoding, which duplicates the pretrained decoders and optimizes the duplicates under photometric supervision alone. Then, a Target-Pose Conditioned Adapter is introduced to adapt the representation those decoders read towards rendering, conditioned on the predicted target pose. Extensive experiments show that RDGSplat improves novel view synthesis for three feed-forward models of two architectures on four benchmarks, with every pretrained weight frozen. On RE10K, it raises WM2.0 from 20.918 to 25.149 dB by training 205.5 M added parameters against a frozen 1.4 B backbone, and leaves its predicted depth and pose unchanged.

---

## Documentation

| | |
|---|---|
| [Setup](docs/setup.md) | environment, backbone weights, datasets |
| [Training](docs/train.md) | prerequisites, configuration and the training command |
| [Evaluation](docs/eval.md) | novel view synthesis and metric geometry |
| [Generalization to NAS3R](docs/nas3r.md) | the same method on a second backbone |
| [License](docs/license.md) | terms, territory and attribution |

---

## Model Zoo

| Checkpoint | Backbone | Trained on | Steps | Download |
|---|---|---|---|---|
| `rdgsplat_wm2_re10k.pt` | HY-World 2.0 | RE10K | 200k | [HuggingFace](https://huggingface.co/microjet378/RDGSplat) |
| `rdgsplat_nas3r_re10k.ckpt` | NAS3R, random init | RE10K | 50k | [HuggingFace](https://huggingface.co/microjet378/RDGSplat) |
| `rdgsplat_nas3r_vggt_re10k.ckpt` | NAS3R, VGGT init | RE10K | 50k | [HuggingFace](https://huggingface.co/microjet378/RDGSplat) |

```bash
mkdir -p checkpoints          # rdgsplat_wm2_re10k.pt goes here
```

The two NAS3R checkpoints are loaded from inside a NAS3R checkout instead.

---

## Quick Start

```bash
pip install -e .

python eval/nvs/launch.py \
    --chunks_dir ./datasets/re10k/test \
    --eval_index ./assets/evaluation_index_re10k.json \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --fraction 0.05 \
    --output_dir outputs/eval/re10k_quick
```

---

## Training

```bash
python train/train.py --config config/rdgsplat.yaml \
    --chunks_dir ./datasets/re10k/train \
    --output_dir outputs/rdgsplat_re10k \
    --num_steps 200000
```

Details: [Training](docs/train.md).

---

## Evaluation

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
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --original_h 270 --original_w 480 \
    --output_dir outputs/eval/dl3dv

# DTU
python eval/nvs/launch.py \
    --chunks_dir ./datasets/dtu/test \
    --eval_index ./assets/evaluation_index_dtu.json \
    --ckpt checkpoints/rdgsplat_wm2_re10k.pt \
    --original_h 512 --original_w 640 \
    --output_dir outputs/eval/dtu
```

Metric geometry and the frozen-backbone baselines: [Evaluation](docs/eval.md).

---

## Generalization to NAS3R

NAS3R runs under its own Hydra entry point, from inside a NAS3R checkout:
[Generalization to NAS3R](docs/nas3r.md).

---

## Citation

If you find this project useful, please consider citing:

```bibtex
@article{zheng2026rdgsplat,
  title={RDGSplat: Render-Dedicated Geometry for Novel View Synthesis},
  author={Zheng, Zhijie and Xiang, Xinhao and Zhang, Jiawei},
  journal={arXiv preprint arXiv:2610.09173},
  year={2026}
}
```

---

## License

This work is a Model Derivative of Tencent HY-World 2.0 and is distributed
under the Tencent HY-World 2.0 Community License Agreement. The license does
not apply in the European Union, the United Kingdom or South Korea. Read
[`License.txt`](License.txt), [`NOTICE`](NOTICE) and
[docs/license.md](docs/license.md) before use.

Tencent is not affiliated with, and does not endorse, this project.

Powered by Tencent HY.

---

## Acknowledgements

Thanks to these great repositories: [HY-World 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0),
[NAS3R](https://github.com/ranrhuang/NAS3R), [VGGT](https://github.com/facebookresearch/vggt),
[CUT3R](https://github.com/CUT3R/CUT3R), [TTT3R](https://github.com/Inception3D/TTT3R),
[gsplat](https://github.com/nerfstudio-project/gsplat) and [pixelSplat](https://github.com/dcharatan/pixelsplat).
Our evaluation protocol and indices follow NAS3R, and our depth evaluation follows CUT3R.
