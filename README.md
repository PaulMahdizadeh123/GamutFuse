<div align="center">

# GamutFuse

### Beyond Y-Channel Substitution in RGB-Infrared Fusion with Registration and Hue-Preserving Color Reconstruction

**Mohammad Mahdizadeh** &nbsp;·&nbsp; **Temurbek Mirzayev**

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.7-%23ee4c2c)](https://pytorch.org/)

[Overview](#overview) &nbsp;|&nbsp;
[Installation](#installation) &nbsp;|&nbsp;
[Quick start](#quick-start) &nbsp;|&nbsp;
[Models](#pretrained-models) &nbsp;|&nbsp;
[Datasets](#datasets) &nbsp;|&nbsp;
[Training](#training) &nbsp;|&nbsp;
[Reproduction](#reproducing-the-paper) &nbsp;|&nbsp;
[Citation](#citation)

</div>

> [!CAUTION]
> **The manuscript is under review. The code and the trained models will be uploaded here after it is accepted.**

Official PyTorch implementation of **GamutFuse**, a framework for color-faithful fusion of
visible (RGB) and infrared images. GamutFuse aligns each unregistered pair, fuses it in the
luminance channel, and restores color with a gamut-preserving reconstruction, adding
infrared detail while keeping the hue of the visible image, with no clipping.

## Overview

GamutFuse has three stages:

- **Registration.** The infrared image is aligned to the RGB luminance with a bounded affine
  transform, estimated separately for every test pair. Already registered pairs are left unchanged.
- **Luminance fusion.** A U-Net with multi-level channel attention fuses the aligned infrared image
  and the RGB luminance, guided by ImageNet-pretrained ConvNeXt-Tiny features.
- **Hue-preserving color reconstruction.** The fused luminance replaces the RGB luminance, and the
  chroma is restored with a per-pixel scale that keeps every channel inside the displayable gamut.

The release covers five benchmarks: EPFL RGB-NIR Scene (near-infrared) and LLVIP, MSRS, RoadScene
and TNO (thermal infrared).

## Release status

- [ ] Training and inference code
- [ ] Pretrained models (EPFL, LLVIP, MSRS, RoadScene, TNO)
- [ ] Train/test splits of the paper
- [ ] Unit and end-to-end tests

The sections below document the release.

## Installation

```bash
git clone <repository-url>
cd GamutFuse
conda create -n gamutfuse python=3.10 -y
conda activate gamutfuse
pip install -r requirements.txt
```

`requirements.txt` pins the tested versions (PyTorch 2.7.1, torchvision 0.22.1, NumPy 1.26.4,
OpenCV 4.10).

<details>
<summary>Using a specific CUDA version or a preinstalled PyTorch</summary>

Install the matching `torch`/`torchvision` pair from
[pytorch.org](https://pytorch.org/get-started/locally/) first, then run:

```bash
pip install -r requirements-no-torch.txt
```

Do the same on NVIDIA containers and DGX systems that ship their own PyTorch build.

</details>

Verify the installation (about 30 s on a GPU machine, a few minutes on CPU):

```bash
python -m unittest discover -s tests -v
```

CUDA tests are skipped automatically on machines without an NVIDIA GPU.

## Quick start

Put the RGB images in one folder and the infrared images in another, with matching file names, and
run:

```bash
python main.py --test --use_gpu \
    --rgb_dir my_pairs/RGB --nir_dir my_pairs/NIR \
    --ckpt checkpoints/gamutfuse_epfl.pth --save_dir results/my_pairs
```

One fused 8-bit PNG per pair is written to `results/my_pairs/`.

| Option | Meaning |
|---|---|
| `--align_mode instance` | per-pair alignment (default, used in the paper) |
| `--align_mode network` | alignment by the trained `AffineAligner` |
| `--align_mode identity` | no alignment, for pairs that are already registered |
| `--save_aligned_nir` | also write the aligned infrared images to `<save_dir>/aligned_nir/` |
| `--save_luminance` | also write the fused and visible luminance to `<save_dir>/luminance/` |
| `--use_gpu` | run on CUDA (or Apple MPS); without it the CPU is used |

The model accepts full-resolution images of any size. The per-pair alignment runs on a copy whose
longer side is at most 512 pixels and takes a few seconds per pair on a GPU. Inference runs in
float32.

## Pretrained models

The `checkpoints/` folder contains the five models used in the paper. All use the ConvNeXt-Tiny
backbone, were trained with the settings in [Training](#training) (seed 42), and were selected by
the lowest validation loss.

| Model | Training data | Selected epoch |
|---|---|:---:|
| `gamutfuse_epfl.pth` | EPFL RGB-NIR Scene (main model) | 10 / 20 |
| `gamutfuse_llvip.pth` | LLVIP | 3 / 20 |
| `gamutfuse_msrs.pth` | MSRS | 15 / 20 |
| `gamutfuse_roadscene.pth` | RoadScene | 19 / 20 |
| `gamutfuse_tno.pth` | TNO | 20 / 20 |

Each file stores the weights together with the full training record: configuration,
train/validation indices, training file names, losses and software versions. Verify the files with:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS)
```

## Datasets

Download the datasets from their original sources:

| Dataset | Modalities | Source |
|---|---|---|
| EPFL RGB-NIR Scene | RGB + near-infrared | [epfl.ch](https://www.epfl.ch/labs/ivrl/research/downloads/rgb-nir-scene-dataset/) |
| LLVIP | visible + infrared | [github.com/bupt-ai-cz/LLVIP](https://github.com/bupt-ai-cz/LLVIP) |
| MSRS | visible + infrared | [github.com/Linfeng-Tang/MSRS](https://github.com/Linfeng-Tang/MSRS) |
| RoadScene | visible + infrared | [github.com/hanna-xu/RoadScene](https://github.com/hanna-xu/RoadScene) |
| TNO | visible + infrared | [figshare.com](https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029) |

**Expected layout.** One folder of RGB images and one folder of infrared images:

```
datasets/<name>/{train,test}/RGB/   visible images
datasets/<name>/{train,test}/NIR/   near-infrared or thermal infrared images
```

- The two images of a pair must have the same file name stem; extensions may differ.
- Supported formats: BMP, JPEG, PNG and TIFF, 8 or 16 bit.
- If the two images of a pair differ in size, the infrared image is resized to the RGB size before
  alignment.

**Paper splits.** The train/test splits are listed in `splits/<dataset>_{train,test}.txt`. For
LLVIP, the paper evaluates every 10th pair of the sorted test list (347 pairs,
`splits/llvip_test_subset.txt`). `scripts/prepare_split.py` builds the folders from a downloaded
dataset:

```bash
# EPFL: category folders with <id>_rgb.tiff / <id>_nir.tiff; pairs are named <category>__<id>.tiff
python scripts/prepare_split.py --epfl_root /path/to/nirscene1 --split splits/epfl_train.txt --out datasets/EPFL/train
python scripts/prepare_split.py --epfl_root /path/to/nirscene1 --split splits/epfl_test.txt  --out datasets/EPFL/test

# LLVIP, MSRS, RoadScene, TNO: visible and infrared images share a file name. Example for MSRS:
python scripts/prepare_split.py --rgb_dir /path/to/msrs/visible --nir_dir /path/to/msrs/infrared \
    --split splits/msrs_test.txt --out datasets/msrs/test
```

Links are created by default; add `--copy` to copy the files instead.

## Training

```bash
bash scripts/train.sh datasets/EPFL logs/epfl
```

This is equivalent to the full command:

```bash
python main.py --train --use_gpu \
    --rgb_dir datasets/EPFL/train/RGB --nir_dir datasets/EPFL/train/NIR \
    --epoch 20 --bs 2 --lr 1e-4 --weight_decay 1e-4 --patch_size 256 \
    --validation_split 0.2 --seed 42 --workers 0 \
    --alignment_weight 0.25 --affine_regularization 0.01 --color_weight 0.1 \
    --train_align network --logdir logs/epfl
```

These are the settings of all released models and the defaults of `main.py`.

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Schedule | cosine annealing over 20 epochs |
| Batch size | 2 |
| Gradient clipping | norm 1.0 |
| Augmentation | random 256 x 256 crops, flips and 90-degree rotations, applied identically to both images |
| Validation | 80/20 train/validation split drawn with the seed |

After every epoch `gamutfuse_latest.pth` is written, and `gamutfuse_best.pth` is updated when the
validation loss improves. The ImageNet weights of ConvNeXt-Tiny are downloaded by torchvision on
first use; `--no_pretrained_backbone` trains without them.

| Option | Meaning |
|---|---|
| `--train_align network` | train the `AffineAligner` jointly with the fusion network (default, used for the released models) |
| `--train_align identity` | train the fusion network on the pairs as given; the alignment and affine-prior terms have no effect |

<details>
<summary>Exporting a checkpoint for sharing</summary>

This drops the optimizer state and local paths and leaves the weights unchanged:

```bash
python scripts/export_checkpoint.py --src logs/epfl/gamutfuse_best.pth --dst checkpoints/my_model.pth --dataset EPFL
```

</details>

## Reproducing the paper

All commands are run from the repository root.

### Step 1. Check the environment

After [Installation](#installation):

```bash
python -m unittest discover -s tests -v        # all tests must pass (CUDA tests skip without a GPU)
(cd checkpoints && sha256sum -c SHA256SUMS)    # all five checkpoints must report OK
```

### Step 2. Download the datasets

Use the links in [Datasets](#datasets).

### Step 3. Build the train/test folders

```bash
# EPFL RGB-NIR Scene
for s in train test; do
  python scripts/prepare_split.py --epfl_root /path/to/nirscene1 --split splits/epfl_$s.txt --out datasets/EPFL/$s
done

# LLVIP, MSRS, RoadScene, TNO: point --rgb_dir / --nir_dir at the folders that hold ALL visible and
# ALL infrared images of the dataset (the split lists select the right pairs)
for d in llvip msrs roadscene tno; do
  for s in train test; do
    python scripts/prepare_split.py --rgb_dir /path/to/$d/visible --nir_dir /path/to/$d/infrared \
        --split splits/${d}_$s.txt --out datasets/$d/$s
  done
done

# LLVIP evaluation subset used in the paper (347 pairs)
python scripts/prepare_split.py --rgb_dir /path/to/llvip/visible --nir_dir /path/to/llvip/infrared \
    --split splits/llvip_test_subset.txt --out datasets/llvip/test_subset
```

The script stops with an error if any listed pair is missing, so a successful run confirms that the
folders contain exactly the pairs used in the paper.

### Step 4. Generate the fused images

```bash
# Main NIR result: EPFL test set (143 pairs)
python main.py --test --use_gpu --rgb_dir datasets/EPFL/test/RGB --nir_dir datasets/EPFL/test/NIR \
    --ckpt checkpoints/gamutfuse_epfl.pth --save_dir results/epfl

# In-domain models on the infrared datasets
python main.py --test --use_gpu --rgb_dir datasets/llvip/test_subset/RGB --nir_dir datasets/llvip/test_subset/NIR \
    --ckpt checkpoints/gamutfuse_llvip.pth --save_dir results/llvip
for d in msrs roadscene tno; do
  python main.py --test --use_gpu --rgb_dir datasets/$d/test/RGB --nir_dir datasets/$d/test/NIR \
      --ckpt checkpoints/gamutfuse_$d.pth --save_dir results/$d
done

# Cross-domain: the EPFL model applied to the infrared datasets
for d in msrs roadscene tno; do
  python main.py --test --use_gpu --rgb_dir datasets/$d/test/RGB --nir_dir datasets/$d/test/NIR \
      --ckpt checkpoints/gamutfuse_epfl.pth --save_dir results/epfl_on_$d
done
python main.py --test --use_gpu --rgb_dir datasets/llvip/test_subset/RGB --nir_dir datasets/llvip/test_subset/NIR \
    --ckpt checkpoints/gamutfuse_epfl.pth --save_dir results/epfl_on_llvip
```

The results in the paper use the default per-pair alignment (`--align_mode instance`). Add
`--align_mode identity` (no alignment) or `--align_mode network` (trained aligner) to produce the
corresponding comparison rows. Each run writes one fused PNG per test pair, which can then be
evaluated with the image-fusion metrics of your choice.

### Step 5. Retrain the models (optional)

<details>
<summary>Show the retraining commands</summary>

```bash
bash scripts/train.sh datasets/EPFL      logs/epfl
bash scripts/train.sh datasets/llvip     logs/llvip
bash scripts/train.sh datasets/msrs      logs/msrs
bash scripts/train.sh datasets/roadscene logs/roadscene
bash scripts/train.sh datasets/tno       logs/tno
```

Each run uses the settings of the released models (20 epochs, batch size 2, seed 42, learned aligner
in the training loop) and keeps the epoch with the lowest validation loss as
`logs/<name>/gamutfuse_best.pth`. The seeded train/validation split is the same as the one stored in
the released checkpoints. To check this, compare the stored indices:

```bash
python -c "
from models.checkpoint import load_checkpoint
a = load_checkpoint('checkpoints/gamutfuse_epfl.pth'); b = load_checkpoint('logs/epfl/gamutfuse_best.pth')
print('same split:', a['training_indices'] == b['training_indices'] and a['validation_indices'] == b['validation_indices'])"
```

Then repeat step 4 with `--ckpt logs/<name>/gamutfuse_best.pth`. Retrained weights match the
released ones only on identical hardware and software, so expect close but not bit-identical
numbers.

</details>

### Reproducibility notes

- The released models reproduce the fused images of the paper exactly with the environment in
  `requirements.txt` on an NVIDIA GPU (tested on Linux, CUDA 12.8).
- The per-pair aligner runs several hundred optimization steps, so very small numerical differences
  (other GPUs, CPU instead of GPU, other library versions) can lead to slightly different transforms
  and therefore slightly different images and scores. `--align_mode identity` and
  `--align_mode network` are much less sensitive.
- Training is seeded (initialization, split, augmentation, data order) and deterministic on the same
  device and software. Bit-identical results across different hardware, thread counts or library
  versions are not guaranteed.
- On Apple MPS the affine warp of the trained aligner runs on the CPU, because PyTorch has no MPS
  backward kernel for `grid_sample`.

## Repository structure

```
main.py                     command-line entry point (training and inference)
models/gamutfuse.py         GamutFuse model, AffineAligner, color reconstruction
models/instance_aligner.py  per-pair affine alignment
models/fusion_net.py        U-Net fusion network with channel attention
models/feature_backbone.py  ConvNeXt-Tiny feature pyramid
models/losses.py            fusion, alignment and registration losses
models/training.py          training loop and checkpoint writing
models/checkpoint.py        checkpoint loading
data/rgbnir_dataset.py      paired RGB-NIR data loading and augmentation
scripts/                    training/inference wrappers, data preparation, checkpoint export
splits/                     train/test file lists of the paper (and the LLVIP evaluation subset)
checkpoints/                released models
tests/                      unit and end-to-end tests
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{mahdizadeh2026gamutfuse,
  title   = {GamutFuse: Beyond Y-Channel Substitution in RGB--Infrared Fusion with Registration and Hue-Preserving Color Reconstruction},
  author  = {Mahdizadeh, Mohammad and Mirzayev, Temurbek},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## Acknowledgements

We thank the authors of the EPFL RGB-NIR Scene, LLVIP, MSRS, RoadScene and TNO datasets for making
their data publicly available.

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions, please open an issue or contact Mohammad (Paul) Mahdizadeh at
[Paul.Mahdizadeh@gmail.com](mailto:Paul.Mahdizadeh@gmail.com).
