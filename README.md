# GamutFuse

> [!CAUTION]
> **The manuscript is UNDER review at the moment. We will upload the code and the trained models here after it is accepted.**
> 
Official PyTorch implementation of **GamutFuse**, a framework for colour-faithful fusion of
visible (RGB) and infrared images. GamutFuse aligns each unregistered pair, fuses it in the
luminance channel, and restores colour with a gamut-preserving reconstruction, adding
infrared detail while keeping the hue of the visible image, with no clipping.

This repository contains the code and the trained checkpoints needed to reproduce the paper.
For a step-by-step walkthrough, see [Reproducing the paper](#reproducing-the-paper).



## Installation

```bash
git clone <this repository>
cd GamutFuse
conda create -n gamutfuse python=3.10 -y
conda activate gamutfuse
pip install -r requirements.txt
```

`requirements.txt` pins the tested versions (PyTorch 2.7.1, torchvision 0.22.1, NumPy 1.26.4,
OpenCV 4.10). For a particular CUDA version, install the matching `torch`/`torchvision` pair from
[pytorch.org](https://pytorch.org/get-started/locally/) first and then
`pip install -r requirements-no-torch.txt`. The same applies to NVIDIA containers and DGX systems that
ship their own PyTorch build.

Check the installation (about 30 s on a GPU machine, a few minutes on CPU):

```bash
python -m unittest discover -s tests -v
```

The CUDA tests are skipped automatically on machines without an NVIDIA GPU.

## Checkpoints

The `checkpoints/` folder contains the five models used in the paper. All use the ConvNeXt-Tiny backbone,
were trained with the settings in [Training](#training) (seed 42), and were selected by the lowest
validation loss.

| File | Training data | Epoch |
|---|---|---|
| `gamutfuse_epfl.pth` | EPFL RGB-NIR Scene (main model) | 10 / 20 |
| `gamutfuse_llvip.pth` | LLVIP | 3 / 20 |
| `gamutfuse_msrs.pth` | MSRS | 15 / 20 |
| `gamutfuse_roadscene.pth` | RoadScene | 19 / 20 |
| `gamutfuse_tno.pth` | TNO | 20 / 20 |

Each file stores the model weights together with the full training record (training configuration,
train/validation indices, training file names, losses and software versions). Checksums are in
`checkpoints/SHA256SUMS` (`sha256sum -c SHA256SUMS` inside the folder).

## Data

Download the datasets from their original sources:

- EPFL RGB-NIR Scene dataset: <https://www.epfl.ch/labs/ivrl/research/downloads/rgb-nir-scene-dataset/>
- LLVIP: <https://github.com/bupt-ai-cz/LLVIP>
- MSRS: <https://github.com/Linfeng-Tang/MSRS>
- RoadScene: <https://github.com/hanna-xu/RoadScene>
- TNO Image Fusion Dataset: <https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029>

The code expects one folder of RGB (visible) images and one folder of NIR (or infrared) images; the two
images of a pair must have the same file name stem (extensions may differ). Supported formats are
BMP, JPEG, PNG and TIFF, 8 or 16 bit. If the two images of a pair differ in size, the NIR image is
resized to the RGB size before alignment.

The train/test splits of the paper are listed in `splits/<dataset>_{train,test}.txt`. For LLVIP, the
paper evaluates every 10th pair of the sorted test list (347 pairs, `splits/llvip_test_subset.txt`).
`scripts/prepare_split.py` builds the expected folders from a downloaded dataset:

```bash
# EPFL (category folders with <id>_rgb.tiff / <id>_nir.tiff; pairs are named <category>__<id>.tiff)
python scripts/prepare_split.py --epfl_root /path/to/nirscene1 --split splits/epfl_train.txt --out datasets/EPFL/train
python scripts/prepare_split.py --epfl_root /path/to/nirscene1 --split splits/epfl_test.txt  --out datasets/EPFL/test

# Datasets whose visible and infrared images share a file name (LLVIP, MSRS, RoadScene, TNO), e.g. MSRS
python scripts/prepare_split.py --rgb_dir /path/to/MSRS/test/<visible> --nir_dir /path/to/MSRS/test/<infrared> \
    --split splits/msrs_test.txt --out datasets/MSRS/test
```

The result is `datasets/<NAME>/{train,test}/{RGB,NIR}/`. Links are created by default; add `--copy`
to copy the files instead. Infrared datasets (LLVIP, MSRS, RoadScene, TNO) are used in exactly the
same way, with the infrared image in place of the NIR image.

## Inference

```bash
python main.py --test --use_gpu \
    --rgb_dir datasets/EPFL/test/RGB --nir_dir datasets/EPFL/test/NIR \
    --ckpt checkpoints/gamutfuse_epfl.pth --save_dir results/epfl
```

or `bash scripts/test.sh datasets/EPFL checkpoints/gamutfuse_epfl.pth results/epfl`.

The fused images are written as `results/epfl/<stem>.png` (8-bit RGB). Useful options:

| Option | Meaning |
|---|---|
| `--align_mode instance` | per-pair alignment (default, used in the paper) |
| `--align_mode network` | alignment by the trained `AffineAligner` |
| `--align_mode identity` | no alignment, for pairs that are already registered |
| `--save_aligned_nir` | also write the aligned NIR images to `<save_dir>/aligned_nir/` |
| `--save_luminance` | also write the fused and visible luminance to `<save_dir>/luminance/` |
| `--use_gpu` | run on CUDA (or Apple MPS); without it the CPU is used |

The model works on full-resolution images of any size; the per-pair alignment runs on a copy whose
longer side is at most 512 pixels and takes a few seconds per pair on a GPU. Inference runs in float32.

## Training

```bash
python main.py --train --use_gpu \
    --rgb_dir datasets/EPFL/train/RGB --nir_dir datasets/EPFL/train/NIR \
    --epoch 20 --bs 2 --lr 1e-4 --weight_decay 1e-4 --patch_size 256 \
    --validation_split 0.2 --seed 42 --workers 0 \
    --alignment_weight 0.25 --affine_regularization 0.01 --color_weight 0.1 \
    --train_align network --logdir logs/epfl
```

or `bash scripts/train.sh datasets/EPFL logs/epfl`. These are the settings of all released checkpoints
(and the defaults of `main.py`). Training uses AdamW with cosine annealing over the epochs, gradient-norm
clipping at 1.0, random 256 x 256 crops with flips and 90-degree rotations (applied identically to both
images), and an 80/20 train/validation split drawn with the seed. After every epoch,
`gamutfuse_latest.pth` is written, and `gamutfuse_best.pth` when the validation loss improves. The
ImageNet weights of ConvNeXt-Tiny are downloaded by torchvision on first use
(`--no_pretrained_backbone` trains without them).

`--train_align network` (default) trains the `AffineAligner` jointly with the fusion network, as for the
released checkpoints. `--train_align identity` trains the fusion network on the pairs as given
(the alignment and affine-prior terms then have no effect).

To shrink a training checkpoint for sharing (drops the optimizer state and local paths, keeps the
weights unchanged):

```bash
python scripts/export_checkpoint.py --src logs/epfl/gamutfuse_best.pth --dst checkpoints/my_model.pth --dataset EPFL
```
## Reproducing the paper

All commands are run from the repository root.

**1. Install and check the environment**

```bash
conda create -n gamutfuse python=3.10 -y
conda activate gamutfuse
pip install -r requirements.txt
python -m unittest discover -s tests -v                # all tests must pass (CUDA tests skip without a GPU)
(cd checkpoints && sha256sum -c SHA256SUMS)            # all five checkpoints must report OK
```

**2. Download the datasets** from the links in [Data](#data).

**3. Build the paper's train/test folders**

```bash
# EPFL RGB-NIR Scene
for s in train test; do
  python scripts/prepare_split.py --epfl_root /path/to/nirscene1 --split splits/epfl_$s.txt --out datasets/EPFL/$s
done

# LLVIP, MSRS, RoadScene, TNO: point --rgb_dir / --nir_dir at the folders that hold ALL visible and ALL
# infrared images of the dataset (the split lists select the right pairs)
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
folders contain exactly the paper's pairs.

**4. Reproduce the fused images with the released checkpoints**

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

The paper's results use the default per-pair alignment (`--align_mode instance`). Add
`--align_mode identity` (no alignment) or `--align_mode network` (trained aligner) to produce the
corresponding comparison rows. Each run writes one fused PNG per test pair; evaluate them with the
image-fusion metrics of your choice.
**5. Retrain the models from scratch (optional)**

```bash
bash scripts/train.sh datasets/EPFL      logs/epfl
bash scripts/train.sh datasets/llvip     logs/llvip
bash scripts/train.sh datasets/msrs      logs/msrs
bash scripts/train.sh datasets/roadscene logs/roadscene
bash scripts/train.sh datasets/tno       logs/tno
```

Each run uses the settings of the released checkpoints (20 epochs, batch size 2, seed 42, learned
aligner in the training loop) and keeps the epoch with the lowest validation loss as
`logs/<name>/gamutfuse_best.pth`. The seeded train/validation split is the same as the one stored in
the released checkpoints. To check, compare the stored indices:

```bash
python -c "
from models.checkpoint import load_checkpoint
a = load_checkpoint('checkpoints/gamutfuse_epfl.pth'); b = load_checkpoint('logs/epfl/gamutfuse_best.pth')
print('same split:', a['training_indices'] == b['training_indices'] and a['validation_indices'] == b['validation_indices'])"
```

Then use the new checkpoint in step 4 with `--ckpt logs/<name>/gamutfuse_best.pth`. Retrained weights
match the released ones only on identical hardware and software (see the notes below), so expect
close but not bit-identical numbers.

## Reproducibility notes

- The released checkpoints reproduce the paper's fused images exactly with the environment in
  `requirements.txt` on an NVIDIA GPU (tested on Linux, CUDA 12.8).
- The per-pair aligner runs several hundred optimisation steps, so very small numerical differences
  (other GPUs, CPU instead of GPU, other library versions) can lead to slightly different transforms and
  therefore slightly different images and scores. `--align_mode identity` and `--align_mode network`
  are much less sensitive.
- Training is seeded (initialisation, split, augmentation, data order) and deterministic on the same
  device and software. Bit-identical results across different hardware, thread counts or library
  versions are not guaranteed.
- On Apple MPS the affine warp of the trained aligner runs on the CPU, because PyTorch has no MPS backward
  kernel for `grid_sample`.

## Repository structure

```
main.py                     command-line entry point (training and inference)
models/gamutfuse.py         GamutFuse model, AffineAligner, colour reconstruction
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



## Citing

```bibtex
@article{mahdizadeh2026gamutfuse,
  title   = {GamutFuse: Beyond Y-Channel Substitution in RGB--Infrared Fusion with Registration and Hue-Preserving Color Reconstruction},
  author  = {Mahdizadeh, Mohammad and Mirzayev, Temurbek},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License
MIT License

## Contact
Mohammad Mahdizadeh (Paul Mahdizadeh), Paul.Mahdizadeh@gmail.com

