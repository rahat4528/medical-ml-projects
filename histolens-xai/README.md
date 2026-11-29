# histolens-xai

Lymph node metastasis detection on PatchCamelyon (PCam) using ResNet-50 / DenseNet-121 transfer learning and from-scratch Grad-CAM explainability.

> **Medical Disclaimer:** This project is for **research and educational purposes only** and is **not intended for clinical use** or medical diagnosis.

## Purpose & Architecture

- **Lazy Loader (`patchcamelyon_loader.py`)**: Reads PCam HDF5 files lazily inside each DataLoader worker (`h5py.File` opened per worker, never in `__init__`), tries `torchvision.datasets.PCAM` and local HDF5 paths, and supports Kaggle's `histopathologic-cancer-detection` variant (noting that its splits are not the official PCam splits). Applies flips, 90° rotations, and mild color jitter on train only.
- **Model (`transfer_binary_classifier.py`)**: Pretrained ResNet-50 (default) or DenseNet-121 (`--backbone`) with 1-logit binary head (`BCEWithLogitsLoss`). Resizes 96×96 patches to 224×224 so the final conv feature map is 7×7 for Grad-CAM.
- **Grad-CAM (`gradcam_explainer.py`)**: Implemented from scratch using forward and backward hooks, global-average-pooled gradients, ReLU, `[0, 1]` normalization, bilinear upsampling to 96×96, hook cleanup, center 32×32 box energy share, and head-weight randomization sanity check.
- **Audit (`xai_error_audit.py`)**: Generates overlay grids for (a) confident correct, (b) most uncertain, and (c) worst misclassified predictions, plus `center_energy_share.csv`.

## Setup

```bash
cd histolens-xai
pip install -r requirements.txt
```

## How to Run

### Local Smoke Test (CPU, synthetic PCam HDF5)
```bash
pytest
python train_histolens.py --smoke-test
```

### Local / Kaggle Full Training
```bash
python train_histolens.py --data-dir /kaggle/input/patchcamelyon --backbone resnet50 --output-dir /kaggle/working/histolens_results
```

## Results

Results: not run yet.

## Pathologist-Style Review (Template — Populate After Real Results)

- **Nuclear morphology**: *(To be evaluated after inspecting real `confident_correct_grid.png` and `center_energy_share.csv`.)*
- **Stain artifacts & whitespace**: *(To be evaluated after inspecting `worst_misclassified_grid.png` for eosin/hematoxylin artifacts or background whitespace.)*

## Limitations

- Patch-level classification on 96×96 regions lacks slide-level context and neighboring lymph node architecture.
- Grad-CAM spatial resolution (7×7 upsampled to 96×96) provides coarse localization rather than cell-level segmentation.
