# neuromask-flair

Brain MRI FLAIR abnormality segmentation using a 2D U-Net and Soft Dice Loss on the Kaggle LGG MRI Segmentation dataset (`mateuszbuda/lgg-mri-segmentation`).

> **Medical Disclaimer:** This project is for **research and educational purposes only** and is **not intended for clinical use** or medical diagnosis.

## Purpose & Architecture

- **Loader (`dataset_mri_loader.py`)**: Verifies 1-to-1 pairing between `.tif` slices and `_mask.tif` masks, reports orphans, performs seeded patient-level 70/15/15 splits (`splits.json`), computes z-score normalization strictly on the train split, binarizes masks to `{0, 1}`, and applies joint train-only augmentations.
- **Model (`unet_architecture.py`)**: 4-stage encoder, bottleneck, 4-stage decoder with double conv (`Conv2d -> BatchNorm2d -> ReLU`), skip-connection concatenation, configurable `base_channels` (default 32), and 1-channel logit output.
- **Loss & Metrics (`dice_loss.py`)**: Soft Dice loss on sigmoid outputs (`--loss dice` default; optional `--loss dice_bce` ablation). Empty-mask slices receive a Dice/IoU score of `1.0` when both ground truth and prediction are empty, and `0.0` if only one is empty.
- **Evaluation (`eval_mask_overlay.py`)**: Tunes probability threshold on validation only, reports test Dice across (a) all slices, (b) tumor-positive slices only, and (c) mean per patient, plus IoU, and saves 4-panel contour overlays (`MRI | GT | Prediction | Contour`) for best, median, and worst cases in `results/overlays/`.

## Setup

```bash
cd neuromask-flair
pip install -r requirements.txt
```

## How to Run

### Local Smoke Test (CPU, synthetic data)
```bash
pytest
python train_unet.py --smoke-test
```

### Local Full Training
```bash
python train_unet.py --data-dir /path/to/lgg-mri-segmentation/kaggle_3m --output-dir results
```

### Kaggle GPU Notebook
Open `neuromask_kaggle_pipeline.ipynb` on Kaggle with the `lgg-mri-segmentation` dataset attached, or run:
```bash
python train_unet.py --data-dir /kaggle/input/lgg-mri-segmentation/kaggle_3m --output-dir /kaggle/working/neuromask_results
```

## Results

Results: not run yet.

## Limitations

- Trained on 2D axial FLAIR slices independently without 3D volumetric context.
- Performance depends on manual doctor-drawn FLAIR masks from the TCGA-LGG cohort and may not generalize to other scanners or modalities.
