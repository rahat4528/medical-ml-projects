# Medical ML Projects

A monorepo of five self-contained, leakage-proof medical machine learning projects built with PyTorch and designed for Kaggle free GPU notebooks (T4/P100).

> **Medical Disclaimer:** All code, models, and outputs in this repository are for **research and educational purposes only** and are **not intended for clinical use** or medical diagnosis.

## Projects Overview

### 1. [`neuromask-flair/`](neuromask-flair/) — Brain MRI Abnormality Segmentation
Segments LGG brain tumor FLAIR abnormalities slice-by-slice using a 2D U-Net and Soft Dice Loss with patient-level 70/15/15 splits, train-only z-score normalization, validation threshold tuning, and contour overlays.

### 2. [`cardiolead-12/`](cardiolead-12/) — 12-Lead ECG Multi-Label Classification
Classifies 12-lead ECG recordings from PhysioNet PTB-XL using a 4-stage 1D ResNet with independent sigmoids (`BCEWithLogitsLoss`), official `strat_fold` splits, per-lead train standardization, and MI vs rhythm AUROC analysis.

### 3. [`opticgrade-dr/`](opticgrade-dr/) — Diabetic Retinopathy 5-Grade Ordinal Grading
Grades retinal fundus images (0–4) on APTOS 2019 using pretrained `timm` EfficientNet-B3, black-border cropping, optional Ben Graham enhancement, two-stage transfer learning, and Nelder-Mead QWK threshold calibration.

### 4. [`somnowave-seq/`](somnowave-seq/) — Full-Night EEG Sleep Staging
Stages full-night Sleep-EDF polysomnography (Awake, Light, Deep, REM) using MNE-Python 30s epoching, STFT spectrograms + band powers, subject-level splits, and two-step CNN + BiLSTM sequence training.

### 5. [`histolens-xai/`](histolens-xai/) — Lymph Node Metastasis Detection & Grad-CAM XAI
Detects tumor tissue in PatchCamelyon 96×96 histopathology patches using lazy HDF5 loading, ResNet-50 / DenseNet-121 two-stage fine-tuning, from-scratch Grad-CAM hooks, and center 32×32 energy audit grids.

| # | Project | Domain | Core Architecture | Dataset | Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | [`neuromask-flair/`](neuromask-flair/) | Neuro-oncology MRI | 2D U-Net + Soft Dice Loss | Kaggle LGG MRI (`mateuszbuda`) | Ready (Results: not run yet) |
| 2 | [`cardiolead-12/`](cardiolead-12/) | Cardiology ECG | 1D ResNet + `BCEWithLogitsLoss` | PhysioNet PTB-XL | Ready (Results: not run yet) |
| 3 | [`opticgrade-dr/`](opticgrade-dr/) | Ophthalmology | EfficientNet-B3 + Two-Stage Transfer | Kaggle APTOS 2019 | Ready (Results: not run yet) |
| 4 | [`somnowave-seq/`](somnowave-seq/) | Sleep Medicine | MNE + STFT + CNN-BiLSTM | PhysioNet Sleep-EDF Expanded | Ready (Results: not run yet) |
| 5 | [`histolens-xai/`](histolens-xai/) | Digital Pathology | ResNet-50 / DenseNet-121 + Grad-CAM | PatchCamelyon (PCam) | Ready (Results: not run yet) |

## Setup & Smoke Tests (CPU)

```bash
# Install dependencies for a project and run its pytest + synthetic smoke test
cd neuromask-flair && pip install -r requirements.txt && pytest && python train_unet.py --smoke-test
cd ../cardiolead-12 && pip install -r requirements.txt && pytest && python train_multilabel_ecg.py --smoke-test
cd ../opticgrade-dr && pip install -r requirements.txt && pytest && python transfer_learning_trainer.py --smoke-test
cd ../somnowave-seq && pip install -r requirements.txt && pytest && python train_sleep_model.py --smoke-test
cd ../histolens-xai && pip install -r requirements.txt && pytest && python train_histolens.py --smoke-test
```

## Kaggle Run Commands

1. **neuromask-flair**:
   ```bash
   python neuromask-flair/train_unet.py --data-dir /kaggle/input/lgg-mri-segmentation/kaggle_3m --output-dir /kaggle/working/neuromask_results
   ```
2. **cardiolead-12**:
   ```bash
   python cardiolead-12/train_multilabel_ecg.py --data-dir /kaggle/input/ptb-xl-dataset --task diag_plus_rhythm --output-dir /kaggle/working/cardiolead_results
   ```
3. **opticgrade-dr**:
   ```bash
   python opticgrade-dr/transfer_learning_trainer.py --data-dir /kaggle/input/aptos2019-blindness-detection --fold 0 --head cumulative --output-dir /kaggle/working/opticgrade_results
   ```
4. **somnowave-seq**:
   ```bash
   python somnowave-seq/train_sleep_model.py --data-dir /kaggle/input/sleep-edf-expanded --output-dir /kaggle/working/somnowave_results
   ```
5. **histolens-xai**:
   ```bash
   python histolens-xai/train_histolens.py --data-dir /kaggle/input/patchcamelyon --backbone resnet50 --output-dir /kaggle/working/histolens_results
   ```

## Audit Report

See [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) for the full feature-by-feature QA audit and manual Kaggle verification checklist.

## License

MIT — see [LICENSE](LICENSE).
