# Medical ML Projects

A monorepo of five self-contained, leakage-proof medical machine learning projects built with PyTorch and designed for Kaggle free GPU notebooks (T4/P100).

> **Medical Disclaimer:** All code, models, and outputs in this repository are for **research and educational purposes only** and are **not intended for clinical use** or medical diagnosis.

## Projects Overview

| Project | Domain | Task | Core Architecture | Dataset | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`neuromask-flair/`](neuromask-flair/) | Neuro-oncology MRI | Brain FLAIR abnormality segmentation | 2D U-Net + Soft Dice Loss | Kaggle LGG MRI (`mateuszbuda`) | Ready (Results: not run yet) |
| [`cardiolead-12/`](cardiolead-12/) | Cardiology ECG | 12-lead ECG multi-label classification | 1D ResNet + `BCEWithLogitsLoss` | PhysioNet PTB-XL | Ready (Results: not run yet) |
| [`opticgrade-dr/`](opticgrade-dr/) | Ophthalmology | Diabetic retinopathy 5-grade ordinal grading | EfficientNet-B3 + Two-Stage Transfer | Kaggle APTOS 2019 | Ready (Results: not run yet) |
| [`somnowave-seq/`](somnowave-seq/) | Sleep Medicine | Full-night EEG sleep staging | MNE + STFT + CNN-BiLSTM | PhysioNet Sleep-EDF Expanded | Ready (Results: not run yet) |
| [`histolens-xai/`](histolens-xai/) | Digital Pathology | Lymph node metastasis detection & XAI | ResNet-50 / DenseNet-121 + Grad-CAM | PatchCamelyon (PCam) | Ready (Results: not run yet) |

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
