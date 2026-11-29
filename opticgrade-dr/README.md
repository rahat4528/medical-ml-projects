# opticgrade-dr

Diabetic retinopathy 5-grade ordinal grading using pretrained `timm` EfficientNet and two-stage transfer learning on APTOS 2019.

> **Medical Disclaimer:** This project is for **research and educational purposes only** and is **not intended for clinical use** or medical diagnosis.

## Purpose & Architecture

- **Preprocessing & Augmentation (`fundus_augmentation_pipeline.py`)**: Crops black borders to the retinal circle, resizes (default 300 px for EfficientNet-B3), optionally applies Ben Graham local-average subtraction, detects duplicate images by SHA-256 hash, and applies label-preserving train-only augmentations.
- **Model (`efficientnet_ordinal_model.py`)**: `timm` EfficientNet (`efficientnet_b3` default, `efficientnet_b0` for smoke tests) with local weights support and `--head` (`cumulative` 4-sigmoid ordinal default, or `regression` SmoothL1).
- **Two-Stage Transfer (`transfer_learning_trainer.py`)**: Stratified 5-fold CV (`--fold` 0–4), class-balanced sampling, Stage A frozen-backbone head warmup, Stage B full fine-tuning with lower backbone LR, cosine schedule, and CUDA AMP.
- **Evaluation & Submission (`kaggle_score_evaluator.py`)**: Nelder-Mead threshold calibration on validation QWK, QWK + accuracy + MAE + confusion matrix + severe-error count, valid `submission.csv` generation, and late-submission score logging to `results/leaderboard.md`.

## Setup

```bash
cd opticgrade-dr
pip install -r requirements.txt
```

## How to Run

### Local Smoke Test (CPU, synthetic fundus data)
```bash
pytest
python transfer_learning_trainer.py --smoke-test
```

### Local / Kaggle Full Training
```bash
python transfer_learning_trainer.py --data-dir /kaggle/input/aptos2019-blindness-detection --fold 0 --head cumulative --output-dir /kaggle/working/opticgrade_results
```

## Results

Results: not run yet. See [results/leaderboard.md](results/leaderboard.md) for late-submission score tracking.

## Limitations

- APTOS 2019 images come from Aravind Eye Hospital (India) with varying camera resolutions and lighting; domain shift may occur on external screening cohorts.
- Test labels are hidden on Kaggle, requiring late submission for final test QWK evaluation.
