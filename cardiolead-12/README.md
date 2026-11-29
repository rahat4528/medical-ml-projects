# cardiolead-12

12-lead ECG multi-label classification using a 1D ResNet on the PTB-XL dataset.

> **Medical Disclaimer:** This project is for **research and educational purposes only** and is **not intended for clinical use** or medical diagnosis.

## Purpose & Architecture

- **Loader (`ptbxl_timeseries_dataset.py`)**: Reads PTB-XL (`records100` 100 Hz default, `records500` 500 Hz optional) via `wfdb`, parses `scp_codes` with `scp_statements.csv`, supports `--task` (`superdiagnostic`, `subdiagnostic`, `rhythm`, `diag_plus_rhythm` default, `all`), drops classes with `< 50` train positives, enforces official `strat_fold` (1–8 train, 9 val, 10 test) with patient-disjoint assertions, and computes per-lead standardization strictly on train folds.
- **Model (`resnet1d_ecg_model.py`)**: 4-stage 1D ResNet (`[12, T]` input) with stem conv, residual blocks, BatchNorm1d, global average + max pooling, and independent sigmoid logits via `BCEWithLogitsLoss` (never softmax).
- **Training & Evaluation (`train_multilabel_ecg.py`)**: Optional per-class `pos_weight`, `AdamW` + `OneCycleLR`, CUDA AMP, early stopping on validation macro AUROC, validation-tuned per-class F1 thresholds, and separate MI vs rhythm AUROC summary.
- **Benchmark (`benchmark_comparison.py`)**: Compares fold-10 results on the four PTB-XL benchmark tasks (`superdiagnostic`, `subdiagnostic`, `rhythm`, `all`) against `benchmark_reference.yaml` (marked `verify before publishing`).

## Setup

```bash
cd cardiolead-12
pip install -r requirements.txt
```

## How to Run

### Local Smoke Test (CPU, synthetic WFDB data)
```bash
pytest
python train_multilabel_ecg.py --smoke-test
```

### Local / Kaggle Full Training
```bash
python train_multilabel_ecg.py --data-dir /kaggle/input/ptb-xl-dataset --task diag_plus_rhythm --output-dir /kaggle/working/cardiolead_results
python benchmark_comparison.py --results-dir /kaggle/working/cardiolead_results
```

## Results

Results: not run yet.

## Limitations

- 100 Hz downsampled signals may attenuate high-frequency QRS notch features compared to 500 Hz.
- Multi-label co-occurrence depends on PTB-XL SCP statement likelihood thresholds.
