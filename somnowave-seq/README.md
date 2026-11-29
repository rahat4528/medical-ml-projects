# somnowave-seq

Full-night EEG sleep staging using MNE-Python, Fourier STFT spectral features, and a two-step CNN + BiLSTM model on Sleep-EDF Expanded (PhysioNet).

> **Medical Disclaimer:** This project is for **research and educational purposes only** and is **not intended for clinical use** or medical diagnosis.

## Purpose & Architecture

- **MNE Epoching (`mne_eeg_epoching.py`)**: Reads EDF and hypnogram annotations via MNE-Python (auto-fetched via `mne.datasets.sleep_physionet.age.fetch_data` or local `--data-dir`), picks `EEG Fpz-Cz` and `EEG Pz-Oz` at 100 Hz, bandpasses 0.5–30 Hz, cuts 30-second epochs, trims wake to at most 30 minutes before/after sleep, drops unscored/movement epochs, maps 4 classes (`Awake, Light, Deep, REM`) or 5 classes (`--five-class`), and splits strictly by **subject** (`splits.json`).
- **Fourier Features (`fourier_spectral_features.py`)**: Computes log-power STFT spectrograms `[channels, freq, time]` and 5 band powers (`delta, theta, alpha, sigma, beta`), normalizes with train-subject statistics, and caches `.npz` files.
- **Model & Training (`cnn_lstm_sleep_model.py`, `train_sleep_model.py`)**: Two-step training with class-weighted `CrossEntropyLoss`: (a) epoch-level CNN pretraining, then (b) end-to-end CNN + BiLSTM over `L=20` consecutive epochs.
- **Evaluation (`hypnogram_evaluator.py`)**: Reports accuracy, macro-F1, Cohen's kappa, per-stage F1, confusion matrix, true-vs-predicted hypnogram plots for best/median/worst test nights, and CNN-only vs CNN+BiLSTM ablation table.

## Setup

```bash
cd somnowave-seq
pip install -r requirements.txt
```

## How to Run

### Local Smoke Test (CPU, synthetic MNE data)
```bash
pytest
python train_sleep_model.py --smoke-test
```

### Local / Kaggle Full Training
```bash
python train_sleep_model.py --data-dir /kaggle/input/sleep-edf-expanded --output-dir /kaggle/working/somnowave_results
```

## Results

Results: not run yet.

## Limitations

- Single-center PhysioNet Sleep-EDF cohort with two bipolar EEG channels (`Fpz-Cz`, `Pz-Oz`) and no EOG/EMG channels.
- Sequence window length (`L=20`, 10 minutes) captures local sleep transitions but not full-night ultradian cycles.
