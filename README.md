# Medical ML Projects

A monorepo of five self-contained, leakage-proof medical machine learning projects built with PyTorch and designed for Kaggle free GPU notebooks (T4/P100).

> **Medical Disclaimer:** All code, models, and outputs in this repository are for **research and educational purposes only** and are **not intended for clinical use** or medical diagnosis.

## Projects

| Project | Domain | Task | Core Architecture | Status |
| :--- | :--- | :--- | :--- | :--- |
| [`neuromask-flair/`](neuromask-flair/) | Neuro-oncology MRI | Brain FLAIR abnormality segmentation | 2D U-Net + Soft Dice Loss | In progress |
| [`cardiolead-12/`](cardiolead-12/) | Cardiology ECG | 12-lead ECG multi-label classification | 1D ResNet (PTB-XL) | Planned |
| [`opticgrade-dr/`](opticgrade-dr/) | Ophthalmology | Diabetic retinopathy 5-grade ordinal grading | EfficientNet + Transfer Learning | Planned |
| [`somnowave-seq/`](somnowave-seq/) | Sleep Medicine | Full-night EEG sleep staging | MNE + STFT + CNN-BiLSTM | Planned |
| [`histolens-xai/`](histolens-xai/) | Digital Pathology | Lymph node metastasis detection & XAI | ResNet-50 / DenseNet-121 + Grad-CAM | Planned |

## Quickstart

Each project is self-contained with its own `requirements.txt`, `config.yaml`, `--smoke-test` CLI flag, and `pytest` suite.

```bash
# Run a project's unit tests and synthetic smoke test on CPU
cd neuromask-flair
pytest
python train_unet.py --smoke-test
```

## License

MIT — see [LICENSE](LICENSE).
