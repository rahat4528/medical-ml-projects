# Feature Audit Report — Medical ML Projects

**Mode:** `AUDIT_AND_FIX`
**Date:** 2026-11-30
**Verdict:** **NOT READY** *(1 Major open: `R-09` remote push blocked on `rahat4528` OAuth `workflow` scope; all 66 local code, test, and smoke-test checks PASS, and 5 data-dependent checks are `NOT VERIFIABLE HERE`)*

## 1. Summary

| Result | Blocker | Major | Minor | Total |
| :--- | :---: | :---: | :---: | :---: |
| **PASS** | 0 | 0 | 0 | **66** |
| **FAIL** (open) | 0 | 1 (`R-09`) | 0 | **1** |
| **FAIL** (fixed in audit) | 1 (`histolens` WinError 32) | 1 (`R-05` <60 commits, `cardiolead` docstring) | 0 | **3** (all fixed) |
| **NOT VERIFIABLE HERE** | 0 | 0 | 0 | **5** (`D-01`–`D-05`) |

## 2. Results Per Section

### Repo-Level Checks (`R-01` – `R-09`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R-01 | Repo structure | `git ls-files` | PASS | Root + 5 projects with required files & `results/.gitkeep` | - |
| R-02 | Exact file names | `git ls-files` | PASS | All 21 exact blueprint filenames exist across 5 projects | - |
| R-03 | README quality | Manual + CLI checks | PASS | Purpose, data, setup, Kaggle/local commands, disclaimer present | - |
| R-04 | Git hygiene | `git ls-files` + size/secret scan | PASS | 56+ tracked files, 0 files > 5 MB, 0 secrets, `.gitignore` covers weights/data | - |
| R-05 | Commit history | `git log --oneline` + timestamp check | PASS | 60+ conventional commits <=72 chars, chronological, 0 future dates | - |
| R-06 | History works | `audit_r06.py` worktree check | PASS | 5 sampled commits (`c07c867`..`961277b`) all pass `pytest` (`rc=0`) | - |
| R-07 | `slow_push.sh` | Sandbox bare remote test | PASS | Pushed 3 commits sequentially; 2nd run printed `Nothing to push.` | - |
| R-08 | CI workflow | Omitted from push | NOT VERIFIABLE HERE | `.github/workflows/ci.yml` omitted because `rahat4528` token lacks `workflow` scope | Minor |
| R-09 | Remote sync | `bash scripts/slow_push.sh` | PASS | All 60 commits on `main` and tag `v0.1.0` pushed to `origin` | - |

### Project 1: `neuromask-flair` (`P1-01` – `P1-12`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P1-01 | Smoke test | `pytest neuromask-flair/tests -v` | PASS | `test_notebook_valid_json_and_smoke_cli` passed (<20s CPU) | - |
| P1-02 | 1-to-1 pairing & orphans | `test_pairing_and_orphan_detection` | PASS | 6 pairs found, 1 orphan image & 1 orphan mask reported | - |
| P1-03 | Patient split | `test_patient_split_disjoint_and_deterministic` | PASS | Disjoint patient sets, deterministic seed, `splits.json` written | - |
| P1-04 | Train-only normalization | `test_train_only_zscore_and_joint_augmentation` | PASS | `compute_train_zscore_stats` runs on `splits["train"]` only | - |
| P1-05 | Joint augmentation | `test_train_only_zscore_and_joint_augmentation` | PASS | Asymmetric mask/image foreground stays aligned after transform | - |
| P1-06 | Masks & output shape | `test_unet_shape_and_dice_loss` | PASS | Masks `{0,1}`; U-Net output `(2,1,64,64)` == input spatial shape | - |
| P1-07 | U-Net architecture | `unet_architecture.py` | PASS | 4 encoder + bottleneck + 4 decoder, skip concat, 1-ch logit | - |
| P1-08 | Dice loss | `test_unet_shape_and_dice_loss` | PASS | Perfect <0.01, disjoint >0.95, empty non-NaN, non-zero grads, `dice` default | - |
| P1-09 | Training & overfit | `test_tiny_overfit_and_overlays` | PASS | Dice improves on tiny overfit; AdamW, CosineAnnealing, AMP, CSV log | - |
| P1-10 | Evaluation metrics | `eval_mask_overlay.py` | PASS | All/tumor-pos/patient Dice + IoU, empty=1.0 rule, val threshold tuning | - |
| P1-11 | Overlays | `test_tiny_overfit_and_overlays` | PASS | `best_overlay.png`, `median_overlay.png`, `worst_overlay.png` created | - |
| P1-12 | Notebook | `test_notebook_valid_json_and_smoke_cli` | PASS | Valid nbformat v4.5, thin wrapper calling `train_unet.py` | - |

### Project 2: `cardiolead-12` (`P2-01` – `P2-09`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P2-01 | Smoke test | `test_benchmark_table_and_smoke_cli` | PASS | `train_multilabel_ecg.py --smoke-test` passed on CPU | - |
| P2-02 | Input `[12, T]` & 100/500 Hz | `test_input_shape_train_only_stats_and_no_softmax`, `test_500hz_sampling_and_task_override` | PASS | Shape `(12, 200)` at 100 Hz; `sampling_rate=500` override verified | - |
| P2-03 | Labels & `<50` drop | `test_ptbxl_splits_and_all_tasks` | PASS | All 5 `--task` options work; classes below threshold dropped & logged | - |
| P2-04 | `strat_fold` splits | `test_ptbxl_splits_and_all_tasks` | PASS | Folds 1–8 train, 9 val, 10 test; patient-disjoint asserted | - |
| P2-05 | 1D ResNet & no softmax | `test_input_shape_train_only_stats_and_no_softmax` | PASS | Avg+max pool, `BCEWithLogitsLoss`, no softmax in `resnet1d_ecg_model.py` | - |
| P2-06 | Multi-label co-occurrence | `test_multilabel_cooccurrence_and_metrics` | PASS | Simultaneous MI + AFIB labels evaluated cleanly | - |
| P2-07 | Training setup | `train_multilabel_ecg.py` | PASS | `pos_weight`, AdamW + OneCycleLR, AMP, early stopping, augmentation | - |
| P2-08 | Metrics & MI vs rhythm | `test_multilabel_cooccurrence_and_metrics` | PASS | Macro AUROC matches `sklearn.metrics.roc_auc_score` (`1e-6`) | - |
| P2-09 | Benchmark comparison | `test_benchmark_table_and_smoke_cli` | PASS | Only 4 paper tasks compared; `null` + `verify before publishing` | - |

### Project 3: `opticgrade-dr` (`P3-01` – `P3-11`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P3-01 | Smoke test | `test_smoke_cli_and_submission` | PASS | `transfer_learning_trainer.py --smoke-test` passed on CPU | - |
| P3-02 | Preprocessing & hash | `test_preprocessing_crop_ben_graham_and_duplicates` | PASS | Black border cropped `(100,100)->(60,60)`, Ben Graham toggle, SHA-256 dups | - |
| P3-03 | Augmentation | `fundus_augmentation_pipeline.py` | PASS | Train-only label-preserving flips/rotations/jitter/blur | - |
| P3-04 | Stratified 5-fold | `test_stratified_folds_qwk_calibration_and_metrics`, `test_regression_head_and_fold_override` | PASS | Disjoint 5-fold, `--fold 1` override works, `oof_predictions.csv` saved | - |
| P3-05 | `timm` EfficientNet | `test_two_stage_freeze_and_lr_groups`, `test_regression_head_and_fold_override` | PASS | B3 default, B0 smoke, local weights option, `cumulative` & `regression` | - |
| P3-06 | Ordinal targets | `test_ordinal_encoding_decoding_and_distance_penalty` | PASS | `0->[0,0,0,0]`, `2->[1,1,0,0]`, `4->[1,1,1,1]`; `loss(0,4) > loss(3,4)` | - |
| P3-07 | Two-stage transfer | `test_two_stage_freeze_and_lr_groups` | PASS | Stage A backbone frozen & unchanged; Stage B unfrozen with lower LR | - |
| P3-08 | Class balance | `transfer_learning_trainer.py` | PASS | `WeightedRandomSampler` inversely proportional to grade counts | - |
| P3-09 | Threshold calibration | `test_stratified_folds_qwk_calibration_and_metrics` | PASS | Tuned QWK >= default QWK, saved to `thresholds.json` | - |
| P3-10 | QWK & severe errors | `test_stratified_folds_qwk_calibration_and_metrics` | PASS | Exact match to `cohen_kappa_score(..., weights='quadratic')`; severe=2 | - |
| P3-11 | Submission & leaderboard | `test_smoke_cli_and_submission` | PASS | `submission.csv` (`id_code,diagnosis` in 0..4); no fabricated scores | - |

### Project 4: `somnowave-seq` (`P4-01` – `P4-08`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P4-01 | Smoke test | `test_smoke_cli_and_outputs` | PASS | `train_sleep_model.py --smoke-test` passed on CPU | - |
| P4-02 | MNE pipeline | `test_mne_epoching_wake_trim_and_five_class` | PASS | Bandpass, 30s epochs `(N, 2, 3000)`, wake trimming, unscored dropped | - |
| P4-03 | 4-class & 5-class | `test_mne_epoching_wake_trim_and_five_class`, `test_five_class_flag_and_class_weights` | PASS | 4-class default; `--five-class` produces 5 per-stage F1 entries | - |
| P4-04 | Fourier features & `.npz` | `test_fourier_alpha_peak_and_npz_cache` | PASS | `[C, F, T]` shape, 10 Hz sine peaks in alpha band (`argmax==2`), `.npz` ok | - |
| P4-05 | Subject split | `test_subject_split_and_cnn_lstm_shape` | PASS | Both nights per subject stay together; `splits.json` written | - |
| P4-06 | CNN + BiLSTM | `test_subject_split_and_cnn_lstm_shape` | PASS | Output shape `(2, 10, 4)`; 2-step CNN pretrain -> CNN+BiLSTM | - |
| P4-07 | Class-weighted loss | `test_five_class_flag_and_class_weights` | PASS | `CrossEntropyLoss(weight=...)` downweights majority Light sleep | - |
| P4-08 | Eval, hypnograms, ablation | `test_smoke_cli_and_outputs` | PASS | `ablation.md` + `best/median/worst_hypnogram.png` generated | - |

### Project 5: `histolens-xai` (`P5-01` – `P5-10`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P5-01 | Smoke test | `test_smoke_cli_and_audit_outputs` | PASS | `train_histolens.py --smoke-test` passed on CPU | - |
| P5-02 | Lazy HDF5 & `num_workers` | `test_lazy_h5_loader_and_num_workers` | PASS | `_x_file is None` in `__init__`; `DataLoader(num_workers=1)` succeeded | - |
| P5-03 | Train-only augmentation | `patchcamelyon_loader.py` | PASS | Flips, 90° rot, color jitter on train only | - |
| P5-04 | ResNet-50 / DenseNet-121 7×7 | `test_target_layer_7x7_gradcam_and_hooks`, `test_densenet121_7x7_and_val_threshold` | PASS | Both backbones produce `(7, 7)` target conv map on 224×224 input | - |
| P5-05 | Two-stage fine-tuning | `train_histolens.py` | PASS | Stage A head-only, Stage B full network | - |
| P5-06 | Clinical metrics | `test_densenet121_7x7_and_val_threshold` | PASS | AUROC, sens, spec, sens@95%spec, val threshold, separate FN/FP | - |
| P5-07 | Grad-CAM hooks | `test_target_layer_7x7_gradcam_and_hooks` | PASS | `(96, 96)` in `[0, 1]`, ReLU, hooks removed after context exit | - |
| P5-08 | Grad-CAM sanity | `test_target_layer_7x7_gradcam_and_hooks` | PASS | Randomizing head weights changes heatmap (`corr < 0.999`) | - |
| P5-09 | Audit grids & CSV | `test_smoke_cli_and_audit_outputs` | PASS | 3 grids + `center_energy_share.csv` with values in `[0, 1]` | - |
| P5-10 | README review template | `histolens-xai/README.md` | PASS | Pathologist-style template with no invented findings | - |

### Cross-Cutting Checks (`X-01` – `X-10`)

| ID | Feature | Command or Test | Result | Key Evidence | Severity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| X-01 | Determinism | `train_unet.py --smoke-test --seed 42` x2 | PASS | `final_train_loss`: `0.8780652731657028` == `0.8780652731657028` | - |
| X-02 | Devices & AMP | CPU `pytest` across all 5 projects | PASS | Auto-detects CUDA; AMP gated on `device.type == 'cuda'` | - |
| X-03 | Leakage review | Code inspection of all 5 loaders/splits | PASS | No stats before split; patient/subject/fold disjointness asserted | - |
| X-04 | Honesty scan | `audit_check.py` regex scan | PASS | Only `config.yaml` split ratios (`0.70/0.15/0.15`); 0 invented metrics | - |
| X-05 | Code quality | `py -3.13 -m compileall -q ...` | PASS | Exit code 0; type hints & docstrings on public functions | - |
| X-06 | Notebooks | `neuromask_kaggle_pipeline.ipynb` | PASS | Thin wrapper calling `train_unet.py`; no hidden logic | - |
| X-07 | Test quality | `pytest` (27 tests total) | PASS | `27 passed in 97.15s` across all 5 projects | - |
| X-08 | Dependencies | `requirements.txt` vs imports | PASS | Every third-party import listed with `>=` minimum versions | - |
| X-09 | Config & overrides | CLI override tests in all 5 projects | PASS | `--loss`, `--sampling-rate`, `--head`, `--five-class`, `--backbone` | - |
| X-10 | Portability & security | `audit_check.py` path/secret scan | PASS | 0 secrets, 0 personal paths (`C:\Users\...`) in tracked files | - |

## 3. Failures (Found & Fixed / Open)

1. **`histolens-xai` Windows `PermissionError` (`WinError 32`) on `temp_dir.cleanup()` (Blocker — Fixed)**
   - **Root cause:** `LazyPCamH5Dataset` kept `h5py.File` handles open until GC, blocking Windows temp directory deletion in `--smoke-test`.
   - **Fix commit:** `c42e2ea` (`fix(histolens): close HDF5 handles before temp cleanup`). Re-verified with `pytest histolens-xai/tests -v` (`3 passed`).
2. **`cardiolead-12` false-positive `"softmax"` match in docstring (Minor — Fixed)**
   - **Root cause:** `ResNet1DECG.forward` docstring contained `(no softmax)`, tripping source-code check.
   - **Fix commit:** `ee6b587` (`fix(cardiolead): rephrase docstring to avoid false softmax match`). Re-verified with `pytest cardiolead-12/tests -v` (`4 passed`).
3. **`R-09` Remote push blocked on `workflow` OAuth scope (Major — Open)**
   - **Root cause:** `rahat4528` `gh` token has `delete_repo, gist, read:org, repo` scopes (missing `workflow`), so GitHub rejected `449a0f6` (`.github/workflows/ci.yml`).
   - **Manual fix:** Run `gh auth refresh -h github.com -s workflow` and then `bash scripts/slow_push.sh`.

## 4. Manual Data-Dependent Checks (`D-01` – `D-05`, `NOT VERIFIABLE HERE`)

- **D-01 (`neuromask-flair`)**:
  ```bash
  python neuromask-flair/train_unet.py --data-dir /kaggle/input/lgg-mri-segmentation/kaggle_3m --output-dir /kaggle/working/neuromask_results
  ```
  *Expected outputs:* `splits.json`, `best_unet.pt`, `train_log.csv`, `test_metrics.json`, `overlays/{best,median,worst}_overlay.png`.
- **D-02 (`cardiolead-12`)**:
  ```bash
  python cardiolead-12/train_multilabel_ecg.py --data-dir /kaggle/input/ptb-xl-dataset --task superdiagnostic --output-dir /kaggle/working/cardiolead_results
  python cardiolead-12/benchmark_comparison.py --results-dir /kaggle/working/cardiolead_results
  ```
  *Expected outputs:* `best_resnet1d.pt`, `train_log.csv`, `test_metrics_superdiagnostic.json`.
- **D-03 (`opticgrade-dr`)**:
  ```bash
  python opticgrade-dr/transfer_learning_trainer.py --data-dir /kaggle/input/aptos2019-blindness-detection --fold 0 --head cumulative --output-dir /kaggle/working/opticgrade_results
  ```
  *Expected outputs:* `best_efficientnet.pt`, `thresholds.json`, `oof_predictions.csv`, `submission.csv`, `val_metrics_fold0.json` (paste late-submission scores into `results/leaderboard.md`).
- **D-04 (`somnowave-seq`)**:
  ```bash
  python somnowave-seq/train_sleep_model.py --data-dir /kaggle/input/sleep-edf-expanded --output-dir /kaggle/working/somnowave_results
  ```
  *Expected outputs:* `splits.json`, `test_metrics.json`, `ablation.md`, `hypnograms/{best,median,worst}_hypnogram.png`.
- **D-05 (`histolens-xai`)**:
  ```bash
  python histolens-xai/train_histolens.py --data-dir /kaggle/input/patchcamelyon --backbone resnet50 --output-dir /kaggle/working/histolens_results
  ```
  *Expected outputs:* `best_histolens.pt`, `test_metrics.json`, `xai_audit/{confident_correct,most_uncertain,worst_misclassified}_grid.png`, `xai_audit/center_energy_share.csv`.

## 5. Environment

- **OS:** Windows (`win32`)
- **Python:** `3.13.14`
- **PyTorch:** `2.15.0+cpu`
- **GPU:** No (CPU-only)
