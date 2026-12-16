# MorphoRRNet — Open Reproducibility Repository & Supplementary Code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25285897.svg)](https://doi.org/10.5281/zenodo.25285897)
[![GitHub](https://img.shields.io/badge/GitHub-huini11%2FMorphoRRNet-181717?logo=github)](https://github.com/huini11/MorphoRRNet)

Accompanying source code, deterministic SHA-256 dataset split manifests, and five-seed experimental logs for:
> **A Compact Piecewise-Linear Network with Scale-Free R–R Fusion for Cross-Database and Inter-Patient ECG Arrhythmia Classification**

- **Source Repository**: https://github.com/huini11/MorphoRRNet
- **Permanent Zenodo Archive (v1.0.0)**: https://doi.org/10.5281/zenodo.25285897 (Concept DOI: https://doi.org/10.5281/zenodo.25285896)

## 1. Key Features
- **100% Causal Streaming Signal Chain**: Forward-only 3rd-order Butterworth IIR bandpass filtering (`sosfilt`, 24-byte state) and strictly causal streaming Pan–Tompkins R-peak detection (`lfilter` + running `SPKI`/`NPKI` envelope tracker; `2.22 KB` total streaming state).
- **Pure Piecewise-Linear / Integer-Only Inference Graph (`MorphoRRNet`)**: Uses exclusively `Conv1d`, `Linear`, `ReLU6`, `MeanPool`, and `MaxPool` (zero `softmax`, zero `tanh`, zero `LayerNorm`, zero `GELU`), deploying **22.50 K parameters** (`1 K = 1,000`), **0.666 M MACs**, **21.97 KB INT8 weight flash**, and **9.01 KB exact `torch.fx` live-tensor SRAM** (`1 KB = 1,024 bytes`), verified via both simulated static W8A8 PTQ across all five CNNs and true hardware-executed PyTorch native `fbgemm` INT8 kernels.
- **Unified Dual-External Multi-Cohort Benchmark (360,065 External Beats Zero-Shot)**:
  - **External Cohort 1 — MIT-BIH SVDB**: All 78 recordings (184,347 beats, 128 Hz resampled to 360 Hz) evaluated zero-shot with 5,000-iteration recording-cluster paired bootstrap and Holm–Bonferroni correction.
  - **External Cohort 2 — St. Petersburg INCART**: All 75 12-lead recordings (32 unique patients parsed from official `.hea` headers, 175,718 Lead II beats, 257 Hz resampled to 360 Hz) evaluated zero-shot with 5,000-iteration 32-patient-cluster paired bootstrap and Holm–Bonferroni correction.
  - **MIT-BIH DS2**: Standard 22-recording DS2 (`DS2_std`, 49,661 beats), strictly unseen 21-subject DS2 (`DS2_strict`, excluding Record `202`, which shares its Holter tape with `DS1_train` Record `201`), and `DS2 excluding Record 232` breakdown.
  - **Fair Baseline & Quantization Suite**: Expanded 6-point learning-rate grid (`{5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2}` on `DS1_val`, with CNN upper-edge verification at `3.2e-2`), identical `LA-Focal` objective across all six input-matched baselines (including 11.46K `TinyCNN-MM`), direct structural re-parameterization & kernel-width comparison, simulated W8A8 PTQ across all five CNNs, native `fbgemm` INT8 execution, and SVEB Precision–Recall / operating-point analysis.

## 2. Reproduction Commands
```bash
pip install -r requirements.txt

# 1. Prepare causal sosfilt splits (mitdb, svdb, incartdb, nstdb) and verify SHA-256 manifest
python scripts/prepare_datasets.py
python scripts/prepare_incart.py

# 2. Run 6-point LR tuning, 16-config x 5-seed training, 5-CNN W8A8 PTQ, PR curves, bootstrap, and causal NSTDB suite
python scripts/run_v4_master_suite.py

# 3. Evaluate zero-shot St. Petersburg INCART (75 recs / 32 patients), native fbgemm INT8, & 3-cohort causal Pan-Tompkins E2E + 20k bootstrap
python scripts/eval_incart_and_real_int8.py
python scripts/eval_v42_reviewer_audit.py

# 4. Print formatted summary tables and generate all 6 vector PDF figures
python scripts/print_tables_v4.py
python scripts/generate_figures_v4.py
```
