# HMT-Transformer v3: Ground-Motion Prediction Model (NGA-West)

A physics-aware Transformer architecture for predicting **32-period Pseudo-Spectral Acceleration (PSA)** ground-motion response spectra ($T = 0.01\text{ s}$ to $10.0\text{ s}$) on the NGA-West earthquake strong-motion database.

---

## Overview

**HMT-Transformer v3** (`HMTTransformerV3`, ~2.38M trainable parameters) maps six earthquake source, path, and site parameters to full 32-period $\log_{10}(\text{PSA})$ response spectra using a 7-token Transformer encoder and a cross-attention spectral decoder.

### Key Highlights
- **7-Token Transformer Encoder**: Learnable `[CLS]` token + 6 input feature tokens (`Mw`, `Rjb`, `log10(Rjb)`, `log10(Vs30)`, `Depth`, `Fault`) with `d_model = 160`, `n_heads = 8`, `n_layers = 5`.
- **32-Period Spectral Decoder**: 32 period query tokens ($T = 0.01\text{ s}$ to $10.0\text{ s}$, with $T = 0.01\text{ s}$ as the PGA proxy) cross-attend to the encoded representations.
- **Event-Wise Data Partitioning**: 10,269 NGA-West records split strictly by earthquake ID (`EQID`) via `GroupShuffleSplit` (6,907 train / 1,493 validation / 1,869 test) to prevent data leakage across recordings from the same seismic event.
- **Physics-Aware Monotonicity Constraints**: Training loss enforces physically consistent scaling for:
  - Distance attenuation ($\text{PSA}(R_{\text{near}}) \ge \text{PSA}(R_{\text{far}})$)
  - Site stiffness ordering ($V_{s30}$ ordering at PGA and short periods)
  - Magnitude scaling ($\text{PSA}(M_{w,\text{high}}) \ge \text{PSA}(M_{w,\text{low}})$)
- **Interpretability & GMM Benchmarking**: Includes attention heatmaps, SHAP feature importance analysis, residual decomposition ($\sigma_\tau$, $\sigma_\phi$, $\sigma_T$), and spectral/distance attenuation comparisons against NGA-West2 Ground Motion Models (GMMs).

---

## Architecture

![HMT-Transformer v3 Architecture](results/Fig03_Architecture.png)

---

## Independent Test-Set Results

Evaluated on **1,869 held-out test records** (disjoint earthquake events) across all 32 spectral periods in $\log_{10}(\text{PSA in g})$ units:

| Metric / Period | $R^2$ | RMSE ($\log_{10}$) | Bias ($\log_{10}$) |
|---|---:|---:|---:|
| **Mean across 32 periods** | **0.7841** *(0.7155 – 0.8735)* | **0.5262** | **-0.0466** |
| **PGA ($T = 0.01\text{ s}$)** | 0.8186 | 0.4518 | -0.0403 |
| **$T = 0.10\text{ s}$** | 0.7662 | 0.5362 | -0.0662 |
| **$T = 1.00\text{ s}$** | 0.7431 | 0.5575 | -0.0300 |
| **$T = 10.00\text{ s}$** | 0.8735 | 0.4978 | -0.0370 |

Full per-period statistics, residual components ($\sigma_\tau, \sigma_\phi, \sigma_T$), and regression performance parameters ($R, K, K', R_0^2, R_0'^2$) are available in [`results/metrics/`](results/metrics/).

---

## Visual Results

### Regression & Residual Analysis
| Predicted vs. Actual ($\log_{10}$ PSA) | Residual Standard Deviation ($\sigma_\tau, \sigma_\phi, \sigma_T$) |
|:---:|:---:|
| ![Regression Plots](results/Fig05_Regression_Plots.png) | ![Standard Deviation](results/Fig08_Standard_Deviation.png) |

### Physical Sensitivity & Interpretability
| SHAP Feature Importance | Attention Heatmap |
|:---:|:---:|
| ![SHAP Feature Importance](results/Fig10_Feature_Importance_SHAP.png) | ![Attention Heatmap](results/Fig06_Attention_Heatmap.png) |

### Comparison with Ground Motion Models (GMMs)
| Predicted Spectra vs. GMMs | Distance Attenuation vs. GMMs |
|:---:|:---:|
| ![HMT vs GMM Spectra](results/Fig12_HMT_vs_GMM_Spectra.png) | ![Distance Attenuation GMMs](results/Fig13_Distance_Attenuation_GMMs.png) |

---

## Repository Contents

```text
.
├── HMT_NGA_WEST_Final_Log10_32Periods.ipynb   # End-to-end training, evaluation, SHAP & figures pipeline
├── results/
│   ├── Fig00_Training_History.png             # Training/validation curves & visual results (Fig00–Fig13)
│   ├── ...
│   ├── logs/training_history.json             # Epoch-wise training metrics
│   ├── metrics/                               # Dataset stats, per-period R²/STD, and performance tables
│   └── reproducibility_manifest.json          # Model config, period list, splits, and test summary
├── .gitignore
└── README.md
```

> **Note:** Large raw dataset files (`NGA_West_filtered.csv`) and binary model checkpoints (`.pt` / `.joblib`) are excluded from this repository to keep it lightweight.

---

## Tech Stack

- **Deep Learning**: PyTorch (`nn.TransformerEncoder`, cross-attention spectral decoder)
- **Data & Evaluation**: NumPy, Pandas, scikit-learn (`GroupShuffleSplit`, `StandardScaler`), SciPy
- **Explainability & Visualization**: SHAP, Matplotlib
