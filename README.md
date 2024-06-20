# House Price Prediction — Regression Analysis

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2.2-150458?style=flat-square&logo=pandas&logoColor=white)
![numpy](https://img.shields.io/badge/numpy-1.26.4-013243?style=flat-square&logo=numpy&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-3.8.4-11557C?style=flat-square)
![seaborn](https://img.shields.io/badge/seaborn-0.13.2-4C78A8?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-2ECC71?style=flat-square)

---

## Overview

A comparative regression study on the **California Housing dataset** (20,640 census block groups, 8 features). Four models — Linear Regression, Ridge, Lasso, and Random Forest — are trained, cross-validated, and evaluated side-by-side. The pipeline runs end-to-end from a single script, auto-fetches the dataset on first run, and writes four publication-quality figures to `outputs/figures/`.

**Target variable:** Median house value per census block group, expressed in $100,000 USD units.

---

## Pipeline

```
Raw Data (data/california_housing.csv  |  sklearn auto-fetch)
         │
         ▼
  ┌─────────────────────────────────────────┐
  │  Exploratory Data Analysis              │
  │  · House value distribution histogram   │
  │  · Median income vs price scatter       │
  │  · Feature correlation heatmap          │
  │  · Geographic price map (lat / lon)     │
  └──────────────────┬──────────────────────┘
                     │
                     ▼
  ┌─────────────────────────────────────────┐
  │  Preprocessing                          │
  │  · 80 / 20 stratified train-test split  │
  │  · StandardScaler — fit on train only   │
  └──────────────────┬──────────────────────┘
                     │
                     ▼
  ┌──────────────────────────────────────────────────────────┐
  │                    Model Training                         │
  │                                                           │
  │  Linear Regression    Ridge (α = 1.0)   Lasso (α = 0.001)│
  │  (OLS baseline)                                           │
  │                   Random Forest (n = 200 trees)           │
  └──────────────────┬───────────────────────────────────────┘
                     │
                     ▼
  ┌─────────────────────────────────────────┐
  │  Evaluation                             │
  │  · MAE / RMSE / R²  (held-out test set) │
  │  · 5-Fold Cross-Validated R²            │
  └──────────────────┬──────────────────────┘
                     │
                     ▼
  ┌─────────────────────────────────────────┐
  │  Figures  →  outputs/figures/           │
  │  · 01_eda.png                           │
  │  · 02_actual_vs_predicted.png           │
  │  · 03_residuals.png                     │
  │  · 04_metrics_importance.png            │
  └─────────────────────────────────────────┘
```

| Stage | Details |
|---|---|
| **Load Data** | Reads `data/california_housing.csv`; auto-fetches from sklearn on first run and caches locally |
| **EDA** | 4-panel figure: value distribution, income-price scatter, correlation heatmap, geographic heat map |
| **Preprocessing** | 80/20 split (`random_state=42`) — `StandardScaler` fitted exclusively on the training split |
| **Training** | 4 models trained; 5-fold `KFold` CV (`shuffle=True`, `random_state=42`) run on training data |
| **Evaluation** | MAE, RMSE, R², and CV-R² computed per model against the held-out test set |
| **Visualization** | Actual vs Predicted scatter, residuals scatter, grouped metric bars, RF feature importance |

---

## Results

| Model | MAE | RMSE | R² | CV R² (5-Fold) |
|---|---|---|---|---|
| Linear Regression | 0.5330 | 0.7460 | 0.576 | 0.612 |
| Ridge (α = 1.0) | 0.5330 | 0.7460 | 0.576 | 0.612 |
| Lasso (α = 0.001) | 0.5330 | 0.7450 | 0.577 | 0.612 |
| **Random Forest (200 trees)** | **0.3270** | **0.5040** | **0.806** | **0.806** |

> **Best model: Random Forest** — explains **80.6%** of house value variance (R² = 0.806), reducing RMSE by 32% relative to the linear baseline. Units: $100,000 USD. Split: 80% train / 20% test, `random_state = 42`.

---

## Output Figures

### Exploratory Data Analysis
Four-panel EDA: house value distribution with median marker, income-vs-price scatter (2,000-sample), lower-triangular feature correlation heatmap, and a geographic price heat map plotting census blocks by latitude and longitude.

![EDA Analysis](outputs/figures/01_eda.png)

---

### Actual vs Predicted — All Models
Scatter plots of predicted vs actual values for all four models. The dashed diagonal represents a perfect predictor. Random Forest points cluster tightly around the diagonal (R² = 0.806, RMSE = 0.504), while the linear models show visible over-prediction at capped values (R² ≈ 0.576).

![Actual vs Predicted](outputs/figures/02_actual_vs_predicted.png)

---

### Residuals Analysis — All Models
Residual-vs-predicted plots for each model. Linear models display a pronounced fan-shaped heteroscedasticity at high predicted values, consistent with the dataset's 5.0 price cap. Random Forest residuals are substantially tighter and more centered around zero across the full prediction range.

![Residuals Analysis](outputs/figures/03_residuals.png)

---

### Model Comparison and Feature Importance
Left panel: grouped bar chart comparing MAE, RMSE, and R² for all four models — Random Forest dominates across every metric. Right panel: Random Forest feature importance (Gini impurity) ranked horizontally. **MedInc** (median income) is the strongest predictor by a large margin, followed by **AveOccup** and geographic features (**Latitude**, **Longitude**).

![Metrics and Feature Importance](outputs/figures/04_metrics_importance.png)

---

## How to Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Run the full pipeline:**
```bash
python predict.py
```

The dataset is fetched automatically from `sklearn.datasets` on the first execution and cached to `data/california_housing.csv` for subsequent runs. All figures are written to `outputs/figures/`.

**Expected terminal output:**
```
=========================================================
  House Price Prediction - California Housing Dataset
=========================================================
Dataset: 20640 rows x 9 cols

[1/4] Generating EDA plots ...
[2/4] Preprocessing ...
  Train: 16512  Test: 4128
[3/4] Training & evaluating models ...
  Linear Regression      MAE=0.5330  RMSE=0.7460  R2=0.576  CV-R2=0.612
  Ridge                  MAE=0.5330  RMSE=0.7460  R2=0.576  CV-R2=0.612
  Lasso                  MAE=0.5330  RMSE=0.7450  R2=0.577  CV-R2=0.612
  Random Forest          MAE=0.3270  RMSE=0.5040  R2=0.806  CV-R2=0.806
  Best model by R2: Random Forest
[4/4] Saving plots ...
=========================================================
  Done. Figures saved to outputs/figures/
=========================================================
```

---

## Project Structure

```
house_price_prediction/
│
├── predict.py                  # End-to-end pipeline: EDA → Preprocessing → Training → Evaluation → Plots
├── requirements.txt            # Python dependencies
│
├── data/
│   └── california_housing.csv  # 20,640 rows × 9 cols — auto-generated on first run
│
└── outputs/
    └── figures/
        ├── 01_eda.png                  # EDA — 4-panel exploratory analysis
        ├── 02_actual_vs_predicted.png  # Actual vs Predicted scatter — all 4 models
        ├── 03_residuals.png            # Residuals scatter — all 4 models
        └── 04_metrics_importance.png   # Metric comparison + RF feature importance
```

---

## Tech Stack

| Component | Library | Version |
|---|---|---|
| Language | Python | 3.11 |
| ML / Modeling | scikit-learn | 1.4.2 |
| Data Manipulation | pandas | 2.2.2 |
| Numerical Computing | numpy | 1.26.4 |
| Plotting | matplotlib | 3.8.4 |
| Statistical Visualization | seaborn | 0.13.2 |

**Models:** Linear Regression (OLS baseline), Ridge Regression, Lasso Regression, Random Forest Regressor
**Evaluation:** MAE, RMSE, R², 5-Fold Cross-Validated R²
**Dataset:** California Housing — `sklearn.datasets.fetch_california_housing` (20,640 samples, 8 features)
