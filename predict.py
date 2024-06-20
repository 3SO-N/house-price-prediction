"""
House Price Prediction — California Housing Dataset
Compares Linear Regression, Ridge, Lasso, and Random Forest with full evaluation.

Author: Asim Almuayqili
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Config ───────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5
DATA_PATH    = "data/california_housing.csv"
FIGURES_DIR  = "outputs/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11})
COLORS = ["#3498DB", "#E74C3C", "#2ECC71", "#E67E22"]

# ── 1. Load Data ──────────────────────────────────────────────────────────────
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        print("Loading California Housing dataset ...")
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame.copy()
        os.makedirs("data", exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"  Saved to {DATA_PATH}")
    print(f"Dataset: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


# ── 2. EDA Plots ──────────────────────────────────────────────────────────────
def plot_eda(df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("California Housing — Exploratory Analysis",
                 fontsize=15, fontweight="bold")

    # Target distribution
    axes[0, 0].hist(df["MedHouseVal"], bins=40, color="#3498DB", edgecolor="white", alpha=0.85)
    axes[0, 0].set_xlabel("Median House Value ($100k)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("House Value Distribution")
    axes[0, 0].axvline(df["MedHouseVal"].median(), color="#E74C3C",
                       linestyle="--", linewidth=1.5, label=f"Median={df['MedHouseVal'].median():.2f}")
    axes[0, 0].legend()

    # Income vs Price scatter
    sample = df.sample(2000, random_state=RANDOM_STATE)
    sc = axes[0, 1].scatter(sample["MedInc"], sample["MedHouseVal"],
                             c=sample["MedHouseVal"], cmap="viridis",
                             alpha=0.4, s=12)
    plt.colorbar(sc, ax=axes[0, 1], label="House Value")
    axes[0, 1].set_xlabel("Median Income (10k USD)")
    axes[0, 1].set_ylabel("Median House Value ($100k)")
    axes[0, 1].set_title("Income vs House Value")

    # Correlation heatmap
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=axes[1, 0], cmap="coolwarm",
                annot=True, fmt=".2f", linewidths=0.5, annot_kws={"size": 8})
    axes[1, 0].set_title("Feature Correlation Heatmap")

    # Geographic heat map (lat/lon)
    sc2 = axes[1, 1].scatter(sample["Longitude"], sample["Latitude"],
                              c=sample["MedHouseVal"], cmap="hot_r",
                              alpha=0.4, s=8)
    plt.colorbar(sc2, ax=axes[1, 1], label="House Value")
    axes[1, 1].set_xlabel("Longitude")
    axes[1, 1].set_ylabel("Latitude")
    axes[1, 1].set_title("Geographic Price Distribution")

    plt.tight_layout()
    path = f"{FIGURES_DIR}/01_eda.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 3. Preprocessing ──────────────────────────────────────────────────────────
def preprocess(df):
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler  = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=X.columns)

    return X_train, X_test, y_train, y_test, X.columns.tolist()


# ── 4. Train & Evaluate ───────────────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge":             Ridge(alpha=1.0),
        "Lasso":             Lasso(alpha=0.001, max_iter=5000),
        "Random Forest":     RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    }

    cv      = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    print("\n-- Model Results ------------------------------------------")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mae    = mean_absolute_error(y_test, y_pred)
        rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
        r2     = r2_score(y_test, y_pred)
        cv_r2  = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")

        results[name] = {
            "model":  model,
            "mae":    mae,
            "rmse":   rmse,
            "r2":     r2,
            "cv_r2":  cv_r2.mean(),
            "y_pred": y_pred,
        }
        print(f"  {name:<22} MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}  CV-R2={cv_r2.mean():.4f}")
    return results


# ── 5. Actual vs Predicted Plots ──────────────────────────────────────────────
def plot_predictions(results, y_test):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Actual vs Predicted — All Models", fontsize=15, fontweight="bold")

    for ax, (name, res), color in zip(axes.flat, results.items(), COLORS):
        ax.scatter(y_test, res["y_pred"], alpha=0.25, s=8, color=color)
        lims = [min(y_test.min(), res["y_pred"].min()),
                max(y_test.max(), res["y_pred"].max())]
        ax.plot(lims, lims, "k--", linewidth=1)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{name}\nR2={res['r2']:.3f}  RMSE={res['rmse']:.3f}")
        ax.set_xlim(lims)
        ax.set_ylim(lims)

    plt.tight_layout()
    path = f"{FIGURES_DIR}/02_actual_vs_predicted.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 6. Residuals Plot ─────────────────────────────────────────────────────────
def plot_residuals(results, y_test):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Residuals Analysis — All Models", fontsize=15, fontweight="bold")

    for ax, (name, res), color in zip(axes.flat, results.items(), COLORS):
        residuals = np.array(y_test) - res["y_pred"]
        ax.scatter(res["y_pred"], residuals, alpha=0.25, s=8, color=color)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Predicted Value")
        ax.set_ylabel("Residual")
        ax.set_title(f"{name} — Residuals")

    plt.tight_layout()
    path = f"{FIGURES_DIR}/03_residuals.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 7. Metrics Summary & Feature Importance ──────────────────────────────────
def plot_metrics_and_importance(results, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Model Comparison & Feature Importance", fontsize=14, fontweight="bold")

    # Metric bar chart
    names = list(results.keys())
    x     = np.arange(len(names))
    w     = 0.25
    maes  = [results[n]["mae"]  for n in names]
    rmses = [results[n]["rmse"] for n in names]
    r2s   = [results[n]["r2"]   for n in names]

    axes[0].bar(x - w, maes,  w, label="MAE",  color="#3498DB")
    axes[0].bar(x,     rmses, w, label="RMSE", color="#E74C3C")
    axes[0].bar(x + w, r2s,   w, label="R2",   color="#2ECC71")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_title("MAE / RMSE / R2 by Model")
    axes[0].legend()

    # Random Forest feature importance
    rf           = results["Random Forest"]["model"]
    importances  = pd.Series(rf.feature_importances_, index=feature_names).sort_values()
    bar_colors   = ["#E74C3C" if v >= importances.quantile(0.75) else "#95A5A6"
                    for v in importances]
    importances.plot(kind="barh", ax=axes[1], color=bar_colors, edgecolor="white")
    axes[1].set_xlabel("Importance Score")
    axes[1].set_title("Random Forest — Feature Importance")
    axes[1].axvline(importances.mean(), color="#2C3E50", linestyle="--",
                    linewidth=1, label="Mean")
    axes[1].legend()

    plt.tight_layout()
    path = f"{FIGURES_DIR}/04_metrics_importance.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 57)
    print("  House Price Prediction - California Housing Dataset")
    print("=" * 57)

    df = load_data()

    print("\n[1/4] Generating EDA plots ...")
    plot_eda(df)

    print("\n[2/4] Preprocessing ...")
    X_train, X_test, y_train, y_test, feature_names = preprocess(df)
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    print("\n[3/4] Training & evaluating models ...")
    results = train_models(X_train, X_test, y_train, y_test)

    best = max(results, key=lambda n: results[n]["r2"])
    print(f"\n  Best model by R2: {best}")

    print("\n[4/4] Saving plots ...")
    plot_predictions(results, y_test)
    plot_residuals(results, y_test)
    plot_metrics_and_importance(results, feature_names)

    print("\n" + "=" * 57)
    print("  Done. Figures saved to outputs/figures/")
    print("=" * 57)
