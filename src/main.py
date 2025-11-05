"""
src/main.py

Complete pipeline + 8 plots for the UCI Credit Approval (crx.csv) dataset.
This version is backward-compatible with different scikit-learn versions
(by selecting the correct OneHotEncoder argument dynamically).

Requirements:
- Put crx.csv into ../data/crx.csv (project root /data/crx.csv)
- Run: python src/main.py

Outputs:
- src/outputs/plots/*.png
- src/outputs/coef_oddsratios.csv
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path
import sys
import inspect

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_recall_curve, auc
)

# ---------------- Config ----------------
RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "crx.csv"
OUTDIR = Path(__file__).resolve().parent / "outputs"
PLOTS_DIR = OUTDIR / "plots"
OUTDIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Helpers ----------------
def show_and_save(fig, fname, tight=True):
    if tight:
        fig.tight_layout()
    path = PLOTS_DIR / fname
    fig.savefig(path, dpi=200)
    print("Saved:", path)
    plt.show()

def get_ohe_kwargs():
    """Return kwargs for OneHotEncoder compatible with installed sklearn."""
    params = inspect.signature(OneHotEncoder).parameters
    kwargs = {"handle_unknown": "ignore"}
    # prefer sparse_output if available, else fallback to sparse
    if "sparse_output" in params:
        kwargs["sparse_output"] = False
    elif "sparse" in params:
        kwargs["sparse"] = False
    else:
        # unlikely, but leave default (some very old versions)
        pass
    return kwargs

# ---------------- Data loader ----------------
def load_credit_data(csv_path=DATA_PATH):
    if not csv_path.exists():
        print(f"ERROR: Dataset not found at {csv_path}", file=sys.stderr)
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path, header=None, na_values='?')
    ncols = df.shape[1]
    df.columns = [f"A{i}" for i in range(1, ncols + 1)]
    print(f"Loaded CSV with {ncols} columns and {len(df)} rows")

    # detect target column (look for '+'/'-' values, rightmost to leftmost)
    target_col = None
    for col in df.columns[::-1]:
        vals = df[col].dropna().astype(str).unique()[:50]
        if any(v in ['+', '-'] for v in vals):
            target_col = col
            break
    if target_col is None:
        target_col = df.columns[-1]
        print(f"Warning: Could not find '+'/'-' labels; defaulting to last column '{target_col}' as target")

    # map +/- to 1/0 if present
    if df[target_col].dropna().astype(str).isin(['+', '-']).any():
        df[target_col] = df[target_col].map({'+': 1, '-': 0})
        print(f"Mapped target column {target_col} from '+'/'-' to 1/0")
    else:
        # try to coerce to numeric
        try:
            df[target_col] = pd.to_numeric(df[target_col])
            print(f"Coerced target column {target_col} to numeric")
        except Exception:
            print(f"Note: target column {target_col} values: {df[target_col].dropna().unique()[:10]}")

    # choose numeric candidates typical for CRX (if present)
    numeric_candidates = ["A2", "A3", "A8", "A11", "A14"]
    numeric_features = [c for c in numeric_candidates if c in df.columns]

    # fallback: infer numeric features by attempting conversion
    if len(numeric_features) == 0:
        inferred = []
        for c in df.columns:
            if c == target_col:
                continue
            try:
                pd.to_numeric(df[c].dropna())
                inferred.append(c)
            except Exception:
                pass
        numeric_features = inferred

    categorical_features = [c for c in df.columns if c not in numeric_features + [target_col]]

    print("\nDetected:")
    print(" Target:", target_col)
    print(" Numeric features:", numeric_features)
    print(" Categorical features:", categorical_features)
    print("\nMissing (%) per column:")
    print((df.isna().mean() * 100).round(2))

    return df, numeric_features, categorical_features, target_col

# ---------------- EDA plots ----------------
def plot_target_distribution(df, target_col):
    fig, ax = plt.subplots()
    sns.countplot(x=target_col, data=df, ax=ax)
    ax.set_title("Target distribution (1 = approved, 0 = denied)")
    ax.set_xlabel("Approval")
    ax.set_ylabel("Count")
    show_and_save(fig, "01_target_distribution.png")

def plot_missing_heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
    ax.set_title("Missing values heatmap")
    show_and_save(fig, "02_missing_heatmap.png")

def plot_numeric_histograms(df, numeric_features):
    if not numeric_features:
        print("No numeric features to plot histograms.")
        return
    n = len(numeric_features)
    cols = min(6, n)
    rows = (cols + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4 * rows))
    axes = axes.flatten()
    for i, col in enumerate(numeric_features[:cols]):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i])
        axes[i].set_title(f"Histogram: {col}")
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    show_and_save(fig, "03_numeric_histograms.png")

def plot_numeric_boxplots(df, numeric_features):
    if not numeric_features:
        print("No numeric features to plot boxplots.")
        return
    n = len(numeric_features)
    cols = min(6, n)
    rows = (cols + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4 * rows))
    axes = axes.flatten()
    for i, col in enumerate(numeric_features[:cols]):
        sns.boxplot(x=df[col], ax=axes[i])
        axes[i].set_title(f"Boxplot: {col}")
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    show_and_save(fig, "04_numeric_boxplots.png")

def plot_correlation_heatmap(df, numeric_features, target_col):
    cols = [c for c in numeric_features if c in df.columns] + [target_col]
    if len(cols) < 2:
        print("Not enough numeric columns for correlation heatmap; skipping.")
        return
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap (numeric + target)")
    show_and_save(fig, "05_correlation_heatmap.png")

# ---------------- Model / pipeline ----------------
def build_pipeline(numeric_features, categorical_features):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    ohe_kwargs = get_ohe_kwargs()
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(**ohe_kwargs))
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numeric_features),
        ("cat", cat_pipeline, categorical_features)
    ], remainder='drop')
    clf = LogisticRegression(solver="liblinear", class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000)
    pipe = Pipeline([("preprocessor", preprocessor), ("clf", clf)])
    return pipe

# ---------------- Eval plots ----------------
def plot_roc_curve(y_test, y_proba):
    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = None
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}" if roc_auc is not None else "ROC")
    ax.plot([0,1],[0,1],"--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    show_and_save(fig, "06_roc_curve.png")

def plot_pr_curve(y_test, y_proba):
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)
    fig, ax = plt.subplots()
    ax.plot(recall, precision, label=f"PR AUC={pr_auc:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    show_and_save(fig, "07_pr_curve.png")

def plot_feature_importance(pipe, numeric_features, categorical_features):
    pre = pipe.named_steps["preprocessor"]
    num_names = numeric_features
    cat_names = []
    if len(categorical_features) > 0:
        try:
            ohe = pre.named_transformers_["cat"].named_steps["ohe"]
            # get_feature_names_out should exist in modern sklearn; catch otherwise
            if hasattr(ohe, "get_feature_names_out"):
                cat_names = list(ohe.get_feature_names_out(categorical_features))
            else:
                # fallback: generate names using categories_ if present
                try:
                    cats = ohe.categories_
                    cat_names = []
                    for col_name, cat_list in zip(categorical_features, cats):
                        for cat in cat_list:
                            cat_names.append(f"{col_name}__{cat}")
                except Exception:
                    cat_names = [f"cat_{i}" for i in range(len(pre.transformers_[1][1]._legacy_transformer))]
        except Exception:
            cat_names = []

    feature_names = num_names + cat_names
    coef = pipe.named_steps["clf"].coef_[0]
    k = min(len(feature_names), len(coef))
    feat = feature_names[:k]
    vals = coef[:k]
    or_df = pd.DataFrame({"feature": feat, "coef": vals, "odds_ratio": np.exp(vals)})
    or_df = or_df.sort_values(by="odds_ratio", ascending=False).head(40)
    csv_path = OUTDIR / "coef_oddsratios.csv"
    or_df.to_csv(csv_path, index=False)
    print("Saved coefficients & odds ratios to:", csv_path)

    # barplot (log scale)
    fig, ax = plt.subplots(figsize=(8, max(4, len(or_df) * 0.15)))
    sns.barplot(x="odds_ratio", y="feature", data=or_df, ax=ax)
    ax.set_xscale("log")
    ax.set_title("Top features by Odds Ratio (log scale)")
    ax.set_xlabel("Odds Ratio (log scale)")
    show_and_save(fig, "08_feature_importance_oddsratio.png")

# ---------------- Main flow ----------------
def main():
    df, numeric_features, categorical_features, target_col = load_credit_data()

    # 1-5: EDA plots
    plot_target_distribution(df, target_col)
    plot_missing_heatmap(df)
    plot_numeric_histograms(df, numeric_features)
    plot_numeric_boxplots(df, numeric_features)
    plot_correlation_heatmap(df, numeric_features, target_col)

    # Prepare data for modeling
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    # Train/test split (stratify)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Build & fit pipeline
    pipe = build_pipeline(numeric_features, categorical_features)
    pipe.fit(X_train, y_train)

    # Predictions & evaluation
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)
    print("\nClassification report:\n", classification_report(y_test, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    # 6-7: ROC & PR curves
    plot_roc_curve(y_test, y_proba)
    plot_pr_curve(y_test, y_proba)

    # 8: Feature importance (odds ratios)
    plot_feature_importance(pipe, numeric_features, categorical_features)

    print("\nAll plots saved in:", PLOTS_DIR)
    print("Coef CSV saved in:", OUTDIR / "coef_oddsratios.csv")
    print("Done.")

if __name__ == "__main__":
    main()
