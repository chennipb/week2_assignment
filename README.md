# 🏦 Credit Approval Prediction — Logistic Regression

**Week 2 Assignment — Binary Classification with Logistic Regression**  
FinTech Credit Application Risk Assessment | Built in **Python + VS Code + GitHub**

---

## 🎯 Objective

Develop a **binary classification model** using **logistic regression** to predict whether a credit card application is **approved or denied**.  
You’ll explore the dataset, preprocess mixed-type data, train a logistic regression model, interpret its coefficients (odds ratios), analyze thresholds, and evaluate performance with metrics like ROC-AUC and F1-score.

---
## 🧠 Scenario

As a data scientist at a **FinTech startup**, your task is to automate the triage of incoming credit applications.  
Using historical data (income, credit history, debts, etc.), the model learns to classify whether an application should be approved or rejected.

---

## ⚙️ Toolchain

| Tool | Purpose |
|------|----------|
| **Visual Studio Code** | Local development & debugging |
| **Git + GitHub** | Version control & submission |
| **Python 3.10+** | Core language |
| **NumPy, Pandas** | Data handling |
| **scikit-learn** | Modeling, preprocessing, metrics |
| **Matplotlib, Seaborn** | EDA & visualization |
| **openpyxl** | Optional Excel reading support |

---

## 📊 Dataset

**Source:** [UCI Credit Approval Dataset (via Kaggle)](https://www.kaggle.com/datasets/echo9k/uci-credit-approval)

- File: `data/crx.csv`
- Records: **690**
- Features: **15 attributes + 1 target**
- Target variable:  
  - `A16`: `+` = Approved → `1`  
  - `-` = Denied → `0`
- Mixture of **numeric**, **categorical**, and **missing values** (`?` replaced with `NaN`)

---

## 🧩 Preprocessing Pipeline

Implemented using **scikit-learn’s `Pipeline` + `ColumnTransformer`**:

| Step | Description |
|------|--------------|
| **1. Handle missing values** | `SimpleImputer(strategy="median")` for numerics; `SimpleImputer(strategy="most_frequent")` for categoricals |
| **2. Encode categoricals** | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| **3. Scale numerics** | `StandardScaler()` |
| **4. Model** | `LogisticRegression(solver="liblinear", class_weight="balanced")` |

All steps are encapsulated in one pipeline to ensure reproducibility and prevent data leakage.

---

## 🧮 Model Details

- **Algorithm:** Logistic Regression  
- **Solver:** `liblinear` (suitable for small datasets and L2 regularization)
- **Regularization:** Default (C=1.0)
- **Class balancing:** `class_weight='balanced'` to counter minor class imbalance
- **Random State:** 42 for reproducibility

---

## 📈 Evaluation Metrics

| Metric | Value |
|---------|-------|
| **Accuracy** | 0.86 |
| **Precision (Approved)** | 0.83 |
| **Recall (Approved)** | 0.87 |
| **F1-Score (Approved)** | 0.85 |
| **ROC-AUC** | ≈ 0.90 |
| **Confusion Matrix** | `[[66, 11], [8, 53]]` |

**Interpretation:**
- 66 correctly predicted denials, 53 correctly predicted approvals.
- A strong recall (0.87) suggests the model captures most approved applications.
- Balanced precision and recall make it reliable for credit screening.

---

## 📊 Generated Plots (EDA + Evaluation)

All plots are saved in `src/outputs/plots/` automatically when you run the script.

| File | Description |
|------|--------------|
| `01_target_distribution.png` | Target class balance |
| `02_missing_heatmap.png` | Missing values overview |
| `03_numeric_histograms.png` | Feature distributions |
| `04_numeric_boxplots.png` | Outlier visualization |
| `05_correlation_heatmap.png` | Numeric correlation + target |
| `06_roc_curve.png` | ROC curve with AUC |
| `07_pr_curve.png` | Precision-Recall curve |
| `08_feature_importance_oddsratio.png` | Feature importance (odds ratios) |

---

## 🧾 Results Interpretation

- **Odds Ratios** (`exp(coef_)`) quantify how each feature affects approval odds.  
  - > 1 → increases odds of approval  
  - < 1 → decreases odds of approval  
- Example:  
  A feature with odds ratio 2.0 means a one-unit increase **doubles the odds** of approval, holding other factors constant.

Results saved in:
src/outputs/coef_oddsratios.csv


---

## 🧱 Project Structure

credit_approval_logreg_project/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│ └── crx.csv
│
├── src/
│ ├── main.py
│ └── outputs/
│ ├── plots/
│ └── coef_oddsratios.csv



---

## ▶️ How to Run

```bash
# 1️⃣ Create virtual environment
python -m venv .venv
.venv\Scripts\activate     # (Windows)
# source .venv/bin/activate (macOS/Linux)

# 2️⃣ Install dependencies
pip install -r requirements.txt

# 3️⃣ Run pipeline
python src/main.py


🧩 Outputs
✅ All visualizations → src/outputs/plots/
✅ Model coefficients → src/outputs/coef_oddsratios.csv
✅ Final accuracy & metrics printed in terminal

