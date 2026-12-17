# Credit Ledger — Loan Default Risk Prediction (XGBoost + FastAPI)

An end-to-end machine learning project that predicts whether a consumer loan applicant is likely to default. A calibrated XGBoost classifier is trained on ~31.5K loan records, wrapped in a FastAPI service, and exposed through a custom web UI ("Credit Ledger") that shows the default probability, the decision threshold, and a **High Risk / Low Risk** verdict.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Key Features](#key-features)
5. [Technologies and Tools](#technologies-and-tools)
6. [Project Architecture](#project-architecture)
7. [Project Folder Structure](#project-folder-structure)
8. [Dataset](#dataset)
9. [Data Preprocessing](#data-preprocessing)
10. [Exploratory Data Analysis](#exploratory-data-analysis)
11. [Feature Engineering](#feature-engineering)
12. [Model Development and Methodology](#model-development-and-methodology)
13. [Algorithms Used and Why](#algorithms-used-and-why)
14. [Model Training and Evaluation](#model-training-and-evaluation)
15. [Results](#results)
16. [How the Project Works](#how-the-project-works)
17. [Installation and Setup](#installation-and-setup)
18. [How to Run](#how-to-run)
19. [Conclusion](#conclusion)

---

## Project Overview

Lenders must decide quickly whether an applicant will repay a loan. This project turns that decision into a supervised binary classification problem (`loan_status`: 1 = default, 0 = non-default) and delivers it as a working web application:

- **Notebook (`Credit_Risk.ipynb`)** — data cleaning, EDA, baseline and tuned models, threshold selection, probability calibration, SHAP explainability, error analysis, and model export.
- **Backend (`main.py`)** — FastAPI service that loads the saved model and threshold once at startup and serves `POST /predict`.
- **Frontend (`index.html`, `style.css`, `script.js`)** — a dependency-free HTML/CSS/JS interface that collects 11 applicant fields and renders an animated probability gauge and verdict stamp.

## Problem Statement

Given an applicant's personal, loan and credit-bureau details, estimate the **probability of default** and classify the application as high or low risk. The dataset is imbalanced (about 22% defaults), so plain accuracy is misleading and the project focuses on precision, recall, F1, ROC-AUC, PR-AUC and probability calibration.

## Objectives

- Clean the raw data and remove impossible records.
- Compare a Logistic Regression baseline against XGBoost using stratified 5-fold cross-validation.
- Tune XGBoost with randomized search, optimising average precision.
- Handle class imbalance (`scale_pos_weight`, `class_weight="balanced"`).
- Calibrate predicted probabilities and choose an F1-maximising decision threshold.
- Explain predictions with SHAP.
- Serve the model through a REST API and a browser UI, configured for deployment on Render.

## Key Features

- Scikit-learn `Pipeline` + `ColumnTransformer` — preprocessing and model travel together in one pickle, so there is no train/serve skew.
- Class-imbalance handling and a custom, F1-optimised decision threshold (not the default 0.5).
- Sigmoid (Platt) calibration via `CalibratedClassifierCV` so the output behaves like a probability.
- Pydantic request validation (invalid payloads return HTTP 422).
- Model loaded once at startup using FastAPI's `lifespan` handler.
- Single-service deployment: FastAPI also serves the static frontend.
- UI auto-computes `loan_percent_income` from income and loan amount and checks service health on page load.

## Technologies and Tools

| Area | Tools |
|---|---|
| Language | Python, JavaScript, HTML, CSS |
| Data and ML | pandas, NumPy, scikit-learn 1.6.1, XGBoost 2.1.4, SciPy (`randint`, `uniform`) |
| Explainability | SHAP (notebook only) |
| Visualisation | Matplotlib, Seaborn (notebook only) |
| Serialization | joblib 1.4.2 |
| API | FastAPI 0.115.0, Uvicorn 0.30.6, Pydantic 2.9.2 |
| Deployment | Render (`render.yaml`, free plan) |
| Experimentation | Jupyter / Google Colab |

## Project Architecture

```mermaid
flowchart LR
    subgraph Training["Training (Credit_Risk.ipynb)"]
        A[credit_risk_dataset.csv] --> B[Cleaning + stratified split]
        B --> C[ColumnTransformer: impute + one-hot]
        C --> D[XGBoost + RandomizedSearchCV]
        D --> E[Sigmoid calibration, cv=5]
        E --> F[F1-optimal threshold]
        E --> G[(credit_risk_model.pkl)]
        F --> H[(best_threshold.pkl)]
    end
    subgraph Serving["Serving (main.py)"]
        I[Browser UI<br/>index.html / script.js] -- POST /predict JSON --> J[FastAPI + Pydantic]
        G --> J
        H --> J
        J -- probability, prediction, threshold, Result --> I
    end
```

## Project Folder Structure

`main.py` mounts a directory named `static`, so the three frontend files must live inside it:

```
credit-ledger/
├── main.py                    # FastAPI app: model loading, /predict, static mount
├── requirements.txt           # Pinned runtime dependencies
├── render.yaml                # Render deployment blueprint
├── credit_risk_model.pkl      # Calibrated XGBoost pipeline (joblib)
├── best_threshold.pkl         # Saved decision threshold (0.6731)
├── Credit_Risk.ipynb          # EDA, modelling, tuning, calibration, SHAP
├── credit_risk_dataset.csv    # Training data (32,581 rows, 12 columns)
└── static/
    ├── index.html             # Credit Ledger UI
    ├── style.css              # Dark "ledger" theme, gauge and stamp animation
    └── script.js              # Form logic, API call, result rendering
```

## Dataset

| Property | Value |
|---|---|
| File | `credit_risk_dataset.csv` |
| Rows x columns | 32,581 x 12 |
| Target | `loan_status` (0 = no default: 25,473; 1 = default: 7,108 → 21.8% positive) |
| Missing values | `person_emp_length`: 895; `loan_int_rate`: 3,116 |
| Duplicate rows | 165 |
| Source | The files do not document the source. The schema matches the widely used public "Credit Risk Dataset" on Kaggle — confirm and cite it here. |

| Feature | Type | Notes |
|---|---|---|
| `person_age` | numeric | Raw range 20–144 (5 rows above 100) |
| `person_income` | numeric | Annual income; max 6,000,000 |
| `person_home_ownership` | categorical | RENT 16,446 / MORTGAGE 13,444 / OWN 2,584 / OTHER 107 |
| `person_emp_length` | numeric | Years; max 123 (2 rows above 60) |
| `loan_intent` | categorical | EDUCATION, MEDICAL, VENTURE, PERSONAL, DEBTCONSOLIDATION, HOMEIMPROVEMENT |
| `loan_grade` | categorical | A–G (A 10,777 … G 64) |
| `loan_amnt` | numeric | 500 – 35,000 |
| `loan_int_rate` | numeric | 5.42 – 23.22 % |
| `loan_percent_income` | numeric | Loan amount / income (0 – 0.83) |
| `cb_person_default_on_file` | categorical | Y (5,745) / N (26,836) |
| `cb_person_cred_hist_length` | numeric | Years (2 – 30) |

## Data Preprocessing

Implemented in notebook cell "df_copy = df.copy()":

| Step | Effect |
|---|---|
| Drop duplicates | 32,581 → 32,416 rows |
| Keep `18 <= person_age <= 100` | Removes impossible ages |
| Keep `person_emp_length <= person_age` | Removes impossible employment lengths (e.g. 123 years) |
| Keep `loan_amnt > 0` | Removes invalid loans |
| **Rows after cleaning** | **31,522** (1,059 removed in total) |
| Train/test split | 80/20, `stratify=y`, `random_state=42` → 25,217 train / 6,305 test |
| Missing values | Handled **inside the pipeline**: numeric → median imputation; categorical → constant `"Missing"` |
| Encoding | One-hot (`handle_unknown="ignore"`) → 26 model features |
| Scaling | `StandardScaler` for Logistic Regression only; not used for XGBoost (tree-based) |

## Exploratory Data Analysis

The notebook produces: target count plot (class imbalance), boxplots of every numeric column (outlier detection), explicit outlier counts (`person_age > 100`, `person_emp_length > 60`), and a correlation heatmap of numeric features.

## Feature Engineering

No new features were engineered. The existing ratio feature `loan_percent_income` is kept, and the frontend recomputes it automatically (`loan_amnt / person_income`) while allowing manual override. Categorical features are one-hot encoded.

## Model Development and Methodology

1. Two `ColumnTransformer` preprocessors (one with scaling for Logistic Regression, one without for XGBoost).
2. Imbalance handling: `scale_pos_weight = 19772 / 5445 ≈ 3.63` for XGBoost; `class_weight="balanced"` for Logistic Regression.
3. Stratified 5-fold CV on the training set to compare both models.
4. `RandomizedSearchCV` — 150 candidates x 5 folds = 750 fits, scoring = `average_precision`.
5. Evaluation on the untouched test set.
6. F1-optimal threshold from the precision–recall curve.
7. Sigmoid calibration of the tuned model (`CalibratedClassifierCV(cv=5)`).
8. SHAP summary and waterfall plots; false positive / false negative analysis.
9. Export the calibrated pipeline and threshold with `joblib`.

**Best hyperparameters found:** `n_estimators=373`, `max_depth=5`, `learning_rate≈0.1285`, `subsample≈0.897`, `colsample_bytree≈0.653`, `min_child_weight=6`, `gamma≈0.534`.

## Algorithms Used and Why

| Algorithm | Role | Why |
|---|---|---|
| Logistic Regression | Baseline | Simple, interpretable benchmark |
| XGBoost (gradient-boosted trees) | Main model | Handles non-linear interactions and mixed tabular features, built-in imbalance weighting, strong on structured data |
| Platt (sigmoid) calibration | Post-processing | Makes scores behave like real probabilities for risk use |
| SHAP `TreeExplainer` | Explainability | Per-prediction feature attributions, important in lending |

## Model Training and Evaluation

**5-fold cross-validation on the training set (mean):**

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.8705 | 0.8116 | 0.5448 | 0.7781 | 0.6408 |
| XGBoost (before tuning) | 0.9394 | 0.9087 | 0.7913 | 0.7857 | 0.7880 |

**Hold-out test set (6,305 rows) at the default 0.5 cut-off, as printed in the notebook:**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.82 | 0.56 | 0.79 | 0.65 |
| Tuned XGBoost | 0.92 | 0.82 | 0.81 | 0.81 |

The tuned XGBoost made 242 false positives and 260 false negatives on the test set. The best cross-validated average precision from the search was 0.90.

## Results

**Final deployed artifact — calibrated XGBoost + threshold 0.6731.** The notebook does not print metrics for this final artifact, so they were **recomputed by loading `credit_risk_model.pkl` and applying the same data cleaning and split** (`random_state=42`):

| Metric (test, 6,305 rows) | Value |
|---|---|
| ROC-AUC | 0.9526 |
| PR-AUC (average precision) | 0.9102 |
| Accuracy | 0.9389 |
| Precision (default class) | 0.9604 |
| Recall (default class) | 0.7482 |
| F1 (default class) | 0.8411 |
| Brier score | 0.0523 |
| Confusion matrix | TN 4,901 / FP 42 / FN 343 / TP 1,019 |

At a 0.5 cut-off the same model gives precision 0.9107, recall 0.7717, F1 0.8355. The higher threshold trades recall for precision.

Top features by SHAP (summary plot in the notebook, untuned XGBoost on the test set): `loan_percent_income`, `person_income`, `loan_int_rate`, home ownership (`OWN`, `RENT`), then loan intent and loan grade. Higher loan-to-income ratio and interest rate raise predicted default risk; higher income and home ownership lower it.

> **Honest note:** the threshold (0.6731) was chosen on the same test set used to report these numbers, so test F1/precision are slightly optimistic. A separate validation split would give an unbiased estimate.

## How the Project Works

1. User fills 11 fields in the browser (`index.html`).
2. `script.js` builds a JSON payload and calls `POST /predict`.
3. FastAPI validates it against the `LoanApplication` Pydantic model.
4. The payload becomes a one-row `DataFrame`.
5. The pipeline imputes, one-hot encodes, and XGBoost scores it; the calibrated model returns `P(default)`.
6. `main.py` compares the probability with the saved threshold: `prediction = int(probability >= threshold)`.
7. The JSON response is rendered as a gauge, a threshold tick, a stamp and a facts table.

## Installation and Setup

Tested with Python 3.12.

```bash
git clone <your-repo-url> credit-ledger
cd credit-ledger

# frontend files must be inside ./static
mkdir -p static
mv index.html style.css script.js static/

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
pandas==2.2.2
scikit-learn==1.6.1
xgboost==2.1.4
joblib==1.4.2
```

To rerun the notebook you also need: `pip install numpy matplotlib seaborn scipy shap jupyter`.

## How to Run

```bash
uvicorn main:app --reload
```

- Web UI: http://127.0.0.1:8000
- Interactive API docs: http://127.0.0.1:8000/docs

## Conclusion

Credit Ledger demonstrates a complete ML workflow: careful cleaning, imbalance-aware modelling, hyperparameter search, probability calibration, threshold tuning, explainability and deployment. The final calibrated XGBoost model reaches ROC-AUC 0.953 and F1 0.84 on a 6,305-row hold-out set, and is served through a validated FastAPI endpoint with a purpose-built web interface.
