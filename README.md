# Customer Purchase Prediction — Baseline ML Pipeline

**Course:** MBAI 5310G-001 — AI Programming  
**Institution:** Ontario Tech University  
**Assignment:** Week 2 — End-to-End Machine Learning Pipeline

---

## 1. Project Overview

A company wants to predict whether a customer will purchase a product based on their demographic and behavioural information. This helps the marketing team focus campaign efforts on the customers most likely to convert, reducing wasted ad spend and improving revenue.

This project builds a complete end-to-end machine learning pipeline — from raw data to a trained and evaluated model — using Logistic Regression as a baseline binary classifier.

**Prediction target:** `Purchased` — `Yes` (customer will buy) or `No` (customer will not buy)

---

## 2. Dataset

**File:** `customer_purchase_dataset.xls`

> **Note:** Despite the `.xls` extension, this file is a plain CSV. Load it with `pd.read_csv()`, not `pd.read_excel()`.

| Property | Detail |
|---|---|
| Total rows | 51 (50 unique after removing 1 duplicate) |
| Columns | 9 |
| Target variable | `Purchased` (Yes / No) |
| Target distribution | Yes: 32 (62.7%) — No: 19 (37.3%) |
| Geographic scope | 4 cities in Ontario, Canada (Toronto, Oshawa, Ajax, Whitby) |
| Membership tiers | Basic, Silver, Gold |

**Features used (7):**

| Feature | Type | Preprocessing |
|---|---|---|
| Age | Numerical | StandardScaler |
| Income | Numerical | Median imputation + StandardScaler |
| Website_Visits | Numerical | StandardScaler |
| Previous_Purchases | Numerical | StandardScaler |
| Gender | Categorical | OneHotEncoder |
| City | Categorical | Mode imputation + OneHotEncoder |
| Membership_Level | Categorical | Mode imputation + OneHotEncoder |

**Missing values in raw data:**

| Column | Missing Count | Strategy |
|---|---|---|
| Income | 1 | Median imputation |
| City | 1 | Mode imputation |
| Membership_Level | 1 | Mode imputation |

`Customer_ID` is excluded — it is a unique row identifier with no predictive value.

---

## 3. Machine Learning Workflow

1. **Load and inspect** the dataset (shape, dtypes, missing values, duplicates)
2. **Understand the business problem** — binary classification, target variable identified
3. **Identify features and target** — 7 features selected, `Customer_ID` excluded
4. **Define X and y** — target mapped to numeric (No → 0, Yes → 1)
5. **Clean the data** — remove 1 duplicate row, impute 3 missing values
6. **Set up preprocessing** — `ColumnTransformer` combining `StandardScaler` (numerical) and `OneHotEncoder` (categorical); fitted on training data only to prevent data leakage
7. **Split the data** — 80% training (40 rows), 20% testing (10 rows), stratified by target class
8. **Apply preprocessing** — `fit_transform` on training set, `transform` on test set
9. **Train Logistic Regression** — `LogisticRegression(max_iter=1000, random_state=42)`
10. **Evaluate** — confusion matrix, accuracy, precision, recall, F1-score, classification report

---

## 4. Model Used

### Logistic Regression

- Finds a linear decision boundary between the two classes (Purchased vs Not Purchased)
- Output is a probability score that is thresholded at 0.5 to produce a binary prediction
- `max_iter=1000` ensures convergence on this dataset
- `random_state=42` ensures reproducibility
- Chosen as the **baseline model** — simple, interpretable, and a standard starting point for binary classification tasks

---

## 5. Evaluation Metrics

| Metric | What it measures |
|---|---|
| **Accuracy** | Overall percentage of correct predictions |
| **Precision** | Of all customers predicted as buyers, how many actually bought |
| **Recall** | Of all actual buyers, how many were correctly identified |
| **F1-Score** | Harmonic mean of precision and recall — balances both |
| **Confusion Matrix** | Exact counts of True Positives, True Negatives, False Positives, False Negatives |

> **Most important metric for this problem: Recall**  
> In a marketing context, missing a real buyer (false negative) loses a sale. Sending a campaign to a non-buyer (false positive) only wastes a small cost. A model that finds more actual buyers is more valuable to the business.

---

## 6. Results

**Reported results after running the notebook:**

| Metric | Logistic Regression |
|---|---|
| Accuracy | 1.00 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-Score | 1.00 |

### Why Perfect Scores Are Expected — Not Impressive

The test set contains only **10 rows** (20% of 50). With such a small evaluation set, a single correct prediction changes accuracy by 10 percentage points. The dataset also has highly separable features — `Membership_Level` alone is a near-perfect predictor of purchase behavior in this sample. The model appears to perform perfectly because the test data is so small that there is little opportunity to make a mistake.

These scores do **not** mean the model is ready for real-world use. They should be interpreted as a consequence of the dataset size, not as evidence of a generalizable model.

---

## 7. Interpretation

### False Positives vs False Negatives

| Error | What happens | Business consequence |
|---|---|---|
| **False Positive** | Model predicts customer will buy — they do not | Campaign sent to a non-buyer → small wasted cost |
| **False Negative** | Model predicts customer will not buy — they do | A real buyer is missed entirely → lost sale, lost revenue |

False negatives are more costly. The model should prioritize recall over precision in a real deployment.

### Why Accuracy Alone Can Be Misleading

If the dataset were 90% non-buyers, a model that always predicted "No" would achieve 90% accuracy while identifying zero actual buyers. Precision, recall, and F1-score provide a more complete picture of model usefulness.

---

## 8. Limitations and Responsible AI

- **Very small dataset:** Only 50 rows after cleaning. A test set of 10 rows makes evaluation metrics statistically unreliable. One wrong prediction shifts accuracy by 10%. The model cannot be trusted for real decisions without a much larger dataset.
- **Geographic bias:** All customers are from 4 cities in Ontario. The model may not generalize to customers from other regions with different income levels, purchasing patterns, or demographics.
- **Class imbalance:** 62.7% of customers purchased. On a larger dataset, this imbalance could cause the model to over-predict "Yes" and miss the minority class patterns.
- **Feature limitations:** The dataset does not include factors known to influence purchasing decisions — product price, previous satisfaction, seasonality, or referral source. The model may miss important signals.
- **Static model:** Customer behaviour changes over time. A model trained on this data may become less accurate as market conditions, product offerings, or customer demographics shift. Regular retraining and monitoring are needed.
- **Human judgment is required:** This model should be used as a decision-support tool, not an autonomous decision-maker. Predictions — especially borderline ones — should be reviewed by a human before driving real marketing campaigns.

---

## 9. How to Run the Notebook

### Requirements

```
pandas
scikit-learn
```

Install with:

```bash
pip install pandas scikit-learn
```

### Steps

1. Place both files in the same folder:
   - `Week2_ML_Pipeline.ipynb`
   - `customer_purchase_dataset.xls`

2. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab

3. Run all cells from top to bottom:
   - **Jupyter:** `Kernel → Restart Kernel and Run All Cells`
   - **Google Colab:** `Runtime → Restart session and run all`

4. All outputs (confusion matrix, metrics, classification report) will appear inline

> The dataset file uses a `.xls` extension but is a plain CSV. The notebook reads it with `pd.read_csv()` — no Excel library required.

---

## 10. Repository Structure

```
Week 2/
├── README.md                        ← This file
├── Week2_ML_Pipeline.ipynb          ← Main notebook
└── customer_purchase_dataset.xls    ← Dataset (CSV format despite .xls extension)
```

---

*This model is a learning exercise demonstrating an end-to-end ML pipeline. It should not be used for real business decisions. Evaluation results are inflated due to the small dataset size and should not be taken as evidence of a generalizable model.*
