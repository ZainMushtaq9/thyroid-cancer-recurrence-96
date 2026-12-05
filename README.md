# Thyroid Cancer Recurrence Prediction from Clinical Features

Predict recurrence of differentiated thyroid cancer (Yes/No) from Age and 15 clinical categorical features for 364 patients (after removing 19 exact duplicate rows from 383), using 4 models.

## Results

| Model | CV accuracy (5-fold) | CV ROC-AUC | Test accuracy | Precision | Recall (recurred) | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.9414 | 0.9900 | 0.9452 | 0.8750 | 0.9545 | 0.9130 | 0.9875 |
| Logistic Regression | 0.9621 | 0.9894 | 0.9452 | 0.8750 | 0.9545 | 0.9130 | 0.9750 |
| Random Forest | 0.9552 | 0.9903 | 0.9452 | 0.8750 | 0.9545 | 0.9130 | 0.9719 |
| SVM (RBF) | 0.9552 | 0.9906 | 0.9589 | 0.9524 | 0.9091 | 0.9302 | 0.9697 |

- Test set: **73 held-out patients** (22 recurred, 51 not recurred).
- Honest headline: test accuracy **0.9452** for the notebook-selected XGBoost (ROC-AUC 0.9875) — never 96%. But state the second number too: **SVM (RBF) has the higher test accuracy, 0.9589**, with the best precision (0.9524) and F1 (0.9302), at lower ROC-AUC (0.9697) and lower recall of recurred cases (0.9091 vs 0.9545).
- XGBoost catches 21 of 22 recurred cases (recall 0.9545) and misses 1; it falsely flags 3 of 51 non-recurrences.
- Most-frequent-class baseline: **0.6986** (always predict no recurrence).
- Final live demo in the notebook: **3/3 CORRECT**.

## The Response caveat — read this before quoting the 0.9452

The strongest predictors are not early signals. **Response** (treatment response, measured after therapy) is the top Random Forest feature (Response_Indeterminate importance 0.2594; all Response categories combined 0.4166), and its categories nearly determine the outcome — recurrence is 0.5% for "Excellent" response and 97.8% for "Structural Incomplete". Risk, Stage, T, N and M are staging variables that already encode prognosis. This is risk stratification from known clinical status, not early prediction from pre-treatment data. Full discussion in `REPORT.md`.

## Data

364 patients after dedupe (383 raw, 19 exact duplicates removed, 0 missing values). Recurrence rate 29.7% (108/364). Recurrence by Risk: High 100% (32/32), Intermediate 62.7%, Low 5.2%. By Stage: I 20.7%, II 78.1%, III/IVA/IVB 100%. By Response: Excellent 0.5%, Indeterminate 11.5%, Biochemical Incomplete 47.8%, Structural Incomplete 97.8%. Mean Age: recurred 47.11 vs not recurred 38.78.

![Category bar charts: Gender, Smoking, Pathology, Risk](figures/category-bars.png)

![Staging bar charts: T, N, M, Stage](figures/staging-bars.png)

![Recurrence share by Stage](figures/recurrence-by-stage.png)

![Confusion matrix, XGBoost, test set](figures/confusion-matrix.png)

![ROC curves on the held-out test set, all models](figures/roc-curves.png)

![Random Forest feature importance, top 15](figures/feature-importance.png)

## Files

- `28-thyroid-cancer-recurrence-96-github.ipynb` — the full analysis, 31 code cells, executed with stored outputs (0 errors). Loads the local `Thyroid_Diff.csv`, dedupes, trains 4 models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: category bars, staging bars, age distribution, correlation heatmap, recurrence by stage, confusion matrix, ROC curves, feature importance, learning curve.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `Thyroid_Diff.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
