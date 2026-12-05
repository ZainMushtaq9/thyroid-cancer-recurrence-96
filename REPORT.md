# Thyroid Cancer Recurrence Prediction from Clinical Features

## 1. Title

Thyroid Cancer Recurrence Prediction from Clinical Features: XGBoost Selected by ROC-AUC, with SVM Holding the Higher Test Accuracy

## 2. Abstract

This project predicts recurrence of differentiated thyroid cancer (Yes/No) from Age and 15 clinical categorical features for 364 patients (after removing 19 exact duplicate rows from 383), using 4 models — XGBoost, Random Forest, Logistic Regression and SVM (RBF) — evaluated on 73 held-out test patients (22 recurred, 51 not recurred).

The honest headline is test accuracy **0.9452** (69/73) for the notebook-selected XGBoost, not the 96% the folder name suggests — and the full picture needs the second number too: **SVM (RBF) has the higher test accuracy, 0.9589** (70/73), with the best precision (0.9524) and F1 (0.9302), but a lower ROC-AUC (0.9697 vs 0.9875), so the notebook's ROC-AUC selection rule picks XGBoost. Logistic Regression and Random Forest tie XGBoost at 0.9452 with identical precision (0.875), recall (0.9545) and F1 (0.913). XGBoost's 5-fold cross-validation accuracy is 0.9414. The final live demo is **3/3 CORRECT**.

## 3. Gap

Differentiated thyroid cancer usually has a good prognosis, but a minority of patients recur — 108 of 364 here (29.7%) — and recurrence changes follow-up intensity, imaging and treatment. The clinical question is whether routine recorded features (tumour stage, nodal status, risk group, treatment response, age, smoking) can flag the patients who will recur.

Two things limit every honest answer here. First, the strongest predictors are not early signals: **Response** (the treatment response category) is measured after therapy, and Response alone nearly determines the outcome — recurrence is 0.5% for "Excellent" response and 97.8% for "Structural Incomplete" — while Risk, Stage, T, N and M are staging variables that already encode prognosis. A model leaning on them is restating known clinical status (risk stratification) more than predicting from pre-treatment data. Second, the data are small and single-centre: 364 patients, a test set of 73, and some categories with a handful of rows (M1, T4b, Stage III/IVA/IVB all recur at 100% in this file). The 96% in the folder name is wrong on its face — no executed model reaches it — and is not used anywhere in this report.

What was missing was a comparison that states both selection rules (ROC-AUC and accuracy) instead of quietly picking the one that flatters the chosen model, and that names the post-treatment leakage in the feature set rather than burying it.

## 4. Innovation

The comparison is built around three choices that the usual accuracy-only table does not make:

- **Both selection rules are reported.** The notebook selects by ROC-AUC, which picks XGBoost (0.9875). But SVM (RBF) wins on test accuracy (0.9589 vs 0.9452), precision (0.9524 vs 0.875) and F1 (0.9302 vs 0.913) while losing on ROC-AUC (0.9697) and on recall of recurred cases (0.9091 vs 0.9545). This report states both, with XGBoost as the notebook-selected best and SVM as the accuracy-best, instead of crowning one number.
- **Recall of the recurred class is the clinical metric.** Missing a recurrence costs more than a false alarm, so recall on the recurred class (0.9545 for XGBoost — 21 of 22 caught, 1 missed) and the per-class report sit next to accuracy in every table, and cross-validation reports recall as well as accuracy and ROC-AUC.
- **The post-treatment feature is disclosed, not hidden.** Response is the top Random Forest feature (Response_Indeterminate importance 0.2594, more than double the next feature) and its categories nearly determine recurrence. Section 8 states plainly that the model is therefore a risk-stratification model built partly on post-treatment information, and the future plan includes a pre-treatment-only variant that drops Response to measure how much signal survives.

## 5. Methodology

1. **Load** the local file `Thyroid_Diff.csv` (383 rows, 17 columns: Age + 15 categorical features + `Recurred`).
2. **Explore** the raw data: dtypes (Age numeric, 16 text columns), missing values (0), exact duplicates (19 — 4.96%), Age statistics (mean 40.87, std 15.13, range 15–82), and the target balance (No 275, Yes 108).
3. **Clean**: drop exact duplicate rows (383 → 364, 19 removed); missing values after cleaning: 0. Target after cleaning: No 256, Yes 108 (29.7% recurred).
4. **Explore relationships**: unique values per categorical column; bar charts for Gender / Smoking / Pathology / Risk and T / N / M / Stage; Age histogram and Age-by-recurrence boxplot; recurrence rate per category for all 15 categorical features; recurrence by Risk, Stage and Response; label-encoded correlation with recurrence (EDA only); correlation heatmap; mean Age by recurrence; Risk × Recurred crosstab; recurrence share by Stage (stacked bar).
5. **Encode**: the 15 categorical features one-hot encoded inside a `ColumnTransformer`, Age standard-scaled; target binarised (Yes = 1).
6. **Split** stratified 80/20 (`random_state=42`): train 291 (86 recurred), test 73 (22 recurred).
7. **Train** 4 models in pipelines: XGBoost (300 trees, depth 3, lr 0.05), Random Forest (300 trees), Logistic Regression (max_iter=2000) and SVM (RBF, probability=True).
8. **Validate** with 5-fold stratified cross-validation on the training set (accuracy, ROC-AUC and recall of the recurred class), plus an XGBoost learning curve (5-fold, 6 training sizes) and a predicted-probability distribution check on the test set.
9. **Evaluate** on the 73 held-out test patients: accuracy, precision, recall (recurred), F1, ROC-AUC and average precision; classification report and confusion matrix for the selected best model; ROC curves for all models; Random Forest feature importance (top 15); train-vs-test gap table. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 383 records of differentiated thyroid cancer patients with clinical features and a recurrence label — factual provenance only; no external notebook or author is referenced here.

| Item | Value |
|---|---|
| File | `Thyroid_Diff.csv` (local file) |
| Raw rows | 383 |
| Columns | 17 (Age + 15 categorical features + target) |
| Target | `Recurred` — Yes / No |
| Target (raw) | No 275 (71.8%), Yes 108 (28.2%) |
| Missing values | 0 |
| Exact duplicate rows | 19 (4.96%) |
| Rows after dedupe | 364 |
| Target (after dedupe) | No 256, Yes 108 (29.7% recurred) |
| Age | mean 40.87, std 15.13, range 15–82; mean Age No 38.78, Yes 47.11 |
| Train rows | 291 (86 recurred) |
| Test rows | 73 (22 recurred, 51 not recurred) |

Categorical features: Gender (F/M), Smoking, Hx Smoking, Hx Radiothreapy, Thyroid Function (5 values), Physical Examination (5), Adenopathy (6), Pathology (Follicular, Hurthel cell, Micropapillary, Papillary), Focality (Uni-/Multi-Focal), Risk (Low/Intermediate/High), T (T1a–T4b), N (N0/N1a/N1b), M (M0/M1), Stage (I/II/III/IVA/IVB), Response (Biochemical Incomplete, Excellent, Indeterminate, Structural Incomplete).

Recurrence rate per category (after dedupe): Risk High 1.000 (32/32), Intermediate 0.627, Low 0.052; Stage I 0.207, II 0.781, III 1.000, IVA 1.000, IVB 1.000; Response Excellent 0.005, Indeterminate 0.115, Biochemical Incomplete 0.478, Structural Incomplete 0.978; M1 1.000 vs M0 0.260; T4b 1.000, T4a 0.950, T3b 0.875, T3a 0.427, T2 0.145, T1b 0.125, T1a 0.022; N1b 0.763, N1a 0.455, N0 0.108; Adenopathy Extensive 1.000, Posterior 1.000, Bilateral 0.844, Left 0.706, Right 0.625, No 0.116; Gender M 0.592, F 0.225; Smoking Yes 0.673, No 0.238; Hx Radiothreapy Yes 0.857, No 0.286; Focality Multi-Focal 0.515, Uni-Focal 0.167; Pathology Micropapillary 0.000, Papillary 0.332, Follicular 0.429, Hurthel cell 0.300.

Risk × Recurred crosstab: High 0 No / 32 Yes; Intermediate 38 No / 64 Yes; Low 218 No / 12 Yes.

![Category bar charts: Gender, Smoking, Pathology, Risk](figures/category-bars.png)

![Staging bar charts: T, N, M, Stage](figures/staging-bars.png)

![Age distribution and Age by recurrence](figures/age-distribution.png)

![Correlation heatmap, label-encoded view, EDA only](figures/correlation-heatmap.png)

![Recurrence share by Stage](figures/recurrence-by-stage.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown. Precision, recall and F1 are for the recurred class (Yes).

### Model comparison (test set, n = 73)

| Model | CV accuracy (5-fold, train only) | CV ROC-AUC | CV recall (recurred) | Test accuracy | Precision | Recall (recurred) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.9414 | 0.9900 | 0.8948 | 0.9452 | 0.8750 | 0.9545 | 0.9130 | 0.9875 | 0.9800 |
| Logistic Regression | 0.9621 | 0.9894 | 0.9065 | 0.9452 | 0.8750 | 0.9545 | 0.9130 | 0.9750 | 0.9745 |
| Random Forest | 0.9552 | 0.9903 | 0.8830 | 0.9452 | 0.8750 | 0.9545 | 0.9130 | 0.9719 | 0.9656 |
| SVM (RBF) | 0.9552 | 0.9906 | 0.8595 | 0.9589 | 0.9524 | 0.9091 | 0.9302 | 0.9697 | 0.9654 |

Best model by test ROC-AUC (the notebook's selection rule): **XGBoost** (0.9875). Best model by test accuracy: **SVM (RBF)** (0.9589) — also best on precision (0.9524) and F1 (0.9302), but it misses 2 of 22 recurred cases (recall 0.9091) where XGBoost misses 1 (recall 0.9545). Logistic Regression has the best CV accuracy (0.9621) and CV recall (0.9065) of all four models. Three models tie at test accuracy 0.9452 with identical precision, recall and F1 — identical confusion counts (21 recurred caught, 3 false alarms, 1 missed).

### Classification report — XGBoost, test set (n = 73)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No recurrence | 0.9796 | 0.9412 | 0.9600 | 51 |
| Recurred | 0.8750 | 0.9545 | 0.9130 | 22 |
| **Accuracy** | | | **0.9452** | **73** |
| Macro avg | 0.9273 | 0.9479 | 0.9365 | 73 |
| Weighted avg | 0.9481 | 0.9452 | 0.9458 | 73 |

Confusion matrix (rows = actual, columns = predicted): no recurrence → no recurrence 48, no recurrence → recurred 3; recurred → no recurrence 1, recurred → recurred 21. One recurrence is missed and three non-recurrences are falsely flagged.

![Confusion matrix, XGBoost, test set](figures/confusion-matrix.png)

![ROC curves on the held-out test set, all models](figures/roc-curves.png)

### Predicted probabilities (XGBoost, test set)

| Item | Value |
|---|---|
| Mean predicted probability of recurrence | 0.3204 |
| Share of test rows with probability ≥ 0.50 | 0.3288 |
| Share of test rows with probability ≥ 0.90 | 0.2603 |
| Share of test rows with probability ≤ 0.10 | 0.6301 |

The model is confident at the extremes — 63% of test rows score ≤ 0.10 and 26% score ≥ 0.90 — and the observed recurrence rate (22/73 = 0.3014) sits close to the mean predicted probability (0.3204).

### Feature importance (Random Forest, top 15)

| Feature | Importance |
|---|---|
| Response_Indeterminate | 0.2594 |
| Risk_Intermediate | 0.0927 |
| Response_Biochemical Incomplete | 0.0842 |
| T_T4b | 0.0597 |
| Adenopathy_Left | 0.0526 |
| Response_Structural Incomplete | 0.0444 |
| M_M1 | 0.0384 |
| N_N1a | 0.0383 |
| Risk_High | 0.0345 |
| Response_Excellent | 0.0286 |
| Focality_Uni-Focal | 0.0203 |
| Focality_Multi-Focal | 0.0179 |
| Pathology_Papillary | 0.0179 |
| Gender_F | 0.0135 |
| Age | 0.0128 |

Three of the top six features are Response categories (combined importance 0.3880) — the post-treatment variable dominates the model, as Section 8 discusses. Age itself contributes only 0.0128.

![Random Forest feature importance, top 15](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 291 training rows only. CV accuracy: Logistic Regression 0.9621, SVM (RBF) 0.9552, Random Forest 0.9552, XGBoost 0.9414. CV ROC-AUC: SVM 0.9906, Random Forest 0.9903, XGBoost 0.9900, Logistic Regression 0.9894. CV recall (recurred): Logistic Regression 0.9065, XGBoost 0.8948, Random Forest 0.8830, SVM 0.8595. CV and test accuracy agree within 0.017 for every model, so the test results are not a lucky split.
- **Train/test gap:** SVM (RBF) train 0.9656, test 0.9589, gap 0.0067. XGBoost train 0.9966, test 0.9452, gap 0.0514. Random Forest train 1.0000, test 0.9452, gap 0.0548. Logistic Regression train 0.9725, test 0.9452, gap 0.0273. The notebook prints no quality-gate verdict string; the verdict below is the stager's reading of these gaps.
- **Overfit / underfit verdict:** mild overfitting only for the tree models — Random Forest memorises training (1.0000) and XGBoost nearly does (0.9966), while their CV accuracies (0.9552 and 0.9414) sit below training by 0.045–0.055. The learning curve confirms the gap is modest: XGBoost validation accuracy ends at 0.9623 with training accuracy still above it, but the two curves converge rather than diverge. SVM and Logistic Regression do not overfit (gaps 0.0067 and 0.0273). Nothing underfits: every model beats the 0.6986 most-frequent-class baseline (always predict no recurrence) by 0.25 or more.
- **Honest reading of 0.9452:** the score is real under the stated protocol and its limits are the protocol's limits. The test set is 73 patients from the same single-centre file as training; the three tied models have identical confusion counts, so the 0.9452 is one draw of a small test set, not a precise estimate. And the strongest signal is post-treatment: Response categories carry 0.4166 of the Random Forest importance, Risk/Stage/T/N/M are staging variables, and several categories recur at 100% in this file — the model stratifies patients whose clinical status is already largely known. A pre-treatment-only model (no Response) is the honest next test; until then this is risk stratification, not early prediction.
- **Correlation sign note:** the label-encoded EDA correlations (Risk −0.727, Response 0.703, N 0.625, T 0.553, Stage 0.445) use alphabetical label encoding, so the sign for Risk is an encoding artefact (High = 0, Intermediate = 1, Low = 2 — higher encoded Risk means lower recurrence). Magnitudes, not signs, are the takeaway, and the per-category recurrence rates in Section 6 are the authoritative view.
- **Data quality:** 0 missing values; 19 exact duplicate rows removed (4.96% of the raw file); 0 rows removed by any other cleaning step.

![Learning curve, XGBoost](figures/learning-curve.png)

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost, test ROC-AUC 0.9875) live on 3 held-out test patients drawn at random with seed 42, with the true label next to each prediction:

| Sample | Predicted Recurred | True Recurred | Verdict |
|---|---|---|---|
| 1 | No | No | CORRECT |
| 2 | Yes | Yes | CORRECT |
| 3 | Yes | Yes | CORRECT |

**Correct: 3 / 3.** (Two of the three draws are recurred cases, so the demo checks the model on the minority class it must not miss.)

## 10. Future plan

1. **Pre-treatment-only variant:** drop Response (and re-check without it) to measure how much signal survives from features known before treatment — the honest test of early prediction.
2. **More patients, more centres:** 364 rows and a 73-row test set is the binding constraint; an external cohort is needed before any claim about generalisation.
3. **Threshold tuning for recall:** pick the decision threshold on the recurred class (currently 0.9545 recall at 0.5) and price the false alarms that come with pushing recall toward 1.0.
4. **Fix the tree overfitting:** constrain depth and add regularisation so Random Forest stops memorising training (1.0000), and re-check whether XGBoost keeps its ROC-AUC edge.
5. **Calibrated probabilities:** add probability calibration and report the Brier score, since the predicted probabilities (mean 0.3204) are already close to the observed rate and could support risk-tiered follow-up.
6. **Rare-category handling:** categories that recur at 100% in this file (M1, T4b, Stage III/IVA/IVB) need larger counts before they can be trusted as rules rather than small-sample artefacts.

## 11. References

- Differentiated thyroid cancer patient dataset — 383 records with clinical features (Age, Gender, Smoking, history, Thyroid Function, Physical Examination, Adenopathy, Pathology, Focality, Risk, T, N, M, Stage, Response) and a recurrence label. (Data provenance; the file used here is shipped locally as `Thyroid_Diff.csv`.)
- Scikit-learn — LogisticRegression, RandomForestClassifier, SVC, StratifiedKFold cross-validation, learning curves, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `28-thyroid-cancer-recurrence-96-github.ipynb` — 31 code cells, all executed with stored outputs (execution counts 1–31, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the local data file.
- **File needed in the same folder:** `Thyroid_Diff.csv` (383 rows, 17 columns). The notebook loads the local file only — no download step and no external data path.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, Seaborn, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, cross-validation folds, the models and the final demo draw, so a rerun gives the same numbers.
- **Split rule (exact):** drop exact duplicate rows first (383 → 364), then a stratified 80/20 split (`random_state=42`): train 291 (86 recurred), test 73 (22 recurred).
- **Expected outputs:** XGBoost test accuracy 0.9452 with ROC-AUC 0.9875 and CV accuracy 0.9414; SVM (RBF) test accuracy 0.9589 with ROC-AUC 0.9697; Logistic Regression and Random Forest tie XGBoost at 0.9452; most-frequent-class baseline 0.6986; final demo 3/3 CORRECT.
- **Stored-output note:** the executed notebook's stored outputs contain a harmless scikit-learn FutureWarning about the SVC `probability` parameter (cells 20–21), kept exactly as executed.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
