# XGBoost Thyroid Cancer Recurrence Prediction
## Complete Report
**Notebook:** `thyroid-cancer-recurrence-96.ipynb` (54 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used where the pipeline sets one:** 42
**What changed in this build:** training and results are identical to the checked baseline — same models, same split, same seed where the baseline sets one. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. The notebook is code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line.
**Changes made for this environment:**
- The data file is read from the local data/ folder.
- The Cramér’s V helper functions are defined once before the EDA cells and reused by the later heatmap cell.
- The categorical countplot grid is drawn at 16x28 inches instead of 20x80, same content.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Thyroid_Diff.csv (383 rows, 17 columns) |
| Models | XGBoost (XGBClassifier, defaults, seed 42) with label-encoded categorical features |
| Train / test split | 80/20 stratified split, seed 42 |
| Target | `Recurred` — Recurred: No = cancer did not come back (275, 71.8%), Yes = recurred (108, 28.2%) |

What the code does: LabelEncoder on all 15 categorical features plus the target; 80/20 stratified train/test split (seed 42); XGBoost with default settings.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Rows | **383** |
| Columns | **17** |
| Target | `Recurred` — Recurred: No = cancer did not come back (275, 71.8%), Yes = recurred (108, 28.2%) |
| Duplicated rows | 19 |
| Literal missing values (NaN) | **0 in total** |
| Local copy in this repo | `data/Thyroid_Diff.csv` |

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Age | 41.25 | 15.3144 | 15.0 | 38.0 | 82.0 |
| Risk_enc | 0.456 | 0.652 | 0.0 | 0.0 | 2.0 |
| Stage_enc | 0.2143 | 0.6283 | 0.0 | 0.0 | 4.0 |
| Pathology_enc | 1.0632 | 0.6461 | 0.0 | 1.0 | 3.0 |

---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | Key finding |
|---|---|---|
| 1 | Dataset shape, columns and data types | 383 rows x 17 columns; all column types listed in outputs/tables/dtypes.csv |
| 2 | First 10 rows | First 10 records of the file. |
| 3 | Last 10 rows | Last 10 records of the file. |
| 4 | Descriptive statistics | Descriptive statistics for the numeric columns. e.g. Age: mean 41.25, min 15.0, max 82.0 |
| 5 | Target balance | Target balance: No: 256 (70.33%); Yes: 108 (29.67%) |
| 6 | Missing values | Literal missing values: 0 in total across all columns. |
| 7 | Duplicates and unique values | Duplicated rows: 19. |
| 8 | Histograms of all features | Histograms of the 1 numeric features. |
| 9 | Boxplots and outliers (IQR rule) | Boxplots and IQR outlier counts. most outliers in Age (0, 0.0%) |
| 10 | Correlation matrix (numbers) | Correlation matrix of the numeric features. strongest pair M / Stage (r = 0.75) |
| 11 | Correlation heatmap | Correlation heatmap of the same matrix. |
| 12 | Feature distribution by target (1) | Distribution of Age by Recurred. |
| 13 | Feature distribution by target (2) | Distribution of Risk_enc by Recurred. |
| 14 | Feature distribution by target (3) | Distribution of Stage_enc by Recurred. |
| 15 | Scatter plot by target (1) | Scatter: Age vs Risk_enc, coloured by Recurred. |
| 16 | Scatter plot by target (2) | Scatter: Stage_enc vs Pathology_enc, coloured by Recurred. |
| 17 | Boxplot by target (1) | Boxplot: Age by Recurred. |
| 18 | Boxplot by target (2) | Boxplot: Risk_enc by Recurred. |
| 19 | Group means by target | Group means by Recurred. highest recurrence rate: Adenopathy = Extensive (1.0, n=7) |
| 20 | Pair relationships | Pair plot of Age, Risk_enc, Stage_enc, Pathology_enc, coloured by Recurred. |
| 21 | Crosstab by target (1) | Crosstab of Risk vs Recurred (row percentages) with a stacked bar chart. |
| 22 | Crosstab by target (2) | Crosstab of Stage vs Recurred (row percentages) with a stacked bar chart. |
| 23 | Grouped boxplots by target | Boxplots of Age by Recurred. |
| 24 | Crosstab by target (3) | Crosstab of Response vs Recurred (row percentages) with a stacked bar chart. |
| 25 | Feature-target association, ranked | Ranked correlation of each feature with Recurred. Strongest: Response +0.897, Risk +0.732, Adenopathy +0.633 |
| 26 | Banded rates (1) | Target rate by Age band. highest rate in band >60 (0.6154, n=52) |
| 27 | Banded rates (2) | Target rate by Age band. highest rate in band >70 (0.7368, n=19) |
| 28 | Banded rates (3) | Target rate by Age band. highest rate in band >65 (0.6364, n=33) |
| 29 | Banded rates (4) | Target rate by Age band. highest rate in band >80 (0.6667, n=3) |
| 30 | Rates by group | Target rate by Risk. highest rate: High (1.0, n=32) |
---
## 4. Models
| Step | Settings |
|---|---|
| Model(s) | XGBoost (XGBClassifier, defaults, seed 42) with label-encoded categorical features |
| Train / test split | 80/20 stratified split, seed 42 |
| Preprocessing | See Section 1 pipeline |
---
## 5. Results
All numbers below are what this project measured by running the code (test set n=73). The notebook title carries a 96% figure. This run measured **0.9726 (71/73)** for the best model.
The majority-class test accuracy is 0.6986, so the model beats guessing the majority class.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | Test n |
|---|---|---|---|---|---|---|
| XGBoost | **0.9726** | 0.9675 | 0.9675 | 0.9675 | 0.9804 | 73 |

Full table: `outputs/tables/model_comparison.csv`.

Per-class results for XGBoost (test set, n=73):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 0.9804 | 0.9804 | 0.9804 | 51.0 |
| 1 | 0.9545 | 0.9545 | 0.9545 | 22.0 |

Full table: `outputs/tables/classification_report.csv`.
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Full table: `outputs/tables/cv_table.csv`. Fold scores: 0.9831, 0.9655, 0.9138, 0.9138, 0.9483. **Mean 0.9449, std 0.0277.**

### 6.2 Confusion matrix (test set, n=73; rows = true, columns = predicted)
| | Predicted 0 | Predicted 1 |
|---|---|---|
| **True 0** | **50** | 1 |
| **True 1** | 1 | **21** |
Chart: `outputs/figures/confusion_matrix.png`.

### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| XGBoost | **0.9804** |
Chart: `outputs/figures/roc_curve.png`.

### 6.4 Feature importance
Full table: `outputs/tables/feature_importance.csv`. Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | Stage | 0.5645 |
| 2 | Response | 0.2689 |
| 3 | Risk | 0.0855 |
| 4 | Adenopathy | 0.0152 |
| 5 | Age | 0.0149 |
| 6 | Gender | 0.0142 |
| 7 | N | 0.011 |
| 8 | T | 0.0093 |
| 9 | Physical Examination | 0.0082 |
| 10 | Pathology | 0.0052 |

### 6.5 Learning curve
Full table: `outputs/tables/learning_curve.csv`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 19 | 1.0000 | 0.9088 |
| 63 | 0.9879 | 0.9323 |
| 106 | 0.9966 | 0.9299 |
| 150 | 1.0000 | 0.9455 |
| 194 | 1.0000 | 0.9253 |

---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (27 files)
| File | Content |
|---|---|
| `confusion_matrix.png` | Confusion matrix (test set) |
| `eda05_target_balance.png` | Target balance chart |
| `eda06_missing.png` | Missing values per column |
| `eda08_histograms.png` | Histograms of numeric features |
| `eda09_boxplots.png` | Boxplots and outliers |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_age_by_target.png` | Feature distribution by target |
| `eda13_risk_enc_by_target.png` | Feature distribution by target |
| `eda14_stage_enc_by_target.png` | Feature distribution by target / scatter |
| `eda15_age_vs_risk_enc.png` | Scatter plot by target / top words |
| `eda16_stage_enc_vs_pathology_enc.png` | Scatter plot by target |
| `eda17_age_box_by_target.png` | Boxplot by target |
| `eda18_risk_enc_box_by_target.png` | Boxplot by target |
| `eda20_pairplot.png` | Pair plot / density plot |
| `eda21_risk_by_target.png` | Crosstab chart by target |
| `eda22_stage_by_target.png` | Crosstab chart by target |
| `eda23_group_boxplots.png` | Grouped boxplots by target |
| `eda24_response_by_target.png` | Crosstab / band chart by target |
| `eda25_feature_target_corr.png` | Ranked feature-target association |
| `eda26_age_bands.png` | Target rate by band |
| `eda27_age_bands.png` | Target rate by band |
| `eda28_age_bands.png` | Target rate by band |
| `eda29_age_bands.png` | Target rate by band |
| `eda30_rates_by_target.png` | Target rate by group |
| `feature_importance.png` | Feature importance (top 20) |
| `learning_curve_xgb.png` | Learning curve |
| `roc_curve.png` | ROC curve |
### Tables — `outputs/tables/` (24 files)
| File | Content |
|---|---|
| `classification_report.csv` | Precision, recall, F1 per class |
| `correlation_matrix.csv` | Feature correlation / association matrix |
| `cv_table.csv` | Cross-validation accuracy per fold |
| `dataset_summary.csv` | Descriptive statistics |
| `dtypes.csv` | Column names, types, non-null counts, unique counts |
| `duplicates_unique.csv` | Unique values per column |
| `eda21_risk_by_target.csv` | Crosstab by target (row percentages) |
| `eda22_stage_by_target.csv` | Crosstab by target (row percentages) |
| `eda24_response_by_target.csv` | Crosstab / band table by target |
| `eda25_feature_target_corr.csv` | Ranked feature-target association |
| `eda26_age_bands.csv` | Counts and target rate by band |
| `eda27_age_bands.csv` | Counts and target rate by band |
| `eda28_age_bands.csv` | Counts and target rate by band |
| `eda29_age_bands.csv` | Counts and target rate by band |
| `eda30_rates_by_target.csv` | Target rate by group |
| `feature_importance.csv` | Feature importance (or top TF-IDF terms) |
| `group_means_by_target.csv` | Group means (or rates) by target |
| `head.csv` | First 10 rows |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `missing_zero_counts.csv` | Missing values and zero counts per column |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC per model |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `tail.csv` | Last 10 rows |
| `target_distribution.csv` | Target counts and percentages |
### Other files in this folder
| File | Content |
|---|---|
| `thyroid-cancer-recurrence-96.ipynb` | **The notebook** — 54 code cells, 0 markdown cells, executed, no errors |
| `data/Thyroid_Diff.csv` | The dataset (383 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
| `outputs/models/run_summary.txt` | One-page run summary |
---
## 8. Limitations
1. Single-centre data: 383 patients from one published thyroid dataset; results do not generalise to other hospitals or populations without external validation.
2. Small test set (n=73): one patient changing sides moves accuracy by about 1.4 points.
3. The target is imbalanced (108 recurred vs 275 not recurred); accuracy alone hides per-class behaviour, so the per-class table in Section 5 matters.
4. No calibration, no threshold tuning, no external test set.
5. Not a medical device. This is a learning notebook and must not be used to diagnose or to make treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 28-thyroid-cancer-recurrence-96
# 2. Use the project Python environment
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
thyroid-cancer-recurrence-96.ipynb \
--output thyroid-cancer-recurrence-96.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads `data/Thyroid_Diff.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`.
