# XGBoost Thyroid Cancer Recurrence Prediction
An ML notebook, with a full 30-cell EDA, model training and validation.
Training and results are identical to the checked baseline (same models, same split, same seed where the baseline sets one). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
- **Dataset:** Thyroid_Diff.csv — 383 rows, target `Recurred`
- **Notebook:** `thyroid-cancer-recurrence-96.ipynb` (54 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=73)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | **0.9726** | 0.9675 | 0.9675 | 0.9675 | 0.9804 |
## Graphs
![eda05 target balance](outputs/figures/eda05_target_balance.png)
![eda25 feature target corr](outputs/figures/eda25_feature_target_corr.png)
![confusion matrix](outputs/figures/confusion_matrix.png)
![feature importance](outputs/figures/feature_importance.png)
![roc curve](outputs/figures/roc_curve.png)
![learning curve xgb](outputs/figures/learning_curve_xgb.png)
## What's inside
- `thyroid-cancer-recurrence-96.ipynb` — clean notebook: 54 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), training and validation
- `data/Thyroid_Diff.csv` — dataset (383 rows)
- `outputs/figures/` — 27 PNG charts
- `outputs/tables/` — 24 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 28-thyroid-cancer-recurrence-96
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
thyroid-cancer-recurrence-96.ipynb \
--output thyroid-cancer-recurrence-96.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
