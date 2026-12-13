# Predicting Top 14 injuries from match sheets

Advanced Machine Learning project (DSBA, CentraleSupélec & ESSEC).

**Research question:** using only public appearance data, can we rank Top 14 players by their risk of being out injured after their next match, better than a seasonal baseline, and which kinds of information carry that signal?

The full write-up is in [`report/main.pdf`](report/main.pdf).

## Pipeline

Run the notebooks in this order. Each one reads the CSV files written by the previous steps.

| Notebook | Role | Inputs | Outputs |
|---|---|---|---|
| `00_rugbypy_exploration.ipynb` | First test of the `rugbypy` package. Abandoned: coverage starts in 2022 only | `rugbypy` API | none |
| `01_data_collection.ipynb` | Scraping of all.rugby player pages, cleaning, biometrics, gold dataset | all.rugby | `top14_matches_processed.csv`, `top14_gold_players.csv` |
| `02a_features_v1.ipynb` | First target (gap of 28+ days) and first feature set | processed matches, gold players | `top14_ml_features.csv` |
| `02b_training_v1.ipynb` | First benchmark (XGBoost, LightGBM, CatBoost, RF, SVM) on the v1 target | `top14_ml_features.csv` | none |
| `03_target_v2.ipynb` | Target v2: club matches missed, reliability filters, strict variant, manual validation sample | processed matches, v1 features (for comparison) | `top14_target_v2.csv`, `label_validation_sample.csv` |
| `04_features_v2.ipynb` | Features on daily series (load, history, biometrics, calendar, context) | `top14_target_v2.csv`, gold players | `top14_ml_features_v2.csv`, `feature_groups_v2.json` |
| `05_evaluation.ipynb` | Rolling-origin evaluation, baselines, ablations, bootstrap, GroupKFold, calibration, SHAP | `top14_ml_features_v2.csv` | none |

Steps 02a and 02b are the first version of the project. They are kept because the report compares v1 and v2: the v1 target mostly captured the off-season and international windows, and its models were close to a month-of-year baseline.

## Other files

- `app.py`: Streamlit dashboard on the v2 model (`streamlit run app.py`). It shows a post-match risk for the 2025/26 season, ranked against the season, with SHAP contributions.
- `report/`: LaTeX source, figures and PDF. `report/figs.py` regenerates the figures from `CSV/top14_ml_features_v2.csv`.
- `CSV/label_validation_sample.csv`: 100 sampled positives, 40 checked manually against press reports.

## Main results (v2 target, seasons 2019/20 to 2025/26)

| Model | PR-AUC | Lift | ROC-AUC |
|---|---|---|---|
| Prevalence | 0.103 | 1.03 | 0.51 |
| Calendar baseline | 0.115 | 1.15 | 0.54 |
| XGBoost, load only | 0.141 | 1.41 | 0.59 |
| XGBoost, history only | 0.162 | 1.62 | 0.61 |
| Logistic regression, all features | 0.169 | 1.68 | 0.63 |
| XGBoost, all features | 0.169 | 1.68 | 0.62 |

## Requirements

Python 3.10+, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `requests`, `beautifulsoup4`, `lxml`, `tqdm`, `streamlit`, `plotly`. The v1 benchmark also uses `lightgbm`, `catboost` and `shap`.
