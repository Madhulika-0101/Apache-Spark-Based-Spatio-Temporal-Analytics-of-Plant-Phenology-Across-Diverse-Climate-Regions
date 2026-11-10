# LA-2 extension — ML & DL one-week-ahead forecasts of weekly "Open flowers" prevalence + Streamlit app

| File | Purpose |
|---|---|
| `la2_core.py` | shared code: causal features, 3 ML models, 3 DL models (PyTorch), metrics, conformal intervals, compute monitor, deployment helpers |
| `LA2_ML_DL_1week.ipynb` | the experiment (10 sections, outputs cleared). Writes `la2_ml_outputs/`, `artifacts/`, `data/` |
| `train_final.py` | re-trains the six deployment models on all data (CLI alternative to notebook section 10) |
| `app.py` | Streamlit demo (forecast, back-test explorer, leaderboard, compute & scalability, data, about) |
| `build_notebook.py`, `nb_ml.py` | regenerate the `.ipynb` from the percent-format source |

## Models (all forecast `prevalence[t+1]`, one week ahead)
* **ML:** Ridge regression, Random Forest, Histogram Gradient Boosting (scikit-learn) on 18 engineered features + site one-hot.
* **DL:** LSTM, GRU, 1-D CNN (PyTorch) on the last 26 weeks (value, observed-flag, sin/cos week) + static features + site embedding; sigmoid output.

## Protocol
Same 94 (site, origin) points as the statistical LA-2 study (last 104 weeks, one origin every 8 weeks, target observed). At each of the 60 origin dates every model is trained only on rows whose target week is not later than that date (all sites pooled). Features are strictly causal (verified by a leakage test in section 3). ML intervals are online split-conformal.

## Run
```bash
pip install -r requirements_ml.txt
# put the weekly file produced by the statistical notebook here (optional files give the statistical comparison):
#   la2_outputs/weekly_prevalence_open_flowers.csv   (required)
#   la2_outputs/forecast_results.csv, la2_outputs/benchmark_models.csv   (optional)
jupyter nbconvert --to notebook --execute LA2_ML_DL_1week.ipynb --output LA2_ML_DL_1week_executed.ipynb --ExecutePreprocessor.timeout=-1
streamlit run app.py
```
Environment variables (all optional): `LA2_WEEKLY_CSV`, `LA2_STUDY_RESULTS`, `LA2_STUDY_BENCH`, `LA2_ML_OUT_DIR`, `LA2_ARTIFACT_DIR`, `LA2_APP_DATA_DIR`, `LA2_QUICK=1` (fewer DL epochs, fewer bootstrap repetitions).
Windows PowerShell: `$env:LA2_WEEKLY_CSV="C:\path\weekly_prevalence_open_flowers.csv"`.

If PyTorch is missing the three ML models still run and the app hides the DL models.

## Outputs (`la2_ml_outputs/`)
`ml_dl_predictions.csv` (every forecast + conformal intervals), `leaderboard_all_models.csv`, `metrics_by_site.csv`, `paired_bootstrap_ml_dl.csv`, `compute_metrics.csv`, `inference_benchmark.csv`, `training_scalability.csv`, `feature_importance.csv`, `ml_dl_training_log.csv`, `leakage_test.csv`, `run_manifest_ml_dl.json`, `figures/ml0*.png`.

## Metrics
Performance: MAE, MSE, RMSE, MASE, bias, predictive R², median/max absolute error, WAPE, sMAPE, Pearson r, Spearman ρ, direction accuracy, peak-week precision/recall/F1, skill vs seasonal-naïve and vs always-zero, interval coverage/width/Winkler score, paired bootstrap tests.
Compute: wall and CPU time per model, number of trainings and samples, training time per 1k samples, prediction time and latency (p50/p95), throughput vs batch size, peak RSS, parameters, serialised model size, approximate MACs per prediction, training-time scalability vs sample count, whole-run time and OS peak memory.
