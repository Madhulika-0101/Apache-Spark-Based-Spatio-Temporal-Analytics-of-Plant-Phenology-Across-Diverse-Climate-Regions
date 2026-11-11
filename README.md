# Spatio-Temporal Analytics of NEON Plant Phenology — End Semester Project

**Big Data Analytics · Apache Spark-Based Spatio-Temporal Analytics of Plant Phenology Across Diverse Climate Regions**

| | |
|---|---|
| Dataset | NEON *Plant phenology observations*, data product **DP1.10055.001** — https://data.neonscience.org/data-products/DP1.10055.001 |
| Final report | `End_Semester_Project_Report.docx` (54 pages) |

This project takes the raw NEON plant-phenology archive from 19,640 CSV files to a deployed forecasting demo:

1. **Stage 1 – Spark preprocessing & visualisation (Assignment 1).** Clean and join the raw tables with Apache Spark, write partitioned Parquet, draw five Plotly figures.
2. **Stage 2 – Statistical forecasting (LA-2).** Build a validated ten-site subset and a weekly *prevalence* series of the phenophase **"Open flowers"**; compare seasonal-naïve, STL-ARIMA, STL-ARIMA-SF and SARIMA at 1, 4 and 8 weeks.
3. **Stage 3 – ML / DL forecasting.** Compare Ridge, Random Forest, Histogram Gradient Boosting, LSTM, GRU and a 1-D CNN with the statistical models at the 1-week horizon, with a full set of performance and compute metrics.
4. **Stage 4 – Streamlit application.** Serve the six ML/DL models with intervals, a back-test explorer, leaderboard, compute page and data explorer.

**Target definition.** For site *s* and Monday-start week *w*: `prevalence = n_yes / (n_yes + n_no)` pooled over all plants. `missed` / `uncertain` records are not valid. A week with no valid record is **missing (NaN), never 0**.

---

## 1. Pipeline at a glance

```
Raw NEON CSVs (19,640 files, 47 sites)
        │  Stage 1 – Spark: inventory → load → clean → join (fan-out ≈ 58x) → Parquet
        ▼
Partitioned Parquet  year=*/siteID=*   (357,561,994 rows = 6,170,292 distinct observations)
        │  Stage 2 – per partition: de-duplicate on uid, validate → 10-site subset → weekly series
        ▼
weekly_prevalence_open_flowers.csv  (4,882 site-weeks, 38 % unobserved)
        │                                    │
        │ rolling-origin re-fits             │ Stage 3 – causal features; 6 models re-trained
        ▼                                    ▼ at each of 60 origin dates (1 week ahead)
4 statistical models                    3 ML + 3 DL models
        └──────────── same 94 (site, origin) evaluation points ────────────┘
                               │
                leaderboard · metrics · compute · significance tests
                               │
                Stage 4 – artifacts/ → Streamlit app
```

## 2. Results at a glance (one week ahead, 94 common evaluation points)

| Rank (RMSE) | Algorithm | Family | MAE | RMSE | MASE | R² |
|---|---|---|---|---|---|---|
| 1 | Random Forest | ML | 0.0192 | 0.0315 | 0.479 | 0.776 |
| 2 | SARIMA | Statistical | 0.0199 | 0.0323 | **0.420** | 0.765 |
| 3 | Histogram Gradient Boosting | ML | 0.0206 | 0.0335 | 0.510 | 0.747 |
| 4 | GRU | DL | 0.0249 | 0.0349 | 0.655 | 0.725 |
| 5 | Ridge | ML | 0.0235 | 0.0368 | 0.587 | 0.694 |
| 6 | 1-D CNN | DL | 0.0255 | 0.0370 | 0.672 | 0.691 |
| 7 | LSTM | DL | 0.0268 | 0.0378 | 0.701 | 0.678 |
| 8 | STL-ARIMA | Statistical | 0.0261 | 0.0442 | 0.554 | 0.559 |
| 9 | Persistence (reference) | Reference | 0.0250 | 0.0450 | 0.651 | 0.543 |
| 10 | Seasonal-naïve | Statistical | 0.0286 | 0.0501 | 0.583 | 0.434 |
| 11 | STL-ARIMA-SF | Statistical | 0.0298 | 0.0542 | 0.597 | 0.337 |

* The top tier (Random Forest, SARIMA, Gradient Boosting) is **statistically indistinguishable** (paired site-cluster bootstrap); only 11 of 38 ML/DL tests and 8 of 30 statistical tests are significant.
* At 4 and 8 weeks (statistical models only) the seasonal-naïve baseline has the lowest pooled RMSE and no ranking is statistically established.
* Compute (Windows 11, 12 logical CPUs): statistical study **108.2 min** (SARIMA ≈ 39 s per fit, 96.9 % of model compute); ML/DL study **27.5 min** (training time for 60 retrainings: Ridge 0.5 s, Gradient Boosting 35.7 s, Random Forest 52.8 s, CNN 206 s, LSTM 400 s, GRU 734 s). A CUDA GPU was available but the networks ran on the CPU.

Full tables, figures and discussion are in the report.

## 3. Repository layout

Recommended layout. The files were produced in separate steps, so arrange them like this for the relative paths below to work:

```
neon-phenology-forecasting/
│
├── README.md
│
├── End_Semester_Project_Report.docx
│   └── Final report (all 10 algorithms, no code)
│
├── Paper_to_be_referred.pdf
│   └── Reference research paper
│
├── .ipynb_checkpoints/
│   └── Jupyter Notebook autosaved checkpoints
│
├── Preprocessing_and_Visualization/
│   │
│   ├── Assignment_1_Dataset_Details.ipynb
│   ├── Assignment_1_Preprocessing.ipynb
│   ├── Assignment_1_Visualization_Updated.ipynb
│   ├── BL.AI.U4AID24061_Assignment_1.docx
│   ├── Dataset_Description.docx
│   ├── Preprocessing_PDF.pdf
│   ├── Preprocessing_PDF_Updated.pdf
│   │
│   └── .ipynb_checkpoints/
│       └── Assignment_1_Visualization_Updated-checkpoint.ipynb
│
├── Statistical_Algorithms/
│   │
│   ├── Previous_Work/
│   │   ├── 01_kmeans_clustering.py
│   │   ├── 02_logistic_regression.py
│   │   ├── 03_random_forest_classifier.py
│   │   ├── 04_linear_regression.py
│   │   ├── Assignment_2_Architectural_Diagram_And_Algorithms.docx
│   │   ├── KMeans_Clustering.ipynb
│   │   ├── Linear_Regression.ipynb
│   │   ├── Logistic_Regression.ipynb
│   │   ├── Random_Forest_Classifier.ipynb
│   │   └── Visualizations_Algorithms.ipynb
│   │       └── Earlier statistical algorithm implementations
│   │
│   ├── Actual_Statistical/
│   │   │
│   │   └── BDA_LA_2/
│   │       │
│   │       ├── BDA_LA2_Madhulika.ipynb
│   │       │   └── Statistical study (outputs cleared)
│   │       │
│   │       ├── BL.AI.U4AID24061_LA2_Report.docx
│   │       │   └── Statistical-only report
│   │       │
│   │       ├── README.md
│   │       ├── requirements.txt
│   │       │
│   │       ├── build_notebook.py
│   │       │   └── Regenerates the .ipynb from percent-format sources
│   │       │
│   │       ├── make_smoke_test_parquet.py
│   │       │   └── Synthetic data, smoke tests only
│   │       │
│   │       ├── .ipynb_checkpoints/
│   │       │   ├── LA2_STL_ARIMA_vs_SARIMA-checkpoint.ipynb
│   │       │   └── LA2_STL_ARIMA_vs_SARIMA_Updated-checkpoint.ipynb
│   │       │
│   │       └── la2_outputs/
│   │           ├── benchmark_models.csv
│   │           ├── benchmark_models_by_site.csv
│   │           ├── benchmark_stages.csv
│   │           ├── benchmark_summary.csv
│   │           ├── dataset_size_reduction.csv
│   │           ├── diagnostics_error_concentration.csv
│   │           ├── feature_inventory.csv
│   │           ├── forecast_results.csv
│   │           ├── forecast_results.parquet
│   │           ├── mase_scale_by_site.csv
│   │           ├── metrics_by_site_model_horizon.csv
│   │           ├── metrics_common_origins.csv
│   │           ├── metrics_macro_avg_sites_model_horizon.csv
│   │           ├── metrics_pooled_model_horizon.csv
│   │           ├── metrics_reference_benchmarks.csv
│   │           ├── model_failures.csv
│   │           ├── neon_la2_subset_10sites.parquet
│   │           ├── paired_bootstrap_tests.csv
│   │           ├── phenophase_candidates.csv
│   │           ├── phenophase_candidates_by_site.csv
│   │           ├── preprocessing_diagnostics.csv
│   │           ├── preprocessing_log_by_partition.csv
│   │           ├── preprocessing_steps.csv
│   │           ├── run_manifest.json
│   │           ├── selected_model_orders.csv
│   │           ├── sensitivity_fit_warnings.csv
│   │           ├── site_coverage_report.csv
│   │           ├── site_eligibility.csv
│   │           ├── status_mix_by_site.csv
│   │           ├── thin_weeks_by_site.csv
│   │           ├── weekly_counts_all_phenophases.parquet
│   │           ├── weekly_prevalence_open_flowers.csv
│   │           ├── weekly_prevalence_open_flowers.parquet
│   │           │
│   │           └── figures/
│   │               ├── fig01_weekly_prevalence_by_site.png
│   │               ├── fig02_site_coverage.png
│   │               ├── fig03_forecast_vs_actual_h1.png
│   │               ├── fig03_forecast_vs_actual_h4.png
│   │               ├── fig03_forecast_vs_actual_h8.png
│   │               ├── fig04_pooled_metrics_by_horizon.png
│   │               ├── fig05_mase_heatmap_site_model.png
│   │               ├── fig06_interval_coverage_and_width.png
│   │               ├── fig07_computational_benchmarks.png
│   │               └── fig08_paired_bootstrap_mae.png
│   │
│   └── .ipynb_checkpoints/
│       └── Previous statistical algorithm checkpoints
│
└── ML_and_DL/
    │
    ├── app.py
    │   └── Streamlit application
    │
    ├── build_notebook.py
    ├── la2_core.py
    │   └── Shared code: features, 6 models, metrics, compute monitor
    │
    ├── LA2_ML_DL_1week.ipynb
    │   └── ML/DL experiment (outputs cleared)
    │
    ├── LA2_ML_DL_1week_executed.ipynb
    │   └── Executed ML/DL experiment
    │
    ├── nb_ml.py
    │   └── Notebook source (percent format)
    │
    ├── train_final.py
    │   └── Trains the six deployment models
    │
    ├── README_ML_DL.md
    ├── requirements_ml.txt
    │
    ├── .ipynb_checkpoints/
    │   └── LA2_ML_DL_1week-checkpoint.ipynb
    │
    ├── data/
    │   └── weekly_prevalence_open_flowers.csv
    │
    ├── artifacts/
    │   ├── CNN1D.pt
    │   ├── GRU.pt
    │   ├── HistGradientBoosting.joblib
    │   ├── LSTM.pt
    │   ├── RandomForest.joblib
    │   ├── Ridge.joblib
    │   └── meta.json
    │       └── Trained models and metadata
    │
    ├── la2_ml_outputs/
    │   ├── compute_metrics.csv
    │   ├── feature_importance.csv
    │   ├── inference_benchmark.csv
    │   ├── leaderboard_all_models.csv
    │   ├── leakage_test.csv
    │   ├── metrics_by_site.csv
    │   ├── ml_dl_predictions.csv
    │   ├── ml_dl_training_log.csv
    │   ├── paired_bootstrap_ml_dl.csv
    │   ├── run_manifest_ml_dl.json
    │   ├── training_scalability.csv
    │   │
    │   └── figures/
    │       ├── ml01_leaderboard.png
    │       ├── ml02_actual_vs_predicted.png
    │       ├── ml03_site_forecasts.png
    │       ├── ml04_compute_metrics.png
    │       ├── ml05_scalability.png
    │       ├── ml06_importance_and_loss.png
    │       └── ml07_interval_coverage.png
    │
    └── __pycache__/
        └── la2_core.cpython-312.pyc
```

> **Stage 1 note.** The Spark notebook of Assignment 1 is not among the files generated for stages 2–4. Those stages only need its **output**: the partitioned Parquet folder and, optionally, `neon_site_metadata.csv`.

## 4. Requirements

* **Python 3.12** (tested with 3.12.10; Windows 11 and Linux).
* **Stage 1 only:** Java and PySpark (Spark 3.5.x was used) plus Plotly for the figures.
* **Stages 2–4 (no Spark or Java needed):**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install pandas numpy pyarrow statsmodels scipy matplotlib psutil requests \
            scikit-learn joblib torch plotly "streamlit>=1.50" jupyter nbformat
```

  or use `2_la2_statistical/requirements.txt` (stage 2) and `3_la2_ml_dl/requirements_ml.txt` (stages 3–4).

* PyTorch from PyPI is CPU-only on Windows and macOS (small download). On Linux the default wheel pulls several GB of CUDA libraries — install a CPU build if disk space is limited. Without PyTorch the three ML models and the app still work and the DL models are skipped or hidden.
* Library versions used for the reported results: pandas 2.2.3, NumPy 2.5.4, PyArrow 20.0.0, statsmodels 0.15.0, scikit-learn 1.9.1, PyTorch 2.14.1, Streamlit ≥ 1.50.

## 5. How to run

### Stage 1 – Spark preprocessing (Assignment 1)
Run the Assignment 1 notebook to produce the Parquet folder (default used by stage 2: `C:\Users\madhu\Downloads\NEON_phenology_analytical`, layout `year=YYYY/siteID=XXXX/part-*.parquet`) and the site-metadata lookup `neon_site_metadata.csv`. If the CSV is missing, stage 2 downloads the site metadata from the NEON API (`https://data.neonscience.org/api/v0/sites`).

### Stage 2 – statistical study (≈ 108 min on the authors' laptop)
```powershell
cd 2_la2_statistical
$env:NEON_PARQUET_DIR = "C:\path\to\NEON_phenology_analytical"
$env:NEON_SITE_METADATA_CSV = "C:\path\to\neon_site_metadata.csv"   # optional
jupyter nbconvert --to notebook --execute LA2_STL_ARIMA_vs_SARIMA.ipynb --output LA2_executed.ipynb --ExecutePreprocessor.timeout=-1
```
* Dry run first with `LA2_QUICK=1` (coarse origins, fewer candidate models).
* To force another phenophase set `PHENOPHASE_OVERRIDE = "Leaves"` in the configuration cell (a near-tie warning is printed when the automatic choice is ambiguous).
* Main outputs in `la2_outputs/`: `weekly_prevalence_open_flowers.csv/.parquet`, `neon_la2_subset_10sites.parquet`, `forecast_results.csv`, `metrics_*.csv`, `paired_bootstrap_tests.csv`, `benchmark_*.csv`, `dataset_size_reduction.csv`, `feature_inventory.csv`, `site_*.csv`, `figures/`.

### Stage 3 – ML / DL experiment (≈ 27 min on the authors' laptop)
```powershell
cd 3_la2_ml_dl
$env:LA2_WEEKLY_CSV    = "..\2_la2_statistical\la2_outputs\weekly_prevalence_open_flowers.csv"   # required
$env:LA2_STUDY_RESULTS = "..\2_la2_statistical\la2_outputs\forecast_results.csv"                 # optional: adds the statistical models to the leaderboard
$env:LA2_STUDY_BENCH   = "..\2_la2_statistical\la2_outputs\benchmark_models.csv"                 # optional
jupyter nbconvert --to notebook --execute LA2_ML_DL_1week.ipynb --output LA2_ML_DL_1week_executed.ipynb --ExecutePreprocessor.timeout=-1
```
* If you copy the stage-2 outputs into `3_la2_ml_dl/la2_outputs/`, no environment variables are needed.
* The notebook verifies that its 94 evaluation points equal those of the statistical study, runs a feature-leakage test, trains and evaluates all models, writes `la2_ml_outputs/`, **and trains the six deployment models into `artifacts/`** (section 10). Wait for the last cell to finish; the app needs `artifacts/meta.json`.
* `LA2_QUICK=1` shortens the deep-learning training and the bootstrap.

### Stage 4 – Streamlit app
```bash
cd 3_la2_ml_dl
streamlit run app.py
```
If `artifacts/` is missing or stale, retrain without re-running the notebook:
```bash
python train_final.py --weekly data/weekly_prevalence_open_flowers.csv --backtest la2_ml_outputs/ml_dl_predictions.csv --epochs 40
```
Tabs: **Forecast** (week after each site's last observation, intervals, ensemble, what-if override), **Back-test**, **Leaderboard**, **Compute & scalability**, **Data**, **About**. All charts render on a white background; undefined metric values show as `n/a`.

### Rebuilding the notebooks from source (optional)
```bash
python build_notebook.py LA2_ML_DL_1week.ipynb nb_ml.py     # ML/DL notebook (run inside 3_la2_ml_dl)
```
The statistical notebook is built the same way by `2_la2_statistical/tools/build_notebook.py` from its percent-format source parts.

## 6. Configuration (environment variables)

| Variable | Used by | Default | Meaning |
|---|---|---|---|
| `NEON_PARQUET_DIR` | stage 2 | `C:\Users\madhu\Downloads\NEON_phenology_analytical` | Hive-partitioned Parquet folder |
| `NEON_SITE_METADATA_CSV` | stage 2 | `C:\Users\madhu\Downloads\neon_site_metadata.csv` | site name / coordinates / domain |
| `LA2_OUT_DIR` | stage 2 | `la2_outputs` | output folder |
| `LA2_WEEKLY_CSV` | stage 3 | `la2_outputs/weekly_prevalence_open_flowers.csv` | weekly dataset from stage 2 |
| `LA2_STUDY_RESULTS` | stage 3 | `la2_outputs/forecast_results.csv` | statistical forecasts (optional) |
| `LA2_STUDY_BENCH` | stage 3 | `la2_outputs/benchmark_models.csv` | statistical compute times (optional) |
| `LA2_ML_OUT_DIR` | stage 3 | `la2_ml_outputs` | ML/DL output folder |
| `LA2_ARTIFACT_DIR` | stage 3 | `artifacts` | saved deployment models |
| `LA2_APP_DATA_DIR` | stage 3 | `data` | folder where the weekly CSV is copied for the app |
| `LA2_QUICK` | stages 2 and 3 | `0` | `1` = fast dry-run settings |

Key settings. Statistical notebook (configuration cell): the ten sites, horizons `[1, 4, 8]`, seasonal period 52, evaluation window 104 weeks, origin step 8 weeks, candidate orders, `SARIMA_ENFORCE_STATIONARITY = True`, `MIN_VALID_OBS_PER_WEEK = 1`. ML/DL (`la2_core.py` and notebook): look-back 26 weeks, 8 lags, DL epochs 40 (first training) / 12 (fine-tuning), seed 42.

## 7. Method summary

* **De-duplication first.** The Spark join multiplies every observation about 58× (357.6 M rows against 6.17 M observations). All later stages de-duplicate on `uid`, partition by partition, so memory is bounded by the largest site-year (about 1.9 M raw rows).
* **Statistical models** (per site, rolling origin with expanding window, 111 fits each): seasonal-naïve; STL-ARIMA; STL-ARIMA-SF (seasonal-profile gap filling); SARIMA(p,0,q)(0,1,1)₅₂ with enforced stationarity. Orders are chosen once per site by AIC on the first training window.
* **ML/DL models** (global across sites, re-trained at each of 60 origin dates using only data available at that date): Ridge (α = 3), Random Forest (300 trees), Histogram Gradient Boosting (300 iterations); LSTM, GRU and 1-D CNN (about 6.5–8.4 k parameters, warm-started fine-tuning). 18 causal tabular features plus a site indicator; the DL models also get a 26-week sequence and a site embedding.
* **No leakage.** The evaluation window is the last 104 weeks of each site; features use only past weeks (verified by a truncation test on 30 site/cut-point combinations); gap filling and phenophase selection use only the training or selection window.
* **Metrics.** MAE, MSE, RMSE, MedAE, MaxAE, MASE, bias, predictive R², WAPE, sMAPE, Pearson / Spearman correlation, direction accuracy, peak-week precision / recall / F1, skill vs seasonal-naïve and vs always-zero, interval coverage / width / Winkler score, paired site-cluster bootstrap. **Compute:** wall and CPU time, peak RSS, training and inference time, latency and throughput vs batch size, parameters, model size, multiply-accumulates, training-time scalability, dataset-size reduction.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError: Parquet folder not found` | Set `NEON_PARQUET_DIR`; the folder must contain `year=*/siteID=*` sub-folders. |
| Windows paths with backslashes | Use PowerShell `$env:VAR = "C:\path"` or raw strings; avoid trailing backslashes. |
| Statistical notebook runs for hours | Expected (SARIMA with period 52 ≈ 39 s per fit). Use `LA2_QUICK=1` first. |
| App says trained models were not found | `artifacts/meta.json` is missing: finish section 10 of the ML/DL notebook or run `train_final.py`. |
| App shows `n/a` | Metric undefined by design (R² needs ≥ 10 points; direction accuracy is undefined for persistence; parameter counts for DL only). Captions in the app explain each case. |
| Interval lower bound is 0 | The interval is clipped at 0 because prevalence cannot be negative; widths are fixed back-test radii. |
| `ModuleNotFoundError: torch` | Install PyTorch, or continue without it (ML models only). |
| DL training is slow and uses many CPU threads | The networks are tiny and run on the CPU (GPU not used). Limiting threads with `torch.set_num_threads(2–4)` may help (untested). |
| Random Forest single prediction ≈ 120 ms | Thread-pool overhead (`n_jobs=-1`); the current `la2_core.py` sets `n_jobs=1` when loading the deployment models. |
| NumPy "generic unit for timedelta" DeprecationWarning | Harmless; comes from the pandas 2.2.3 + NumPy 2.5.4 combination. |
| Streamlit `width="stretch"` error | Upgrade Streamlit: `pip install -U "streamlit>=1.50"`. |
| A requested site is skipped | It is absent from the Parquet folder; the pipeline reports it in the site-coverage table and continues. |

## 9. Limitations

* One phenophase ("Open flowers"), chosen through a near-tie with "Leaves"; about two evaluation seasons per site; 94 one-week points and 11 peak weeks; BONA, NIWO and UNDE have fewer than 10 points per horizon.
* The ML/DL models were evaluated at **one week only**, with one seed and fixed (untuned) hyper-parameters; their conformal intervals exist for 74 of the 94 points.
* Compute numbers come from one machine; the statistical and ML/DL workloads are not strictly comparable; projections to all 47 sites are extrapolations.
* The app's "next week" forecast is a live forecast from models trained on all data up to 2024-12-30, not a back-test (use the Back-test tab for honest accuracy).
* Data generated by `tools/make_smoke_test_parquet.py` is **synthetic**; never report results obtained from it.

## 10. Data source, citation and acknowledgements

Data: National Ecological Observatory Network (NEON), *Plant phenology observations* (DP1.10055.001). Please follow NEON's data-usage and citation policy (https://www.neonscience.org/data-samples/data-policies-citation) when reusing the data or results. Libraries: Apache Spark, pandas, NumPy, PyArrow, statsmodels, SciPy, scikit-learn, PyTorch, Matplotlib, Plotly, Streamlit, psutil, Jupyter. Literature references are listed in the report.
