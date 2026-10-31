# LA-2 — STL-ARIMA vs SARIMA on NEON Plant Phenology (DP1.10055.001)

`LA2_STL_ARIMA_vs_SARIMA.ipynb` reuses the Parquet dataset written at the end of Assignment 1
(`NEON_phenology_analytical`, Hive-partitioned `year=*/siteID=*`) and forecasts weekly phenophase prevalence
at 10 sites (HARV, UNDE, GRSM, KONZ, CPER, CLBJ, NIWO, ONAQ, SOAP, BONA) with STL-ARIMA, SARIMA and a seasonal-naive baseline.

The notebook is shipped **without outputs**: every table and figure appears only after you run it on your Parquet files.

## 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
No Spark / Java / Hadoop is needed — this notebook reads the Parquet files with PyArrow.

## 2. Point the notebook at your data
Defaults are the LA-1 paths (`C:\Users\madhu\Downloads\NEON_phenology_analytical`, `...\neon_site_metadata.csv`).
Override without editing the notebook:
```bash
# Windows PowerShell
$env:NEON_PARQUET_DIR = "D:\data\NEON_phenology_analytical"
$env:NEON_SITE_METADATA_CSV = "D:\data\neon_site_metadata.csv"   # optional; falls back to the NEON API
$env:LA2_OUT_DIR = "la2_outputs"                                  # optional
# macOS/Linux:  export NEON_PARQUET_DIR=/data/NEON_phenology_analytical
```
The folder must contain `year=YYYY/siteID=XXXX/part-*.parquet`.

## 3. Run
```bash
jupyter lab LA2_STL_ARIMA_vs_SARIMA.ipynb        # Run > Run All Cells
# or headless:
jupyter nbconvert --to notebook --execute LA2_STL_ARIMA_vs_SARIMA.ipynb --output LA2_executed.ipynb --ExecutePreprocessor.timeout=-1
```
* Dry run first (coarse origins, fewer candidate models): set `LA2_QUICK=1`.
* Expect the SARIMA step (period 52) to dominate runtime; the first full run reports real timings in `benchmark_*.csv`.
* To force a phenophase, set `PHENOPHASE_OVERRIDE = "Leaves"` (or another name listed in `phenophase_candidates.csv`) in the config cell.

## 4. Outputs (`la2_outputs/`)
| File | Content |
|---|---|
| `feature_inventory.csv` | every feature: actual dtype, description, source, role, missing stats, transformations |
| `neon_la2_subset_10sites.parquet` | validated, de-duplicated observation-level subset |
| `preprocessing_steps.csv`, `preprocessing_diagnostics.csv`, `preprocessing_log_by_partition.csv`, `status_mix_by_site.csv` | audit trail of every cleaning step |
| `site_coverage_report.csv`, `site_eligibility.csv` | site validation and modelling eligibility (with reasons) |
| `phenophase_candidates*.csv` | coverage ranking used to pick the phenophase |
| `weekly_counts_all_phenophases.parquet`, `weekly_prevalence_<phenophase>.csv/.parquet` | weekly datasets |
| `forecast_results.csv/.parquet` | every forecast: site, origin, horizon, actual, point forecast, 80/95 % PI, MASE scale |
| `selected_model_orders.csv`, `model_failures.csv` | AIC-selected orders, failed fits |
| `metrics_by_site_model_horizon.csv`, `metrics_pooled_model_horizon.csv`, `metrics_macro_avg_sites_model_horizon.csv` | MAE, MSE, RMSE, MASE, bias, R², PI coverage / width / interval score |
| `benchmark_stages.csv`, `benchmark_models.csv`, `benchmark_models_by_site.csv`, `benchmark_summary.csv`, `dataset_size_reduction.csv` | time, peak memory, size reduction |
| `figures/*.png` | 7 figure families |
| `run_manifest.json` | config, environment, outputs |

## 5. Smoke test (optional)
`tools/make_smoke_test_parquet.py` writes a **synthetic** dataset with the same layout/schema so you can confirm the environment works.
It produces no scientific result — never report outputs from a run that points at it.
`tools/build_notebook.py` regenerates the `.ipynb` from the percent-format sources.
