# %% [markdown]
# # LA-2 (extension) — Machine-Learning and Deep-Learning forecasts of weekly "Open flowers" prevalence (1 week ahead)
#
# **Task.** Forecast the **weekly prevalence of the phenophase "Open flowers"** one week ahead at 10 NEON sites, with
# **3 machine-learning** models (Ridge regression, Random Forest, Histogram Gradient Boosting) and **3 deep-learning** models
# (LSTM, GRU, 1-D CNN), and compare them with the statistical models of the LA-2 study (seasonal-naïve, STL-ARIMA, STL-ARIMA-SF, SARIMA).
#
# **Input.** `weekly_prevalence_open_flowers.csv`, the weekly dataset exported by the LA-2 statistical notebook (prevalence =
# valid "yes" / valid "yes"+"no" records; weeks without valid observations are `NaN`, never 0).
#
# **Protocol (identical to the statistical study → results are directly comparable).**
# * Evaluation points = the same (site, origin) pairs: last 104 weeks of every site, one origin every 8 weeks, scored only if the target week was observed.
# * At every origin date every model is **re-trained using only data available at that date** (rows whose target week ≤ origin date, all sites pooled).
# * Features of row *i* use only weeks ≤ *i* (last-observation-carried-forward for gaps) – verified by a leakage test in section 3.
# * Prediction intervals for ML/DL models: **online split-conformal** (radius = quantile of the model's own errors that were already known at the origin).
#
# | Section | Content |
# |---|---|
# | 1 | Configuration |
# | 2 | Load and validate the weekly data |
# | 3 | Causal features + leakage test |
# | 4 | Evaluation points |
# | 5 | Train / predict all models (compute monitored) |
# | 6 | Performance metrics and leaderboard (ML, DL, statistical) |
# | 7 | Significance tests |
# | 8 | Compute metrics: time, memory, size, latency, scalability |
# | 9 | Figures |
# | 10 | Deployment artifacts for the Streamlit app + manifest |

# %% [markdown]
# ## 1. Configuration

# %%
import os, sys, json, time, math, shutil, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from IPython.display import display
except Exception:
    display = print
sys.path.insert(0, str(Path.cwd()))
import la2_core as core

T_START = time.perf_counter()
WEEKLY_CSV = Path(os.environ.get("LA2_WEEKLY_CSV", "la2_outputs/weekly_prevalence_open_flowers.csv"))
STUDY_RESULTS_CSV = Path(os.environ.get("LA2_STUDY_RESULTS", "la2_outputs/forecast_results.csv"))   # optional: statistical-model forecasts
STUDY_BENCH_CSV = Path(os.environ.get("LA2_STUDY_BENCH", "la2_outputs/benchmark_models.csv"))        # optional: their compute times
OUT_DIR = Path(os.environ.get("LA2_ML_OUT_DIR", "la2_ml_outputs"))
ART_DIR = Path(os.environ.get("LA2_ARTIFACT_DIR", "artifacts"))
DATA_DIR = Path(os.environ.get("LA2_APP_DATA_DIR", "data"))
FIG_DIR = OUT_DIR / "figures"
for d in (OUT_DIR, FIG_DIR, ART_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
QUICK = os.environ.get("LA2_QUICK", "0") == "1"
EPOCHS_FIRST, EPOCHS_FT = (10, 4) if QUICK else (40, 12)      # DL: full training at the first date, short fine-tuning afterwards
BOOTSTRAP_REPS = 1000 if QUICK else 5000
np.random.seed(SEED)
if core.TORCH_OK:
    core.torch.manual_seed(SEED)
    core.torch.set_num_threads(max(1, os.cpu_count() or 1))
SYSTEM = core.system_info()
print(json.dumps(SYSTEM, indent=1))
print("QUICK =", QUICK, "| epochs (first, fine-tune) =", (EPOCHS_FIRST, EPOCHS_FT), "| weekly csv =", WEEKLY_CSV)
if not core.TORCH_OK:
    warnings.warn("PyTorch is not installed: only the 3 ML models will run. `pip install torch` to enable LSTM / GRU / CNN.")

# %% [markdown]
# ## 2. Load and validate the weekly data

# %%
WEEKLY = core.load_weekly(WEEKLY_CSV)
SERIES = core.series_by_site(WEEKLY)
SITES = sorted(SERIES)
summary = pd.DataFrame({s: dict(weeks=len(v), observed=int(v.notna().sum()), pct_missing=round(100 * v.isna().mean(), 1),
                                first=v.index[0].date(), last=v.index[-1].date(), mean_prev=round(float(v.mean()), 4),
                                pct_zero=round(100 * float((v.dropna() == 0).mean()), 1), max_prev=round(float(v.max()), 3)) for s, v in SERIES.items()}).T
display(summary)
assert WEEKLY["prevalence"].dropna().between(0, 1).all(), "prevalence must lie in [0, 1]"
assert all(isinstance(v.index, pd.DatetimeIndex) and v.index.freqstr is not None for v in SERIES.values())
print(f"{len(SITES)} sites | {len(WEEKLY):,} weekly rows | {WEEKLY['prevalence'].notna().sum():,} observed weeks")

# %% [markdown]
# ## 3. Causal feature engineering and leakage test
#
# For every (site, week *i*) the model must predict `prevalence[i+1]` from information available at week *i*:
#
# | Feature | Meaning |
# |---|---|
# | `lag0 … lag7` | last 8 weekly values (gaps carried forward) |
# | `mean4`, `mean13`, `diff1` | short/long rolling means and the last weekly change |
# | `stale`, `obs_last` | weeks since the last real observation; was week *i* observed? |
# | `seas`, `seas_mean3` | value one year before the target week, and the mean of the 3 weeks around it |
# | `tsin`, `tcos` | week-of-year of the target week (sine / cosine) |
# | `site_mean` | expanding mean of the site's observed prevalence to date |
# | site one-hot / embedding | which site |
#
# The sequence models additionally receive the last 26 weeks as a (26 × 4) tensor: value, observed-flag, sin/cos of the week.

# %%
FS = core.build_features(SERIES, SITES)
print("rows:", len(FS.df), "| sequence tensor:", FS.seq.shape, "| usable training rows:", int((FS.df['y_next'].notna() & FS.df['row_ok']).sum()))

# ---- leakage test: features of the past must not change when the future is removed ----
chk = []
for site in SITES:
    y = SERIES[site].rename(site)
    full_df, full_seq = core.site_features(y, SITES.index(site))
    for cut in (len(y) - 40, len(y) - 100, int(len(y) * 0.6)):
        part_df, part_seq = core.site_features(y.iloc[:cut + 1], SITES.index(site))
        cols = core.TAB_COLS + core.STATIC_COLS
        same_tab = np.allclose(full_df.iloc[:cut + 1][cols].to_numpy(float), part_df[cols].to_numpy(float), atol=1e-12)
        same_seq = np.allclose(full_seq[:cut + 1], part_seq, atol=1e-6)
        chk.append(dict(site=site, cut=cut, tabular_identical=same_tab, sequence_identical=same_seq))
chk = pd.DataFrame(chk)
assert chk[["tabular_identical", "sequence_identical"]].all().all(), "feature leakage detected"
print(f"Leakage test passed on {len(chk)} (site, cut) combinations: features at week i are identical with or without the future.")
chk.to_csv(OUT_DIR / "leakage_test.csv", index=False)

# %% [markdown]
# ## 4. Evaluation points (same as the statistical study)

# %%
POINTS = core.make_eval_points(SERIES)
print(f"{len(POINTS)} scored (site, origin) points | {POINTS['origin_week'].nunique()} distinct origin dates | per site:", POINTS.groupby('site').size().to_dict())
STUDY = None
if STUDY_RESULTS_CSV.exists():
    s = pd.read_csv(STUDY_RESULTS_CSV, parse_dates=["origin_week", "target_week"])
    s = s[(s["horizon"] == 1) & (s["status"] == "ok")]
    ref = s[s["model"] == "SARIMA"][["site", "origin_week", "target_week", "actual"]].sort_values(["site", "origin_week"]).reset_index(drop=True)
    mine = POINTS[["site", "origin_week", "target_week", "actual"]].sort_values(["site", "origin_week"]).reset_index(drop=True)
    same = ref.shape == mine.shape and (ref[["site", "origin_week", "target_week"]].values == mine[["site", "origin_week", "target_week"]].values).all() \
        and np.allclose(ref["actual"], mine["actual"])
    print("Evaluation points identical to the statistical study:", same)
    assert same, "evaluation points differ from the statistical study"
    STUDY = s
else:
    print("Statistical-study results not found -> leaderboard will contain only the ML / DL models and the persistence reference.")

# %% [markdown]
# ## 5. Train and predict all models (compute-monitored)
#
# *Machine learning* models are fitted from scratch at each of the origin dates. *Deep learning* models are trained from scratch at the first
# date and then **fine-tuned** (warm start) at each later date on the data available then – they never see data after the forecast origin.
# Wall time, CPU time and peak RSS are recorded for every model.

# %%
with core.Monitor() as MON_ALL:
    PRED, COMP, TRAINLOG, CURVES, FINALS = core.run_experiment(FS, POINTS, epochs_first=EPOCHS_FIRST, epochs_ft=EPOCHS_FT, seed=SEED)
PRED = core.add_conformal_intervals(PRED)
PRED.to_csv(OUT_DIR / "ml_dl_predictions.csv", index=False)
TRAINLOG.to_csv(OUT_DIR / "ml_dl_training_log.csv", index=False)
print(f"{len(PRED)} predictions from {PRED['model'].nunique()} models | experiment wall time {MON_ALL.res['wall_s']:.1f}s | peak RSS {MON_ALL.res['peak_rss_mb']:.0f} MB")

# %% [markdown]
# ## 6. Performance metrics and leaderboard
#
# Point metrics: MAE, MSE, RMSE, **MASE** (scale = in-sample lag-52 seasonal-naïve MAE), bias, predictive R² (benchmark = training mean),
# median and maximum absolute error, WAPE, sMAPE, Pearson r, Spearman ρ, direction accuracy (does the forecast move the right way from the last value?),
# peak-week detection precision / recall / F1 (target ≥ 0.10) and – when available – interval coverage, width and Winkler score.

# %%
ALL = PRED.copy()
ALL["family"] = ALL["model"].map(lambda m: "ML" if m in core.MODELS_ML else "DL" if m in core.MODELS_DL else "Reference")
if STUDY is not None:
    st = STUDY.merge(PRED[PRED["model"] == "Persistence"][["site", "origin_week", "last_value"]], on=["site", "origin_week"], how="left")
    st = st[["site", "origin_week", "target_week", "actual", "mase_scale", "train_mean", "model", "forecast", "lo80", "hi80", "lo95", "hi95", "last_value"]].copy()
    st["family"] = "Statistical"
    ALL = pd.concat([ALL, st], ignore_index=True)
LEADER = core.metrics_table(ALL, ["model"])
fam = ALL.drop_duplicates("model").set_index("model")["family"]
LEADER.insert(1, "family", LEADER["model"].map(fam))
base_row = LEADER[LEADER["model"] == "Seasonal-naive"]
if len(base_row):
    LEADER["RMSE_ratio_vs_snaive"] = LEADER["RMSE"] / float(base_row["RMSE"].iloc[0])
    LEADER["MAE_skill_vs_snaive_pct"] = 100 * (1 - LEADER["MAE"] / float(base_row["MAE"].iloc[0]))
zero = np.abs(POINTS["actual"]).mean()
LEADER["MAE_skill_vs_always_zero_pct"] = 100 * (1 - LEADER["MAE"] / zero)
LEADER["rank_RMSE"] = LEADER["RMSE"].rank().astype(int)
LEADER = LEADER.sort_values("RMSE").reset_index(drop=True)
LEADER.to_csv(OUT_DIR / "leaderboard_all_models.csv", index=False)
BY_SITE = core.metrics_table(ALL, ["model", "site"])
BY_SITE.to_csv(OUT_DIR / "metrics_by_site.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", lambda v: f"{v:,.4f}")
display(LEADER[["model", "family", "n", "MAE", "RMSE", "MASE", "Bias", "R2_oos", "MedAE", "MaxAE", "WAPE", "Pearson_r", "Spearman_rho", "Direction_acc",
                "RMSE_ratio_vs_snaive", "MAE_skill_vs_snaive_pct", "MAE_skill_vs_always_zero_pct"]])
print("Peak-week detection (target >= 0.10) and prediction intervals:")
display(LEADER[["model", "Peak_n", "Peak_precision", "Peak_recall", "Peak_F1"] + [c for c in LEADER.columns if c.startswith("PI")]])

# %% [markdown]
# ## 7. Significance tests (paired site-cluster bootstrap on identical points)

# %%
ML_DL = [m for m in core.MODELS_ML + core.MODELS_DL if m in set(PRED["model"])]
pairs = [(m, "Persistence") for m in ML_DL]
if STUDY is not None:
    pairs += [(m, "Seasonal-naive") for m in ML_DL] + [(m, "SARIMA") for m in ML_DL]
best_ml = LEADER[LEADER["model"].isin(core.MODELS_ML)]["model"].iloc[0]
dl_rank = LEADER[LEADER["model"].isin(core.MODELS_DL)]["model"]
if len(dl_rank):
    pairs.append((best_ml, dl_rank.iloc[0]))
BOOT = core.paired_bootstrap(ALL, pairs, reps=BOOTSTRAP_REPS, seed=SEED)
BOOT.to_csv(OUT_DIR / "paired_bootstrap_ml_dl.csv", index=False)
display(BOOT[["model_A", "model_B", "metric", "n_points", "mean_diff_A_minus_B", "ci95_lo", "ci95_hi", "verdict"]])

# %% [markdown]
# ## 8. Compute metrics
#
# | Metric | How it is measured |
# |---|---|
# | wall time, CPU time | `perf_counter`, `psutil` CPU times, per model over all origin dates |
# | peak memory | RSS sampled every 50 ms (includes native buffers) |
# | training time | per training and total; number of trainings and training samples |
# | prediction time | total, per prediction, p50/p95 latency and throughput vs batch size |
# | model size | parameters, serialised bytes, approximate multiply-accumulates per prediction (DL) |
# | scalability | training time vs number of training samples; inference throughput vs batch size |

# %%
COMP["predict_ms_per_prediction"] = 1000 * COMP["predict_s_total"] / COMP["n_predictions"].replace(0, np.nan)
COMP["train_s_per_1k_samples"] = 1000 * COMP["train_s_mean"] / COMP["mean_train_samples"]
COMP["wall_s_total_incl_predict"] = COMP["train_s_total"].fillna(0) + COMP["predict_s_total"]
ml_bytes = {}
import joblib, io
for n, m in FINALS.items():
    if n in core.MODELS_ML:
        buf = io.BytesIO(); joblib.dump(m, buf, compress=3); ml_bytes[n] = buf.getbuffer().nbytes
COMP["model_bytes"] = COMP["model"].map(ml_bytes).fillna(COMP.get("model_bytes"))
COMP.to_csv(OUT_DIR / "compute_metrics.csv", index=False)
display(COMP)
INFER = core.inference_benchmark(FS, FINALS)
INFER.to_csv(OUT_DIR / "inference_benchmark.csv", index=False)
SCAL = core.training_scalability(FS, POINTS["origin_week"].max(), epochs=5 if QUICK else 10, seed=SEED)
SCAL.to_csv(OUT_DIR / "training_scalability.csv", index=False)
IMPORT = core.feature_importance(FINALS, FS.sites)
IMPORT.to_csv(OUT_DIR / "feature_importance.csv", index=False)
display(INFER.pivot(index="model", columns="batch_size", values="latency_p50_ms"))
display(SCAL.pivot_table(index="model", columns="n_samples", values="train_s"))
if STUDY_BENCH_CSV.exists():
    print("Statistical models (from the statistical study), for comparison:")
    display(pd.read_csv(STUDY_BENCH_CSV)[["model", "n_fits", "selection_seconds", "fit_seconds", "forecast_seconds", "mean_fit_seconds"]])

# %% [markdown]
# ## 9. Figures

# %%
COL = {"ML": "#2ca02c", "DL": "#9467bd", "Statistical": "#1f77b4", "Reference": "#7f7f7f"}
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG_DIR / name, dpi=150); plt.show(); plt.close(fig)

# 1 leaderboard
L = LEADER.sort_values("RMSE")
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, met in zip(axs, ["MAE", "RMSE", "MASE", "R2_oos"]):
    ax.barh(L["model"], L[met], color=[COL[f] for f in L["family"]]); ax.invert_yaxis(); ax.set_title(met)
    if met == "R2_oos": ax.axvline(0, color="k", lw=0.6)
axs[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()], labels=list(COL), fontsize=7)
fig.suptitle("One-week-ahead accuracy on the 94 common evaluation points (lower is better except R²)")
save(fig, "ml01_leaderboard.png")

# 2 actual vs predicted
names = [m for m in core.MODELS_ML + core.MODELS_DL if m in set(PRED["model"])]
fig, axs = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
for ax, m in zip(axs.ravel(), names):
    d = PRED[PRED["model"] == m]
    ax.scatter(d["actual"], d["forecast"], s=14, alpha=0.7, color=COL["ML" if m in core.MODELS_ML else "DL"])
    ax.plot([0, 0.4], [0, 0.4], "k--", lw=0.7); ax.set_title(f"{m} (RMSE {np.sqrt(((d['forecast'] - d['actual']) ** 2).mean()):.4f})")
    ax.set_xlabel("actual"); ax.set_ylabel("forecast")
save(fig, "ml02_actual_vs_predicted.png")

# 3 per-site series
best_dl = dl_rank.iloc[0] if len(dl_rank) else None
show = [best_ml] + ([best_dl] if best_dl else []) + (["SARIMA"] if STUDY is not None else []) + ["Persistence"]
fig, axs = plt.subplots(5, 2, figsize=(14, 12), sharey=True)
for ax, site in zip(axs.ravel(), SITES):
    s = SERIES[site]; d0 = ALL[(ALL["site"] == site)]["target_week"].min() - pd.Timedelta(days=7 * 20)
    ax.plot(s[s.index >= d0].index, s[s.index >= d0].values, "k.-", lw=0.7, ms=3, label="actual")
    for m in show:
        d = ALL[(ALL["site"] == site) & (ALL["model"] == m)].sort_values("target_week")
        ax.plot(d["target_week"], d["forecast"], "o-", ms=3, lw=0.8, label=m)
    ax.set_title(site, fontsize=9)
axs[0, 0].legend(fontsize=7, ncol=5)
save(fig, "ml03_site_forecasts.png")

# 4 compute
C = COMP.copy()
fig, axs = plt.subplots(1, 4, figsize=(17, 4))
axs[0].barh(C["model"], C["train_s_total"].fillna(0) + 1e-3, color=[COL.get(f, "#999") for f in C["family"]]); axs[0].set_xscale("log"); axs[0].set_title("total training time (s, log)")
axs[1].barh(C["model"], C["predict_ms_per_prediction"].fillna(0), color=[COL.get(f, "#999") for f in C["family"]]); axs[1].set_title("prediction time per forecast (ms)")
axs[2].barh(C["model"], C["peak_rss_mb"], color=[COL.get(f, "#999") for f in C["family"]]); axs[2].set_title("peak RSS (MB)")
axs[3].barh(C["model"], C["model_bytes"].fillna(0) / 1024, color=[COL.get(f, "#999") for f in C["family"]]); axs[3].set_xscale("symlog"); axs[3].set_title("model size (KB)")
for ax in axs[1:]: ax.set_yticklabels([])
save(fig, "ml04_compute_metrics.png")

# 5 scalability
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for m, g in SCAL.groupby("model"):
    axs[0].plot(g["n_samples"], g["train_s"], "o-", label=m)
axs[0].set_xlabel("training samples"); axs[0].set_ylabel("training time (s)"); axs[0].set_yscale("log"); axs[0].set_title("Training-time scalability"); axs[0].legend(fontsize=7)
for m, g in INFER.groupby("model"):
    axs[1].plot(g["batch_size"], g["throughput_pred_per_s"], "o-", label=m)
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("batch size"); axs[1].set_ylabel("predictions / second"); axs[1].set_title("Inference throughput")
save(fig, "ml05_scalability.png")

# 6 importance + loss curves
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
rf = IMPORT[IMPORT["model"] == "RandomForest"].nlargest(12, "importance")
axs[0].barh(rf["feature"], rf["importance"], color=COL["ML"]); axs[0].invert_yaxis(); axs[0].set_title("Random-forest feature importance (top 12)")
for m, c in CURVES.items():
    axs[1].plot(c, label=m)
axs[1].set_yscale("log"); axs[1].set_xlabel("epoch (cumulative over warm-started trainings)"); axs[1].set_ylabel("training MSE"); axs[1].set_title("Deep-learning training loss"); axs[1].legend()
save(fig, "ml06_importance_and_loss.png")

# 7 intervals
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, lvl in zip(axs, core.PI_LEVELS):
    col = f"PI{int(lvl * 100)}_coverage"
    d = LEADER.dropna(subset=[col]).sort_values(col)
    ax.barh(d["model"], d[col], color=[COL[f] for f in d["family"]]); ax.axvline(lvl, color="k", ls="--"); ax.set_title(f"empirical coverage, nominal {int(lvl * 100)}%"); ax.set_xlim(0, 1.05)
save(fig, "ml07_interval_coverage.png")

# %% [markdown]
# ## 10. Deployment artifacts for the Streamlit app and run manifest
# All six models are re-trained on **everything available** (all sites, all weeks with a known next week) and saved; the conformal radii come from the
# out-of-sample back-test above. The app and `train_final.py` use exactly this code.

# %%
INFO = core.train_final_models(FS, ART_DIR, residual_pool=PRED[PRED["model"].isin(core.MODELS_ML + core.MODELS_DL)], epochs=EPOCHS_FIRST, seed=SEED)
shutil.copy(WEEKLY_CSV, DATA_DIR / "weekly_prevalence_open_flowers.csv")
print("artifacts:", sorted(p.name for p in ART_DIR.iterdir()))
TOTAL = time.perf_counter() - T_START
manifest = dict(total_runtime_s=round(TOTAL, 1), peak_rss_mb_lifetime=core.lifetime_peak_rss_mb(), system=SYSTEM, quick=QUICK, epochs=[EPOCHS_FIRST, EPOCHS_FT],
                n_points=len(POINTS), models=sorted(set(ALL["model"])), outputs={p.name: p.stat().st_size for p in sorted(OUT_DIR.rglob("*")) if p.is_file()})
(OUT_DIR / "run_manifest_ml_dl.json").write_text(json.dumps(manifest, indent=2, default=str))
print(f"Done in {TOTAL / 60:.1f} min | peak RSS (OS) {manifest['peak_rss_mb_lifetime']} MB | outputs in {OUT_DIR.resolve()}")
