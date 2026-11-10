"""
app.py - Streamlit demo: one-week-ahead forecasts of weekly "Open flowers" prevalence at 10 NEON sites.

Run:   streamlit run app.py

Needs (created by the notebook LA2_ML_DL_1week.ipynb or by train_final.py):
    data/weekly_prevalence_open_flowers.csv     weekly dataset (bundled or uploaded)
    artifacts/                                  trained models + meta.json
    la2_ml_outputs/*.csv                        back-test results, leaderboard, compute metrics (optional pages)
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import la2_core as core

BASE = Path(__file__).parent
ART, OUT, DATA = BASE / "artifacts", BASE / "la2_ml_outputs", BASE / "data" / "weekly_prevalence_open_flowers.csv"
FAMILY = {**{m: "ML" for m in core.MODELS_ML}, **{m: "DL" for m in core.MODELS_DL}}
FAM_COLOR = {"ML": "#2ca02c", "DL": "#9467bd", "Statistical": "#1f77b4", "Reference": "#7f7f7f"}

st.set_page_config(page_title="NEON Open-flowers forecaster", page_icon="🌼", layout="wide")

def plot(fig):
    """Render a plotly figure on a WHITE background whatever the Streamlit theme is (theme=None stops Streamlit restyling it)."""
    fig.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#1f1f1f"))
    fig.update_xaxes(gridcolor="#e6e6e6", linecolor="#9e9e9e", zerolinecolor="#cfcfcf")
    fig.update_yaxes(gridcolor="#e6e6e6", linecolor="#9e9e9e", zerolinecolor="#cfcfcf")
    st.plotly_chart(fig, theme=None, width="stretch")


COUNT_COLS = {"n", "n_trainings", "n_params", "approx_macs_per_pred", "model_bytes", "n_points", "n_eval", "batch_size", "n_samples", "total_epochs",
              "mean_train_samples", "Peak_n", "PI80_n", "PI95_n", "n_scheduled", "n_sites", "n_fits"}


def show_table(df: pd.DataFrame, digits: int = 4):
    """Show a table where missing values read 'n/a' (numbers stay numeric, so sorting still works)."""
    d = df.reset_index(drop=True)
    fmt = {c: ("{:,.0f}" if c in COUNT_COLS else f"{{:,.{digits}f}}") for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])}
    st.dataframe(d.style.format(fmt, na_rep="n/a"), width="stretch", hide_index=True)



# ------------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading trained models ...")
def get_forecaster():
    return core.Forecaster(ART)


@st.cache_data(show_spinner=False)
def read_weekly(source) -> pd.DataFrame:
    return core.load_weekly(source if isinstance(source, (str, Path)) else io.BytesIO(source))


@st.cache_data(show_spinner=False)
def read_csv_if(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def need_artifacts():
    st.error("Trained models were not found in `artifacts/`.")
    st.markdown("Run the notebook **LA2_ML_DL_1week.ipynb** (section 10) or:\n```bash\npython train_final.py --weekly data/weekly_prevalence_open_flowers.csv --backtest la2_ml_outputs/ml_dl_predictions.csv\n```")
    st.stop()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🌼 Open-flowers forecaster")
st.sidebar.caption("Weekly prevalence of the phenophase *Open flowers* (valid yes / valid yes+no), NEON DP1.10055.001, one week ahead.")
src = st.sidebar.radio("Weekly data", ["Bundled dataset", "Upload weekly CSV"], index=0)
if src == "Upload weekly CSV":
    up = st.sidebar.file_uploader("CSV with columns siteID, week_start, prevalence", type="csv")
    if up is None:
        st.info("Upload a weekly CSV (same format as `weekly_prevalence_open_flowers.csv`) or switch to the bundled dataset.")
        st.stop()
    weekly = read_weekly(up.getvalue())
else:
    if not DATA.exists():
        st.error(f"Bundled dataset not found: {DATA}")
        st.stop()
    weekly = read_weekly(str(DATA))
series = core.series_by_site(weekly)

if not (ART / "meta.json").exists():
    need_artifacts()
fc = get_forecaster()
meta = fc.meta
sites_ok = [s for s in series if s in fc.sites]
if not sites_ok:
    st.error("None of the sites in this file were part of the training data.")
    st.stop()
site = st.sidebar.selectbox("Site", sites_ok, index=0)
names = st.sidebar.multiselect("Models", list(fc.models), default=list(fc.models))
level = st.sidebar.radio("Prediction interval", [80, 95], index=1, horizontal=True)
if not core.TORCH_OK:
    st.sidebar.warning("PyTorch not installed: deep-learning models are hidden.")
st.sidebar.divider()
st.sidebar.caption(f"Models trained on data up to **{meta['last_training_week']}** ({meta['n_train_samples']:,} samples).")

tabs = st.tabs(["🔮 Forecast", "📊 Back-test", "🏆 Leaderboard", "⚙️ Compute & scalability", "🗂 Data", "ℹ️ About"])

# ------------------------------------------------------------------ tab 1: live forecast
with tabs[0]:
    y = series[site].copy()
    last_week, last_val = y.index[-1], float(y.iloc[-1])
    st.subheader(f"{site}: forecast for the week of {(last_week + pd.Timedelta(days=7)).date()}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Last observed week", str(last_week.date()))
    c2.metric("Last observed prevalence", f"{last_val:.3f}")
    obs = y.dropna()
    c3.metric("Site 90th percentile (observed weeks)", f"{obs.quantile(0.9):.3f}")
    with st.expander("What-if: change the last observed value"):
        use = st.checkbox("Override the last week's prevalence")
        newv = st.slider("Hypothetical prevalence of the last observed week", 0.0, 1.0, float(min(max(last_val, 0), 1)), 0.005, disabled=not use)
        if use:
            y.iloc[-1] = newv
    if not names:
        st.warning("Select at least one model in the sidebar.")
    else:
        try:
            res = fc.forecast_next_week(y, site, names)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        lo, hi = f"lo{level}", f"hi{level}"
        res["family"] = res["model"].map(FAMILY)
        ens = res["forecast"].mean()
        ordr = read_csv_if(str(OUT / "leaderboard_all_models.csv"))
        best = None
        if ordr is not None:
            cand = ordr[ordr["model"].isin(names)].sort_values("RMSE")
            best = cand["model"].iloc[0] if len(cand) else None
        k1, k2, k3 = st.columns(3)
        k1.metric("Ensemble mean of selected models", f"{ens:.3f}")
        if best:
            r = res[res["model"] == best].iloc[0]
            k2.metric(f"Best back-test model: {best}", f"{r['forecast']:.3f}", help="Lowest RMSE on the 94 back-test points among the selected models")
            k3.metric(f"{level}% interval of {best}", f"{r[lo]:.3f} – {r[hi]:.3f}" if pd.notna(r[lo]) else "n/a")
        pct = float((obs <= ens).mean())
        st.caption(f"The ensemble forecast is higher than {100 * pct:.0f}% of the observed weeks of {site} (a value near 0 is typical outside the flowering season).")
        hist_n = st.slider("Weeks of history to plot", 26, min(260, len(y)), 104, 13)
        h = y.iloc[-hist_n:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines+markers", name="observed", line=dict(color="black", width=1.5), marker=dict(size=4), connectgaps=False))
        for _, r in res.iterrows():
            err = None
            if pd.notna(r[lo]):
                err = dict(type="data", symmetric=False, array=[r[hi] - r["forecast"]], arrayminus=[r["forecast"] - r[lo]], thickness=1.2, width=4)
            fig.add_trace(go.Scatter(x=[r["target_week"]], y=[r["forecast"]], mode="markers", name=r["model"], marker=dict(size=11, symbol="diamond", color=FAM_COLOR[r["family"]], line=dict(width=1, color="black")), error_y=err))
        fig.update_layout(height=430, yaxis_title="prevalence of Open flowers", xaxis_title="week", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
        fig.update_yaxes(range=[-0.02, max(0.45, float(np.nanmax(np.r_[h.values, res["forecast"].values])) * 1.2)])
        plot(fig)
        show = res[["model", "family", "forecast", lo, hi]].rename(columns={lo: f"lower {level}%", hi: f"upper {level}%"}).round(4)
        show_table(show)
        st.caption("A lower bound of 0 means the interval was clipped at 0 (prevalence cannot be negative); forecasts of about 0 are expected outside the flowering season. Lower/upper = forecast \u00b1 a fixed back-test radius, so the interval width is the same for every site and week.")
        st.download_button("Download forecasts (CSV)", show.to_csv(index=False).encode(), file_name=f"forecast_{site}.csv", mime="text/csv")
        st.caption("Intervals are conformal radii taken from the out-of-sample back-test of each model (pooled over sites); they are not site-specific.")

# ------------------------------------------------------------------ tab 2: back-test explorer
with tabs[1]:
    bt = read_csv_if(str(OUT / "ml_dl_predictions.csv"))
    st.subheader("Out-of-sample back-test (one week ahead)")
    if bt is None:
        st.info("Run the notebook to create `la2_ml_outputs/ml_dl_predictions.csv`.")
    else:
        bt["origin_week"], bt["target_week"] = pd.to_datetime(bt["origin_week"]), pd.to_datetime(bt["target_week"])
        b = bt[bt["site"] == site]
        pick = st.multiselect("Models to show", sorted(b["model"].unique()), default=[m for m in ["RandomForest", "HistGradientBoosting", "LSTM", "Persistence"] if m in set(b["model"])] or sorted(b["model"].unique())[:3], key="btm")
        s = series[site]
        t0 = b["target_week"].min() - pd.Timedelta(days=7 * 12)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s[s.index >= t0].index, y=s[s.index >= t0].values, mode="lines+markers", name="actual", line=dict(color="black"), marker=dict(size=4)))
        for m in pick:
            d = b[b["model"] == m].sort_values("target_week")
            fig.add_trace(go.Scatter(x=d["target_week"], y=d["forecast"], mode="markers", marker=dict(size=9, symbol="diamond"), name=m))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="prevalence", legend=dict(orientation="h"))
        plot(fig)
        st.caption("Each point is a forecast made one week earlier by a model trained only on data available at that time (re-trained every 8 weeks of the test window).")
        ms = read_csv_if(str(OUT / "metrics_by_site.csv"))
        if ms is not None:
            st.markdown(f"**Metrics at {site}**")
            cols = [c for c in ["model", "n", "MAE", "RMSE", "MASE", "Bias", "R2_oos", "Direction_acc"] if c in ms.columns]
            show_table(ms[ms["site"] == site][cols].sort_values("RMSE"))
            st.caption("n/a = not defined: R\u00b2 is withheld when a site has fewer than 10 scored points; direction accuracy needs at least 5 weeks in which both the actual and the forecast move away from the last value. With so few points per site (6\u201312), site-level rankings are indicative only.")

# ------------------------------------------------------------------ tab 3: leaderboard
with tabs[2]:
    lb = read_csv_if(str(OUT / "leaderboard_all_models.csv"))
    st.subheader("Leaderboard on the common evaluation points")
    if lb is None:
        st.info("Run the notebook to create `leaderboard_all_models.csv`.")
    else:
        metric = st.selectbox("Metric", [c for c in ["RMSE", "MAE", "MASE", "R2_oos", "Bias", "MedAE", "WAPE", "Direction_acc", "Peak_F1", "Pearson_r"] if c in lb.columns])
        d = lb.sort_values(metric, ascending=metric not in ("R2_oos", "Direction_acc", "Peak_F1", "Pearson_r"))
        fig = px.bar(d, x=metric, y="model", color="family", orientation="h", color_discrete_map=FAM_COLOR, height=420)
        fig.update_yaxes(autorange="reversed")
        plot(fig)
        show_cols = [c for c in ["model", "family", "n", "MAE", "RMSE", "MASE", "Bias", "R2_oos", "MedAE", "MaxAE", "WAPE", "sMAPE", "Pearson_r", "Spearman_rho", "Direction_acc",
                                 "Peak_precision", "Peak_recall", "Peak_F1", "MAE_skill_vs_snaive_pct", "MAE_skill_vs_always_zero_pct"] if c in lb.columns]
        show_table(lb[show_cols])
        st.caption("n/a: direction accuracy is undefined for Persistence (its forecast equals the last value); sMAPE is unreliable here because about half of the targets are exactly 0.")
        pi_cols = [c for c in lb.columns if c.startswith("PI")]
        if pi_cols:
            st.markdown("**Prediction intervals** (ML/DL: online conformal, first ~20 points have no interval; statistical: model-based)")
            show_table(lb[["model"] + pi_cols])
        bs = read_csv_if(str(OUT / "metrics_by_site.csv"))
        if bs is not None:
            pv = bs.pivot(index="site", columns="model", values="RMSE")
            st.markdown("**RMSE by site and model**")
            plot(px.imshow(pv, text_auto=".3f", aspect="auto", color_continuous_scale="RdYlGn_r", height=430))
        bt = read_csv_if(str(OUT / "paired_bootstrap_ml_dl.csv"))
        if bt is not None:
            st.markdown("**Paired site-cluster bootstrap** (negative difference = model A better; significant if the 95% interval excludes 0)")
            show_table(bt, digits=5)

# ------------------------------------------------------------------ tab 4: compute & scalability
with tabs[3]:
    st.subheader("Compute metrics")
    cm = read_csv_if(str(OUT / "compute_metrics.csv"))
    if cm is None:
        st.info("Run the notebook to create `compute_metrics.csv`.")
    else:
        cols = [c for c in ["model", "family", "n_trainings", "train_s_total", "train_s_mean", "predict_ms_per_prediction", "peak_rss_mb", "cpu_s", "n_params", "approx_macs_per_pred", "model_bytes", "mean_train_samples", "train_s_per_1k_samples"] if c in cm.columns]
        cm = cm.copy()
        for _n, _m in fc.models.items():                       # parameter counts for the ML models come from the deployed models
            if _n in core.MODELS_ML and "n_params" in cm.columns:
                cm.loc[cm["model"] == _n, "n_params"] = core.ml_param_count(_m)
        show_table(cm[cols])
        st.caption("Persistence has no training (0 trainings, 0 s). n_params for ML models = coefficients (Ridge) or tree nodes (RandomForest, HistGradientBoosting) of the deployed model; approximate MACs per prediction are only defined for the deep-learning models (n/a otherwise). Peak memory of the DL runs includes the PyTorch/CUDA initialisation.")
        a, b = st.columns(2)
        with a:
            plot(px.bar(cm, x="model", y="train_s_total", color="family", log_y=True, color_discrete_map=FAM_COLOR, title="Total training time (s, log)"))
        with b:
            plot(px.bar(cm, x="model", y="peak_rss_mb", color="family", color_discrete_map=FAM_COLOR, title="Peak memory (MB)"))
    ib, sc = read_csv_if(str(OUT / "inference_benchmark.csv")), read_csv_if(str(OUT / "training_scalability.csv"))
    if sc is not None:
        plot(px.line(sc, x="n_samples", y="train_s", color="model", markers=True, log_y=True, title="Training time vs number of training samples"))
    if ib is not None:
        plot(px.line(ib, x="batch_size", y="throughput_pred_per_s", color="model", markers=True, log_x=True, log_y=True, title="Inference throughput vs batch size"))
        show_table(ib, digits=3)
    mf = OUT / "run_manifest_ml_dl.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        st.markdown(f"**Whole experiment:** {m['total_runtime_s'] / 60:.1f} min, process peak memory {m['peak_rss_mb_lifetime']} MB")
        st.json(m["system"], expanded=False)

# ------------------------------------------------------------------ tab 5: data
with tabs[4]:
    st.subheader(f"Weekly series of {site}")
    s = series[site]
    a, b, c, d = st.columns(4)
    a.metric("Weeks", len(s)); b.metric("Observed", int(s.notna().sum())); c.metric("Missing", f"{100 * s.isna().mean():.0f}%"); d.metric("Exactly zero (observed)", f"{100 * float((s.dropna() == 0).mean()):.0f}%")
    plot(px.line(s.reset_index().rename(columns={"index": "week", site: "prevalence"}), x="week", y="prevalence", height=360))
    st.caption("Gaps are weeks without any valid yes/no record (shown as breaks, never as zero).")
    summ = pd.DataFrame({k: dict(weeks=len(v), observed=int(v.notna().sum()), pct_missing=round(100 * v.isna().mean(), 1), mean=round(float(v.mean()), 4), max=round(float(v.max()), 3)) for k, v in series.items()}).T
    st.dataframe(summ, width="stretch")

# ------------------------------------------------------------------ tab 6: about
with tabs[5]:
    st.markdown(f"""
### What this app does
Forecasts the **share of tagged plants with open flowers** one week ahead at ten NEON sites (HARV, UNDE, GRSM, KONZ, CPER, CLBJ, NIWO, ONAQ, SOAP, BONA),
from the weekly dataset built from NEON product DP1.10055.001.

**Models:** 3 machine-learning (Ridge, Random Forest, Histogram Gradient Boosting) and 3 deep-learning (LSTM, GRU, 1-D CNN) models trained on lagged values,
seasonal features and a site identifier; all models were re-trained at each origin date in the back-test using only data available at that date.

**Intervals:** online split-conformal radii from the back-test errors (pooled over sites).

### Caveats
* Results are for **one phenophase** and about **two seasons per site**; the back-test has 94 points.
* The prevalence is zero-inflated (about half of the observed weeks are exactly 0) and flowering peaks are short, so peak height and timing are the hardest part.
* The live forecast uses models trained on all data to {meta['last_training_week']}; it is **not** a back-test. Use the *Back-test* tab for honest accuracy.
* System at training time: Python {meta['system']['python']}, scikit-learn {meta['system']['sklearn']}, torch {meta['system']['torch']}.
""")
