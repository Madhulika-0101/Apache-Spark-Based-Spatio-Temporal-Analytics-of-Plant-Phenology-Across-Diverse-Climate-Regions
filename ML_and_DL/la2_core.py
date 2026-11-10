"""
la2_core.py - shared code for the LA-2 ML / DL one-week-ahead study and the Streamlit demo.

Task      : forecast the WEEKLY PREVALENCE of the phenophase "Open flowers" ONE WEEK AHEAD at 10 NEON sites.
Input     : the weekly dataset exported by the LA-2 statistical notebook (weekly_prevalence_open_flowers.csv).
Models    : 3 machine-learning models (Ridge, RandomForest, HistGradientBoosting)
            3 deep-learning models    (LSTM, GRU, 1-D CNN)             [PyTorch]
Protocol  : identical (site, origin) evaluation points as the statistical study (last 104 weeks, origin every 8 weeks),
            every model is re-trained at every origin date on data that were available at that date -> no leakage.

Everything in this module is deterministic given the seed and uses no data from after the forecast origin.
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from numpy.lib.stride_tricks import sliding_window_view

try:                                         # PyTorch is optional: ML models still work without it
    import torch
    import torch.nn as nn
    TORCH_OK = True
except Exception:                            # pragma: no cover
    torch, nn, TORCH_OK = None, None, False

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------------------------------------------
# configuration (shared by notebook, trainer and app)
# ------------------------------------------------------------------------------------------------------------------
PHENOPHASE = "Open flowers"
SEASONAL_PERIOD = 52
LOOKBACK = 26             # weeks fed to the sequence models
N_LAGS = 8                # lagged values fed to the tabular models
MIN_ORIGIN_INDEX = 52     # first week index that has a full year of history (needed for the seasonal-lag features)
TEST_WINDOW_WEEKS = 104
ORIGIN_STEP_WEEKS = 8
PI_LEVELS = (0.80, 0.95)
PEAK_THRESHOLD = 0.10
MODELS_ML = ["Ridge", "RandomForest", "HistGradientBoosting"]
MODELS_DL = ["LSTM", "GRU", "CNN1D"]
STATIC_COLS = ["seas", "seas_mean3", "stale_s", "tsin", "tcos", "site_mean"]   # all already in [-1, 1]
TAB_COLS = [f"lag{k}" for k in range(N_LAGS)] + ["mean4", "mean13", "stale", "obs_last", "diff1", "seas", "seas_mean3",
                                                  "tsin", "tcos", "site_mean"]


# ------------------------------------------------------------------------------------------------------------------
# data loading
# ------------------------------------------------------------------------------------------------------------------
def load_weekly(path) -> pd.DataFrame:
    """Read the weekly dataset written by the LA-2 statistical notebook and validate the columns we rely on."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    need = {"siteID", "week_start", "prevalence"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"weekly file lacks required columns {sorted(miss)}")
    if "phenophaseName" in df.columns:
        df = df[df["phenophaseName"] == PHENOPHASE] if (df["phenophaseName"] == PHENOPHASE).any() else df
    return df.sort_values(["siteID", "week_start"]).reset_index(drop=True)


def series_by_site(weekly: pd.DataFrame) -> "OrderedDict[str, pd.Series]":
    """One complete Monday-weekly series per site; weeks without valid observations are NaN (never 0)."""
    out = OrderedDict()
    for site, g in weekly.groupby("siteID", sort=True):
        s = g.set_index("week_start")["prevalence"].astype(float)
        s = s[~s.index.duplicated(keep="first")]
        grid = pd.date_range(s.index.min(), s.index.max(), freq="W-MON")
        out[site] = s.reindex(grid)
    return out


def seasonal_naive_scale(y: np.ndarray, m: int = SEASONAL_PERIOD) -> float:
    d = np.abs(y[m:] - y[:-m])
    d = d[~np.isnan(d)]
    return float(d.mean()) if len(d) >= 5 and d.mean() > 0 else np.nan


def make_eval_points(series: dict) -> pd.DataFrame:
    """Same (site, origin) points as the statistical study: last 104 weeks, one origin every 8 weeks,
    scored only when the target week (origin + 1) was actually observed."""
    rows = []
    for site, s in series.items():
        v, idx, n = s.to_numpy(float), s.index, len(s)
        for o in range(n - TEST_WINDOW_WEEKS - 1, n - 1, ORIGIN_STEP_WEEKS):
            if o + 1 <= n - 1 and not np.isnan(v[o + 1]):
                rows.append(dict(site=site, origin_week=idx[o], target_week=idx[o + 1], actual=float(v[o + 1]),
                                 mase_scale=seasonal_naive_scale(v[:o + 1]), train_mean=float(np.nanmean(v[:o + 1])),
                                 n_train=o + 1))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------
# causal feature engineering
# ------------------------------------------------------------------------------------------------------------------
def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """a[i-k] with edge padding (rows with i < k are never used for training)."""
    if k == 0:
        return a.copy()
    return np.concatenate([np.full(k, a[0]), a[:-k]])


def _sincos(dates: pd.DatetimeIndex):
    w = np.asarray(dates.isocalendar().week, dtype=float)
    ang = 2 * np.pi * (w - 1) / 52.18
    return np.sin(ang), np.cos(ang)


class FeatureSet:
    """Tabular frame + sequence tensor for ALL (site, origin-week) rows. Every feature of row i only uses data up to
    week i (last-observation-carried-forward gap handling), so a row can be built once and reused at any later origin."""

    def __init__(self, df: pd.DataFrame, seq: np.ndarray, sites: list):
        self.df, self.seq, self.sites = df, seq, sites


def site_features(y: pd.Series, site_idx: int, lookback: int = LOOKBACK) -> tuple[pd.DataFrame, np.ndarray]:
    v = y.to_numpy(float)
    n, idx = len(v), y.index
    obs = ~np.isnan(v)
    filled = pd.Series(v).ffill().fillna(0.0).to_numpy()                         # LOCF: strictly causal
    stale = np.zeros(n)
    c = 0
    for i in range(n):
        c = 0 if obs[i] else c + 1
        stale[i] = min(c, 52)
    cs, cn = np.cumsum(np.where(obs, v, 0.0)), np.cumsum(obs)
    site_mean = np.where(cn > 0, cs / np.maximum(cn, 1), 0.0)
    tdates = idx + pd.Timedelta(days=7)                                          # week being forecast
    tsin, tcos = _sincos(tdates)
    osin, ocos = _sincos(idx)
    f = {f"lag{k}": _shift(filled, k) for k in range(N_LAGS)}
    f["mean4"] = pd.Series(filled).rolling(4, min_periods=1).mean().to_numpy()
    f["mean13"] = pd.Series(filled).rolling(13, min_periods=1).mean().to_numpy()
    f["stale"], f["stale_s"], f["obs_last"] = stale, stale / 52.0, obs.astype(float)
    f["diff1"] = f["lag0"] - f["lag1"]
    f["seas"] = _shift(filled, 51)                                                # value one year before the target week
    f["seas_mean3"] = (_shift(filled, 52) + _shift(filled, 51) + _shift(filled, 50)) / 3.0
    f["tsin"], f["tcos"], f["site_mean"] = tsin, tcos, site_mean
    df = pd.DataFrame(f)
    df.insert(0, "site", y.name if y.name is not None else str(site_idx))
    df.insert(1, "site_idx", site_idx)
    df.insert(2, "origin_week", idx)
    df.insert(3, "target_week", tdates)
    df["y_next"] = np.append(v[1:], np.nan)                                       # NaN if unobserved / not yet known
    df["row_ok"] = np.arange(n) >= MIN_ORIGIN_INDEX
    ch = np.column_stack([filled, obs.astype(float), osin, ocos])                 # (n, 4) channels per week
    pad = np.vstack([np.repeat(ch[:1], lookback - 1, axis=0), ch])
    seq = sliding_window_view(pad, (lookback, ch.shape[1]))[:, 0].astype(np.float32)
    return df, seq


def build_features(series: dict, sites: list | None = None) -> FeatureSet:
    sites = list(sites) if sites is not None else sorted(series)
    dfs, seqs = [], []
    for s in series:
        ser = series[s].rename(s)
        d, q = site_features(ser, sites.index(s))
        dfs.append(d)
        seqs.append(q)
    return FeatureSet(pd.concat(dfs, ignore_index=True), np.concatenate(seqs, axis=0), sites)


def tab_matrix(fs_df: pd.DataFrame, sites: list) -> np.ndarray:
    """Tabular design matrix: engineered features + one-hot site indicators."""
    X = fs_df[TAB_COLS].to_numpy(float)
    oh = np.zeros((len(fs_df), len(sites)))
    oh[np.arange(len(fs_df)), fs_df["site_idx"].to_numpy(int)] = 1.0
    return np.hstack([X, oh])


def tab_columns(sites: list) -> list:
    return TAB_COLS + [f"site_{s}" for s in sites]


def dl_arrays(fs: FeatureSet, mask) -> tuple:
    d = fs.df[mask]
    seq = fs.seq[np.asarray(mask)]
    static = d[STATIC_COLS].to_numpy(np.float32)
    site = d["site_idx"].to_numpy(np.int64)
    y = d["y_next"].to_numpy(np.float32)
    return seq, static, site, y


# ------------------------------------------------------------------------------------------------------------------
# machine-learning models (scikit-learn)
# ------------------------------------------------------------------------------------------------------------------
def make_ml_models(seed: int = 42) -> "OrderedDict[str, object]":
    return OrderedDict([
        ("Ridge", Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=3.0))])),
        ("RandomForest", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.6, n_jobs=-1, random_state=seed)),
        ("HistGradientBoosting", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=10,
                                                               l2_regularization=1.0, random_state=seed)),
    ])


# ------------------------------------------------------------------------------------------------------------------
# deep-learning models (PyTorch)
# ------------------------------------------------------------------------------------------------------------------
if TORCH_OK:
    class _RNNNet(nn.Module):
        def __init__(self, kind, n_sites, seq_ch=4, static_dim=len(STATIC_COLS), hidden=32, emb=4, drop=0.1):
            super().__init__()
            cell = nn.LSTM if kind == "LSTM" else nn.GRU
            self.rnn = cell(seq_ch, hidden, batch_first=True)
            self.emb = nn.Embedding(n_sites, emb)
            self.head = nn.Sequential(nn.Linear(hidden + static_dim + emb, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

        def forward(self, seq, static, site):
            out, _ = self.rnn(seq)
            z = torch.cat([out[:, -1, :], static, self.emb(site)], dim=1)
            return torch.sigmoid(self.head(z)).squeeze(1)

    class _CNNNet(nn.Module):
        def __init__(self, n_sites, seq_ch=4, static_dim=len(STATIC_COLS), ch=32, emb=4, drop=0.1):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(seq_ch, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, ch, 3, padding=2, dilation=2), nn.ReLU())
            self.emb = nn.Embedding(n_sites, emb)
            self.head = nn.Sequential(nn.Linear(2 * ch + static_dim + emb, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

        def forward(self, seq, static, site):
            h = self.conv(seq.transpose(1, 2))
            z = torch.cat([h.mean(dim=2), h[:, :, -1], static, self.emb(site)], dim=1)
            return torch.sigmoid(self.head(z)).squeeze(1)


class DLRegressor:
    """Thin wrapper giving the three PyTorch networks a fit / predict interface (warm-start friendly)."""

    def __init__(self, kind: str, n_sites: int, hidden: int = 32, lr: float = 2e-3, wd: float = 1e-4, batch: int = 64, seed: int = 42):
        if not TORCH_OK:
            raise RuntimeError("PyTorch is not installed; install torch to use the deep-learning models.")
        self.kind, self.n_sites, self.hidden, self.lr, self.wd, self.batch, self.seed = kind, n_sites, hidden, lr, wd, batch, seed
        torch.manual_seed(seed)
        self.net = _CNNNet(n_sites, ch=hidden) if kind == "CNN1D" else _RNNNet(kind, n_sites, hidden=hidden)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=wd)
        self.loss_history: list = []

    def fit(self, seq, static, site, y, epochs: int) -> float:
        """Train for `epochs` more epochs (continues from the current weights). Returns seconds per epoch."""
        t0 = time.perf_counter()
        S, X, I, Y = (torch.from_numpy(a) for a in (seq, static, site, y))
        n = len(Y)
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            tot = 0.0
            for b in range(0, n, self.batch):
                j = perm[b:b + self.batch]
                self.opt.zero_grad()
                loss = torch.mean((self.net(S[j], X[j], I[j]) - Y[j]) ** 2)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                tot += loss.item() * len(j)
            self.loss_history.append(tot / n)
        return (time.perf_counter() - t0) / max(epochs, 1)

    @torch.no_grad() if TORCH_OK else (lambda f: f)
    def predict(self, seq, static, site) -> np.ndarray:
        self.net.eval()
        out = self.net(torch.from_numpy(np.array(seq, dtype=np.float32)), torch.from_numpy(np.array(static, dtype=np.float32)), torch.from_numpy(np.array(site, dtype=np.int64)))
        return np.clip(out.numpy(), 0.0, 1.0)

    # ---- size / cost descriptors ----
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def approx_macs(self, L: int = LOOKBACK) -> int:
        """Approximate multiply-accumulates for ONE prediction (weights only, biases/activations ignored)."""
        H, S, E = self.hidden, len(STATIC_COLS), 4
        if self.kind == "LSTM":
            core = L * 4 * H * (4 + H)
        elif self.kind == "GRU":
            core = L * 3 * H * (4 + H)
        else:
            core = L * (4 * 3 * H + H * 3 * H)
        head = ((2 * H if self.kind == "CNN1D" else H) + S + E) * 64 + 64
        return int(core + head)

    def state_bytes(self) -> int:
        import io
        buf = io.BytesIO()
        torch.save(self.net.state_dict(), buf)
        return buf.getbuffer().nbytes

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "kind": self.kind, "n_sites": self.n_sites, "hidden": self.hidden}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(ck["kind"], ck["n_sites"], hidden=ck["hidden"])
        m.net.load_state_dict(ck["state"])
        m.net.eval()
        return m


# ------------------------------------------------------------------------------------------------------------------
# compute monitoring
# ------------------------------------------------------------------------------------------------------------------
class PeakRSS(threading.Thread):
    """Samples this process' resident memory every 50 ms (captures native / BLAS / torch buffers too)."""

    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.proc, self.interval, self.evt = psutil.Process(os.getpid()), interval, threading.Event()
        self.peak = self.proc.memory_info().rss

    def run(self):
        while not self.evt.is_set():
            try:
                self.peak = max(self.peak, self.proc.memory_info().rss)
            except psutil.Error:
                pass
            self.evt.wait(self.interval)

    def stop(self):
        self.evt.set()
        self.join()


class Monitor:
    """Context manager: wall time, CPU time, RSS before / peak / after for a block of work."""

    def __init__(self):
        self.res = {}

    def __enter__(self):
        self.p = psutil.Process(os.getpid())
        self.rss0 = self.p.memory_info().rss
        self.cpu0 = sum(self.p.cpu_times()[:2])
        self.mon = PeakRSS()
        self.mon.start()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        wall = time.perf_counter() - self.t0
        self.mon.stop()
        rss1 = self.p.memory_info().rss
        self.res = dict(wall_s=wall, cpu_s=sum(self.p.cpu_times()[:2]) - self.cpu0, rss_start_mb=self.rss0 / 2**20,
                        peak_rss_mb=max(self.mon.peak, rss1) / 2**20, rss_end_mb=rss1 / 2**20)


def lifetime_peak_rss_mb() -> float:
    try:
        mi = psutil.Process(os.getpid()).memory_info()
        if hasattr(mi, "peak_wset"):
            return round(mi.peak_wset / 2**20, 1)
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 2**20 if sys.platform == "darwin" else r / 1024, 1)
    except Exception:
        return float("nan")


def system_info() -> dict:
    import sklearn
    d = dict(python=platform.python_version(), platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(),
             ram_gb=round(psutil.virtual_memory().total / 2**30, 1), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
             torch=(torch.__version__ if TORCH_OK else "not installed"))
    d["cuda_available"] = bool(TORCH_OK and torch.cuda.is_available())
    return d


# ------------------------------------------------------------------------------------------------------------------
# evaluation: point metrics, interval metrics, conformal intervals, bootstrap
# ------------------------------------------------------------------------------------------------------------------
def interval_score(y, lo, hi, alpha):
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def add_conformal_intervals(pred: pd.DataFrame, min_residuals: int = 20) -> pd.DataFrame:
    """Online split-conformal intervals. For a forecast made at origin O the radius is the (1-alpha) quantile of the
    absolute errors of the SAME model on forecasts whose target week is <= O (i.e. errors that were already known),
    pooled over sites. Early forecasts without enough known errors get no interval (NaN)."""
    out = pred.sort_values(["model", "origin_week"]).copy()
    for lvl in PI_LEVELS:
        out[f"lo{int(lvl * 100)}"], out[f"hi{int(lvl * 100)}"] = np.nan, np.nan
    for m, g in out.groupby("model"):
        err = (g["actual"] - g["forecast"]).abs().to_numpy()
        tgt, org = g["target_week"].to_numpy(), g["origin_week"].to_numpy()
        for pos, ix in enumerate(g.index):
            known = err[tgt <= org[pos]]
            if len(known) < min_residuals:
                continue
            for lvl in PI_LEVELS:
                k = min(len(known), int(math.ceil((len(known) + 1) * lvl)))
                q = np.sort(known)[k - 1]
                f = g.loc[ix, "forecast"]
                out.loc[ix, f"lo{int(lvl * 100)}"], out.loc[ix, f"hi{int(lvl * 100)}"] = max(0.0, f - q), min(1.0, f + q)
    return out


def point_metrics(d: pd.DataFrame, peak: float = PEAK_THRESHOLD, min_n_r2: int = 10) -> dict:
    """All point-forecast metrics for a block of predictions (columns: actual, forecast, mase_scale, train_mean, last_value)."""
    d = d.dropna(subset=["actual", "forecast"])
    n = len(d)
    out = dict(n=n)
    if n == 0:
        return out
    y, f = d["actual"].to_numpy(), d["forecast"].to_numpy()
    e = f - y
    sst = float(((y - d["train_mean"].to_numpy()) ** 2).sum())
    out.update(MAE=np.abs(e).mean(), MSE=(e ** 2).mean(), RMSE=math.sqrt((e ** 2).mean()), MedAE=float(np.median(np.abs(e))),
               MaxAE=float(np.abs(e).max()), Bias=e.mean(), MASE=float((np.abs(e) / d["mase_scale"].to_numpy()).mean()),
               WAPE=float(np.abs(e).sum() / max(y.sum(), 1e-9)), sMAPE=float(np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(f) + 1e-3))),
               R2_oos=(1 - (e ** 2).sum() / sst) if (n >= min_n_r2 and sst > 0) else np.nan)
    out["Pearson_r"] = float(np.corrcoef(y, f)[0, 1]) if n > 2 and np.std(y) > 0 and np.std(f) > 0 else np.nan
    if n > 2 and np.std(y) > 0 and np.std(f) > 0:
        from scipy.stats import spearmanr
        out["Spearman_rho"] = float(spearmanr(y, f)[0])
    else:
        out["Spearman_rho"] = np.nan
    if "last_value" in d:                                    # does the model get the direction of change right?
        dy, df_ = y - d["last_value"].to_numpy(), f - d["last_value"].to_numpy()
        mv = (np.abs(dy) > 1e-9) & (np.abs(df_) > 1e-9)           # direction undefined if the forecast equals the last value
        out["Direction_acc"] = float((np.sign(dy[mv]) == np.sign(df_[mv])).mean()) if mv.sum() >= 5 else np.nan
    ay, af = y >= peak, f >= peak                            # detection of "peak weeks"
    tp, fp, fn = int((ay & af).sum()), int((~ay & af).sum()), int((ay & ~af).sum())
    out.update(Peak_n=int(ay.sum()), Peak_precision=tp / (tp + fp) if tp + fp else np.nan, Peak_recall=tp / (tp + fn) if tp + fn else np.nan,
               Peak_F1=(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else np.nan)
    for lvl in PI_LEVELS:
        lo, hi = d.get(f"lo{int(lvl * 100)}"), d.get(f"hi{int(lvl * 100)}")
        if lo is not None and lo.notna().any():
            h = lo.notna() & hi.notna()
            yy = d.loc[h, "actual"]
            out[f"PI{int(lvl * 100)}_n"] = int(h.sum())
            out[f"PI{int(lvl * 100)}_coverage"] = float(((yy >= lo[h]) & (yy <= hi[h])).mean())
            out[f"PI{int(lvl * 100)}_median_width"] = float((hi[h] - lo[h]).median())
            out[f"PI{int(lvl * 100)}_interval_score"] = float(interval_score(yy, lo[h], hi[h], 1 - lvl).mean())
    return out


def metrics_table(pred: pd.DataFrame, by: list) -> pd.DataFrame:
    rows = []
    for keys, g in pred.groupby(by, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **point_metrics(g)})
    return pd.DataFrame(rows)


def paired_bootstrap(pred: pd.DataFrame, pairs: list, reps: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Paired bootstrap of the mean loss difference A - B on identical (site, origin) points, resampling whole sites."""
    rng = np.random.default_rng(seed)
    d = pred.copy()
    d["ae"], d["se"] = (d["forecast"] - d["actual"]).abs(), (d["forecast"] - d["actual"]) ** 2
    piv = d.pivot_table(index=["site", "origin_week"], columns="model", values=["ae", "se"])
    out = []
    for a, b in pairs:
        for met, lab in (("ae", "MAE"), ("se", "MSE")):
            if (met, a) not in piv.columns or (met, b) not in piv.columns:
                continue
            diff = (piv[(met, a)] - piv[(met, b)]).dropna()
            if len(diff) < 5:
                continue
            s, v = diff.index.get_level_values(0).to_numpy(), diff.to_numpy()
            us = pd.unique(s)
            ssum = np.array([v[s == u].sum() for u in us])
            sn = np.array([(s == u).sum() for u in us])
            pk = rng.integers(0, len(us), size=(reps, len(us)))
            st = ssum[pk].sum(1) / sn[pk].sum(1)
            lo, hi = np.percentile(st, [2.5, 97.5])
            out.append(dict(model_A=a, model_B=b, metric=lab, n_points=len(diff), mean_diff_A_minus_B=v.mean(), ci95_lo=lo, ci95_hi=hi,
                            significant_95=bool(lo > 0 or hi < 0), verdict=(a if hi < 0 else b if lo > 0 else "no clear difference")))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------------------
# rolling-origin experiment (ML + DL), one-week horizon
# ------------------------------------------------------------------------------------------------------------------
def run_experiment(fs: FeatureSet, points: pd.DataFrame, ml_names=None, dl_names=None, epochs_first: int = 40, epochs_ft: int = 12,
                   seed: int = 42, verbose: bool = True):
    """Re-train every model at every origin date and predict the points of that date.
    Returns (predictions, compute table, per-date training log, loss curves, final model objects at the last date)."""
    df = fs.df
    ml_names = list(ml_names) if ml_names is not None else MODELS_ML
    dl_names = [m for m in (dl_names if dl_names is not None else MODELS_DL)] if TORCH_OK else []
    dates = sorted(points["origin_week"].unique())
    key = {(s, o): i for i, (s, o) in enumerate(zip(df["site"], df["origin_week"]))}
    X_all = tab_matrix(df, fs.sites)
    preds, comp, trainlog, curves, finals = [], [], [], {}, {}
    base = points.copy()
    base["last_value"] = [df.at[key[(s, o)], "lag0"] for s, o in zip(base["site"], base["origin_week"])]

    def rows_for(d):
        pts = base[base["origin_week"] == d]
        return pts, np.array([key[(s, d)] for s in pts["site"]])

    def emit(model, pts, f):
        t = pts.copy()
        t["model"], t["forecast"] = model, np.clip(f, 0, 1)
        preds.append(t)

    # --- persistence reference (no training) ---
    with Monitor() as mon:
        for d in dates:
            pts, ix = rows_for(d)
            emit("Persistence", pts, df["lag0"].to_numpy()[ix])
    comp.append(dict(model="Persistence", family="reference", n_trainings=0, train_s_total=0.0, predict_s_total=mon.res["wall_s"], **{k: mon.res[k] for k in ("cpu_s", "peak_rss_mb")}))

    # --- ML models: fit from scratch at every origin date ---
    protos = make_ml_models(seed)
    for name in ml_names:
        tr_t, pr_t, n_samples = [], [], []
        with Monitor() as mon:
            for d in dates:
                m = ((df["target_week"] <= d) & df["y_next"].notna() & df["row_ok"]).to_numpy()
                model = clone(protos[name])
                t0 = time.perf_counter()
                model.fit(X_all[m], df.loc[m, "y_next"].to_numpy())
                tr_t.append(time.perf_counter() - t0)
                pts, ix = rows_for(d)
                t0 = time.perf_counter()
                f = model.predict(X_all[ix])
                pr_t.append(time.perf_counter() - t0)
                n_samples.append(int(m.sum()))
                emit(name, pts, f)
                trainlog.append(dict(model=name, origin_date=d, n_train_samples=int(m.sum()), train_s=tr_t[-1], epochs=np.nan))
        finals[name] = model
        comp.append(dict(model=name, family="ML", n_trainings=len(dates), train_s_total=sum(tr_t), train_s_mean=np.mean(tr_t), predict_s_total=sum(pr_t),
                         n_predictions=len(points), mean_train_samples=float(np.mean(n_samples)), **{k: mon.res[k] for k in ("cpu_s", "peak_rss_mb")}))
        if verbose:
            print(f"  {name}: {len(dates)} trainings, {sum(tr_t):.1f}s train, peak {mon.res['peak_rss_mb']:.0f} MB")

    # --- DL models: warm-started across origin dates (only ever trained on data available at those dates) ---
    for name in dl_names:
        tr_t, pr_t, n_samples = [], [], []
        net = DLRegressor(name, len(fs.sites), seed=seed)
        with Monitor() as mon:
            for k, d in enumerate(dates):
                m = ((df["target_week"] <= d) & df["y_next"].notna() & df["row_ok"]).to_numpy()
                seq, static, site, y = dl_arrays(fs, m)
                ep = epochs_first if k == 0 else epochs_ft
                t0 = time.perf_counter()
                net.fit(seq, static, site, y, ep)
                tr_t.append(time.perf_counter() - t0)
                pts, ix = rows_for(d)
                t0 = time.perf_counter()
                f = net.predict(fs.seq[ix], df.loc[ix, STATIC_COLS].to_numpy(np.float32), df.loc[ix, "site_idx"].to_numpy(np.int64))
                pr_t.append(time.perf_counter() - t0)
                n_samples.append(int(m.sum()))
                emit(name, pts, f)
                trainlog.append(dict(model=name, origin_date=d, n_train_samples=int(m.sum()), train_s=tr_t[-1], epochs=ep))
        curves[name], finals[name] = list(net.loss_history), net
        comp.append(dict(model=name, family="DL", n_trainings=len(dates), train_s_total=sum(tr_t), train_s_mean=np.mean(tr_t), predict_s_total=sum(pr_t),
                         n_predictions=len(points), mean_train_samples=float(np.mean(n_samples)), n_params=net.n_params(), approx_macs_per_pred=net.approx_macs(),
                         model_bytes=net.state_bytes(), total_epochs=len(net.loss_history), **{k: mon.res[k] for k in ("cpu_s", "peak_rss_mb")}))
        if verbose:
            print(f"  {name}: {len(dates)} trainings (warm start), {sum(tr_t):.1f}s train, {net.n_params():,} params, peak {mon.res['peak_rss_mb']:.0f} MB")
    pred = pd.concat(preds, ignore_index=True)
    return pred, pd.DataFrame(comp), pd.DataFrame(trainlog), curves, finals


# ------------------------------------------------------------------------------------------------------------------
# inference / scalability micro-benchmarks
# ------------------------------------------------------------------------------------------------------------------
def inference_benchmark(fs: FeatureSet, finals: dict, batch_sizes=(1, 32, 256, 1024), reps: int = 30) -> pd.DataFrame:
    df = fs.df
    X_all = tab_matrix(df, fs.sites)
    ok = np.flatnonzero(df["row_ok"].to_numpy())
    rows = []
    rng = np.random.default_rng(0)
    for name, model in finals.items():
        for bs in batch_sizes:
            ix = rng.choice(ok, size=bs, replace=True)
            if isinstance(model, DLRegressor):
                args = (fs.seq[ix], df.loc[ix, STATIC_COLS].to_numpy(np.float32), df.loc[ix, "site_idx"].to_numpy(np.int64))
                fn = lambda: model.predict(*args)
            else:
                Xb = X_all[ix]
                fn = lambda: model.predict(Xb)
            fn()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            ts = np.array(ts)
            rows.append(dict(model=name, batch_size=bs, latency_p50_ms=1000 * np.percentile(ts, 50), latency_p95_ms=1000 * np.percentile(ts, 95),
                             throughput_pred_per_s=bs / np.median(ts)))
    return pd.DataFrame(rows)


def training_scalability(fs: FeatureSet, last_date, fractions=(0.25, 0.5, 0.75, 1.0), epochs: int = 10, seed: int = 42) -> pd.DataFrame:
    """Training time versus number of training samples (all samples available at `last_date`, sub-sampled in time order)."""
    df = fs.df
    X_all = tab_matrix(df, fs.sites)
    m_all = np.flatnonzero(((df["target_week"] <= last_date) & df["y_next"].notna() & df["row_ok"]).to_numpy())
    protos = make_ml_models(seed)
    rows = []
    for fr in fractions:
        ix = m_all[: max(10, int(len(m_all) * fr))]
        for name, proto in protos.items():
            t0 = time.perf_counter()
            clone(proto).fit(X_all[ix], df["y_next"].to_numpy()[ix])
            rows.append(dict(model=name, family="ML", fraction=fr, n_samples=len(ix), train_s=time.perf_counter() - t0, epochs=np.nan))
        if TORCH_OK:
            mask = np.zeros(len(df), bool)
            mask[ix] = True
            seq, static, site, y = dl_arrays(fs, mask)
            for name in MODELS_DL:
                net = DLRegressor(name, len(fs.sites), seed=seed)
                t0 = time.perf_counter()
                net.fit(seq, static, site, y, epochs)
                rows.append(dict(model=name, family="DL", fraction=fr, n_samples=len(ix), train_s=time.perf_counter() - t0, epochs=epochs))
    return pd.DataFrame(rows)


def ml_param_count(model) -> float:
    """Size descriptor for the ML models: Ridge = coefficients + intercept, RandomForest = total tree nodes,
    HistGradientBoosting = total tree nodes over all boosting iterations (NaN if it cannot be determined)."""
    try:
        if isinstance(model, Pipeline):
            return float(model.named_steps["model"].coef_.size + 1)
        if hasattr(model, "estimators_"):
            return float(sum(e.tree_.node_count for e in model.estimators_))
        if hasattr(model, "_predictors"):
            return float(sum(p.nodes.shape[0] for stage in model._predictors for p in stage))
    except Exception:
        pass
    return float("nan")


def feature_importance(finals: dict, sites: list) -> pd.DataFrame:
    cols = tab_columns(sites)
    rows = []
    if "RandomForest" in finals:
        for c, v in zip(cols, finals["RandomForest"].feature_importances_):
            rows.append(dict(model="RandomForest", feature=c, importance=float(v), kind="impurity (normalised)"))
    if "Ridge" in finals:
        coefs = finals["Ridge"].named_steps["model"].coef_
        a = np.abs(coefs) / max(np.abs(coefs).sum(), 1e-12)
        for c, v, raw in zip(cols, a, coefs):
            rows.append(dict(model="Ridge", feature=c, importance=float(v), kind=f"|standardised coefficient| (signed={raw:+.4f})"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------
# deployment artifacts (used by train_final.py and by the Streamlit app)
# ------------------------------------------------------------------------------------------------------------------
def train_final_models(fs: FeatureSet, out_dir, residual_pool: pd.DataFrame | None = None, epochs: int = 40, seed: int = 42, verbose=True) -> dict:
    """Train all six models on EVERYTHING available (all sites, all weeks with a known next week) and save them."""
    import joblib
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = fs.df
    X_all = tab_matrix(df, fs.sites)
    m = (df["y_next"].notna() & df["row_ok"]).to_numpy()
    info = dict(sites=fs.sites, tab_columns=tab_columns(fs.sites), n_train_samples=int(m.sum()), last_training_week=str(df.loc[m, "target_week"].max().date()),
                phenophase=PHENOPHASE, horizon_weeks=1, lookback=LOOKBACK, trained_models=[], timing_s={}, system=system_info())
    for name, proto in make_ml_models(seed).items():
        t0 = time.perf_counter()
        model = clone(proto).fit(X_all[m], df.loc[m, "y_next"].to_numpy())
        info["timing_s"][name] = time.perf_counter() - t0
        joblib.dump(model, out / f"{name}.joblib", compress=3)
        info["trained_models"].append(name)
        if verbose:
            print(f"  saved {name} ({info['timing_s'][name]:.1f}s)")
    if TORCH_OK:
        seq, static, site, y = dl_arrays(fs, m)
        for name in MODELS_DL:
            net = DLRegressor(name, len(fs.sites), seed=seed)
            t0 = time.perf_counter()
            net.fit(seq, static, site, y, epochs)
            info["timing_s"][name] = time.perf_counter() - t0
            net.save(out / f"{name}.pt")
            info["trained_models"].append(name)
            if verbose:
                print(f"  saved {name} ({info['timing_s'][name]:.1f}s)")
    if residual_pool is not None and len(residual_pool):             # conformal radii from the out-of-sample backtest
        rad = {}
        for mname, g in residual_pool.groupby("model"):
            err = (g["actual"] - g["forecast"]).abs().to_numpy()
            rad[mname] = {str(int(l * 100)): float(np.sort(err)[min(len(err), int(math.ceil((len(err) + 1) * l))) - 1]) for l in PI_LEVELS}
        info["conformal_radius"] = rad
    (out / "meta.json").write_text(json.dumps(info, indent=2, default=str))
    return info


class Forecaster:
    """Loads the saved models and forecasts the week after the last observed week of any site series."""

    def __init__(self, art_dir):
        import joblib
        self.dir = Path(art_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.sites = self.meta["sites"]
        self.models = {}
        for name in self.meta["trained_models"]:
            if name in MODELS_ML:
                self.models[name] = joblib.load(self.dir / f"{name}.joblib")
                if hasattr(self.models[name], "n_jobs"):            # single-row inference is much faster without a thread pool
                    self.models[name].set_params(n_jobs=1)
            elif TORCH_OK and (self.dir / f"{name}.pt").exists():
                self.models[name] = DLRegressor.load(self.dir / f"{name}.pt")
        self.radius = self.meta.get("conformal_radius", {})

    def forecast_next_week(self, y: pd.Series, site: str, names=None) -> pd.DataFrame:
        if site not in self.sites:
            raise ValueError(f"site {site} was not part of the training data ({self.sites})")
        y = y.copy()
        y.name = site
        d, seq = site_features(y, self.sites.index(site))
        d["site"] = site
        i = len(d) - 1                                                   # origin = last observed/known week
        if i < MIN_ORIGIN_INDEX:
            raise ValueError("at least 53 weeks of history are needed for a forecast")
        row = d.iloc[[i]]
        out = []
        for name in (names or list(self.models)):
            mdl = self.models[name]
            if isinstance(mdl, DLRegressor):
                f = float(mdl.predict(seq[[i]], row[STATIC_COLS].to_numpy(np.float32), row["site_idx"].to_numpy(np.int64))[0])
            else:
                f = float(np.clip(mdl.predict(tab_matrix(row, self.sites))[0], 0, 1))
            r = dict(model=name, forecast=f, target_week=row["target_week"].iloc[0], origin_week=row["origin_week"].iloc[0])
            for lvl in PI_LEVELS:
                q = self.radius.get(name, {}).get(str(int(lvl * 100)))
                r[f"lo{int(lvl * 100)}"], r[f"hi{int(lvl * 100)}"] = (max(0.0, f - q), min(1.0, f + q)) if q is not None else (np.nan, np.nan)
            out.append(r)
        return pd.DataFrame(out)
