"""
train_final.py - train the six deployment models (3 ML + 3 DL) on all available data and write them to ./artifacts.

Usage:
    python train_final.py --weekly data/weekly_prevalence_open_flowers.csv --backtest la2_ml_outputs/ml_dl_predictions.csv --epochs 40

--backtest is optional; when given, the out-of-sample back-test errors are used to compute the conformal prediction-interval radii
that the Streamlit app shows around each forecast.
"""
import argparse
from pathlib import Path

import pandas as pd

import la2_core as core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", default="data/weekly_prevalence_open_flowers.csv")
    ap.add_argument("--backtest", default="la2_ml_outputs/ml_dl_predictions.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    series = core.series_by_site(core.load_weekly(a.weekly))
    fs = core.build_features(series, sorted(series))
    pool = None
    if Path(a.backtest).exists():
        pool = pd.read_csv(a.backtest, parse_dates=["origin_week", "target_week"])
        pool = pool[pool["model"].isin(core.MODELS_ML + core.MODELS_DL)]
    info = core.train_final_models(fs, a.out, residual_pool=pool, epochs=a.epochs, seed=a.seed)
    print("trained:", info["trained_models"], "| samples:", info["n_train_samples"], "| last training week:", info["last_training_week"])


if __name__ == "__main__":
    main()
