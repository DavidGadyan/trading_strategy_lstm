# predict.py
# pip install numpy pandas matplotlib joblib tensorflow

import argparse
import glob
import os
import re
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model

from data_collector import fetch_price_data, series_to_supervised


# ----------------- helpers -----------------
def _sanitize(text: str) -> str:
    text = text.replace("/", "")
    text = re.sub(r"\s+", "_", text)
    return re.sub(r"[^A-Za-z0-9._-]", "", text)

def _find_latest_model_base(symbol: str, interval: str, artifacts_dir: str = "artifacts") -> str:
    """
    Return base path without extension for latest LSTM model:
    e.g. artifacts/lstm_BTCUSDT_1h_20251028_121530
    """
    sym = _sanitize(symbol)
    iv = _sanitize(interval)
    pattern = os.path.join(artifacts_dir, f"lstm_{sym}_{iv}_*.keras")
    candidates = glob.glob(pattern)
    if not candidates:
        raise FileNotFoundError(f"No LSTM models found for {symbol=} {interval=} under {artifacts_dir}/")
    # Prefer timestamp in filename, fallback to mtime
    def _stamp(p: str) -> str:
        m = re.search(r"_(\d{8}_\d{6})\.keras$", p)
        return m.group(1) if m else "00000000_000000"
    candidates.sort(key=lambda p: (_stamp(p), os.path.getmtime(p)))
    latest = candidates[-1]
    base, _ = os.path.splitext(latest)
    return base  # without extension

def _get_model_expected_shape(model) -> Tuple[int, int]:
    """
    Returns (timesteps, n_features) from model.input_shape = (None, T, F)
    """
    ishape = model.input_shape
    if not isinstance(ishape, tuple) or len(ishape) < 3:
        raise ValueError(f"Unexpected model.input_shape: {ishape}")
    timesteps = int(ishape[1])
    n_features = int(ishape[2])
    if timesteps <= 0 or n_features <= 0:
        raise ValueError(f"Non-positive shape from model.input_shape: {ishape}")
    return timesteps, n_features


# ----------------- core -----------------
def predict_recent(
    symbol: str,
    interval: str,
    n_predict: int = 50,
    artifacts_dir: str = "artifacts",
    lookback: str = "365d",
    target_col: str = "average",              # target feature should be FIRST in feature_cols
    feature_cols: Optional[List[str]] = None, # default is [target, open, high, low, close, volume] if present
    show_plot: bool = False,
) -> dict:
    """
    Use the most recent LSTM for (symbol, interval) to predict the last n_predict points.
    Saves a PNG plot next to the model.
    """
    # 1) Load artifacts
    base = _find_latest_model_base(symbol, interval, artifacts_dir=artifacts_dir)
    model_path = base + ".keras"
    x_scaler_path = base + "_x_scaler.joblib"
    y_scaler_path = base + "_y_scaler.joblib"

    model = load_model(model_path)
    x_scaler = joblib.load(x_scaler_path)
    y_scaler = joblib.load(y_scaler_path)

    # 2) Read model's expected shape
    timesteps, n_features = _get_model_expected_shape(model)
    expected_flat_features = timesteps * n_features
    if getattr(x_scaler, "n_features_in_", None) != expected_flat_features:
        raise ValueError(
            f"X-scaler feature count {getattr(x_scaler, 'n_features_in_', None)} "
            f"does not match model expectation {expected_flat_features} = timesteps({timesteps})*n_features({n_features})."
        )

    # 3) Fetch fresh market data
    df = fetch_price_data(
        ticker=symbol,
        interval=interval,
        lookback=lookback,
        market="auto",
        exchange_id="binance",
    )
    if df.empty:
        raise ValueError("No market data returned. Try a longer --lookback.")

    # 4) Feature selection/order. Ensure target first.
    df = df.copy()
    if target_col == "average":
        df["average"] = (df["high"] + df["low"]) / 2.0

    if feature_cols is None:
        # default order
        order = [target_col, "open", "high", "low", "close", "volume"]
        seen = set()
        feature_cols = [c for c in order if c in df.columns and not (c in seen or seen.add(c))]
    # Validate count
    if len(feature_cols) != n_features:
        raise ValueError(
            f"Model expects n_features={n_features} per timestep, but feature_cols has {len(feature_cols)}.\n"
            f"feature_cols={feature_cols}"
        )

    # 5) Window into supervised
    base_feats = df[feature_cols].astype("float32").values
    sup = series_to_supervised(base_feats, n_in=timesteps, n_out=1)
    if sup.empty:
        raise ValueError("series_to_supervised produced no rows. Increase --lookback or reduce model window.")
    # first timesteps are lost to lagging
    # flat X
    X_flat = sup.iloc[:, : expected_flat_features].values.astype("float32")

    # y_true aligned to var1(t) (first feature at current time)
    if "var1(t)" in sup.columns:
        y_true = sup["var1(t)"].values.astype("float32")
    else:
        # position fallback: first column of the output block
        y_true = sup.iloc[:, expected_flat_features + 0].values.astype("float32")

    # timestamps aligned
    t_index = pd.to_datetime(df["datetime"], utc=True).iloc[timesteps: timesteps + len(sup)]

    # 6) Scale & reshape for LSTM
    X_sc = x_scaler.transform(X_flat)
    X_seq = X_sc.reshape(-1, timesteps, n_features)

    # 7) Predict and inverse-scale
    y_pred_sc = model.predict(X_seq, verbose=0)
    y_pred = y_scaler.inverse_transform(y_pred_sc).ravel()

    # 8) Evaluate on last n_predict points
    n = max(1, min(int(n_predict), len(y_true)))
    y_true_last = y_true[-n:]
    y_pred_last = y_pred[-n:]
    t_last = t_index.iloc[-n:]

    mae = float(np.mean(np.abs(y_true_last - y_pred_last)))
    rmse = float(np.sqrt(np.mean((y_true_last - y_pred_last) ** 2)))
    ss_res = float(np.sum((y_true_last - y_pred_last) ** 2))
    ss_tot = float(np.sum((y_true_last - np.mean(y_true_last)) ** 2)) if len(y_true_last) > 1 else 0.0
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    mape = float(np.mean(np.abs((y_true_last - y_pred_last) / np.maximum(1e-12, np.abs(y_true_last)))) * 100.0)

    # 9) Plot
    png_path = base + f"_pred_last{n}.png"
    plt.figure(figsize=(10, 5))
    plt.plot(t_last, y_true_last, label="Actual")
    plt.plot(t_last, y_pred_last, label="Predicted")
    plt.title(f"{symbol} {interval} | Last {n} predictions")
    plt.xlabel("Time")
    plt.ylabel(target_col)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()

    print(f"[PREDICT] Using model: {os.path.abspath(model_path)}")
    print(f"[PREDICT] Saved plot to: {os.path.abspath(png_path)}")
    print(f"[PREDICT] MAE: {mae:.6f} | RMSE: {rmse:.6f} | R2: {r2:.6f} | MAPE: {mape:.4f}%")

    return {
        "model_path": model_path,
        "png_path": png_path,
        "metrics": {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape},
        "timesteps": timesteps,
        "n_features": n_features,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "n_predict": n,
        "timestamps": t_last,
        "y_true": y_true_last,
        "y_pred": y_pred_last,
    }


# ----------------- CLI -----------------
def parse_args():
    p = argparse.ArgumentParser(description="Predict last N points with latest LSTM for a symbol/interval.")
    p.add_argument("--symbol", type=str, required=True, help='e.g. "BTC/USDT" or "AAPL"')
    p.add_argument("--interval", type=str, required=True, help='e.g. "1h", "1d"')
    p.add_argument("--n-predict", type=int, default=50, help="How many most-recent points to evaluate/plot.")
    p.add_argument("--lookback", type=str, default="365d", help='Data lookback, e.g. "365d", "2y".')
    p.add_argument("--artifacts-dir", type=str, default="artifacts", help="Where models are saved.")
    p.add_argument("--target-col", type=str, default="average", help="Target feature (first in feature set).")
    p.add_argument(
        "--feature-cols",
        type=str,
        default="",
        help='Comma-separated custom features, first must be target. '
             'Default uses [target,open,high,low,close,volume] if present.',
    )
    p.add_argument("--show-plot", action="store_true", help="Show the plot interactively.")
    return p.parse_args()


def main():
    args = parse_args()
    feature_cols = [c.strip() for c in args.feature_cols.split(",") if c.strip()] if args.feature_cols else None
    predict_recent(
        symbol=args.symbol,
        interval=args.interval,
        n_predict=args.n_predict,
        artifacts_dir=args.artifacts_dir,
        lookback=args.lookback,
        target_col=args.target_col,
        feature_cols=feature_cols,
        show_plot=args.show_plot,
    )


if __name__ == "__main__":
    main()
 

 ## python predict.py --symbol "BTC/USDT" --interval 1h --target-col close --feature-cols "close,open,high,low,volume" --n-predict 10 --show-plot