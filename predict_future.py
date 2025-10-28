# predict_future.py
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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # <-- NEW

from data_collector import fetch_price_data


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

def _interval_to_offset(interval: str) -> pd.tseries.offsets.BaseOffset:
    """
    Map '1m','5m','15m','30m','1h','2h','4h','6h','12h','1d','3d','1w','1mo'
    to a pandas DateOffset.
    """
    m = interval.lower()
    mapping = {
        "1m": "1min", "2m": "2min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
        "60m": "60min", "90m": "90min",
        "1h": "1H", "2h": "2H", "4h": "4H", "6h": "6H", "8h": "8H", "12h": "12H",
        "1d": "1D", "3d": "3D",
        "1w": "7D",
        "1mo": "1M", "3mo": "3M",
    }
    key = mapping.get(m, None)
    if key is None:
        try:
            return pd.tseries.frequencies.to_offset(m)
        except Exception:
            raise ValueError(f"Unsupported interval '{interval}' for future timestamp generation.")
    return pd.tseries.frequencies.to_offset(key)


# ----------------- core -----------------
def predict_future(
    symbol: str,
    interval: str,
    n_future: int = 20,
    artifacts_dir: str = "artifacts",
    lookback: str = "365d",
    target_col: str = "average",               # target feature should be FIRST in feature_cols
    feature_cols: Optional[List[str]] = None,  # default: [target, open, high, low, close, volume] if present
    fill_mode: str = "carry",                  # how to fill unknown future non-target features: "carry" or "repeat_target"
    show_plot: bool = False,
    inset_last: int = 24,                      # <-- NEW: number of recent observed points in inset
) -> dict:
    """
    Predict n_future steps ahead recursively with the latest LSTM for (symbol, interval).
    Saves a PNG of recent actuals + future predictions next to the model.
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

    # 3) Fetch seed data
    df = fetch_price_data(
        ticker=symbol,
        interval=interval,
        lookback=lookback,
        market="auto",
        exchange_id="binance",
    )
    if df.empty:
        raise ValueError("No market data returned. Try a longer lookback.")

    df = df.copy()
    if target_col == "average":
        df["average"] = (df["high"] + df["low"]) / 2.0

    # Default feature order: target first
    if feature_cols is None:
        order = [target_col, "open", "high", "low", "close", "volume"]
        seen = set()
        feature_cols = [c for c in order if c in df.columns and not (c in seen or seen.add(c))]
    if len(feature_cols) != n_features:
        raise ValueError(
            f"Model expects n_features={n_features} per timestep, but feature_cols has {len(feature_cols)}.\n"
            f"feature_cols={feature_cols}"
        )

    # Need at least timesteps rows to seed window
    if len(df) < timesteps:
        raise ValueError(f"Not enough rows to seed. Need at least {timesteps}, have {len(df)}.")

    # 4) Build the last observed window (unscaled), shape (timesteps, n_features)
    last_window_unscaled = df[feature_cols].astype("float32").values[-timesteps:, :]
    # Keep a copy of the last observed timestamps for context plotting
    t_recent = pd.to_datetime(df["datetime"], utc=True)
    t_seed_end = t_recent.iloc[-1]

    # 5) Recursive forecasting
    preds = []
    window_unscaled = last_window_unscaled.copy()

    for _ in range(n_future):
        flat = window_unscaled.reshape(1, -1)
        flat_sc = x_scaler.transform(flat)
        x_seq = flat_sc.reshape(1, timesteps, n_features)
        y_next_sc = model.predict(x_seq, verbose=0)
        y_next = y_scaler.inverse_transform(y_next_sc)[0, 0]
        preds.append(float(y_next))

        # roll window: drop oldest, append new row
        next_row = window_unscaled[-1, :].copy()
        next_row[0] = y_next

        if fill_mode == "repeat_target":
            next_row[1:] = y_next
        # else "carry": leave non-target features unchanged

        window_unscaled = np.vstack([window_unscaled[1:], next_row])

    preds = np.array(preds, dtype="float32")

    # 6) Build future timestamps
    step = _interval_to_offset(interval)
    t_future_start = t_seed_end + step
    future_index = pd.date_range(t_future_start, periods=n_future, freq=step)

    # 7) Plot: recent actuals + future predictions
    # Context: last `timesteps` observed target values
    actual_tail = df[target_col].values[-timesteps:]
    actual_time_tail = t_recent.iloc[-timesteps:]

    png_path = base + f"_forecast_{n_future}.png"
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(actual_time_tail, actual_tail, label="Actual (context)")
    ax.plot(future_index, preds, label="Forecast", linestyle="--")
    ax.set_title(f"{symbol} {interval} | {n_future}-step forecast")
    ax.set_xlabel("Time")
    ax.set_ylabel(target_col)
    ax.legend()
    plt.tight_layout()

    # 7b) Inset: last 24 observed intervals (or fewer) + first min(24, n_future) forecasts
    last_n = max(1, min(inset_last, len(df)))
    inset_obs_time = t_recent.iloc[-last_n:]
    inset_obs_vals = df[target_col].values[-last_n:]
    inset_pred_n = min(inset_last, n_future)
    inset_pred_time = future_index[:inset_pred_n]
    inset_pred_vals = preds[:inset_pred_n]

    axins = inset_axes(ax, width="45%", height="45%", loc="upper left", borderpad=1.0)
    axins.plot(inset_obs_time, inset_obs_vals, label="Actual (last)", linewidth=1.5)
    axins.plot(inset_pred_time, inset_pred_vals, label="Forecast (next)", linestyle="--", linewidth=1.5)
    axins.set_title(f"Last {last_n} & Next {inset_pred_n}", fontsize=9)
    # tidy inset ticks
    for label in axins.get_xticklabels():
        label.set_rotation(30)
        label.set_fontsize(8)
    for label in axins.get_yticklabels():
        label.set_fontsize(8)

    plt.savefig(png_path, dpi=150)
    print(f"[FORECAST] Saved plot to: {os.path.abspath(png_path)}")

    return {
        "model_path": model_path,
        "forecast_png": png_path,
        "timesteps": timesteps,
        "n_features": n_features,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "n_future": n_future,
        "future_timestamps": future_index,
        "y_future": preds,
    }


# ----------------- CLI -----------------
def parse_args():
    p = argparse.ArgumentParser(description="Forecast future periods with the latest LSTM for a symbol/interval.")
    p.add_argument("--symbol", type=str, required=True, help='e.g. "BTC/USDT" or "AAPL"')
    p.add_argument("--interval", type=str, required=True, help='e.g. "1h", "1d"')
    p.add_argument("--n-future", type=int, default=20, help="How many future steps to forecast.")
    p.add_argument("--lookback", type=str, default="365d", help='Data lookback to seed the window, e.g. "365d".')
    p.add_argument("--artifacts-dir", type=str, default="artifacts", help="Where models are saved.")
    p.add_argument("--target-col", type=str, default="average", help="Target feature (first in feature set).")
    p.add_argument(
        "--feature-cols",
        type=str,
        default="",
        help='Comma-separated custom features, first must be target. '
             'Default uses [target,open,high,low,close,volume] if present.',
    )
    p.add_argument(
        "--fill-mode",
        type=str,
        default="carry",
        choices=["carry", "repeat_target"],
        help='How to fill unknown future non-target features. "carry" holds last values; '
             '"repeat_target" copies the predicted target into all features.',
    )
    p.add_argument("--inset-last", type=int, default=24, help="How many recent observed intervals to show in the inset.")  # <-- NEW
    p.add_argument("--show-plot", action="store_true", help="Show the plot interactively.")
    return p.parse_args()


def main():
    args = parse_args()
    feature_cols = [c.strip() for c in args.feature_cols.split(",") if c.strip()] if args.feature_cols else None
    out = predict_future(
        symbol=args.symbol,
        interval=args.interval,
        n_future=args.n_future,
        artifacts_dir=args.artifacts_dir,
        lookback=args.lookback,
        target_col=args.target_col,
        feature_cols=feature_cols,
        fill_mode=args.fill_mode,
        show_plot=args.show_plot,
        inset_last=args.inset_last,
    )
    if args.show_plot:
        plt.show()


if __name__ == "__main__":
    main()
