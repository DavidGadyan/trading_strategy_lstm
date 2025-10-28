# training_utils.py

# pip install scikit-learn joblib pandas numpy tensorflow matplotlib

from __future__ import annotations
from typing import Tuple, Optional, Dict, Any, Union, Callable
from datetime import datetime
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # <-- added

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler  # <- added MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_recall_fscore_support
)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
import joblib

# Keras (for LSTM)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ---- import your data fetcher from the provided module ----
# If your file is actually named 'ceollect_data.py', change the import accordingly:
# from ceollect_data import fetch_price_data
from data_collector import *


# =========================
# Splitting
# =========================
def split_dataset(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    method: str = "time",           # "time" or "random"
    time_col: str = "datetime",
    shuffle_random_split: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Union[pd.Series, np.ndarray], Union[pd.Series, np.ndarray]]:
    """
    Split a dataset into train and test.

    method="time" keeps temporal order: the last `test_size` fraction becomes test.
    method="random" uses sklearn's train_test_split.

    Returns: X_train, X_test, y_train, y_test
    """
    assert target in df.columns, f"target '{target}' not in columns"
    assert 0 < test_size < 1, "test_size must be in (0,1)"

    y = df[target]
    X = df.drop(columns=[target])

    if method == "time":
        # sort by time to avoid leakage
        if time_col in X.columns:
            order = np.argsort(pd.to_datetime(X[time_col], utc=True, errors="ignore"))
            X = X.iloc[order].reset_index(drop=True)
            y = y.iloc[order].reset_index(drop=True)
            # If you do NOT want datetime as a feature, uncomment the next line:
            # X = X.drop(columns=[time_col], errors="ignore")
        n_total = len(X)
        n_test = max(1, int(n_total * test_size))
        split_idx = n_total - n_test
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        return X_train, X_test, y_train, y_test

    if method == "random":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=shuffle_random_split, stratify=None
        )
        return X_train, X_test, y_train, y_test

    raise ValueError("method must be 'time' or 'random'")


# =========================
# Save path builder
# =========================
def _sanitize_for_filename(text: str) -> str:
    """Make safe file parts: 'BTC/USDT' -> 'BTCUSDT', spaces->'_', keep alnum._- only."""
    text = text.replace("/", "")
    text = re.sub(r"\s+", "_", text)
    return re.sub(r"[^A-Za-z0-9._-]", "", text)

def build_model_save_path(
    model_name: str,
    ticker: str,
    interval: str,
    save_dir: str = "artifacts",
    ext: str = "joblib",
    use_utc: bool = True,
) -> str:
    """
    Create 'artifacts/<model>_<ticker>_<interval>_<YYYYmmdd_%H%M%S>.joblib'
    """
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S") if use_utc else datetime.now().strftime("%Y%m%d_%H%M%S")
    model_part = _sanitize_for_filename(model_name)
    ticker_part = _sanitize_for_filename(ticker)
    interval_part = _sanitize_for_filename(interval)
    fname = f"{model_part}_{ticker_part}_{interval_part}_{ts}.{ext}"
    os.makedirs(save_dir, exist_ok=True)
    return os.path.join(save_dir, fname)


# =========================
# Loss visualization (separate function)
# =========================
def save_loss_plot(
    history,
    base_artifact_path: Optional[str],
    print_prefix: str = "[RESULT]",
) -> str:
    """
    Save train/test loss curves as a PNG. Uses the base of `base_artifact_path`.
    Returns the PNG file path.
    """
    if base_artifact_path is None:
        os.makedirs("artifacts", exist_ok=True)
        base_artifact_path = os.path.join("artifacts", "model.joblib")
    base, _ext = os.path.splitext(base_artifact_path)
    loss_png = base + "_loss.png"

    plt.figure()
    plt.plot(history.history.get("loss", []), label="train")
    plt.plot(history.history.get("val_loss", []), label="test")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_png, dpi=150)
    plt.close()
    print(f"{print_prefix} Saved loss plot to: {os.path.abspath(loss_png)}")
    return loss_png


# =========================
# Train / evaluate / save
# =========================
def train_evaluate_save(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    X_test: pd.DataFrame,
    y_test: Union[pd.Series, np.ndarray],
    task: str = "regression",                 # "regression" or "classification"
    model_name: str = "auto",                 # "auto","rf","linear","lstm" (reg); "rf","logreg" (cls)
    model_kwargs: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
    print_prefix: str = "[RESULT]",
    plot_loss: bool = False,                  # <-- new toggle
) -> Dict[str, Any]:
    """
    Train a model, print evaluation metrics, and save it to disk.

    Returns: {"model": fitted_model_or_pipeline, "metrics": {...}, "save_path": <model file path>}
    """
    model_kwargs = model_kwargs or {}

    # ---------- LSTM branch (regression) ----------
    if model_name == "lstm":
        if task != "regression":
            raise ValueError("LSTM path currently supports task='regression' only.")
        # hyperparams
        timesteps: int = int(model_kwargs.get("timesteps", 20))
        units: int = int(model_kwargs.get("units", 100))
        epochs: int = int(model_kwargs.get("epochs", 100))
        batch_size: int = int(model_kwargs.get("batch_size", 32))
        verbose: int = int(model_kwargs.get("verbose", 2))
        shuffle: bool = bool(model_kwargs.get("shuffle", False))  # default False for time series

        # numpy arrays
        X_train_np = np.asarray(X_train, dtype=np.float32)
        X_test_np = np.asarray(X_test, dtype=np.float32)
        y_train_np = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
        y_test_np = np.asarray(y_test, dtype=np.float32).reshape(-1, 1)

        # scale X and y (fit on train only)
        x_scaler = MinMaxScaler()
        y_scaler = MinMaxScaler()
        X_train_sc = x_scaler.fit_transform(X_train_np)
        X_test_sc = x_scaler.transform(X_test_np)
        y_train_sc = y_scaler.fit_transform(y_train_np)
        y_test_sc = y_scaler.transform(y_test_np)

        # shape check
        n_features_total = X_train_sc.shape[1]
        if n_features_total % timesteps != 0:
            raise ValueError(
                f"Feature count ({n_features_total}) is not divisible by timesteps ({timesteps}). "
                f"Pass model_kwargs['timesteps'] accordingly."
            )
        n_features = n_features_total // timesteps

        # reshape to [samples, timesteps, features]
        X_train_seq = X_train_sc.reshape(-1, timesteps, n_features)
        X_test_seq = X_test_sc.reshape(-1, timesteps, n_features)

        # build model
        model = Sequential()
        model.add(LSTM(units, input_shape=(timesteps, n_features)))
        model.add(Dense(1))
        model.compile(loss="mae", optimizer="adam")

        # train
        history = model.fit(
            X_train_seq, y_train_sc,
            validation_data=(X_test_seq, y_test_sc),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            shuffle=shuffle,
        )

        # save artifacts (use save_path base)
        if save_path is None:
            os.makedirs("artifacts", exist_ok=True)
            save_path = os.path.join("artifacts", "model.joblib")  # base path for naming

        base, _ext = os.path.splitext(save_path)
        model_path = base + ".keras"
        x_scaler_path = base + "_x_scaler.joblib"
        y_scaler_path = base + "_y_scaler.joblib"

        # optional loss plot
        if plot_loss:
            save_loss_plot(history, save_path, print_prefix=print_prefix)

        # predict & inverse scale
        y_pred_sc = model.predict(X_test_seq, verbose=0)
        y_pred = y_scaler.inverse_transform(y_pred_sc).ravel()
        y_true = y_test_np.ravel()

        # metrics on original scale
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))
        metrics = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
        print(f"{print_prefix} Regression (LSTM) -> MAE: {mae:.6f} | RMSE: {rmse:.6f} | R2: {r2:.6f}")

        # persist
        model.save(model_path)
        joblib.dump(x_scaler, x_scaler_path)
        joblib.dump(y_scaler, y_scaler_path)

        print(f"{print_prefix} Saved LSTM model to: {os.path.abspath(model_path)}")
        print(f"{print_prefix} Saved X scaler to: {os.path.abspath(x_scaler_path)}")
        print(f"{print_prefix} Saved y scaler to: {os.path.abspath(y_scaler_path)}")

        return {"model": model, "metrics": metrics, "save_path": model_path}

    # ---------- Original sklearn branch ----------
    # choose model
    if task == "regression":
        if model_name in ("auto", "rf"):
            base_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, **model_kwargs)
            needs_scaler = False
        elif model_name == "linear":
            base_model = LinearRegression(**model_kwargs)
            needs_scaler = True
        else:
            raise ValueError("Unsupported model_name for regression. Use 'auto', 'rf', 'linear', or 'lstm'.")
    elif task == "classification":
        if model_name in ("auto", "rf"):
            base_model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, **model_kwargs)
            needs_scaler = False
        elif model_name == "logreg":
            base_model = LogisticRegression(max_iter=200, **model_kwargs)
            needs_scaler = True
        else:
            raise ValueError("Unsupported model_name for classification. Use 'auto','rf','logreg'.")
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    steps = []
    if needs_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", base_model))
    pipe = Pipeline(steps)

    # fit
    pipe.fit(X_train, y_train)

    # predict & metrics
    y_pred = pipe.predict(X_test)
    if task == "regression":
        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))
        metrics = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
        print(f"{print_prefix} Regression -> MAE: {mae:.6f} | RMSE: {rmse:.6f} | R2: {r2:.6f}")
    else:
        acc = float(accuracy_score(y_test, y_pred))
        pr, rc, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
        metrics = {"Accuracy": acc, "Precision_w": float(pr), "Recall_w": float(rc), "F1_w": float(f1)}
        print(f"{print_prefix} Classification -> Acc: {acc:.4f} | Prec_w: {pr:.4f} | Recall_w: {rc:.4f} | F1_w: {f1:.4f}")

    # save
    if save_path is None:
        # If caller forgets to build a path, make a generic one
        os.makedirs("artifacts", exist_ok=True)
        save_path = os.path.join("artifacts", "model.joblib")
    joblib.dump(pipe, save_path)
    print(f"{print_prefix} Saved model to: {os.path.abspath(save_path)}")

    return {"model": pipe, "metrics": metrics, "save_path": save_path}


# =========================
# End-to-end wrapper (fetch → feature/target → split → train → save)
# =========================
def train_evaluate_save_from_source(
    ticker: str,
    interval: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    lookback: Optional[str] = None,
    market: str = "auto",
    exchange_id: str = "binance",
    # feature/target
    feature_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    target_fn: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
    target_col: Optional[str] = None,
    drop_time_col_from_features: bool = False,
    # split
    test_size: float = 0.2,
    method: str = "time",
    time_col: str = "datetime",
    shuffle_random_split: bool = True,
    # training
    task: str = "regression",
    model_name: str = "auto",
    model_kwargs: Optional[Dict[str, Any]] = None,
    save_dir: str = "artifacts",
    print_prefix: str = "[RESULT]",
    plot_loss: bool = False,  # <-- new argument passed through
) -> Dict[str, Any]:
    """
    One call to handle: fetch -> optional features/target -> split -> train -> save.
    Auto-generates save_path = f"{model}_{ticker}_{interval}_{timestamp}.joblib"
    """
    # fetch raw OHLCV
    df = fetch_price_data(
        ticker=ticker,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        lookback=lookback,
        market=market,
        exchange_id=exchange_id,
    )
    if df.empty:
        raise ValueError("No data returned for the given parameters.")

    # feature engineering (optional)
    if feature_fn is not None:
        df = feature_fn(df.copy())

    # target
    if target_fn is not None:
        y = target_fn(df)
        df = df.copy()
        df["__target__"] = y
        target_col_final = "__target__"
    elif target_col is not None:
        if target_col not in df.columns:
            raise ValueError(f"target_col '{target_col}' not found in dataframe.")
        target_col_final = target_col
    else:
        raise ValueError("You must provide either target_fn or target_col.")

    # clean na
    df = df.dropna().reset_index(drop=True)

    # split
    X_train, X_test, y_train, y_test = split_dataset(
        df=df if not drop_time_col_from_features else df.drop(columns=[time_col], errors="ignore").assign(**{time_col: df[time_col]}),
        target=target_col_final,
        test_size=test_size,
        method=method,
        time_col=time_col,
        shuffle_random_split=shuffle_random_split,
    )

    # build save path with model/ticker/interval/timestamp
    save_path = build_model_save_path(
        model_name=model_name,
        ticker=ticker,
        interval=interval,
        save_dir=save_dir,
        ext="joblib",
        use_utc=True,
    )

    # train/eval/save
    result = train_evaluate_save(
        X_train=X_train.drop(columns=[time_col], errors="ignore"),
        y_train=y_train,
        X_test=X_test.drop(columns=[time_col], errors="ignore"),
        y_test=y_test,
        task=task,
        model_name=model_name,          # pass "lstm" here to use the new branch
        model_kwargs=model_kwargs,
        save_path=save_path,
        print_prefix=print_prefix,
        plot_loss=plot_loss,            # <-- pass through
    )

    # include splits in output for convenience
    result.update({"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test})
    return result