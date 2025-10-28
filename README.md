# Trading Strategy LSTM Toolkit 📈🧠

A complete toolkit for fetching financial data, training models, evaluating predictions, and forecasting future price movements using **LSTM neural networks** and **machine learning**.

Supports:
✅ Crypto (via Binance / ccxt)  
✅ Stocks (via yfinance)  

---

## 📁 Project Structure



```
├─ data_collector.py # Fetch OHLCV data + lag → supervised conversion
├─ training_utils.py # LSTM/RF training + evaluation + metrics + plots
├─ predict.py # Test predictions on recent real candles
├─ predict_future.py # Forecast multiple steps into the future
├─ artifacts/ # Saved models, scalers, charts
└─ README.md # You are here 🚀
```

---

## ⚙️ Installation

```bash
pip install pandas numpy python-dateutil joblib
pip install ccxt yfinance
pip install scikit-learn
pip install tensorflow matplotlib


Optional for Windows plotting:

import matplotlib
matplotlib.use("TkAgg")

📡 Fetch Price Data
from data_collector import fetch_price_data

df = fetch_price_data(
    ticker="BTC/USDT",
    interval="1h",
    lookback="90d"
)
print(df.head())


✅ Returns: datetime, open, high, low, close, volume (UTC)

Convert series to supervised format:

from data_collector import series_to_supervised
supervised = series_to_supervised(df[['close']].values, n_in=20, n_out=1)

🏋️‍♂️ Train Model

Use train_evaluate_save_from_source() to:
➡ Fetch data
➡ Build features
➡ Train model
➡ Evaluate
➡ Save artifacts

from training_utils import train_evaluate_save_from_source

train_evaluate_save_from_source(
    ticker="BTC/USDT",
    interval="1h",
    lookback="365d",
    task="regression",
    model_name="lstm",
    model_kwargs={
        "timesteps": 20,
        "units": 100,
        "epochs": 50,
        "batch_size": 32,
        "verbose": 2,
        "shuffle": False
    },
    save_dir="artifacts",
    plot_loss=True
)
```

📌 Saved artifacts example:

artifacts/lstm_BTCUSDT_1h_20250101_120000.keras
artifacts/lstm_BTCUSDT_1h_20250101_120000_x_scaler.joblib
artifacts/lstm_BTCUSDT_1h_20250101_120000_y_scaler.joblib
artifacts/lstm_BTCUSDT_1h_20250101_120000_loss.png

🔍 Predict Recent (Backtest)

Evaluates how well the trained model predicts recent true values:
```
python predict.py --symbol "BTC/USDT" --interval 1h \
  --n-predict 100 \
  --target-col average \
  --feature-cols "average,open,high,low,close" \
  --show-plot
```

📊 Output:

artifacts/..._pred_last100.png
MAE, RMSE, R2, MAPE shown in terminal

🔮 Predict Future (Forecasting)

Multi-step recursive forecasting of unseen future candles:
```
python predict_future.py --symbol "BTC/USDT" --interval 1h \
  --n-future 48 \
  --target-col average \
  --feature-cols "average,open,high,low,close" \
  --inset-last 24 \
  --show-plot
```

✅ Features:

Future prediction line

Context history of recent real candles

Inset zoom panel: last 24 + next 24 intervals

📁 Saved:

artifacts/..._forecast_48.png

🧠 Feature Alignment Rules (IMPORTANT)

For LSTMs:

Requirement	Meaning
🥇 Target first	ex: "average,open,high,low,close"
timesteps * n_features == scaler.n_features_in_	shapes must match
Same features & order in training + prediction	otherwise model = confused blob 🤖

Common setup:

--target-col average --feature-cols "average,open,high,low,close"

📊 Metrics Reference
Metric	Description
MAE	Mean Absolute Error
RMSE	Penalizes big mistakes more
R²	% of variance explained
MAPE	% relative error
🔧 Troubleshooting
Issue	Fix
Feature mismatch	Fix --feature-cols to match training
Plot not showing	Add --show-plot
Not enough data	Increase --lookback
Model input mismatch	Check model input shape from scaler/model
🚀 Full Workflow Example
# Train
```
python -c "from training_utils import train_evaluate_save_from_source;
train_evaluate_save_from_source(
  ticker='BTC/USDT',
  interval='1h',
  lookback='365d',
  task='regression',
  model_name='lstm',
  model_kwargs={'timesteps':20,'units':100,'epochs':50,'batch_size':32,'verbose':2},
  plot_loss=True
)"
```
# Backtest / recent predict
```
python predict.py --symbol "BTC/USDT" --interval 1h \
  --n-predict 100 --target-col average \
  --feature-cols "average,open,high,low,close" \
  --show-plot
```
# Forecast into future
```
python predict_future.py --symbol "BTC/USDT" --interval 1h \
  --n-future 48 --inset-last 24 \
  --target-col average \
  --feature-cols "average,open,high,low,close" \
  --show-plot
```

✅ Summary
Task	Script
Data Fetch	data_collector.py
Train + Save Model	training_utils.py
Evaluate Recent Performance	predict.py
Forecast Future Movement	predict_future.py

You now have a complete ML pipeline for algorithmic trading research.

💌 Contributions & Upgrades Welcome

Ideas:

Support multiple exchanges dynamically

Auto hyperparameter optimization

Live trading module with Bybit/Binance
