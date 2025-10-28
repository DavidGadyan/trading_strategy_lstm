from data_collector import series_to_supervised, collect_data, read_dataset, get_filename, fetch_price_data, collect_and_save
from train_evaluate_save import  *

# # Crypto, last 90 days of 1h candles from Binance
# df_crypto = fetch_price_data("BTC/USDT", interval="1h", lookback="90d")
# print("df_crypto>>", df_crypto)

# # Stocks, last 2 years of daily candles from yfinance
# df_stock = fetch_price_data("AAPL", interval="1d", lookback="2y")
# print("df_stock>>", df_stock)

# # Explicit dates (UTC), weekly crypto candles
# df_w = fetch_price_data("ETH/USDT", interval="1w",
#                         start_date="2023-01-01", end_date="2025-01-01")
# print("df_w>>", df_w)

# # Save with your filename pattern
# csv_path = collect_and_save("BTC/USDT", interval="15m", lookback="7d")
# print("csv_path>>", csv_path)

# =========================
# Tiny example (remove or adapt in prod)
# =========================
if __name__ == "__main__":
    # Example features/target
    def make_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ret"] = df["close"].pct_change()
        df["ret_1"] = df["ret"].shift(1)
        df["ret_2"] = df["ret"].shift(2)
        df["vol_norm"] = df["volume"] / df["volume"].rolling(20).mean()
        return df

    def make_target_next_return(df: pd.DataFrame) -> pd.Series:
        return df["close"].pct_change().shift(-1)  # regression target: next candle return

    # Train on crypto with a time-based split
    out = train_evaluate_save_from_source(
        ticker="SOL/USDT",
        interval="1h",
        lookback="2y",
        market="crypto",
        feature_fn=None,                         # keep as-is
        target_fn=lambda df: df["close"].shift(-1),  # example target
        test_size=0.2,
        method="time",
        task="regression",
        model_name="lstm",
        model_kwargs={"timesteps": 1, "units": 100, "epochs": 25, "batch_size": 64, "verbose": 2, "shuffle": False},
        save_dir="artifacts",
        plot_loss=True,  # <- turn on PNG loss plot
    )

    print("Saved model:", out["save_path"])
