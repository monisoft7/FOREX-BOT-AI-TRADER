from __future__ import annotations

import numpy as np
import pandas as pd


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data["body_raw"] = data["close"] - data["open"]
    data["body"] = data["body_raw"].abs()
    data["upper_wick"] = data["high"] - data[["close", "open"]].max(axis=1)
    data["lower_wick"] = data[["close", "open"]].min(axis=1) - data["low"]
    data["range"] = (data["high"] - data["low"]).clip(lower=1e-9)
    data["body_ratio"] = data["body"] / data["range"]

    data["bullish"] = (data["body_raw"] > 0).astype(int)
    data["bearish"] = (data["body_raw"] < 0).astype(int)
    data["doji"] = (data["body_ratio"] <= 0.15).astype(int)

    data["hammer"] = (
        (data["lower_wick"] >= data["body"] * 2.0)
        & (data["upper_wick"] <= data["body"] * 1.1)
        & (data["body_ratio"] <= 0.45)
    ).astype(int)

    data["shooting_star"] = (
        (data["upper_wick"] >= data["body"] * 2.0)
        & (data["lower_wick"] <= data["body"] * 1.1)
        & (data["body_ratio"] <= 0.45)
    ).astype(int)

    prev_open = data["open"].shift(1)
    prev_close = data["close"].shift(1)
    prev_high = data["high"].shift(1)
    prev_low = data["low"].shift(1)

    prev_bullish = prev_close > prev_open
    prev_bearish = prev_close < prev_open

    data["engulfing_bull"] = (
        prev_bearish
        & (data["close"] > data["open"])
        & (data["open"] <= prev_close)
        & (data["close"] >= prev_open)
    ).astype(int)

    data["engulfing_bear"] = (
        prev_bullish
        & (data["close"] < data["open"])
        & (data["open"] >= prev_close)
        & (data["close"] <= prev_open)
    ).astype(int)

    data["inside_bar"] = ((data["high"] < prev_high) & (data["low"] > prev_low)).astype(int)
    data["outside_bar"] = ((data["high"] > prev_high) & (data["low"] < prev_low)).astype(int)

    data["rejection_score"] = np.where(
        data["bullish"] == 1,
        data["lower_wick"] / data["range"],
        data["upper_wick"] / data["range"],
    )
    return data
