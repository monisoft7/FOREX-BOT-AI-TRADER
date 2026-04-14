from __future__ import annotations

import pandas as pd
import ta

from candle_features import add_candle_features
from config import timeframe_label_prefix


def enrich_timeframe(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy().sort_values("datetime").reset_index(drop=True)
    if len(data) < 220:
        raise ValueError(
            f"Timeframe data is too short ({len(data)} rows). "
            "At least ~220 rows are needed to compute EMA200 and ADX/ATR safely."
        )
    data = add_candle_features(data)

    data["ema20"] = ta.trend.ema_indicator(data["close"], window=20)
    data["ema50"] = ta.trend.ema_indicator(data["close"], window=50)
    data["ema200"] = ta.trend.ema_indicator(data["close"], window=200)
    data["ema20_slope"] = data["ema20"].diff(3)
    data["ema50_slope"] = data["ema50"].diff(3)

    data["rsi"] = ta.momentum.rsi(data["close"], window=14)

    macd = ta.trend.MACD(data["close"], window_slow=26, window_fast=12, window_sign=9)
    data["macd"] = macd.macd()
    data["macd_signal"] = macd.macd_signal()
    data["macd_hist"] = macd.macd_diff()

    data["adx"] = ta.trend.adx(data["high"], data["low"], data["close"], window=14)
    data["atr"] = ta.volatility.average_true_range(
        data["high"], data["low"], data["close"], window=14
    )
    data["atr_pct"] = data["atr"] / data["close"]
    data["returns_1"] = data["close"].pct_change(1)
    data["returns_3"] = data["close"].pct_change(3)

    data["trend_bias"] = (
        (data["close"] > data["ema50"]).astype(float) * 0.25
        + (data["ema50"] > data["ema200"]).astype(float) * 0.35
        + (data["ema20_slope"] > 0).astype(float) * 0.20
        + (data["ema50_slope"] > 0).astype(float) * 0.20
    )
    data["momentum_bias"] = (
        ((data["rsi"] - 50.0) / 50.0).clip(-1, 1) * 0.6
        + data["macd_hist"].fillna(0).clip(-1, 1) * 0.4
    )
    return data


def merge_timeframes(
    execution_df: pd.DataFrame,
    higher_timeframes: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    merged = execution_df.copy().sort_values("datetime")
    columns_to_merge = [
        "close",
        "ema20",
        "ema50",
        "ema200",
        "ema20_slope",
        "ema50_slope",
        "rsi",
        "adx",
        "atr",
        "atr_pct",
        "trend_bias",
        "momentum_bias",
        "doji",
        "hammer",
        "shooting_star",
        "engulfing_bull",
        "engulfing_bear",
    ]

    for timeframe, frame in higher_timeframes.items():
        prefix = timeframe_label_prefix(timeframe)
        ready = frame[["datetime", *columns_to_merge]].copy()
        ready = ready.rename(
            columns={column: f"{prefix}_{column}" for column in columns_to_merge}
        )
        merged = pd.merge_asof(
            merged.sort_values("datetime"),
            ready.sort_values("datetime"),
            on="datetime",
            direction="backward",
        )

    merged["session_hour"] = merged["datetime"].dt.hour
    return merged.dropna().reset_index(drop=True)
