from __future__ import annotations

import pandas as pd

from config import BotConfig
from schemas import RegimeAssessment


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _pick_extreme(series: pd.Series | None, fallback: pd.Series) -> pd.Series:
    if series is None or series.dropna().empty:
        return fallback
    return series


def assess_market_regime(
    history: pd.DataFrame,
    config: BotConfig,
    spread_pips: float | None = None,
) -> RegimeAssessment:
    latest = history.iloc[-1]
    adx = float(latest.get("adx", 0.0) or 0.0)
    atr = float(latest.get("atr", 0.0) or 0.0)
    atr_pct = float(latest.get("atr_pct", 0.0) or 0.0)
    close = float(latest.get("close", 0.0) or 0.0)
    ema20 = float(latest.get("ema20", close) or close)
    ema50 = float(latest.get("ema50", close) or close)
    ema200 = float(latest.get("ema200", close) or close)
    ema20_slope = float(latest.get("ema20_slope", 0.0) or 0.0)
    ema50_slope = float(latest.get("ema50_slope", 0.0) or 0.0)
    current_range = float(latest.get("range", 0.0) or 0.0)

    reasons: list[str] = []
    metrics = {
        "adx": round(adx, 4),
        "atr": round(atr, 6),
        "atr_pct": round(atr_pct, 6),
        "spread_pips": round(float(spread_pips), 4) if spread_pips is not None else None,
        "close": round(close, 6),
        "range": round(current_range, 6),
    }

    max_spread = float(config.risk.max_spread_pips)
    if spread_pips is not None and max_spread > 0:
        spread_ratio = float(spread_pips) / max_spread
        metrics["spread_ratio"] = round(spread_ratio, 4)
        if spread_ratio >= float(config.regime.degraded_spread_ratio):
            reasons.append("spread is near or above degraded threshold")
            confidence = _clip(spread_ratio)
            summary = f"degraded regime: spread ratio {spread_ratio:.2f} is too high"
            return RegimeAssessment(
                name="degraded",
                confidence=confidence,
                market_quality_multiplier=float(config.regime.degraded_market_quality_multiplier),
                risk_multiplier=float(config.regime.degraded_risk_multiplier),
                block_entries=bool(config.regime.block_degraded),
                reasons=reasons,
                metrics=metrics,
                summary=summary,
            )

    if atr <= 0 or close <= 0:
        reasons.append("market volatility inputs are invalid")
        return RegimeAssessment(
            name="degraded",
            confidence=1.0,
            market_quality_multiplier=float(config.regime.degraded_market_quality_multiplier),
            risk_multiplier=float(config.regime.degraded_risk_multiplier),
            block_entries=bool(config.regime.block_degraded),
            reasons=reasons,
            metrics=metrics,
            summary="degraded regime: ATR or close input is invalid",
        )

    lookback = max(2, min(int(config.regime.breakout_lookback_bars), len(history)))
    window = history.tail(lookback)
    prior_window = window.iloc[:-1] if len(window) > 1 else window
    high_source = prior_window["high"] if "high" in prior_window.columns else prior_window["close"]
    low_source = prior_window["low"] if "low" in prior_window.columns else prior_window["close"]
    prior_high = float(_pick_extreme(high_source, prior_window["close"]).max())
    prior_low = float(_pick_extreme(low_source, prior_window["close"]).min())
    breakout_buffer = atr * float(config.regime.breakout_close_buffer_atr)
    bullish_breakout = close >= prior_high + breakout_buffer
    bearish_breakout = close <= prior_low - breakout_buffer
    metrics["prior_high"] = round(prior_high, 6)
    metrics["prior_low"] = round(prior_low, 6)
    metrics["breakout_buffer"] = round(breakout_buffer, 6)

    bullish_trend = close > ema20 > ema50 > ema200 and ema20_slope > 0 and ema50_slope > 0
    bearish_trend = close < ema20 < ema50 < ema200 and ema20_slope < 0 and ema50_slope < 0
    aligned_trend = bullish_trend or bearish_trend

    if (bullish_breakout or bearish_breakout) and adx >= float(config.regime.range_adx_threshold):
        reasons.append("close pushed beyond recent range with sufficient ADX")
        confidence = _clip(0.65 + ((adx - float(config.regime.range_adx_threshold)) / 25.0))
        direction = "bullish" if bullish_breakout else "bearish"
        return RegimeAssessment(
            name="breakout",
            confidence=confidence,
            market_quality_multiplier=float(config.regime.breakout_market_quality_multiplier),
            risk_multiplier=float(config.regime.breakout_risk_multiplier),
            reasons=reasons,
            metrics={**metrics, "direction": direction},
            summary=f"breakout regime: {direction} break beyond recent range",
        )

    if atr_pct <= float(config.regime.compression_atr_pct_threshold) and adx <= float(config.regime.range_adx_threshold):
        reasons.append("ATR percent is compressed and ADX is muted")
        confidence = _clip(
            0.55
            + max(0.0, (float(config.regime.compression_atr_pct_threshold) - atr_pct))
            / max(float(config.regime.compression_atr_pct_threshold), 1e-9)
            * 0.35
        )
        return RegimeAssessment(
            name="compression",
            confidence=confidence,
            market_quality_multiplier=float(config.regime.compression_market_quality_multiplier),
            risk_multiplier=float(config.regime.compression_risk_multiplier),
            reasons=reasons,
            metrics=metrics,
            summary="compression regime: volatility and directional strength are both compressed",
        )

    if adx >= float(config.regime.trend_adx_threshold) and aligned_trend:
        reasons.append("EMA alignment and ADX confirm directional trend")
        confidence = _clip(0.60 + ((adx - float(config.regime.trend_adx_threshold)) / 30.0))
        direction = "bullish" if bullish_trend else "bearish"
        return RegimeAssessment(
            name="trend",
            confidence=confidence,
            market_quality_multiplier=float(config.regime.trend_market_quality_multiplier),
            risk_multiplier=float(config.regime.trend_risk_multiplier),
            reasons=reasons,
            metrics={**metrics, "direction": direction},
            summary=f"trend regime: {direction} alignment with supportive ADX",
        )

    reasons.append("directional strength is limited and price remains inside recent structure")
    confidence = _clip(0.55 + max(0.0, (float(config.regime.range_adx_threshold) - adx)) / max(float(config.regime.range_adx_threshold), 1e-9) * 0.25)
    return RegimeAssessment(
        name="range",
        confidence=confidence,
        market_quality_multiplier=float(config.regime.range_market_quality_multiplier),
        risk_multiplier=float(config.regime.range_risk_multiplier),
        reasons=reasons,
        metrics=metrics,
        summary="range regime: market is rotating without strong directional expansion",
    )
