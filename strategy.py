from __future__ import annotations

import pandas as pd

from config import BotConfig, timeframe_label_prefix
from ml_model import DirectionModelBundle
from schemas import NewsImpact, SignalDecision


_BORDERLINE_ML_DISAGREEMENT_BAND = 0.10
_STRONG_TECHNICAL_SCORE_GAP_BUFFER = 0.02
_BORDERLINE_DECISIVE_CONFLICT_MARGIN = 0.03


def _score_single_timeframe(row: pd.Series, prefix: str = "") -> tuple[float, float]:
    def pick(name: str):
        return row[f"{prefix}{name}"]

    long_score = 0.0
    short_score = 0.0

    if pick("close") > pick("ema50"):
        long_score += 0.20
    else:
        short_score += 0.20

    if pick("ema50") > pick("ema200"):
        long_score += 0.30
    else:
        short_score += 0.30

    if pick("ema20_slope") > 0:
        long_score += 0.15
    else:
        short_score += 0.15

    if pick("ema50_slope") > 0:
        long_score += 0.10
    else:
        short_score += 0.10

    if pick("rsi") >= 52:
        long_score += 0.10
    elif pick("rsi") <= 48:
        short_score += 0.10

    if pick("momentum_bias") > 0:
        long_score += 0.15
    elif pick("momentum_bias") < 0:
        short_score += 0.15

    return long_score, short_score


def _score_candles(row: pd.Series) -> tuple[float, float, list[str]]:
    long_score = 0.0
    short_score = 0.0
    reasons: list[str] = []

    if row["hammer"] == 1 or row["engulfing_bull"] == 1:
        long_score += 0.20
        reasons.append("bullish candle confirmation")
    if row["shooting_star"] == 1 or row["engulfing_bear"] == 1:
        short_score += 0.20
        reasons.append("bearish candle confirmation")
    if row["doji"] == 1:
        long_score -= 0.05
        short_score -= 0.05
        reasons.append("doji lowers conviction")
    return long_score, short_score, reasons


def _entry_extension_atr(row: pd.Series) -> float:
    atr = float(row.get("atr", 0.0) or 0.0)
    if atr <= 0:
        return 0.0
    return abs(float(row["close"]) - float(row["ema20"])) / atr


def _opposing_reversal_signal(action: str, row: pd.Series) -> str | None:
    bullish_reversal = row["hammer"] == 1 or row["engulfing_bull"] == 1
    bearish_reversal = row["shooting_star"] == 1 or row["engulfing_bear"] == 1
    if action == "BUY" and bearish_reversal:
        return "bearish reversal candle opposes buy setup"
    if action == "SELL" and bullish_reversal:
        return "bullish reversal candle opposes sell setup"
    return None


def _overextended_entry_reason(action: str, row: pd.Series, config: BotConfig) -> str | None:
    extension_atr = _entry_extension_atr(row)
    if extension_atr < config.strategy.max_entry_extension_atr:
        return None

    rsi = float(row["rsi"])
    close = float(row["close"])
    ema20 = float(row["ema20"])
    if action == "BUY" and close > ema20 and rsi >= config.strategy.overbought_rsi:
        return "buy setup is overextended above EMA20"
    if action == "SELL" and close < ema20 and rsi <= config.strategy.oversold_rsi:
        return "sell setup is overextended below EMA20"
    return None


def _apply_conviction_penalty(
    action: str,
    long_score: float,
    short_score: float,
    penalty: float,
) -> tuple[float, float]:
    if action == "BUY":
        return max(0.0, long_score - penalty), short_score
    return long_score, max(0.0, short_score - penalty)


def _decision_metadata(
    score_gap: float,
    entry_extension_atr: float,
    model_long: float,
    model_short: float,
    model_used: bool,
) -> dict:
    return {
        "score_gap": round(score_gap, 4),
        "entry_extension_atr": round(entry_extension_atr, 4),
        "model_long": round(model_long, 4),
        "model_short": round(model_short, 4),
        "model_used": model_used,
    }


def _classify_ml_conflict(ml_conf: float, threshold: float) -> tuple[str, float]:
    decisive_margin = max(0.0, float(ml_conf) - float(threshold))
    if decisive_margin <= _BORDERLINE_DECISIVE_CONFLICT_MARGIN:
        return "borderline", decisive_margin
    return "strong", decisive_margin


def _strong_technical_context(score_gap: float, row: pd.Series, config: BotConfig) -> bool:
    return (
        float(row.get("adx", 0.0) or 0.0) >= config.strategy.strong_trend_adx
        and score_gap >= config.strategy.min_score_gap + _STRONG_TECHNICAL_SCORE_GAP_BUFFER
    )


def generate_signal(
    history: pd.DataFrame,
    model_bundle: DirectionModelBundle,
    config: BotConfig,
    news_impact: NewsImpact | None = None,
) -> SignalDecision:
    row = history.iloc[-1]
    reasons: list[str] = []

    if news_impact and news_impact.block_entries:
        reasons.append(news_impact.summary or "high-impact news window")
        return SignalDecision(
            action="HOLD",
            confidence=0.0,
            long_score=0.0,
            short_score=0.0,
            regime="blocked",
            reasons=reasons,
            news_penalty=news_impact.penalty,
        )

    base_long, base_short = _score_single_timeframe(row)
    reasons.append("execution timeframe scored")

    if float(row["adx"]) < config.strategy.min_execution_adx * 0.5:
        reasons.append("execution ADX below threshold")
        return SignalDecision(
            action="HOLD",
            confidence=0.0,
            long_score=base_long,
            short_score=base_short,
            regime="weak_trend",
            reasons=reasons,
            news_penalty=news_impact.penalty if news_impact else 0.0,
        )

    higher_long = 0.0
    higher_short = 0.0
    aligned_long = True
    aligned_short = True

    for timeframe in config.data.trend_timeframes:
        prefix = f"{timeframe_label_prefix(timeframe)}_"
        tf_long, tf_short = _score_single_timeframe(row, prefix=prefix)
        higher_long += tf_long
        higher_short += tf_short
        reasons.append(f"{timeframe} trend context added")
        aligned_long &= tf_long >= tf_short
        aligned_short &= tf_short >= tf_long

        if config.strategy.require_higher_tf_alignment and not aligned_long and not aligned_short:
            return SignalDecision(
                action="HOLD",
                confidence=0.0,
                long_score=base_long + higher_long,
                short_score=base_short + higher_short,
                regime="no_trend_alignment",
                reasons=reasons,
                news_penalty=news_impact.penalty if news_impact else 0.0,
            )

        tf_adx = float(row[f"{prefix}adx"])
        if tf_adx < config.strategy.min_higher_tf_adx * 0.75:
            reasons.append(f"{timeframe} ADX below threshold")
            if config.strategy.require_higher_tf_alignment:
                return SignalDecision(
                    action="HOLD",
                    confidence=0.0,
                    long_score=base_long + higher_long,
                    short_score=base_short + higher_short,
                    regime="weak_higher_tf_trend",
                    reasons=reasons,
                    news_penalty=news_impact.penalty if news_impact else 0.0,
                )

            adx_scale = max(0.5, tf_adx / max(config.strategy.min_higher_tf_adx * 0.75, 1e-9))
            higher_long -= tf_long * (1.0 - adx_scale)
            higher_short -= tf_short * (1.0 - adx_scale)
            reasons.append(f"{timeframe} trend context down-weighted by low ADX")

    if not config.strategy.require_higher_tf_alignment and not aligned_long and not aligned_short:
        reasons.append("higher timeframe alignment is mixed but not mandatory")

    candle_long, candle_short, candle_reasons = _score_candles(row)
    reasons.extend(candle_reasons)

    if config.strategy.avoid_doji_entries and row["doji"] == 1:
        if float(row["adx"]) < config.strategy.strong_trend_adx:
            reasons.append("doji entry blocked by strategy filter")
            return SignalDecision(
                action="HOLD",
                confidence=0.0,
                long_score=base_long + higher_long + candle_long,
                short_score=base_short + higher_short + candle_short,
                regime="indecision",
                reasons=reasons,
                news_penalty=news_impact.penalty if news_impact else 0.0,
            )
        reasons.append("doji allowed because execution ADX is strong")

    model_long = 0.5
    model_short = 0.5
    model_used = False
    use_model = (
        config.model.enabled
        and bool(model_bundle.feature_columns)
        and (
            model_bundle.accuracy >= config.strategy.min_model_accuracy_for_influence
            or not config.strategy.neutralize_model_when_weak
        )
    )
    if config.model.enabled and model_bundle.feature_columns and not use_model:
        reasons.append(
            f"ML neutralized because accuracy {model_bundle.accuracy:.3f} "
            f"is below {config.strategy.min_model_accuracy_for_influence:.3f}"
        )

    long_score = base_long * 0.35 + higher_long * 0.30 + candle_long * 0.10 + model_long * 0.25
    short_score = base_short * 0.35 + higher_short * 0.30 + candle_short * 0.10 + model_short * 0.25

    entry_extension_atr = _entry_extension_atr(row)
    score_action = "BUY" if long_score > short_score else "SELL"

    if config.strategy.block_opposing_reversal_candle:
        opposing_reason = _opposing_reversal_signal(score_action, row)
        if opposing_reason:
            long_score, short_score = _apply_conviction_penalty(
                score_action,
                long_score,
                short_score,
                penalty=0.10,
            )
            if score_action == "BUY":
                reasons.append("bearish reversal candle lowers buy conviction")
            else:
                reasons.append("bullish reversal candle lowers sell conviction")
            score_action = "BUY" if long_score > short_score else "SELL"

    overextended_reason = _overextended_entry_reason(score_action, row, config)
    if overextended_reason:
        long_score, short_score = _apply_conviction_penalty(
            score_action,
            long_score,
            short_score,
            penalty=0.12,
        )
        reasons.append(f"{overextended_reason}; lowers conviction")
        score_action = "BUY" if long_score > short_score else "SELL"

    score_conf = max(long_score, short_score)
    score_gap = abs(long_score - short_score)
    technical_score_gap = score_gap
    metadata = _decision_metadata(score_gap, entry_extension_atr, model_long, model_short, model_used)

    if score_gap < config.strategy.min_score_gap:
        reasons.append("score gap below strategy minimum")
        return SignalDecision(
            action="HOLD",
            confidence=0.0,
            long_score=long_score,
            short_score=short_score,
            regime="low_score_gap",
            reasons=reasons,
            news_penalty=news_impact.penalty if news_impact else 0.0,
            metadata=metadata,
        )

    if use_model:
        model_used = True
        features = history.iloc[[-1]][model_bundle.feature_columns]
        probabilities = model_bundle.predict_proba(features)[0]
        model_short = float(probabilities[0])
        model_long = float(probabilities[1])
        reasons.append(f"ML probability buy={model_long:.2f} sell={model_short:.2f}")

        threshold = config.model.probability_threshold
        if model_long > threshold:
            ml_action = "BUY"
            ml_conf = model_long
        elif model_short > threshold:
            ml_action = "SELL"
            ml_conf = model_short
        else:
            ml_action = None
            ml_conf = None

        model_action = "BUY" if model_long >= model_short else "SELL"
        if model_action == score_action:
            if score_action == "BUY":
                long_score += config.strategy.model_agreement_boost
            else:
                short_score += config.strategy.model_agreement_boost
            reasons.append("ML agrees with technical score")
        else:
            disagreement_penalty = config.strategy.model_disagreement_penalty
            if (
                ml_action is None
            ):
                disagreement_penalty *= config.strategy.non_decisive_ml_disagreement_penalty_scale
            if (
                _strong_technical_context(technical_score_gap, row, config)
                and abs(model_long - model_short) <= _BORDERLINE_ML_DISAGREEMENT_BAND
            ):
                disagreement_penalty *= config.strategy.borderline_ml_disagreement_penalty_multiplier
                reasons.append("borderline ML disagreement softened by strong technical trend")
            long_score, short_score = _apply_conviction_penalty(
                score_action,
                long_score,
                short_score,
                penalty=disagreement_penalty,
            )
            reasons.append("ML disagreement lowers conviction")

        score_action = "BUY" if long_score > short_score else "SELL"
        score_conf = max(long_score, short_score)
        score_gap = abs(long_score - short_score)
        metadata = _decision_metadata(score_gap, entry_extension_atr, model_long, model_short, model_used)

        if score_gap < config.strategy.min_score_gap:
            reasons.append("score gap below strategy minimum after ML adjustment")
            return SignalDecision(
                action="HOLD",
                confidence=0.0,
                long_score=long_score,
                short_score=short_score,
                regime="low_score_gap",
                reasons=reasons,
                news_penalty=news_impact.penalty if news_impact else 0.0,
                metadata=metadata,
            )

        if ml_action is None:
            reasons.append("ML not decisive; technical score retained")

        if ml_action is not None:
            if score_action != ml_action:
                conflict_class, decisive_margin = _classify_ml_conflict(ml_conf, threshold)
                metadata = {
                    **metadata,
                    "ml_conflict_class": conflict_class,
                    "ml_decisive_margin": round(decisive_margin, 4),
                }
                return SignalDecision(
                    action="HOLD",
                    confidence=0.0,
                    long_score=long_score,
                    short_score=short_score,
                    regime="conflict_ml_score",
                    reasons=reasons,
                    news_penalty=news_impact.penalty if news_impact else 0.0,
                    metadata=metadata,
                )

            final_action = ml_action
            final_conf = min(0.99, (ml_conf + score_conf) / 2.0)
        else:
            final_action = score_action
            retention_scale = 0.92
            if _strong_technical_context(technical_score_gap, row, config):
                retention_scale = max(retention_scale, config.strategy.strong_technical_ml_retention_scale)
            final_conf = min(0.99, score_conf * retention_scale)
    else:
        final_action = score_action
        final_conf = min(0.99, score_conf)

    if entry_extension_atr > config.strategy.max_entry_extension_atr:
        return SignalDecision(
            action="HOLD",
            confidence=0.0,
            long_score=long_score,
            short_score=short_score,
            regime="overextended",
            reasons=reasons,
            news_penalty=news_impact.penalty if news_impact else 0.0,
            metadata=metadata,
        )

    if final_action == "SELL" and not config.runtime.allow_short:
        reasons.append("short selling is disabled in runtime config")
        return SignalDecision(
            action="HOLD",
            confidence=0.0,
            long_score=long_score,
            short_score=short_score,
            regime="shorts_disabled",
            reasons=reasons,
            news_penalty=news_impact.penalty if news_impact else 0.0,
            metadata=metadata,
        )

    if (
        final_action == "BUY"
        and config.strategy.require_bullish_confirmation_for_strong_trend_buys
        and _strong_technical_context(technical_score_gap, row, config)
        and "bullish candle confirmation" not in reasons
    ):
        reasons.append("strong trend buy requires bullish candle confirmation")
        return SignalDecision(
            action="HOLD",
            confidence=0.0,
            long_score=long_score,
            short_score=short_score,
            regime="unconfirmed_trend_buy",
            reasons=reasons,
            news_penalty=news_impact.penalty if news_impact else 0.0,
            metadata=metadata,
        )

    return SignalDecision(
        action=final_action,
        confidence=final_conf,
        long_score=long_score,
        short_score=short_score,
        regime="confirmed",
        reasons=reasons,
        news_penalty=news_impact.penalty if news_impact else 0.0,
        metadata=metadata,
    )
