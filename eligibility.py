from __future__ import annotations

from config import BotConfig
from schemas import NewsImpact, RegimeAssessment, SignalDecision, SymbolPerformanceAssessment, TradeEligibility, TradePlan


_SIGNAL_STAGE_BY_REGIME = {
    "blocked": "news",
    "weak_trend": "technical",
    "weak_higher_tf_trend": "technical",
    "no_trend_alignment": "technical",
    "indecision": "technical",
    "low_score_gap": "technical",
    "overextended": "technical",
    "shorts_disabled": "technical",
    "weak_ml": "ml",
    "conflict_ml_score": "ml",
}


def _clip_quality(value: float | None) -> float:
    if value is None:
        return 0.0
    return max(0.0, min(1.0, float(value)))


def technical_quality_from_decision(decision: SignalDecision) -> float:
    return _clip_quality(max(float(decision.long_score or 0.0), float(decision.short_score or 0.0)))


def ml_quality_from_decision(decision: SignalDecision) -> float | None:
    metadata = decision.metadata or {}
    if not metadata.get("model_used"):
        return None
    model_long = float(metadata.get("model_long", 0.0) or 0.0)
    model_short = float(metadata.get("model_short", 0.0) or 0.0)
    return _clip_quality(max(model_long, model_short))


def market_quality_from_context(
    news_impact: NewsImpact,
    market_regime: RegimeAssessment | None = None,
    symbol_memory: SymbolPerformanceAssessment | None = None,
) -> float:
    if news_impact.block_entries:
        return 0.0
    base_quality = _clip_quality(1.0 - float(news_impact.penalty or 0.0))
    if market_regime is None:
        quality = base_quality
    else:
        if market_regime.block_entries:
            return 0.0
        quality = _clip_quality(base_quality * float(market_regime.market_quality_multiplier))
    if symbol_memory is None:
        return quality
    if symbol_memory.block_entries:
        return 0.0
    return _clip_quality(quality * float(symbol_memory.market_quality_multiplier))


def spread_quality(spread_pips: float | None, max_spread_pips: float | None) -> float | None:
    if spread_pips is None or max_spread_pips is None or max_spread_pips <= 0:
        return None
    ratio = max(0.0, float(spread_pips) / float(max_spread_pips))
    return _clip_quality(1.0 - ratio)


def infer_signal_rejection_stage(decision: SignalDecision, news_impact: NewsImpact) -> str:
    if news_impact.block_entries:
        return "news"
    return _SIGNAL_STAGE_BY_REGIME.get(decision.regime, "signal")


def build_trade_eligibility(
    *,
    config: BotConfig,
    decision: SignalDecision,
    news_impact: NewsImpact,
    spread_pips: float | None,
    market_regime: RegimeAssessment | None = None,
    symbol_memory: SymbolPerformanceAssessment | None = None,
    approved: bool,
    final_decision: str,
    rejection_reason: str | None = None,
    rejection_stage: str | None = None,
    reasons: list[str] | None = None,
    technical_quality: float | None = None,
    ml_quality: float | None = None,
    market_quality: float | None = None,
    risk_quality: float | None = None,
    spread_quality_value: float | None = None,
    plan: TradePlan | None = None,
) -> TradeEligibility:
    combined_reasons = list(decision.reasons)
    if reasons:
        for item in reasons:
            if item and item not in combined_reasons:
                combined_reasons.append(item)

    return TradeEligibility(
        signal_action=decision.action,
        approved=approved,
        technical_quality=(
            technical_quality_from_decision(decision)
            if technical_quality is None
            else _clip_quality(technical_quality)
        ),
        ml_quality=ml_quality_from_decision(decision) if ml_quality is None else _clip_quality(ml_quality),
        market_quality=(
            market_quality_from_context(news_impact, market_regime, symbol_memory)
            if market_quality is None
            else _clip_quality(market_quality)
        ),
        risk_quality=_clip_quality(risk_quality if risk_quality is not None else decision.confidence),
        spread_quality=(
            spread_quality(spread_pips, config.risk.max_spread_pips)
            if spread_quality_value is None
            else _clip_quality(spread_quality_value)
        ),
        final_decision=final_decision,
        rejection_reason=rejection_reason,
        rejection_stage=rejection_stage,
        reasons=combined_reasons,
        market_regime=market_regime,
        symbol_memory=symbol_memory,
        plan=plan,
    )
