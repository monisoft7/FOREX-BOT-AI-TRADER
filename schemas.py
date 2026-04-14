from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class NewsImpact:
    penalty: float = 0.0
    block_entries: bool = False
    summary: str = "news filter neutral"
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SignalDecision:
    action: str
    confidence: float
    long_score: float
    short_score: float
    regime: str
    reasons: list[str] = field(default_factory=list)
    news_penalty: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TradePlan:
    action: str
    entry: float
    stop_loss: float
    take_profit: float
    risk_fraction: float
    quantity: float
    confidence: float
    take_profit_levels: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegimeAssessment:
    name: str
    confidence: float
    market_quality_multiplier: float
    risk_multiplier: float
    block_entries: bool = False
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    summary: str = ""


@dataclass
class SymbolPerformanceAssessment:
    symbol: str
    recent_trades_count: int
    rolling_win_rate: float | None
    rolling_loss_streak: int
    rolling_profit_factor: float | None
    recent_hold_rate: float | None
    recent_block_rate: float | None
    recent_block_hold_rate: float | None
    cooldown_active: bool
    cooldown_until: str | None
    market_quality_multiplier: float
    risk_multiplier: float
    block_entries: bool = False
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    summary: str = ""


@dataclass
class TradeEligibility:
    signal_action: str
    approved: bool
    technical_quality: float
    ml_quality: float | None
    market_quality: float
    risk_quality: float
    spread_quality: float | None
    final_decision: str
    rejection_reason: str | None = None
    rejection_stage: str | None = None
    reasons: list[str] = field(default_factory=list)
    market_regime: RegimeAssessment | None = None
    symbol_memory: SymbolPerformanceAssessment | None = None
    plan: TradePlan | None = None


@dataclass
class MarketSnapshot:
    symbol: str
    bid: float
    ask: float
    spread_pips: float
    point: float | None = None
    digits: int | None = None
    tick_size: float | None = None
    tick_value: float | None = None
    contract_size: float | None = None
    volume_min: float | None = None
    volume_max: float | None = None
    volume_step: float | None = None
    trade_stops_level_points: int = 0
    trade_freeze_level_points: int = 0
