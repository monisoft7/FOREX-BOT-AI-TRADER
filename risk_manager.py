from __future__ import annotations

import math

import pandas as pd

from config import BotConfig
from eligibility import build_trade_eligibility
from schemas import MarketSnapshot, NewsImpact, RegimeAssessment, SignalDecision, SymbolPerformanceAssessment, TradeEligibility, TradePlan


def is_oil_symbol(symbol: str) -> bool:
    token = symbol.upper()
    oil_tokens = ("USOIL", "UKOIL", "WTI", "BRENT", "XTI", "XBR", "OIL", "CL", "BRN")
    return any(item in token for item in oil_tokens)


def infer_pip_size(symbol: str, point: float | None = None, digits: int | None = None) -> float:
    symbol = symbol.upper()
    if point and digits is not None and digits > 0:
        if digits in (3, 5):
            return point * 10.0
        if symbol.startswith("XAU") or symbol.startswith("XAG"):
            return point * 10.0
        return point

    if "JPY" in symbol:
        return 0.01
    if symbol.startswith("XAU") or symbol.startswith("XAG"):
        return 0.1
    if is_oil_symbol(symbol):
        return 0.01
    return 0.0001


def estimate_pip_value(
    symbol: str,
    price: float,
    point: float | None = None,
    digits: int | None = None,
    tick_size: float | None = None,
    tick_value: float | None = None,
    contract_size: float | None = None,
) -> float:
    symbol = symbol.upper()
    pip_size = infer_pip_size(symbol, point=point, digits=digits)

    if tick_size and tick_value:
        return tick_value * (pip_size / tick_size)

    if symbol.startswith("XAU"):
        contract = contract_size or 100.0
        return contract * pip_size
    if symbol.startswith("XAG"):
        contract = contract_size or 5000.0
        return contract * pip_size

    if is_oil_symbol(symbol) and contract_size:
        return contract_size * pip_size

    if len(symbol) >= 6 and symbol[:3].isalpha() and symbol[3:6].isalpha():
        base = symbol[:3]
        quote = symbol[3:6]
        contract = contract_size or 100000.0
        pip_value_quote = contract * pip_size
        if quote == "USD":
            return pip_value_quote
        if base == "USD" and price:
            return pip_value_quote / price
        return pip_value_quote

    return 10.0


class AdaptiveRiskManager:
    def __init__(self, config: BotConfig):
        self.config = config

    def assess_trade_eligibility(
        self,
        decision: SignalDecision,
        row: pd.Series,
        equity: float,
        peak_equity: float,
        symbol: str,
        spread_pips: float,
        news_impact: NewsImpact,
        market_regime: RegimeAssessment | None = None,
        symbol_memory: SymbolPerformanceAssessment | None = None,
        entry_price: float | None = None,
        market: MarketSnapshot | None = None,
    ) -> TradeEligibility:
        base_risk_quality = max(
            0.0,
            min(
                1.0,
                float(decision.confidence or 0.0) / max(float(self.config.risk.min_confidence), 1e-9),
            ),
        )
        base_spread_quality = max(
            0.0,
            min(
                1.0,
                1.0 - float(spread_pips or 0.0) / max(float(self.config.risk.max_spread_pips), 1e-9),
            ),
        )

        def reject(
            stage: str,
            reason: str,
            *,
            market_quality: float | None = None,
            risk_quality: float | None = None,
            spread_quality_value: float | None = None,
        ) -> TradeEligibility:
            return build_trade_eligibility(
                config=self.config,
                decision=decision,
                news_impact=news_impact,
                spread_pips=spread_pips,
                market_regime=market_regime,
                symbol_memory=symbol_memory,
                approved=False,
                final_decision="BLOCK" if decision.action != "HOLD" else "HOLD",
                rejection_reason=reason,
                rejection_stage=stage,
                reasons=[reason],
                market_quality=market_quality,
                risk_quality=risk_quality if risk_quality is not None else base_risk_quality,
                spread_quality_value=(
                    spread_quality_value if spread_quality_value is not None else base_spread_quality
                ),
            )

        if decision.action == "HOLD":
            hold_reason = decision.reasons[-1] if decision.reasons else "signal did not produce a tradeable setup"
            return build_trade_eligibility(
                config=self.config,
                decision=decision,
                news_impact=news_impact,
                spread_pips=spread_pips,
                market_regime=market_regime,
                symbol_memory=symbol_memory,
                approved=False,
                final_decision="HOLD",
                rejection_reason=hold_reason,
                rejection_stage="signal",
                reasons=[hold_reason],
                risk_quality=base_risk_quality,
                spread_quality_value=base_spread_quality,
            )

        if market_regime is not None and market_regime.block_entries:
            return reject(
                "regime",
                market_regime.summary or "market regime blocks new entries",
                market_quality=0.0,
                risk_quality=0.0,
            )

        if symbol_memory is not None and symbol_memory.block_entries:
            return reject(
                "symbol_memory",
                symbol_memory.summary or "symbol-specific performance memory blocks new entries",
                market_quality=0.0,
                risk_quality=0.0,
            )

        min_conf = self.config.risk.min_confidence
        if decision.confidence < min_conf:
            return reject(
                "risk",
                f"confidence {decision.confidence:.2f} is below minimum {min_conf:.2f}",
                risk_quality=max(0.0, min(1.0, float(decision.confidence or 0.0) / max(float(min_conf), 1e-9))),
            )

        if spread_pips > self.config.risk.max_spread_pips:
            return reject(
                "spread",
                f"spread {spread_pips:.2f} pips exceeds limit {self.config.risk.max_spread_pips:.2f}",
                spread_quality_value=0.0,
            )

        current_drawdown = 0.0 if peak_equity <= 0 else max(0.0, (peak_equity - equity) / peak_equity)
        if current_drawdown >= self.config.risk.max_total_drawdown:
            return reject(
                "risk",
                (
                    f"drawdown {current_drawdown:.2%} exceeds maximum "
                    f"{self.config.risk.max_total_drawdown:.2%}"
                ),
                risk_quality=0.0,
            )

        atr = float(row["atr"])
        entry = float(entry_price if entry_price is not None else row["close"])
        stop_distance = max(atr * self.config.risk.atr_stop_multiplier, float(row["range"]) * 1.15)
        take_profit_distance = atr * self.config.risk.atr_take_profit_multiplier
        point = market.point if market and market.point else self.config.data.point
        digits = market.digits if market and market.digits is not None else self.config.data.digits
        tick_size = market.tick_size if market and market.tick_size else self.config.data.tick_size
        tick_value = market.tick_value if market and market.tick_value else self.config.data.tick_value
        contract_size = market.contract_size if market and market.contract_size else self.config.data.contract_size

        if market and point and market.trade_stops_level_points > 0:
            minimum_distance = float(market.trade_stops_level_points) * float(point)
            stop_distance = max(stop_distance, minimum_distance)
            take_profit_distance = max(take_profit_distance, minimum_distance)

        reward_to_risk = take_profit_distance / stop_distance if stop_distance > 0 else 0.0
        min_rr = self.config.risk.min_reward_to_risk
        if reward_to_risk < min_rr:
            return reject(
                "risk",
                f"reward to risk {reward_to_risk:.2f} is below minimum {min_rr:.2f}",
                risk_quality=max(0.0, min(1.0, reward_to_risk / max(min_rr, 1e-9))),
            )

        if take_profit_distance < atr * 2.5:
            return reject(
                "risk",
                "take profit distance is too small relative to ATR",
                risk_quality=0.0,
            )

           
        confidence_scale = 0.55 + decision.confidence
        news_scale = 1.0 - news_impact.penalty
        drawdown_scale = max(0.35, 1.0 - current_drawdown / max(self.config.risk.max_total_drawdown, 1e-9))
        volatility_scale = 1.0 if float(row["atr_pct"]) <= 0.004 else 0.75
        score_gap = float(decision.metadata.get("score_gap") or 0.0)
        score_scale = min(1.20, max(0.65, 0.70 + score_gap))
        trend_strength = float(row.get("adx", 0.0) or 0.0)
        trend_scale = 0.85 if trend_strength < 25 else 1.0
        if trend_strength >= 35:
            trend_scale = 1.10
        extension_atr = float(decision.metadata.get("entry_extension_atr") or 0.0)

        if extension_atr > 1.2:
            return reject(
                "market",
                f"entry extension {extension_atr:.2f} ATR exceeds allowable threshold",
                market_quality=max(0.0, min(1.0, 1.0 - (extension_atr / 1.2))),
                risk_quality=base_risk_quality,
            )

        extension_scale = 0.8 if extension_atr >= self.config.strategy.max_entry_extension_atr else 1.0

        risk_fraction = self.config.risk.base_risk_per_trade
        risk_fraction *= (
            confidence_scale
            * news_scale
            * drawdown_scale
            * volatility_scale
            * score_scale
            * trend_scale
            * extension_scale
        )
        if market_regime is not None:
            risk_fraction *= float(market_regime.risk_multiplier)
        if symbol_memory is not None:
            risk_fraction *= float(symbol_memory.risk_multiplier)
        risk_fraction = max(self.config.risk.min_risk_per_trade, risk_fraction)
        risk_fraction = min(self.config.risk.max_risk_per_trade, risk_fraction)

        pip_size = infer_pip_size(
            symbol,
            point=point,
            digits=digits,
        )
        pip_value = estimate_pip_value(
            symbol,
            entry,
            point=point,
            digits=digits,
            tick_size=tick_size,
            tick_value=tick_value,
            contract_size=contract_size,
        )
        if pip_value <= 0:
            return reject("risk", "pip value estimate is invalid", risk_quality=0.0)
        stop_pips = stop_distance / pip_size
        if stop_pips <= 0:
            return reject("risk", "stop distance in pips is invalid", risk_quality=0.0)
        if spread_pips > 0 and stop_pips / spread_pips < self.config.risk.min_stop_to_spread_ratio:
            return reject(
                "spread",
                (
                    f"stop to spread ratio {(stop_pips / spread_pips):.2f} is below minimum "
                    f"{self.config.risk.min_stop_to_spread_ratio:.2f}"
                ),
                spread_quality_value=max(
                    0.0,
                    min(1.0, (stop_pips / spread_pips) / max(self.config.risk.min_stop_to_spread_ratio, 1e-9)),
                ),
            )

        risk_amount = equity * risk_fraction
        quantity = risk_amount / (stop_pips * pip_value)

        min_volume = market.volume_min if market and market.volume_min else self.config.risk.min_lot
        max_volume = market.volume_max if market and market.volume_max else self.config.risk.max_lot
        volume_step = market.volume_step if market and market.volume_step else self.config.risk.lot_step

        if quantity < min_volume:
            return reject(
                "risk",
                f"position size {quantity:.4f} is below market minimum volume {min_volume:.4f}",
                risk_quality=0.0,
            )

        quantity = min(quantity, max_volume)
        if volume_step <= 0:
            volume_step = self.config.risk.lot_step

        steps = math.floor((quantity + 1e-12) / volume_step)
        quantity = steps * volume_step
        step_text = f"{volume_step:.8f}".rstrip("0")
        precision = len(step_text.split(".")[1]) if "." in step_text else 0
        quantity = round(quantity, precision)

        if quantity < min_volume or quantity <= 0:
            return reject(
                "risk",
                f"rounded position size {quantity:.4f} is below minimum executable volume {min_volume:.4f}",
                risk_quality=0.0,
            )

        if decision.action == "BUY":
            stop_loss = entry - stop_distance
            take_profit = entry + take_profit_distance
        else:
            stop_loss = entry + stop_distance
            take_profit = entry - take_profit_distance

        take_profit_levels: list[dict[str, float | str]] = []
        partial_fraction = float(self.config.risk.partial_take_profit_fraction)
        partial_r_multiple = float(self.config.risk.partial_take_profit_r_multiple)
        partial_enabled = (
            self.config.risk.partial_take_profit_enabled
            and 0.0 < partial_fraction < 1.0
            and partial_r_multiple > 0.0
            and partial_r_multiple < reward_to_risk
        )
        if partial_enabled:
            partial_distance = stop_distance * partial_r_multiple
            partial_price = entry + partial_distance if decision.action == "BUY" else entry - partial_distance
            take_profit_levels.append(
                {
                    "name": "tp1",
                    "price": partial_price,
                    "fraction": partial_fraction,
                    "r_multiple": partial_r_multiple,
                }
            )

        final_fraction = 1.0 - partial_fraction if partial_enabled else 1.0
        take_profit_levels.append(
            {
                "name": "tp_final",
                "price": take_profit,
                "fraction": final_fraction,
                "r_multiple": round(reward_to_risk, 4),
            }
        )

        plan = TradePlan(
            action=decision.action,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_fraction=risk_fraction,
            quantity=quantity,
            confidence=decision.confidence,
            take_profit_levels=take_profit_levels,
            reasons=list(decision.reasons),
            metadata={
                "score_gap": decision.metadata.get("score_gap"),
                "spread_pips": spread_pips,
                "news_penalty": news_impact.penalty,
                "market_regime": market_regime.name if market_regime is not None else None,
                "symbol_memory": symbol_memory.summary if symbol_memory is not None else None,
                "reward_to_risk": round(reward_to_risk, 4),
                "entry_extension_atr": decision.metadata.get("entry_extension_atr"),
                "stop_pips": round(stop_pips, 4),
                "entry_price_source": (
                    "market"
                    if market is not None and entry_price is not None
                    else "next_bar_open"
                    if entry_price is not None
                    else "candle_close"
                ),
            },
        )
        return build_trade_eligibility(
            config=self.config,
            decision=decision,
            news_impact=news_impact,
            spread_pips=spread_pips,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            approved=True,
            final_decision="OPEN",
            reasons=["trade plan approved"],
            risk_quality=max(
                0.0,
                min(
                    1.0,
                    (risk_fraction - self.config.risk.min_risk_per_trade)
                    / max(self.config.risk.max_risk_per_trade - self.config.risk.min_risk_per_trade, 1e-9),
                ),
            ),
            spread_quality_value=base_spread_quality,
            plan=plan,
        )

    def build_trade_plan(
        self,
        decision: SignalDecision,
        row: pd.Series,
        equity: float,
        peak_equity: float,
        symbol: str,
        spread_pips: float,
        news_impact: NewsImpact,
        market_regime: RegimeAssessment | None = None,
        symbol_memory: SymbolPerformanceAssessment | None = None,
        entry_price: float | None = None,
        market: MarketSnapshot | None = None,
    ) -> TradePlan | None:
        assessment = self.assess_trade_eligibility(
            decision=decision,
            row=row,
            equity=equity,
            peak_equity=peak_equity,
            symbol=symbol,
            spread_pips=spread_pips,
            news_impact=news_impact,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            entry_price=entry_price,
            market=market,
        )
        return assessment.plan
