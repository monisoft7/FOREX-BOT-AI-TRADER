from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import BotConfig
from progress import emit_trace
from schemas import SymbolPerformanceAssessment


def _safe_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _safe_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_value(item) for item in value]
    if isinstance(value, tuple):
        return [_safe_value(item) for item in value]
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _normalize_symbol(symbol: str) -> str:
    return str(symbol or "").upper().strip()


def _normalize_timestamp(value: Any) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except Exception:
        timestamp = pd.Timestamp.utcnow()
    if timestamp.tzinfo is not None:
        try:
            timestamp = timestamp.tz_convert(None)
        except Exception:
            timestamp = timestamp.tz_localize(None)
    return timestamp


def _format_timestamp(value: Any) -> str:
    return _normalize_timestamp(value).isoformat()


def _memory_path(config: BotConfig) -> Path:
    return Path(config.runtime.symbol_memory_path)


def _default_symbol_state() -> dict[str, Any]:
    return {
        "recent_trades": [],
        "recent_decisions": [],
        "cooldown_until": None,
        "last_trade_at": None,
        "last_trade_pnl": None,
        "last_trade_result": None,
        "last_trade_reason": None,
        "last_decision_at": None,
        "last_decision": None,
    }


def _default_store() -> dict[str, Any]:
    return {
        "updated_at": None,
        "symbols": {},
    }


def load_symbol_memory_store(config: BotConfig) -> dict[str, Any]:
    path = _memory_path(config)
    if path.exists():
        try:
            store = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(store, dict):
                store = _default_store()
        except Exception:
            store = _default_store()
    else:
        store = _default_store()

    store.setdefault("symbols", {})
    if not isinstance(store["symbols"], dict):
        store["symbols"] = {}
    store.setdefault("updated_at", None)
    return store


def save_symbol_memory_store(config: BotConfig, store: dict[str, Any]) -> str:
    path = _memory_path(config)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(_safe_value(store), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return str(path.resolve())
    except Exception as exc:
        emit_trace(config, f"symbol memory write failed path={path} error={exc}")
        return str(path.resolve())


def _ensure_symbol_state(store: dict[str, Any], symbol: str) -> dict[str, Any]:
    normalized = _normalize_symbol(symbol)
    symbols = store.setdefault("symbols", {})
    if normalized not in symbols or not isinstance(symbols.get(normalized), dict):
        symbols[normalized] = _default_symbol_state()
    state = symbols[normalized]
    for key, value in _default_symbol_state().items():
        state.setdefault(key, value if not isinstance(value, list) else list(value))
    return state


def _trade_key(trade: dict[str, Any]) -> str:
    return "|".join(
        [
            str(trade.get("source", "trade")),
            str(trade.get("timestamp", "")),
            str(trade.get("result", "")),
            str(trade.get("pnl", "")),
            str(trade.get("reason", "")),
        ]
    )


def _decision_key(decision: dict[str, Any]) -> str:
    return "|".join(
        [
            str(decision.get("kind", "signal")),
            str(decision.get("timestamp", "")),
            str(decision.get("final_decision", "")),
            str(decision.get("rejection_stage", "")),
            str(decision.get("rejection_reason", "")),
            str(decision.get("runtime_status", "")),
        ]
    )


def _append_unique(items: list[dict[str, Any]], entry: dict[str, Any], key_builder) -> bool:
    entry_key = key_builder(entry)
    if any(str(item.get("key")) == entry_key for item in items):
        return False
    payload = dict(entry)
    payload["key"] = entry_key
    items.append(payload)
    return True


def _trim_state(config: BotConfig, state: dict[str, Any]) -> None:
    trade_window = max(1, int(getattr(config.symbol_memory, "trade_window", 20)))
    decision_window = max(1, int(getattr(config.symbol_memory, "decision_window", 40)))
    state["recent_trades"] = list(state.get("recent_trades", []))[-trade_window:]
    state["recent_decisions"] = list(state.get("recent_decisions", []))[-decision_window:]


def _last_trades(state: dict[str, Any]) -> list[dict[str, Any]]:
    return list(state.get("recent_trades", []))


def _signal_decisions(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in list(state.get("recent_decisions", [])) if item.get("kind", "signal") == "signal"]


def _loss_streak(trades: list[dict[str, Any]]) -> int:
    streak = 0
    for trade in reversed(trades):
        if trade.get("result") == "LOSS":
            streak += 1
            continue
        break
    return streak


def _rolling_profit_factor(trades: list[dict[str, Any]]) -> float | None:
    gross_profit = sum(max(float(trade.get("pnl", 0.0) or 0.0), 0.0) for trade in trades)
    gross_loss = abs(sum(min(float(trade.get("pnl", 0.0) or 0.0), 0.0) for trade in trades))
    if gross_loss <= 0:
        return None
    return round(gross_profit / gross_loss, 4)


def _decision_rate(decisions: list[dict[str, Any]], allowed: set[str]) -> float | None:
    if not decisions:
        return None
    count = sum(1 for decision in decisions if str(decision.get("final_decision", "")).upper() in allowed)
    return round(count / len(decisions), 4)


def _assessment_summary(
    *,
    symbol: str,
    recent_trades_count: int,
    rolling_win_rate: float | None,
    rolling_loss_streak: int,
    recent_hold_rate: float | None,
    recent_block_rate: float | None,
    recent_block_hold_rate: float | None,
    cooldown_active: bool,
    cooldown_until: str | None,
    block_entries: bool,
    reasons: list[str],
) -> str:
    parts = [symbol, f"trades={recent_trades_count}"]
    if rolling_win_rate is not None:
        parts.append(f"win_rate={rolling_win_rate:.2f}")
    parts.append(f"loss_streak={rolling_loss_streak}")
    if recent_hold_rate is not None:
        parts.append(f"hold_rate={recent_hold_rate:.2f}")
    if recent_block_rate is not None:
        parts.append(f"block_rate={recent_block_rate:.2f}")
    if recent_block_hold_rate is not None:
        parts.append(f"block_hold_rate={recent_block_hold_rate:.2f}")
    if cooldown_active:
        parts.append(f"cooldown_until={cooldown_until}")
    if block_entries:
        parts.append("status=blocked")
    elif reasons:
        parts.append("status=review")
    else:
        parts.append("status=neutral")
    return " | ".join(parts)


def build_symbol_performance_assessment(
    config: BotConfig,
    symbol: str,
    as_of: Any,
) -> SymbolPerformanceAssessment:
    normalized = _normalize_symbol(symbol)
    current_time = _normalize_timestamp(as_of)

    if not getattr(config.symbol_memory, "enabled", True):
        return SymbolPerformanceAssessment(
            symbol=normalized,
            recent_trades_count=0,
            rolling_win_rate=None,
            rolling_loss_streak=0,
            rolling_profit_factor=None,
            recent_hold_rate=None,
            recent_block_rate=None,
            recent_block_hold_rate=None,
            cooldown_active=False,
            cooldown_until=None,
            market_quality_multiplier=1.0,
            risk_multiplier=1.0,
            reasons=["symbol memory is disabled"],
            metrics={"enabled": False, "as_of": current_time.isoformat()},
            summary=f"{normalized} | symbol memory disabled",
        )

    store = load_symbol_memory_store(config)
    state = _ensure_symbol_state(store, normalized)
    _trim_state(config, state)

    trades = _last_trades(state)
    decisions = _signal_decisions(state)
    recent_trades_count = len(trades)
    winning_trades = sum(1 for trade in trades if trade.get("result") == "WIN")
    rolling_win_rate = round(winning_trades / recent_trades_count, 4) if recent_trades_count else None
    rolling_loss_streak = _loss_streak(trades)
    rolling_profit_factor = _rolling_profit_factor(trades)
    recent_hold_rate = _decision_rate(decisions, {"HOLD"})
    recent_block_rate = _decision_rate(decisions, {"BLOCK"})
    recent_block_hold_rate = _decision_rate(decisions, {"HOLD", "BLOCK"})

    cooldown_until_text = state.get("cooldown_until")
    cooldown_active = False
    cooldown_timestamp = None
    if cooldown_until_text:
        try:
            cooldown_timestamp = _normalize_timestamp(cooldown_until_text)
            cooldown_active = current_time < cooldown_timestamp
        except Exception:
            cooldown_until_text = None
            cooldown_timestamp = None
            cooldown_active = False

    market_quality_multiplier = 1.0
    risk_multiplier = 1.0
    block_entries = False
    reasons: list[str] = []

    if cooldown_active:
        block_entries = True
        market_quality_multiplier = 0.0
        risk_multiplier = 0.0
        reasons.append(f"cooldown active until {cooldown_until_text}")
    elif state.get("cooldown_until") is None and rolling_loss_streak >= int(
        getattr(config.symbol_memory, "cooldown_loss_streak", 3)
    ):
        block_entries = True
        market_quality_multiplier = 0.0
        risk_multiplier = 0.0
        reasons.append(
            f"loss streak {rolling_loss_streak} reached cooldown threshold "
            f"{config.symbol_memory.cooldown_loss_streak}"
        )
    else:
        min_trades_for_penalty = int(getattr(config.symbol_memory, "min_trades_for_penalty", 5))
        low_win_rate_threshold = float(getattr(config.symbol_memory, "low_win_rate_threshold", 0.40))
        if recent_trades_count >= min_trades_for_penalty and rolling_win_rate is not None:
            if rolling_win_rate < low_win_rate_threshold:
                market_quality_multiplier = min(
                    market_quality_multiplier,
                    float(getattr(config.symbol_memory, "low_win_rate_market_multiplier", 0.85)),
                )
                risk_multiplier = min(
                    risk_multiplier,
                    float(getattr(config.symbol_memory, "low_win_rate_risk_multiplier", 0.80)),
                )
                reasons.append(
                    f"rolling win rate {rolling_win_rate:.2f} is below threshold {low_win_rate_threshold:.2f}"
                )

        warning_loss_streak = int(getattr(config.symbol_memory, "warning_loss_streak", 2))
        if rolling_loss_streak >= warning_loss_streak:
            market_quality_multiplier = min(
                market_quality_multiplier,
                float(getattr(config.symbol_memory, "warning_loss_streak_market_multiplier", 0.80)),
            )
            risk_multiplier = min(
                risk_multiplier,
                float(getattr(config.symbol_memory, "warning_loss_streak_risk_multiplier", 0.70)),
            )
            reasons.append(
                f"loss streak {rolling_loss_streak} is above warning threshold {warning_loss_streak}"
            )

    market_quality_multiplier = max(0.0, min(1.0, float(market_quality_multiplier)))
    risk_multiplier = max(0.0, min(1.0, float(risk_multiplier)))
    summary = _assessment_summary(
        symbol=normalized,
        recent_trades_count=recent_trades_count,
        rolling_win_rate=rolling_win_rate,
        rolling_loss_streak=rolling_loss_streak,
        recent_hold_rate=recent_hold_rate,
        recent_block_rate=recent_block_rate,
        recent_block_hold_rate=recent_block_hold_rate,
        cooldown_active=cooldown_active,
        cooldown_until=cooldown_until_text,
        block_entries=block_entries,
        reasons=reasons,
    )

    return SymbolPerformanceAssessment(
        symbol=normalized,
        recent_trades_count=recent_trades_count,
        rolling_win_rate=rolling_win_rate,
        rolling_loss_streak=rolling_loss_streak,
        rolling_profit_factor=rolling_profit_factor,
        recent_hold_rate=recent_hold_rate,
        recent_block_rate=recent_block_rate,
        recent_block_hold_rate=recent_block_hold_rate,
        cooldown_active=cooldown_active,
        cooldown_until=cooldown_until_text,
        market_quality_multiplier=market_quality_multiplier,
        risk_multiplier=risk_multiplier,
        block_entries=block_entries,
        reasons=reasons,
        metrics={
            "enabled": True,
            "as_of": current_time.isoformat(),
            "trade_window": int(getattr(config.symbol_memory, "trade_window", 20)),
            "decision_window": int(getattr(config.symbol_memory, "decision_window", 40)),
            "signal_decision_count": len(decisions),
            "total_decision_count": len(list(state.get("recent_decisions", []))),
            "last_trade_at": state.get("last_trade_at"),
            "last_trade_pnl": state.get("last_trade_pnl"),
            "last_trade_result": state.get("last_trade_result"),
            "last_trade_reason": state.get("last_trade_reason"),
            "last_decision_at": state.get("last_decision_at"),
            "last_decision": state.get("last_decision"),
        },
        summary=summary,
    )


def ingest_trade_health_summary(
    config: BotConfig,
    symbol: str,
    trade_health: dict[str, Any] | None,
) -> SymbolPerformanceAssessment:
    if not getattr(config.symbol_memory, "enabled", True):
        return build_symbol_performance_assessment(config, symbol, pd.Timestamp.utcnow())

    if not trade_health or not trade_health.get("available"):
        return build_symbol_performance_assessment(config, symbol, pd.Timestamp.utcnow())

    store = load_symbol_memory_store(config)
    normalized = _normalize_symbol(symbol)
    state = _ensure_symbol_state(store, normalized)

    recent_close_deals = list(trade_health.get("recent_close_deals") or [])
    appended = False
    for deal in recent_close_deals:
        timestamp = _format_timestamp(deal.get("time"))
        pnl = round(float(deal.get("pnl", 0.0) or 0.0), 2)
        result = "WIN" if pnl > 0 else "LOSS" if pnl < 0 else "BREAKEVEN"
        trade_entry = {
            "timestamp": timestamp,
            "pnl": pnl,
            "result": result,
            "source": "mt5",
            "reason": deal.get("position_id") or deal.get("order") or deal.get("ticket"),
            "ticket": deal.get("ticket"),
            "order": deal.get("order"),
            "position_id": deal.get("position_id"),
        }
        if _append_unique(state["recent_trades"], trade_entry, _trade_key):
            appended = True
        state["last_trade_at"] = timestamp
        state["last_trade_pnl"] = pnl
        state["last_trade_result"] = result
        state["last_trade_reason"] = trade_entry["reason"]

    consecutive_losses = int(trade_health.get("consecutive_losses", 0) or 0)
    last_close_at = trade_health.get("last_close_at")
    if consecutive_losses >= int(getattr(config.symbol_memory, "cooldown_loss_streak", 3)):
        base_timestamp = _normalize_timestamp(last_close_at) if last_close_at else pd.Timestamp.utcnow()
        cooldown_minutes = int(getattr(config.symbol_memory, "cooldown_minutes", 30))
        proposed_cooldown = (base_timestamp + pd.Timedelta(minutes=max(1, cooldown_minutes))).isoformat()
        current_cooldown = state.get("cooldown_until")
        if current_cooldown is None or _normalize_timestamp(proposed_cooldown) > _normalize_timestamp(current_cooldown):
            state["cooldown_until"] = proposed_cooldown
            appended = True

    if appended:
        _trim_state(config, state)
        store["updated_at"] = pd.Timestamp.utcnow().isoformat()
        save_symbol_memory_store(config, store)

    return build_symbol_performance_assessment(config, normalized, pd.Timestamp.utcnow())


def record_symbol_trade_result(
    config: BotConfig,
    symbol: str,
    timestamp: Any,
    pnl: float,
    reason: str | None = None,
    source: str = "paper",
) -> SymbolPerformanceAssessment:
    if not getattr(config.symbol_memory, "enabled", True):
        return build_symbol_performance_assessment(config, symbol, timestamp)

    store = load_symbol_memory_store(config)
    normalized = _normalize_symbol(symbol)
    state = _ensure_symbol_state(store, normalized)
    timestamp_text = _format_timestamp(timestamp)
    result = "WIN" if pnl > 0 else "LOSS" if pnl < 0 else "BREAKEVEN"
    trade_entry = {
        "timestamp": timestamp_text,
        "pnl": round(float(pnl), 2),
        "result": result,
        "source": source,
        "reason": reason,
    }
    _append_unique(state["recent_trades"], trade_entry, _trade_key)
    state["last_trade_at"] = timestamp_text
    state["last_trade_pnl"] = trade_entry["pnl"]
    state["last_trade_result"] = result
    state["last_trade_reason"] = reason

    _trim_state(config, state)
    if result == "LOSS":
        trades = _last_trades(state)
        loss_streak = _loss_streak(trades)
        if loss_streak >= int(getattr(config.symbol_memory, "cooldown_loss_streak", 3)):
            cooldown_minutes = int(getattr(config.symbol_memory, "cooldown_minutes", 30))
            proposed_cooldown = (
                _normalize_timestamp(timestamp) + pd.Timedelta(minutes=max(1, cooldown_minutes))
            ).isoformat()
            current_cooldown = state.get("cooldown_until")
            if current_cooldown is None or _normalize_timestamp(proposed_cooldown) > _normalize_timestamp(current_cooldown):
                state["cooldown_until"] = proposed_cooldown

    store["updated_at"] = pd.Timestamp.utcnow().isoformat()
    save_symbol_memory_store(config, store)
    return build_symbol_performance_assessment(config, normalized, timestamp)


def record_symbol_cycle_decision(
    config: BotConfig,
    symbol: str,
    timestamp: Any,
    final_decision: str,
    *,
    rejection_reason: str | None = None,
    rejection_stage: str | None = None,
    runtime_status: str | None = None,
) -> SymbolPerformanceAssessment:
    if not getattr(config.symbol_memory, "enabled", True):
        return build_symbol_performance_assessment(config, symbol, timestamp)

    store = load_symbol_memory_store(config)
    normalized = _normalize_symbol(symbol)
    state = _ensure_symbol_state(store, normalized)
    timestamp_text = _format_timestamp(timestamp)
    normalized_decision = str(final_decision or "HOLD").upper()
    kind = "signal"
    if normalized_decision == "MANAGE_OPEN_POSITION":
        kind = "management"
    elif rejection_stage in {"portfolio", "readiness"}:
        kind = "context"

    decision_entry = {
        "timestamp": timestamp_text,
        "final_decision": normalized_decision,
        "rejection_reason": rejection_reason,
        "rejection_stage": rejection_stage,
        "runtime_status": runtime_status,
        "kind": kind,
    }
    _append_unique(state["recent_decisions"], decision_entry, _decision_key)
    _trim_state(config, state)
    state["last_decision_at"] = timestamp_text
    state["last_decision"] = normalized_decision
    store["updated_at"] = pd.Timestamp.utcnow().isoformat()
    save_symbol_memory_store(config, store)
    return build_symbol_performance_assessment(config, normalized, timestamp)
