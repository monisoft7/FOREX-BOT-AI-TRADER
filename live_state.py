from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _default_live_state() -> dict:
    return {
        "symbols": {},
        "last_sync": None,
        "peak_equity": 0.0,
        "last_equity": 0.0,
        "last_balance": 0.0,
        "execution_failure_streak": 0,
        "last_execution_failure": None,
        "trading_pause_until": None,
        "trading_pause_reason": None,
    }


def load_live_state(path: str | Path) -> dict:
    resolved = Path(path)
    if resolved.exists():
        state = json.loads(resolved.read_text(encoding="utf-8"))
    else:
        state = _default_live_state()
    state.setdefault("symbols", {})
    state.setdefault("last_sync", None)
    state.setdefault("peak_equity", 0.0)
    state.setdefault("last_equity", 0.0)
    state.setdefault("last_balance", 0.0)
    state.setdefault("execution_failure_streak", 0)
    state.setdefault("last_execution_failure", None)
    state.setdefault("trading_pause_until", None)
    state.setdefault("trading_pause_reason", None)
    return state


def save_live_state(path: str | Path, state: dict) -> str:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return str(resolved.resolve())


def sync_live_state(state: dict, positions: list[dict]) -> dict:
    state.setdefault("execution_failure_streak", 0)
    state.setdefault("last_execution_failure", None)
    state.setdefault("trading_pause_until", None)
    state.setdefault("trading_pause_reason", None)
    state.setdefault("symbols", {})
    positions_by_symbol = {item["symbol"]: item for item in positions if item.get("symbol")}

    for symbol in list(state["symbols"].keys()):
        if symbol not in positions_by_symbol:
            current = state["symbols"].get(symbol, {})
            if current.get("status") == "pending_sync" and _pending_order_is_fresh(current):
                continue
            del state["symbols"][symbol]

    for symbol, position in positions_by_symbol.items():
        current = state["symbols"].get(symbol, {})
        state["symbols"][symbol] = _merge_live_symbol_state(current, position)

    state["last_sync"] = pd.Timestamp.utcnow().isoformat()
    return state


def _normalize_timestamp(value) -> pd.Timestamp:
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


def get_live_trading_pause_state(state: dict, now=None) -> dict:
    state.setdefault("execution_failure_streak", 0)
    state.setdefault("last_execution_failure", None)
    state.setdefault("trading_pause_until", None)
    state.setdefault("trading_pause_reason", None)

    current_time = _normalize_timestamp(now) if now is not None else pd.Timestamp.utcnow().tz_localize(None)
    pause_until_text = state.get("trading_pause_until")
    pause_reason = state.get("trading_pause_reason")
    active = False

    if pause_until_text:
        try:
            pause_until = _normalize_timestamp(pause_until_text)
        except Exception:
            pause_until = None
        if pause_until is not None and current_time < pause_until:
            active = True
            pause_until_text = pause_until.isoformat()
        else:
            state["execution_failure_streak"] = 0
            state["last_execution_failure"] = None
            state["trading_pause_until"] = None
            state["trading_pause_reason"] = None
            pause_until_text = None
            pause_reason = None

    return {
        "active": active,
        "pause_until": pause_until_text,
        "reason": pause_reason,
        "execution_failure_streak": int(state.get("execution_failure_streak", 0) or 0),
        "last_execution_failure": state.get("last_execution_failure"),
    }


def clear_live_execution_failures(state: dict) -> dict:
    state["execution_failure_streak"] = 0
    state["last_execution_failure"] = None
    if not get_live_trading_pause_state(state).get("active"):
        state["trading_pause_until"] = None
        state["trading_pause_reason"] = None
    return state


def register_live_execution_failure(
    state: dict,
    *,
    timestamp,
    reason: str,
    failure_threshold: int,
    pause_minutes: int,
) -> dict:
    state.setdefault("execution_failure_streak", 0)
    state.setdefault("last_execution_failure", None)
    state.setdefault("trading_pause_until", None)
    state.setdefault("trading_pause_reason", None)

    current_time = _normalize_timestamp(timestamp)
    streak = int(state.get("execution_failure_streak", 0) or 0) + 1
    state["execution_failure_streak"] = streak
    state["last_execution_failure"] = {
        "timestamp": current_time.isoformat(),
        "reason": str(reason or ""),
    }

    threshold = max(1, int(failure_threshold or 1))
    minutes = max(1, int(pause_minutes or 1))
    if streak >= threshold:
        pause_until = (current_time + pd.Timedelta(minutes=minutes)).isoformat()
        state["trading_pause_until"] = pause_until
        state["trading_pause_reason"] = f"execution failure streak {streak} reached threshold {threshold}"

    return state


def register_pending_live_order(state: dict, symbol: str, plan, order_result: dict) -> dict:
    state.setdefault("symbols", {})
    result_payload = order_result.get("result", {})
    ticket = result_payload.get("order") or result_payload.get("deal") or 0
    state["symbols"][symbol] = {
        "ticket": int(ticket or 0),
        "status": "pending_sync",
        "action": plan.action,
        "quantity": float(plan.quantity),
        "initial_quantity": float(plan.quantity),
        "remaining_quantity": float(plan.quantity),
        "entry": float(plan.entry),
        "stop_loss": float(plan.stop_loss),
        "take_profit": float(plan.take_profit),
        "take_profit_levels": [
            {
                "name": str(level.get("name", "")),
                "price": float(level.get("price", plan.take_profit) or plan.take_profit),
                "fraction": float(level.get("fraction", 0.0) or 0.0),
                "quantity": round(float(plan.quantity) * float(level.get("fraction", 0.0) or 0.0), 8),
                "filled": False,
            }
            for level in (plan.take_profit_levels or [{"name": "tp_final", "price": plan.take_profit, "fraction": 1.0}])
        ],
        "initial_stop_loss": float(plan.stop_loss),
        "initial_r": abs(float(plan.entry) - float(plan.stop_loss)),
        "opened_at": pd.Timestamp.utcnow().isoformat(),
        "last_update": pd.Timestamp.utcnow().isoformat(),
    }
    return state


def _merge_live_symbol_state(current: dict, position: dict) -> dict:
    entry = float(position.get("price_open", 0.0) or 0.0)
    stop_loss = float(position.get("stop_loss", 0.0) or 0.0)
    take_profit = float(position.get("take_profit", 0.0) or 0.0)
    initial_stop_loss = float(current.get("initial_stop_loss", stop_loss or entry) or entry)
    initial_r = float(current.get("initial_r", abs(entry - initial_stop_loss)) or abs(entry - initial_stop_loss))

    return {
        "ticket": int(position.get("ticket", current.get("ticket", 0)) or 0),
        "status": "open",
        "symbol": position.get("symbol"),
        "action": position.get("action", current.get("action")),
        "quantity": float(position.get("volume", current.get("quantity", 0.0)) or 0.0),
        "initial_quantity": float(current.get("initial_quantity", position.get("volume", 0.0)) or 0.0),
        "remaining_quantity": float(position.get("volume", current.get("remaining_quantity", 0.0)) or 0.0),
        "entry": entry,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "take_profit_levels": _merge_take_profit_levels(
            current.get("take_profit_levels"),
            take_profit=take_profit,
            current_volume=float(position.get("volume", current.get("remaining_quantity", 0.0)) or 0.0),
        ),
        "initial_stop_loss": initial_stop_loss,
        "initial_r": initial_r,
        "opened_at": current.get("opened_at") or position.get("opened_at"),
        "last_update": pd.Timestamp.utcnow().isoformat(),
    }


def _pending_order_is_fresh(entry: dict) -> bool:
    opened_at = entry.get("opened_at")
    if not opened_at:
        return False
    try:
        age_seconds = (pd.Timestamp.utcnow() - pd.Timestamp(opened_at)).total_seconds()
    except Exception:
        return False
    return age_seconds <= 120


def _merge_take_profit_levels(
    current_levels: list[dict] | None,
    take_profit: float,
    current_volume: float,
) -> list[dict]:
    if not current_levels:
        return [
            {
                "name": "tp_final",
                "price": float(take_profit or 0.0),
                "fraction": 1.0,
                "quantity": float(current_volume or 0.0),
                "filled": False,
            }
        ]

    levels: list[dict] = []
    for level in current_levels:
        levels.append(
            {
                "name": str(level.get("name", "tp")),
                "price": float(level.get("price", take_profit) or take_profit or 0.0),
                "fraction": float(level.get("fraction", 0.0) or 0.0),
                "quantity": float(level.get("quantity", 0.0) or 0.0),
                "filled": bool(level.get("filled", False)),
                "filled_at": level.get("filled_at"),
                "filled_volume": float(level.get("filled_volume", 0.0) or 0.0),
            }
        )
    return levels
