from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from backtester import Backtester, compute_trailing_stop, extract_spread_pips
from config import apply_symbol_overrides, load_config
from data_sources import load_multi_timeframe_data
from audit import record_signal_audit
from eligibility import build_trade_eligibility, infer_signal_rejection_stage
from execution_analytics import record_execution_analytics
from execution import MT5Executor
from indicators import enrich_timeframe, merge_timeframes
from live_state import (
    clear_live_execution_failures,
    get_live_trading_pause_state,
    load_live_state,
    register_live_execution_failure,
    register_pending_live_order,
    save_live_state,
    sync_live_state,
)
from performance_memory import (
    build_symbol_performance_assessment,
    ingest_trade_health_summary,
    record_symbol_cycle_decision,
    record_symbol_trade_result,
)
from ml_model import (
    DirectionModelBundle,
    NullDirectionModel,
    evaluate_model_drift,
    load_versioned_model_bundle,
    save_model_profile,
    save_versioned_model_bundle,
    train_direction_model,
)
from news_filter import build_news_filter
from paper_reporting import generate_paper_report, save_paper_report
from progress import emit_trace
from regime import assess_market_regime
from readiness import _news_provider_error_from_payload, evaluate_live_readiness
from risk_manager import AdaptiveRiskManager
from selector import run_walk_forward_analysis
from schemas import MarketSnapshot
from session_filter import TradingSessionFilter
from schemas import NewsImpact
from schemas import SignalDecision
from strategy import generate_signal


def resolve_symbols(config, symbols_arg: str | None = None) -> list[str]:
    if symbols_arg:
        return [symbol.strip().upper() for symbol in symbols_arg.split(",") if symbol.strip()]
    if config.data.symbols:
        return config.data.symbols
    return [config.data.symbol]


def _symbol_scope_slug(symbol: str) -> str:
    normalized = "".join(ch.lower() if ch.isalnum() else "_" for ch in symbol.strip())
    normalized = normalized.strip("_")
    return normalized or "symbol"


def _scoped_runtime_path(path_text: str, symbol: str) -> str:
    slug = _symbol_scope_slug(symbol)
    if "{symbol}" in path_text:
        return path_text.replace("{symbol}", slug)

    path = Path(path_text)
    stem = path.stem
    suffix = path.suffix
    if stem.endswith(f".{slug}"):
        return str(path)
    scoped_name = f"{stem}.{slug}{suffix}" if suffix else f"{path.name}.{slug}"
    return str(path.with_name(scoped_name))


def apply_runtime_path_scope(config, symbols: list[str]) -> None:
    if not config.runtime.paper_symbol_scoped_paths or len(symbols) != 1:
        return

    symbol = symbols[0]
    config.runtime.paper_state_path = _scoped_runtime_path(config.runtime.paper_state_path, symbol)
    config.runtime.paper_journal_path = _scoped_runtime_path(config.runtime.paper_journal_path, symbol)
    config.runtime.paper_report_path = _scoped_runtime_path(config.runtime.paper_report_path, symbol)
    config.runtime.signal_audit_path = _scoped_runtime_path(config.runtime.signal_audit_path, symbol)
    config.runtime.execution_analytics_path = _scoped_runtime_path(config.runtime.execution_analytics_path, symbol)
    config.runtime.symbol_memory_path = _scoped_runtime_path(config.runtime.symbol_memory_path, symbol)


def _resolve_fast_test_history_bars(config) -> int | None:
    if config.runtime.mode != "paper" or not config.runtime.fast_test_enabled:
        return None

    requested_bars = config.runtime.fast_test_history_bars
    if requested_bars is None or int(requested_bars) <= 0:
        return None

    minimum_safe_bars = max(int(config.data.min_rows_after_features) + 50, 200)
    effective_bars = max(int(requested_bars), minimum_safe_bars)
    return min(int(config.data.history_bars), effective_bars)


def _resolve_paper_session_runtime(args, config) -> tuple[bool, int | None, float | None]:
    fast_test_enabled = config.runtime.mode == "paper" and config.runtime.fast_test_enabled
    use_paper_session = bool(args.paper_loop or args.paper_cycles or fast_test_enabled)
    if not use_paper_session:
        return False, None, None

    cycles = args.paper_cycles
    if fast_test_enabled and not args.paper_loop and cycles is None:
        cycles = 1

    sleep_seconds = args.paper_sleep_seconds
    if fast_test_enabled and cycles is not None and sleep_seconds is None:
        sleep_seconds = 0.0

    return True, cycles, sleep_seconds


def prepare_signal_history(config, dataset):
    if (
        config.runtime.mode in {"paper", "live"}
        and config.runtime.use_closed_candle_for_automated_modes
        and config.data.source == "mt5"
        and len(dataset) > 1
    ):
        history = dataset.iloc[:-1].copy()
        emit_trace(
            config,
            f"using latest closed candle for automated mode symbol={config.data.symbol} rows={len(history)}",
        )
        return history
    return dataset.copy()


def _serialize_position(position):
    if not position:
        return None
    return _json_safe_value(dict(position))


def _deserialize_position(position):
    if not position:
        return None
    payload = dict(position)
    opened_at = payload.get("opened_at")
    if opened_at is not None:
        payload["opened_at"] = pd.Timestamp(opened_at)
    return payload


def _json_safe_value(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe_value(item) for item in value]
    return value


def _default_metrics() -> dict:
    return {
        "cycles_completed": 0,
        "processed_bars": 0,
        "skipped_bars": 0,
        "opened_positions": 0,
        "closed_positions": 0,
        "winning_trades": 0,
        "losing_trades": 0,
        "breakeven_trades": 0,
        "net_realized_pnl": 0.0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "max_balance": 0.0,
        "min_balance": 0.0,
    }


def _round_metrics(metrics: dict) -> dict:
    rounded = dict(metrics)
    for key in ["net_realized_pnl", "gross_profit", "gross_loss", "max_balance", "min_balance"]:
        rounded[key] = round(float(rounded.get(key, 0.0)), 2)
    return rounded


def _ensure_metrics_shape(metrics: dict, balance: float) -> dict:
    base = _default_metrics()
    base.update(metrics or {})
    if not base["max_balance"]:
        base["max_balance"] = balance
    if not base["min_balance"]:
        base["min_balance"] = balance
    return base


def _append_alert(state: dict, alert: dict) -> None:
    alerts = state.setdefault("recent_alerts", [])
    alerts.append(alert)
    max_alerts = 25
    if len(alerts) > max_alerts:
        del alerts[:-max_alerts]


def _load_paper_state(config, symbols: list[str]) -> dict:
    path = Path(config.runtime.paper_state_path)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        state = {
            "balance": config.runtime.initial_balance,
            "peak_balance": config.runtime.initial_balance,
            "metrics": _default_metrics(),
            "recent_alerts": [],
            "symbols": {},
        }
    state.setdefault("symbols", {})
    state["metrics"] = _ensure_metrics_shape(state.get("metrics", {}), float(state.get("balance", config.runtime.initial_balance)))
    state.setdefault("recent_alerts", [])
    for symbol in symbols:
        symbol_state = state["symbols"].setdefault(symbol, {"last_processed_bar": None, "position": None})
        symbol_state.setdefault("last_signal", None)
        symbol_state["metrics"] = _ensure_metrics_shape(
            symbol_state.get("metrics", {}),
            float(state.get("balance", config.runtime.initial_balance)),
        )
        symbol_state["metrics"]["cycles_completed"] = max(
            int(symbol_state["metrics"].get("cycles_completed", 0)),
            int(symbol_state["metrics"].get("processed_bars", 0)) + int(symbol_state["metrics"].get("skipped_bars", 0)),
        )
    state["balance"] = float(state.get("balance", config.runtime.initial_balance))
    state["peak_balance"] = float(state.get("peak_balance", state["balance"]))
    state["metrics"]["max_balance"] = max(float(state["metrics"]["max_balance"]), state["balance"], state["peak_balance"])
    state["metrics"]["min_balance"] = min(float(state["metrics"]["min_balance"]), state["balance"])
    return state


def reset_paper_runtime_files(config) -> list[str]:
    removed_paths: list[str] = []
    for path_text in (
        config.runtime.paper_state_path,
        config.runtime.paper_journal_path,
        config.runtime.paper_report_path,
    ):
        path = Path(path_text)
        if path.exists():
            path.unlink()
            removed_paths.append(str(path.resolve()))
            emit_trace(config, f"paper runtime reset removed path={path}")
    return removed_paths


def _save_paper_state(config, state: dict) -> None:
    path = Path(config.runtime.paper_state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe_value(state), indent=2, ensure_ascii=False), encoding="utf-8")


def _append_paper_journal(config, record: dict) -> None:
    path = Path(config.runtime.paper_journal_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _append_live_journal(config, record: dict) -> None:
    path = Path(config.runtime.live_journal_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _append_execution_analytics(payload: dict, records) -> None:
    if records is None:
        return
    if isinstance(records, dict):
        records = [records]
    normalized = [record for record in records if record]
    if not normalized:
        return
    payload.setdefault("execution_analytics", []).extend(normalized)


def _apply_market_snapshot_to_config(config, market_snapshot: MarketSnapshot) -> None:
    config.data.point = market_snapshot.point
    config.data.digits = market_snapshot.digits
    config.data.tick_size = market_snapshot.tick_size
    config.data.tick_value = market_snapshot.tick_value
    config.data.contract_size = market_snapshot.contract_size


def _find_managed_symbol_position(managed_positions: list[dict], symbol: str) -> dict | None:
    matches = [item for item in managed_positions if item.get("symbol") == symbol]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple managed live positions detected for {symbol}; flatten duplicates before continuing.")
    return matches[0] if matches else None


def _update_live_account_state(live_state: dict, account_snapshot: dict) -> tuple[float, float]:
    balance = float(account_snapshot.get("balance", 0.0) or 0.0)
    equity = float(account_snapshot.get("equity", balance) or balance)
    peak_equity = max(float(live_state.get("peak_equity", 0.0) or 0.0), equity)
    live_state["last_balance"] = balance
    live_state["last_equity"] = equity
    live_state["peak_equity"] = peak_equity
    return equity, peak_equity


def _manage_live_position(
    config,
    executor: MT5Executor,
    latest_row,
    market_snapshot: MarketSnapshot,
    live_state: dict,
    live_position: dict,
):
    symbol = live_position["symbol"]
    execution_records: list[dict] = []
    symbol_state = live_state.setdefault("symbols", {}).setdefault(
        symbol,
        {
            "entry": live_position["price_open"],
            "initial_stop_loss": live_position["stop_loss"] or live_position["price_open"],
            "initial_r": abs((live_position["stop_loss"] or live_position["price_open"]) - live_position["price_open"]),
            "take_profit": live_position["take_profit"],
            "initial_quantity": live_position.get("volume", 0.0),
            "remaining_quantity": live_position.get("volume", 0.0),
            "take_profit_levels": [
                {
                    "name": "tp_final",
                    "price": float(live_position["take_profit"] or 0.0),
                    "fraction": 1.0,
                    "quantity": float(live_position.get("volume", 0.0) or 0.0),
                    "filled": False,
                }
            ],
        },
    )
    current_volume = float(live_position.get("volume", symbol_state.get("remaining_quantity", 0.0)) or 0.0)
    symbol_state["remaining_quantity"] = current_volume
    working_position = {
        "action": live_position["action"],
        "entry": float(symbol_state.get("entry", live_position["price_open"])),
        "stop_loss": float(live_position.get("stop_loss", 0.0) or 0.0),
        "take_profit": float(live_position.get("take_profit", 0.0) or symbol_state.get("take_profit", 0.0)),
        "initial_stop_loss": float(symbol_state.get("initial_stop_loss", live_position.get("stop_loss", 0.0) or live_position["price_open"])),
        "initial_r": float(symbol_state.get("initial_r", abs(float(live_position["price_open"]) - float(live_position.get("stop_loss", 0.0) or live_position["price_open"])))),
        "take_profit_levels": list(symbol_state.get("take_profit_levels", [])),
    }
    current_price = market_snapshot.bid if live_position["action"] == "BUY" else market_snapshot.ask
    pending_levels = [level for level in working_position["take_profit_levels"] if not level.get("filled")]
    if pending_levels:
        next_level = pending_levels[0]
        level_price = float(next_level.get("price", working_position["take_profit"]) or working_position["take_profit"])
        level_hit = current_price >= level_price if live_position["action"] == "BUY" else current_price <= level_price
        if level_hit and current_volume > 0:
            volume_step = float(market_snapshot.volume_step or 0.01)
            min_volume = float(market_snapshot.volume_min or volume_step)
            requested_volume = float(next_level.get("quantity", current_volume) or current_volume)
            is_final_level = len(pending_levels) == 1
            close_volume = current_volume if is_final_level else min(requested_volume, current_volume)
            if not is_final_level and current_volume - close_volume < min_volume:
                close_volume = current_volume
            if volume_step > 0 and close_volume < current_volume:
                close_volume = int((close_volume + 1e-12) / volume_step) * volume_step
            close_volume = round(min(close_volume, current_volume), 8)
            if close_volume > 0:
                close_side = "BUY" if live_position["action"] == "SELL" else "SELL"
                close_request = {
                    "symbol": symbol,
                    "position": int(live_position["ticket"]),
                    "volume": float(close_volume),
                    "price": market_snapshot.ask if close_side == "BUY" else market_snapshot.bid,
                }
                close_started = time.perf_counter()
                try:
                    close_result = executor.close_position_partial(
                        symbol=symbol,
                        ticket=int(live_position["ticket"]),
                        volume=close_volume,
                        position_action=live_position["action"],
                        market=market_snapshot,
                    )
                except Exception as exc:
                    record_execution_analytics(
                        config,
                        action="partial_close",
                        symbol=symbol,
                        timestamp=pd.Timestamp.utcnow(),
                        request=close_request,
                        market=market_snapshot,
                        side=close_side,
                        order_type="MARKET",
                        send_latency_ms=(time.perf_counter() - close_started) * 1000.0,
                        success=False,
                        failure_reason=str(exc),
                    )
                    raise
                execution_records.append(
                    record_execution_analytics(
                        config,
                        action="partial_close",
                        symbol=symbol,
                        timestamp=pd.Timestamp.utcnow(),
                        attempt=close_result,
                        request=close_request,
                        market=market_snapshot,
                        side=close_side,
                        order_type="MARKET",
                        send_latency_ms=(time.perf_counter() - close_started) * 1000.0,
                        success=True,
                    )
                )
                next_level["filled"] = True
                next_level["filled_at"] = pd.Timestamp.utcnow().isoformat()
                next_level["filled_volume"] = close_volume
                symbol_state["take_profit_levels"] = working_position["take_profit_levels"]
                symbol_state["remaining_quantity"] = max(0.0, current_volume - close_volume)

                protection_update = None
                if symbol_state["remaining_quantity"] > 0:
                    breakeven_stop = working_position["entry"]
                    current_stop = float(live_position.get("stop_loss", 0.0) or 0.0)
                    if live_position["action"] == "BUY":
                        breakeven_stop = max(current_stop, breakeven_stop)
                    else:
                        breakeven_stop = min(current_stop, breakeven_stop)
                    if breakeven_stop != current_stop:
                        protection_request = {
                            "symbol": symbol,
                            "position": int(live_position["ticket"]),
                            "sl": float(breakeven_stop),
                            "tp": float(working_position["take_profit"]),
                        }
                        protection_started = time.perf_counter()
                        try:
                            protection_update = executor.update_position_protection(
                                symbol=symbol,
                                ticket=int(live_position["ticket"]),
                                stop_loss=breakeven_stop,
                                take_profit=working_position["take_profit"],
                            )
                        except Exception as exc:
                            record_execution_analytics(
                                config,
                                action="protection_update",
                                symbol=symbol,
                                timestamp=pd.Timestamp.utcnow(),
                                request=protection_request,
                                market=market_snapshot,
                                order_type="SLTP",
                                send_latency_ms=(time.perf_counter() - protection_started) * 1000.0,
                                success=False,
                                failure_reason=str(exc),
                            )
                            raise
                        execution_records.append(
                            record_execution_analytics(
                                config,
                                action="protection_update",
                                symbol=symbol,
                                timestamp=pd.Timestamp.utcnow(),
                                attempt=protection_update,
                                request=protection_request,
                                market=market_snapshot,
                                order_type="SLTP",
                                send_latency_ms=(time.perf_counter() - protection_started) * 1000.0,
                                success=True,
                            )
                        )
                        symbol_state["stop_loss"] = breakeven_stop

                symbol_state["last_update"] = pd.Timestamp.utcnow().isoformat()
                return {
                    "status": "partial_close_submitted",
                    "ticket": live_position["ticket"],
                    "target_name": next_level.get("name"),
                    "closed_volume": close_volume,
                    "remaining_quantity": round(symbol_state["remaining_quantity"], 8),
                    "result": close_result["result"],
                    "protection_update": protection_update["result"] if protection_update else None,
                    "execution_analytics": execution_records,
                }

    desired_stop = compute_trailing_stop(
        config,
        working_position,
        latest_row,
        spread_pips=market_snapshot.spread_pips,
    )
    if desired_stop is None:
        return None

    point = float(market_snapshot.point or 0.0)
    minimum_step = point if point > 0 else 1e-9
    current_stop = float(live_position.get("stop_loss", 0.0) or 0.0)
    if live_position["action"] == "BUY" and desired_stop <= current_stop + minimum_step * 0.5:
        return None
    if live_position["action"] == "SELL" and desired_stop >= current_stop - minimum_step * 0.5:
        return None

    freeze_distance = float(market_snapshot.trade_freeze_level_points or 0) * point
    current_price = market_snapshot.bid if live_position["action"] == "BUY" else market_snapshot.ask
    if freeze_distance > 0 and abs(current_price - desired_stop) <= freeze_distance:
        return {
            "status": "blocked_freeze_level",
            "ticket": live_position["ticket"],
            "desired_stop_loss": round(desired_stop, 6),
        }

    protection_request = {
        "symbol": symbol,
        "position": int(live_position["ticket"]),
        "sl": float(desired_stop),
        "tp": float(working_position["take_profit"]),
    }
    protection_started = time.perf_counter()
    try:
        protection_update = executor.update_position_protection(
            symbol=symbol,
            ticket=int(live_position["ticket"]),
            stop_loss=desired_stop,
            take_profit=working_position["take_profit"],
        )
    except Exception as exc:
        record_execution_analytics(
            config,
            action="protection_update",
            symbol=symbol,
            timestamp=pd.Timestamp.utcnow(),
            request=protection_request,
            market=market_snapshot,
            order_type="SLTP",
            send_latency_ms=(time.perf_counter() - protection_started) * 1000.0,
            success=False,
            failure_reason=str(exc),
        )
        raise
    execution_records.append(
        record_execution_analytics(
            config,
            action="protection_update",
            symbol=symbol,
            timestamp=pd.Timestamp.utcnow(),
            attempt=protection_update,
            request=protection_request,
            market=market_snapshot,
            order_type="SLTP",
            send_latency_ms=(time.perf_counter() - protection_started) * 1000.0,
            success=True,
        )
    )
    symbol_state["stop_loss"] = desired_stop
    symbol_state["take_profit"] = working_position["take_profit"]
    symbol_state["last_update"] = pd.Timestamp.utcnow().isoformat()
    return {
        "status": "updated",
        "ticket": live_position["ticket"],
        "stop_loss": round(desired_stop, 6),
        "result": protection_update["result"],
        "execution_analytics": execution_records,
    }


def _make_paper_bridge(config, balance: float, peak_balance: float, position) -> Backtester:
    bridge = Backtester(pd.DataFrame(), None, config, build_news_filter(config, purpose="backtest"))
    bridge.balance = balance
    bridge.peak_balance = peak_balance
    bridge.position = _deserialize_position(position)
    bridge.trades = []
    return bridge


def _record_open_metrics(state: dict, symbol_state: dict, balance: float) -> None:
    for metrics in (state["metrics"], symbol_state["metrics"]):
        metrics["opened_positions"] += 1
        metrics["max_balance"] = max(float(metrics["max_balance"]), balance)
        metrics["min_balance"] = min(float(metrics["min_balance"]), balance)


def _record_skip_metrics(state: dict, symbol_state: dict) -> None:
    state["metrics"]["skipped_bars"] += 1
    symbol_state["metrics"]["skipped_bars"] += 1


def _record_processed_metrics(state: dict, symbol_state: dict, balance: float) -> None:
    for metrics in (state["metrics"], symbol_state["metrics"]):
        metrics["processed_bars"] += 1
        metrics["max_balance"] = max(float(metrics["max_balance"]), balance)
        metrics["min_balance"] = min(float(metrics["min_balance"]), balance)


def _record_close_metrics(state: dict, symbol_state: dict, closed_trade: dict, balance: float) -> None:
    pnl = float(closed_trade["pnl"])
    gross_profit = max(pnl, 0.0)
    gross_loss = abs(min(pnl, 0.0))
    for metrics in (state["metrics"], symbol_state["metrics"]):
        metrics["closed_positions"] += 1
        metrics["net_realized_pnl"] += pnl
        metrics["gross_profit"] += gross_profit
        metrics["gross_loss"] += gross_loss
        metrics["max_balance"] = max(float(metrics["max_balance"]), balance)
        metrics["min_balance"] = min(float(metrics["min_balance"]), balance)
        if pnl > 0:
            metrics["winning_trades"] += 1
        elif pnl < 0:
            metrics["losing_trades"] += 1
        else:
            metrics["breakeven_trades"] += 1


def _process_paper_symbol_bar(
    config,
    state: dict,
    symbol: str,
    dataset: pd.DataFrame,
    signal_history: pd.DataFrame,
    bar_index: int,
    cycle_index: int,
    enforce_last_processed_guard: bool = True,
    use_next_bar_open_execution: bool = False,
):
    symbol_config = deepcopy(config)
    symbol_config.data.symbol = symbol
    apply_symbol_overrides(symbol_config, symbol)
    symbol_state = state["symbols"].setdefault(symbol, {"last_processed_bar": None, "position": None})
    symbol_state["metrics"]["cycles_completed"] += 1

    latest_row = signal_history.iloc[bar_index]
    execution_time = pd.Timestamp(latest_row["datetime"])
    bar_time = execution_time.isoformat()

    if enforce_last_processed_guard and symbol_state.get("last_processed_bar") == bar_time:
        if symbol_state.get("position") is not None:
            _record_skip_metrics(state, symbol_state)
            event = {
                "event": "skip",
                "cycle": cycle_index,
                "symbol": symbol,
                "status": "skipped",
                "reason": "position already open on this candle",
                "bar_time": bar_time,
                "has_open_position": True,
            }
            _append_paper_journal(symbol_config, event)
            emit_trace(symbol_config, f"paper session symbol skipped (open position) cycle={cycle_index} symbol={symbol} bar={bar_time}")
            return event
        emit_trace(symbol_config, f"re-evaluating same candle {bar_time}")

    bridge = _make_paper_bridge(
        symbol_config,
        balance=float(state["balance"]),
        peak_balance=float(state["peak_balance"]),
        position=symbol_state.get("position"),
    )
    closed_trade = None
    had_position_at_bar_open = bridge.position is not None
    if had_position_at_bar_open:
        bridge._manage_open_position(latest_row, execution_time)
        if bridge.trades:
            closed_trade = bridge.trades[-1]

    payload = None
    opened_position = None
    blocked_by_position_limit = False
    analysis_timestamp = execution_time

    def record_closed_trade(trade: dict) -> None:
        _record_close_metrics(state, symbol_state, trade, float(bridge.balance))
        record_symbol_trade_result(
            symbol_config,
            symbol,
            trade["closed_at"],
            float(trade["pnl"]),
            reason=str(trade.get("exit_reason") or ""),
            source="paper",
        )
        alert = {
            "type": "position_closed",
            "symbol": symbol,
            "bar_time": bar_time,
            "action": trade["action"],
            "pnl": round(float(trade["pnl"]), 2),
            "exit_reason": trade["exit_reason"],
        }
        _append_alert(state, alert)
        emit_trace(
            symbol_config,
            f"paper position closed symbol={symbol} pnl={trade['pnl']:.2f} reason={trade['exit_reason']}",
        )
        _append_paper_journal(
            symbol_config,
            {
                "event": "close",
                "cycle": cycle_index,
                "symbol": symbol,
                "bar_time": bar_time,
                "balance": round(float(bridge.balance), 2),
                "peak_balance": round(max(float(state["peak_balance"]), float(bridge.peak_balance), float(bridge.balance)), 2),
                "trade": trade,
            },
        )

    if closed_trade:
        record_closed_trade(closed_trade)

    if not had_position_at_bar_open and bridge.position is None:
        history_end = bar_index if use_next_bar_open_execution else bar_index + 1
        if history_end <= 0:
            hold_reason = "diagnostic replay requires a prior closed candle before next-bar execution"
            payload = {
                "mode": "paper",
                "symbol": symbol,
                "timeframe": symbol_config.data.execution_timeframe,
                "decision": {"action": "HOLD", "reasons": [hold_reason]},
                "final_decision": "HOLD",
                "trade_eligibility": {
                    "approved": False,
                    "final_decision": "HOLD",
                    "rejection_reason": hold_reason,
                    "rejection_stage": "timing",
                    "reasons": [hold_reason],
                },
                "plan": None,
            }
        else:
            history_slice = signal_history.iloc[:history_end].copy()
            analysis = analyze_signal_cycle(
                symbol_config,
                dataset=dataset,
                signal_history=history_slice,
                equity=float(state["balance"]),
                peak_equity=float(state["peak_balance"]),
                entry_price=float(latest_row["open"]) if use_next_bar_open_execution else None,
            )
            payload = analysis["payload"]
            plan = analysis["plan_obj"]
            analysis_timestamp = pd.Timestamp(analysis["analysis_timestamp"])

            open_positions_count = sum(
                1
                for item in state["symbols"].values()
                if item.get("position") is not None
            )
            if plan is not None and open_positions_count >= symbol_config.risk.max_open_positions:
                blocked_by_position_limit = True
                position_limit_reason = (
                    f"max_open_positions reached ({open_positions_count}/{symbol_config.risk.max_open_positions})"
                )
                payload["final_decision"] = "BLOCK"
                if payload.get("trade_eligibility") is not None:
                    payload["trade_eligibility"]["approved"] = False
                    payload["trade_eligibility"]["final_decision"] = "BLOCK"
                    payload["trade_eligibility"]["rejection_reason"] = position_limit_reason
                    payload["trade_eligibility"]["rejection_stage"] = "portfolio"
                    reasons = list(payload["trade_eligibility"].get("reasons", []))
                    if position_limit_reason not in reasons:
                        reasons.append(position_limit_reason)
                    payload["trade_eligibility"]["reasons"] = reasons
                emit_trace(
                    symbol_config,
                    f"paper open blocked by max_open_positions symbol={symbol} open_positions={open_positions_count}",
                )
            elif plan is not None:
                bridge._open_position(plan, latest_row, execution_time)
                opened_position = bridge.position
                _record_open_metrics(state, symbol_state, float(state["balance"]))
                alert = {
                    "type": "position_opened",
                    "symbol": symbol,
                    "bar_time": bar_time,
                    "action": plan.action,
                    "quantity": plan.quantity,
                    "entry": round(float(plan.entry), 6),
                }
                _append_alert(state, alert)
                emit_trace(
                    symbol_config,
                    f"paper position opened symbol={symbol} action={plan.action} quantity={plan.quantity}",
                )
                _append_paper_journal(
                    symbol_config,
                    {
                        "event": "open",
                        "cycle": cycle_index,
                        "symbol": symbol,
                        "bar_time": bar_time,
                        "balance": round(float(state["balance"]), 2),
                        "peak_balance": round(float(state["peak_balance"]), 2),
                        "alert": alert,
                        "final_decision": payload.get("final_decision"),
                        "trade_eligibility": payload.get("trade_eligibility"),
                        "decision": payload["decision"],
                        "plan": payload["plan"],
                    },
                )
                if use_next_bar_open_execution:
                    bridge._manage_open_position(latest_row, execution_time)
                    if bridge.trades:
                        closed_trade = bridge.trades[-1]
                        record_closed_trade(closed_trade)
    else:
        payload = {
            "mode": "paper",
            "symbol": symbol,
            "final_decision": "MANAGE_OPEN_POSITION",
            "trade_eligibility": None,
            "decision": {
                "action": "MANAGE_OPEN_POSITION",
                "reasons": ["existing paper position is still open"],
            },
            "plan": None,
        }

    state["balance"] = round(float(bridge.balance), 2)
    state["peak_balance"] = round(max(float(state["peak_balance"]), float(bridge.peak_balance), float(bridge.balance)), 2)
    symbol_state["position"] = _serialize_position(bridge.position)

    trade_eligibility = payload.get("trade_eligibility") or {}
    final_decision = payload.get("final_decision", payload["decision"]["action"])
    symbol_state["last_processed_bar"] = bar_time
    symbol_state["last_signal"] = {
        "bar_time": bar_time,
        "decision_action": payload["decision"]["action"],
        "decision_reasons": payload["decision"].get("reasons", []),
        "final_decision": final_decision,
        "rejection_reason": trade_eligibility.get("rejection_reason"),
        "rejection_stage": trade_eligibility.get("rejection_stage"),
        "eligibility_reasons": trade_eligibility.get("reasons", []),
    }
    _record_processed_metrics(state, symbol_state, float(state["balance"]))
    event = {
        "event": "cycle_result",
        "cycle": cycle_index,
        "symbol": symbol,
        "status": "processed",
        "bar_time": bar_time,
        "closed_trade": closed_trade is not None,
        "opened_position": opened_position is not None,
        "has_open_position": symbol_state.get("position") is not None,
        "blocked_by_position_limit": blocked_by_position_limit,
        "balance": state["balance"],
        "peak_balance": state["peak_balance"],
        "decision_action": payload["decision"]["action"],
        "decision_reasons": payload["decision"].get("reasons", []),
        "final_decision": final_decision,
        "rejection_reason": trade_eligibility.get("rejection_reason"),
        "rejection_stage": trade_eligibility.get("rejection_stage"),
        "eligibility_reasons": trade_eligibility.get("reasons", []),
    }
    _append_paper_journal(symbol_config, event)
    record_signal_audit(
        symbol_config,
        payload=payload,
        analysis_timestamp=analysis_timestamp,
        runtime_status=event["decision_action"],
    )
    record_symbol_cycle_decision(
        symbol_config,
        symbol,
        analysis_timestamp,
        final_decision,
        rejection_reason=trade_eligibility.get("rejection_reason"),
        rejection_stage=trade_eligibility.get("rejection_stage"),
        runtime_status=event["decision_action"],
    )
    emit_trace(
        symbol_config,
        (
            f"paper session symbol done cycle={cycle_index} symbol={symbol} "
            f"decision={event['decision_action']} final={event['final_decision']}"
        ),
    )
    return event


def build_feature_dataset(config):
    emit_trace(config, f"build dataset start symbol={config.data.symbol} source={config.data.source}")
    original_history_bars = int(config.data.history_bars)
    effective_history_bars = _resolve_fast_test_history_bars(config)
    if effective_history_bars is not None and effective_history_bars != original_history_bars:
        emit_trace(
            config,
            (
                f"fast test history override symbol={config.data.symbol} "
                f"bars={effective_history_bars} original={original_history_bars}"
            ),
        )
        config.data.history_bars = effective_history_bars
    try:
        frames = load_multi_timeframe_data(config)
    finally:
        config.data.history_bars = original_history_bars
    execution = enrich_timeframe(frames[config.data.execution_timeframe])
    higher = {
        timeframe: enrich_timeframe(frame)
        for timeframe, frame in frames.items()
        if timeframe != config.data.execution_timeframe
    }
    dataset = merge_timeframes(execution, higher)
    if len(dataset) < config.data.min_rows_after_features:
        raise ValueError(
            f"Not enough feature rows ({len(dataset)}) after preprocessing for {config.data.symbol}. "
            "Provide more history in CSV/MT5 before trusting results."
        )
    emit_trace(config, f"build dataset done symbol={config.data.symbol} rows={len(dataset)}")
    return dataset


def train_and_store_model(config, dataset=None):
    apply_symbol_overrides(config, config.data.symbol)
    emit_trace(config, f"model training start symbol={config.data.symbol}")
    if dataset is None:
        dataset = build_feature_dataset(config)

    training_history = dataset.copy()
    emit_trace(config, f"train model artifact start symbol={config.data.symbol} rows={len(training_history)}")
    model_bundle = train_direction_model(training_history.copy(), config)
    if config.selector.enabled:
        emit_trace(config, f"train selector snapshot start symbol={config.data.symbol}")
        model_bundle.qualification = run_walk_forward_analysis(training_history, config)
        emit_trace(config, f"train selector snapshot done symbol={config.data.symbol}")
    artifact = save_versioned_model_bundle(model_bundle, config, config.data.symbol)
    emit_trace(
        config,
        (
            f"train model artifact done symbol={config.data.symbol} "
            f"version={artifact['version']} accuracy={model_bundle.accuracy:.4f}"
        ),
    )
    return {
        "mode": "train_model",
        "symbol": config.data.symbol,
        "version": artifact["version"],
        "artifact_path": artifact["artifact_path"],
        "artifact_root": artifact["artifact_root"],
        "profile_path": artifact["profile_path"],
        "latest_pointer_path": artifact["latest_pointer_path"],
        "latest_registry_path": artifact["latest_registry_path"],
        "model_path": artifact["model_path"],
        "model_accuracy": round(model_bundle.accuracy, 4),
        "model_training_rows": model_bundle.training_rows,
        "dataset_rows": len(training_history),
        "qualification": model_bundle.qualification,
    }


def run_multi_symbol_model_training(config, symbols: list[str]):
    emit_trace(config, f"multi model training start symbols={','.join(symbols)}")
    results = []
    trained_symbols: list[str] = []

    for symbol in symbols:
        symbol_config = deepcopy(config)
        symbol_config.data.symbol = symbol
        emit_trace(symbol_config, f"symbol training start symbol={symbol}")
        try:
            result = train_and_store_model(symbol_config)
            result["status"] = "ok"
            trained_symbols.append(symbol)
        except Exception as exc:
            result = {
                "mode": "train_model",
                "symbol": symbol,
                "status": "error",
                "error": str(exc),
            }
        results.append(result)
        emit_trace(symbol_config, f"symbol training done symbol={symbol} status={result.get('status')}")

    return {
        "mode": "multi_train_model",
        "symbols_requested": len(symbols),
        "symbols_trained": len(trained_symbols),
        "trained_symbols": trained_symbols,
        "results": results,
    }


def run_backtest(config):
    apply_symbol_overrides(config, config.data.symbol)
    emit_trace(config, f"backtest start symbol={config.data.symbol}")
    dataset = build_feature_dataset(config)
    split_index = max(config.model.min_train_size, int(len(dataset) * (1.0 - config.model.test_size)))
    train_df = dataset.iloc[:split_index].copy()
    test_df = dataset.iloc[split_index:].copy()

    emit_trace(config, f"train model start symbol={config.data.symbol} train_rows={len(train_df)}")
    model_bundle = train_direction_model(train_df, config)
    model_registry_path = save_model_profile(model_bundle.profile, config.model.registry_path, config.data.symbol)
    model_drift = (
        evaluate_model_drift(
            test_df,
            model_bundle.profile,
            lookback_rows=config.model.drift_lookback_rows,
            max_feature_zscore=config.model.max_feature_zscore,
            max_drifted_features=config.model.max_drifted_features,
        )
        if config.model.drift_monitor_enabled
        else {"available": False, "ok": True, "reason": "model drift monitoring is disabled"}
    )
    emit_trace(config, f"train model done symbol={config.data.symbol} accuracy={model_bundle.accuracy:.4f}")
    news_filter = build_news_filter(config, purpose="backtest")
    backtester = Backtester(test_df, model_bundle, config, news_filter)
    results = backtester.run()
    results["model_accuracy"] = round(model_bundle.accuracy, 4)
    results["model_training_rows"] = model_bundle.training_rows
    results["model_registry_path"] = model_registry_path
    results["model_drift"] = model_drift
    results["dataset_rows"] = len(dataset)
    emit_trace(config, f"backtest done symbol={config.data.symbol} trades={results.get('trades', 0)} net_profit={results.get('net_profit')}")
    return results


def run_multi_symbol_backtest(config, symbols: list[str]):
    emit_trace(config, f"multi backtest start symbols={','.join(symbols)}")
    per_symbol = []
    for symbol in symbols:
        symbol_config = deepcopy(config)
        symbol_config.data.symbol = symbol
        emit_trace(symbol_config, f"symbol cycle start mode=backtest symbol={symbol}")
        try:
            result = run_backtest(symbol_config)
            if symbol_config.selector.enabled:
                dataset = build_feature_dataset(symbol_config)
                result["qualification"] = run_walk_forward_analysis(dataset, symbol_config)
            result["status"] = "ok"
        except Exception as exc:
            result = {
                "symbol": symbol,
                "status": "error",
                "error": str(exc),
            }
        per_symbol.append(result)
        emit_trace(symbol_config, f"symbol cycle done mode=backtest symbol={symbol} status={result.get('status')}")

    completed = [item for item in per_symbol if item.get("status") == "ok"]
    profitable = [item for item in completed if item.get("net_profit", 0) > 0]
    qualified = [
        item["symbol"]
        for item in completed
        if item.get("qualification", {}).get("summary", {}).get("qualified")
    ]
    aggregate = {
        "symbols_tested": len(symbols),
        "completed": len(completed),
        "profitable_symbols": len(profitable),
        "qualified_symbols": len(qualified),
        "approved_symbols": qualified,
        "net_profit_total": round(sum(item.get("net_profit", 0.0) for item in completed), 2),
        "average_profit_factor": round(
            sum(item.get("profit_factor", 0.0) or 0.0 for item in completed) / len(completed),
            4,
        )
        if completed
        else None,
        "average_model_accuracy": round(
            sum(item.get("model_accuracy", 0.0) for item in completed) / len(completed),
            4,
        )
        if completed
        else None,
    }
    return {
        "mode": "multi_backtest",
        "data_source": config.data.source,
        "aggregate": aggregate,
        "results": per_symbol,
    }


def _hold_payload(symbol: str, reason: str) -> SignalDecision:
    return SignalDecision(
        action="HOLD",
        confidence=0.0,
        long_score=0.0,
        short_score=0.0,
        regime="blocked",
        reasons=[reason],
    )


def analyze_signal_cycle(
    config,
    dataset=None,
    signal_history=None,
    equity: float | None = None,
    peak_equity: float | None = None,
    market_snapshot: MarketSnapshot | None = None,
    entry_price: float | None = None,
):
    if dataset is None:
        dataset = build_feature_dataset(config)
    if signal_history is None:
        signal_history = prepare_signal_history(config, dataset)
    if signal_history.empty:
        raise ValueError(f"No rows available for signal analysis on {config.data.symbol}")

    model_registry_path = None
    model_artifact_path = None
    model_version = None
    if not config.model.enabled:
        model_bundle = DirectionModelBundle(
            model=NullDirectionModel(feature_columns=[]),
            feature_columns=[],
            accuracy=0.5,
        )
        emit_trace(config, f"signal cycle model loading skipped symbol={config.data.symbol} because model.enabled=false")
    elif config.runtime.mode == "backtest":
        emit_trace(config, f"signal cycle train model start symbol={config.data.symbol}")
        model_bundle = train_direction_model(signal_history.copy(), config)
        emit_trace(config, f"signal cycle train model done symbol={config.data.symbol} accuracy={model_bundle.accuracy:.4f}")
    else:
        requested_version = config.model.inference_version or "latest"
        emit_trace(
            config,
            f"signal cycle load model start symbol={config.data.symbol} version={requested_version}",
        )
        model_bundle = load_versioned_model_bundle(config, config.data.symbol, version=config.model.inference_version)
        model_registry_path = model_bundle.registry_path
        model_artifact_path = model_bundle.artifact_path
        model_version = model_bundle.version
        emit_trace(
            config,
            (
                f"signal cycle load model done symbol={config.data.symbol} "
                f"version={model_version} accuracy={model_bundle.accuracy:.4f}"
            ),
        )

    missing_model_features = [
        column for column in model_bundle.feature_columns if column not in signal_history.columns
    ]
    if missing_model_features:
        preview = ", ".join(missing_model_features[:5])
        raise ValueError(
            f"stored model artifact for {config.data.symbol} expects missing features: {preview}"
        )

    model_drift = (
        evaluate_model_drift(
            signal_history,
            model_bundle.profile,
            lookback_rows=config.model.drift_lookback_rows,
            max_feature_zscore=config.model.max_feature_zscore,
            max_drifted_features=config.model.max_drifted_features,
        )
        if config.model.drift_monitor_enabled
        else {"available": False, "ok": True, "reason": "model drift monitoring is disabled"}
    )
    latest_history = signal_history.copy()
    latest_row = signal_history.iloc[-1]
    qualification = None
    eligibility = {
        "qualified": True,
        "reason": "symbol passed automation gate",
    }
    if config.selector.enabled:
        if config.runtime.mode == "backtest":
            qualification = run_walk_forward_analysis(signal_history, config)
        else:
            qualification = model_bundle.qualification
            if not qualification:
                qualification = {
                    "summary": {
                        "qualified": False,
                        "reason": "stored selector qualification is unavailable",
                    },
                    "windows": [],
                }
        if not qualification["summary"]["qualified"]:
            eligibility = {
                "qualified": False,
                "reason": qualification["summary"].get("reason") or "symbol blocked by walk-forward selector",
            }
            emit_trace(config, f"symbol rejected by selector symbol={config.data.symbol}")

    session_filter = TradingSessionFilter(config)
    session_state = session_filter.evaluate(latest_row["datetime"])
    if not eligibility["qualified"]:
        news_impact = NewsImpact(summary="skipped because symbol is blocked")
        decision = _hold_payload(config.data.symbol, eligibility["reason"])
    elif not session_state.allowed:
        news_impact = NewsImpact(summary="skipped because session is blocked")
        decision = _hold_payload(config.data.symbol, session_state.reason)
    else:
        news_filter = build_news_filter(config, purpose="signal")
        news_impact = news_filter.evaluate(latest_row["datetime"], config.data.symbol)
        decision = generate_signal(latest_history, model_bundle, config, news_impact)

    signal_spread_pips = (
        float(market_snapshot.spread_pips)
        if market_snapshot is not None
        else extract_spread_pips(latest_row, config)
    )
    market_regime = assess_market_regime(signal_history, config, spread_pips=signal_spread_pips)
    symbol_memory = build_symbol_performance_assessment(config, config.data.symbol, latest_row["datetime"])
    risk_manager = AdaptiveRiskManager(config)
    if not eligibility["qualified"]:
        trade_eligibility = build_trade_eligibility(
            config=config,
            decision=decision,
            news_impact=news_impact,
            spread_pips=signal_spread_pips,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            approved=False,
            final_decision="HOLD",
            rejection_reason=eligibility["reason"],
            rejection_stage="selector",
            reasons=[eligibility["reason"]],
            market_quality=0.0,
        )
    elif not session_state.allowed:
        trade_eligibility = build_trade_eligibility(
            config=config,
            decision=decision,
            news_impact=news_impact,
            spread_pips=signal_spread_pips,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            approved=False,
            final_decision="HOLD",
            rejection_reason=session_state.reason,
            rejection_stage="session",
            reasons=[session_state.reason],
            market_quality=0.0,
        )
    elif decision.action == "HOLD":
        signal_stage = infer_signal_rejection_stage(decision, news_impact)
        signal_reason = decision.reasons[-1] if decision.reasons else "signal did not produce a tradeable setup"
        trade_eligibility = build_trade_eligibility(
            config=config,
            decision=decision,
            news_impact=news_impact,
            spread_pips=signal_spread_pips,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            approved=False,
            final_decision="HOLD",
            rejection_reason=signal_reason,
            rejection_stage=signal_stage,
            reasons=[signal_reason],
            market_quality=0.0 if signal_stage in {"news", "session", "selector"} else None,
        )
    elif market_regime.block_entries:
        trade_eligibility = build_trade_eligibility(
            config=config,
            decision=decision,
            news_impact=news_impact,
            spread_pips=signal_spread_pips,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            approved=False,
            final_decision="BLOCK",
            rejection_reason=market_regime.summary or "market regime blocks new entries",
            rejection_stage="regime",
            reasons=list(market_regime.reasons) or [market_regime.summary or "market regime blocks new entries"],
            market_quality=0.0,
            risk_quality=0.0,
        )
    elif symbol_memory.block_entries:
        trade_eligibility = build_trade_eligibility(
            config=config,
            decision=decision,
            news_impact=news_impact,
            spread_pips=signal_spread_pips,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            approved=False,
            final_decision="BLOCK",
            rejection_reason=symbol_memory.summary or "symbol-specific performance memory blocks new entries",
            rejection_stage="symbol_memory",
            reasons=list(symbol_memory.reasons)
            or [symbol_memory.summary or "symbol-specific performance memory blocks new entries"],
            market_quality=0.0,
            risk_quality=0.0,
        )
    else:
        effective_entry_price = entry_price
        if effective_entry_price is None and market_snapshot is not None:
            effective_entry_price = market_snapshot.ask if decision.action == "BUY" else market_snapshot.bid
        trade_eligibility = risk_manager.assess_trade_eligibility(
            decision=decision,
            row=latest_row,
            equity=equity if equity is not None else config.runtime.initial_balance,
            peak_equity=peak_equity if peak_equity is not None else config.runtime.initial_balance,
            symbol=config.data.symbol,
            spread_pips=signal_spread_pips,
            news_impact=news_impact,
            market_regime=market_regime,
            symbol_memory=symbol_memory,
            entry_price=effective_entry_price,
            market=market_snapshot,
        )
    plan = trade_eligibility.plan

    payload = {
        "mode": config.runtime.mode,
        "symbol": config.data.symbol,
        "timeframe": config.data.execution_timeframe,
        "eligibility": eligibility,
        "market_regime": asdict(market_regime),
        "symbol_memory": asdict(symbol_memory),
        "qualification": qualification,
        "session": asdict(session_state),
        "decision": asdict(decision),
        "final_decision": trade_eligibility.final_decision,
        "trade_eligibility": asdict(trade_eligibility),
        "news": asdict(news_impact),
        "plan": asdict(plan) if plan else None,
        "market": asdict(market_snapshot) if market_snapshot else None,
        "analysis_spread_pips": round(float(signal_spread_pips), 4),
        "model_accuracy": round(model_bundle.accuracy, 4),
        "model_training_rows": model_bundle.training_rows,
        "model_registry_path": model_registry_path,
        "model_artifact_path": model_artifact_path,
        "model_version": model_version,
        "model_drift": model_drift,
        "dataset_rows": len(signal_history),
    }

    return {
        "payload": payload,
        "latest_row": latest_row,
        "plan_obj": plan,
        "analysis_timestamp": pd.Timestamp(latest_row["datetime"]),
        "signal_history_rows": len(signal_history),
    }


def run_live_readiness_report(config):
    apply_symbol_overrides(config, config.data.symbol)
    executor = MT5Executor(config)
    live_state = load_live_state(config.runtime.live_state_path)
    try:
        terminal_snapshot = executor.get_terminal_snapshot()
        account_snapshot = executor.get_account_snapshot()
        market_snapshot = executor.get_market_snapshot(config.data.symbol)
        _apply_market_snapshot_to_config(config, market_snapshot)
        managed_positions = executor.list_managed_positions()
        live_state = sync_live_state(live_state, managed_positions)
        trading_pause = get_live_trading_pause_state(live_state)
        equity, peak_equity = _update_live_account_state(live_state, account_snapshot)
        paper_report = generate_paper_report(config.runtime.paper_state_path, config.runtime.paper_journal_path)
        try:
            broker_trade_health = executor.get_strategy_trade_health(
                config.data.symbol,
                lookback_days=config.live_readiness.broker_trade_health_lookback_days,
            )
        except Exception as exc:
            broker_trade_health = {"available": False, "error": str(exc)}
        if broker_trade_health.get("available"):
            ingest_trade_health_summary(config, config.data.symbol, broker_trade_health)

        analysis = None
        analysis_error = None
        try:
            dataset = build_feature_dataset(config)
            analysis = analyze_signal_cycle(
                config,
                dataset=dataset,
                equity=equity,
                peak_equity=peak_equity,
                market_snapshot=market_snapshot,
            )
        except Exception as exc:
            analysis_error = str(exc)

        readiness = evaluate_live_readiness(
            config,
            market_snapshot=market_snapshot,
            account_snapshot=account_snapshot,
            terminal_snapshot=terminal_snapshot,
            managed_positions=managed_positions,
            paper_report=paper_report,
            analysis_payload=analysis["payload"] if analysis else None,
            broker_trade_health=broker_trade_health,
        )
        if analysis_error:
            readiness["ready"] = False
            readiness["blocking_issues"].append(f"analysis pipeline failed: {analysis_error}")

        payload = {
            "mode": "live_readiness",
            "symbol": config.data.symbol,
            "ready": readiness["ready"],
            "readiness": readiness,
            "account": {
                "login": account_snapshot.get("login"),
                "server": account_snapshot.get("server"),
                "balance": account_snapshot.get("balance"),
                "equity": account_snapshot.get("equity"),
                "margin_free": account_snapshot.get("margin_free"),
                "trade_allowed": account_snapshot.get("trade_allowed"),
                "trade_expert": account_snapshot.get("trade_expert"),
            },
            "terminal": {
                "connected": terminal_snapshot.get("connected"),
                "trade_allowed": terminal_snapshot.get("trade_allowed"),
                "tradeapi_disabled": terminal_snapshot.get("tradeapi_disabled"),
                "dlls_allowed": terminal_snapshot.get("dlls_allowed"),
            },
            "market": asdict(market_snapshot),
            "managed_positions": managed_positions,
            "trading_pause": trading_pause,
            "broker_trade_health": broker_trade_health,
            "paper_report": paper_report,
            "analysis": analysis["payload"] if analysis else None,
            "live_state_path": save_live_state(config.runtime.live_state_path, live_state),
        }
        _append_live_journal(
            config,
            {
                "event": "live_readiness_report",
                "symbol": config.data.symbol,
                "ready": readiness["ready"],
                "blocking_issues": readiness["blocking_issues"],
                "warnings": readiness["warnings"],
            },
        )
        return payload
    finally:
        executor.shutdown()


def run_signal_cycle(config):
    apply_symbol_overrides(config, config.data.symbol)
    emit_trace(config, f"signal cycle start mode={config.runtime.mode} symbol={config.data.symbol}")
    dataset = build_feature_dataset(config)
    if config.runtime.mode == "live":
        executor = MT5Executor(config)
        try:
            terminal_snapshot = executor.get_terminal_snapshot()
            account_snapshot = executor.get_account_snapshot()
            market_snapshot = executor.get_market_snapshot(config.data.symbol)
            _apply_market_snapshot_to_config(config, market_snapshot)
            live_state = load_live_state(config.runtime.live_state_path)
            managed_positions = executor.list_managed_positions()
            live_state = sync_live_state(live_state, managed_positions)
            equity, peak_equity = _update_live_account_state(live_state, account_snapshot)
            paper_report = generate_paper_report(config.runtime.paper_state_path, config.runtime.paper_journal_path)
            try:
                broker_trade_health = executor.get_strategy_trade_health(
                    config.data.symbol,
                    lookback_days=config.live_readiness.broker_trade_health_lookback_days,
                )
            except Exception as exc:
                broker_trade_health = {"available": False, "error": str(exc)}
            if broker_trade_health.get("available"):
                ingest_trade_health_summary(config, config.data.symbol, broker_trade_health)

            analysis = analyze_signal_cycle(
                config,
                dataset=dataset,
                equity=equity,
                peak_equity=peak_equity,
                market_snapshot=market_snapshot,
            )
            payload = analysis["payload"]
            plan = analysis["plan_obj"]
            latest_row = analysis["latest_row"]
            payload["account"] = {
                "login": account_snapshot.get("login"),
                "server": account_snapshot.get("server"),
                "balance": round(float(account_snapshot.get("balance", 0.0) or 0.0), 2),
                "equity": round(float(account_snapshot.get("equity", 0.0) or 0.0), 2),
                "margin_free": round(float(account_snapshot.get("margin_free", 0.0) or 0.0), 2),
            }
            payload["terminal"] = {
                "connected": terminal_snapshot.get("connected"),
                "trade_allowed": terminal_snapshot.get("trade_allowed"),
                "tradeapi_disabled": terminal_snapshot.get("tradeapi_disabled"),
                "dlls_allowed": terminal_snapshot.get("dlls_allowed"),
            }

            live_state = sync_live_state(live_state, managed_positions)
            readiness = evaluate_live_readiness(
                config,
                market_snapshot=market_snapshot,
                account_snapshot=account_snapshot,
                terminal_snapshot=terminal_snapshot,
                managed_positions=managed_positions,
                paper_report=paper_report,
                analysis_payload=payload,
                broker_trade_health=broker_trade_health,
            )
            payload["live_readiness"] = readiness
            payload["broker_trade_health"] = broker_trade_health
            payload["trading_pause"] = get_live_trading_pause_state(live_state, analysis["analysis_timestamp"])
            live_position = _find_managed_symbol_position(managed_positions, config.data.symbol)
            if live_position is not None:
                payload["live_position"] = live_position
                position_update = _manage_live_position(
                    config,
                    executor,
                    latest_row,
                    market_snapshot,
                    live_state,
                    live_position,
                )
                if position_update:
                    payload["live_position_update"] = position_update
                    _append_execution_analytics(payload, position_update.get("execution_analytics"))
                payload["live_status"] = "managed existing live position"
                plan = None
                _append_live_journal(
                    config,
                    {
                        "event": "manage_position",
                        "symbol": config.data.symbol,
                        "ticket": live_position["ticket"],
                        "update": position_update,
                        "execution_analytics": position_update.get("execution_analytics") if position_update else None,
                    },
                )
            elif config.runtime.require_live_readiness and not readiness["ready"]:
                payload["live_status"] = "blocked: live readiness checks failed"
            elif not config.runtime.live_enabled:
                payload["live_status"] = "blocked: set runtime.live_enabled=true after demo validation"
            elif payload["trading_pause"]["active"]:
                pause_until = payload["trading_pause"].get("pause_until")
                pause_reason = payload["trading_pause"].get("reason")
                payload["live_status"] = (
                    f"blocked: trading pause active until {pause_until}"
                    + (f" ({pause_reason})" if pause_reason else "")
                )
            elif not plan:
                payload["live_status"] = "no order sent because there is no valid trade plan"
            elif len(managed_positions) >= config.risk.max_open_positions:
                payload["live_status"] = "blocked: max_open_positions reached"
            else:
                order_request = {
                    "symbol": config.data.symbol,
                    "volume": float(plan.quantity),
                    "price": market_snapshot.ask if plan.action == "BUY" else market_snapshot.bid,
                    "sl": float(plan.stop_loss),
                    "tp": float(plan.take_profit),
                }
                order_started = time.perf_counter()
                try:
                    payload["live_order"] = executor.place_order(config.data.symbol, plan, market=market_snapshot)
                except Exception as exc:
                    _append_execution_analytics(
                        payload,
                        record_execution_analytics(
                            config,
                            action="place_order",
                            symbol=config.data.symbol,
                            timestamp=analysis["analysis_timestamp"],
                            request=order_request,
                            market=market_snapshot,
                            side=plan.action,
                            order_type="MARKET",
                            send_latency_ms=(time.perf_counter() - order_started) * 1000.0,
                            success=False,
                            failure_reason=str(exc),
                        ),
                    )
                    live_state = register_live_execution_failure(
                        live_state,
                        timestamp=analysis["analysis_timestamp"],
                        reason=str(exc),
                        failure_threshold=config.risk.max_execution_failures_before_pause,
                        pause_minutes=config.risk.trading_pause_minutes_after_execution_failures,
                    )
                    payload["trading_pause"] = get_live_trading_pause_state(live_state, analysis["analysis_timestamp"])
                    payload["live_status"] = "blocked: live order failed"
                    _append_live_journal(
                        config,
                        {
                            "event": "order_failure",
                            "symbol": config.data.symbol,
                            "status": payload["live_status"],
                            "final_decision": payload.get("final_decision"),
                            "trade_eligibility": payload.get("trade_eligibility"),
                            "plan": payload.get("plan"),
                            "error": str(exc),
                            "execution_analytics": payload.get("execution_analytics"),
                            "trading_pause": payload.get("trading_pause"),
                        },
                    )
                    plan = None
                else:
                    _append_execution_analytics(
                        payload,
                        record_execution_analytics(
                            config,
                            action="place_order",
                            symbol=config.data.symbol,
                            timestamp=analysis["analysis_timestamp"],
                            attempt=payload["live_order"],
                            request=order_request,
                            market=market_snapshot,
                            side=plan.action,
                            order_type="MARKET",
                            send_latency_ms=(time.perf_counter() - order_started) * 1000.0,
                            success=True,
                        ),
                    )
                    live_state = clear_live_execution_failures(live_state)
                    payload["trading_pause"] = get_live_trading_pause_state(live_state, analysis["analysis_timestamp"])
                    live_state = register_pending_live_order(live_state, config.data.symbol, plan, payload["live_order"])
                    payload["live_status"] = "live order submitted"
                    _append_live_journal(
                        config,
                        {
                            "event": "open_order",
                            "symbol": config.data.symbol,
                            "final_decision": payload.get("final_decision"),
                            "trade_eligibility": payload.get("trade_eligibility"),
                            "plan": payload["plan"],
                            "order": payload["live_order"]["result"],
                            "market": payload["live_order"]["market"],
                            "execution_analytics": payload.get("execution_analytics"),
                            "trading_pause": payload.get("trading_pause"),
                        },
                    )

            if payload.get("live_status") and payload.get("live_order") is None:
                _append_live_journal(
                    config,
                    {
                        "event": "live_cycle_status",
                        "symbol": config.data.symbol,
                        "status": payload["live_status"],
                        "final_decision": payload.get("final_decision"),
                        "trade_eligibility": payload.get("trade_eligibility"),
                        "readiness": payload.get("live_readiness"),
                        "decision": payload.get("decision"),
                        "trading_pause": payload.get("trading_pause"),
                    },
                )

            live_state = sync_live_state(live_state, executor.list_managed_positions())
            payload["live_state_path"] = save_live_state(config.runtime.live_state_path, live_state)
            record_signal_audit(
                config,
                payload=payload,
                analysis_timestamp=analysis["analysis_timestamp"],
                runtime_status=payload.get("live_status"),
            )
            record_symbol_cycle_decision(
                config,
                config.data.symbol,
                analysis["analysis_timestamp"],
                payload.get("final_decision", payload["decision"]["action"]),
                rejection_reason=payload.get("trade_eligibility", {}).get("rejection_reason"),
                rejection_stage=payload.get("trade_eligibility", {}).get("rejection_stage"),
                runtime_status=payload.get("live_status"),
            )
        finally:
            executor.shutdown()
        emit_trace(
            config,
            (
                f"signal cycle done mode={config.runtime.mode} symbol={config.data.symbol} "
                f"decision={payload['decision']['action']} final={payload.get('final_decision')}"
            ),
        )
        return payload

    analysis = analyze_signal_cycle(config, dataset=dataset)
    payload = analysis["payload"]
    record_signal_audit(
        config,
        payload=payload,
        analysis_timestamp=analysis["analysis_timestamp"],
    )
    if config.runtime.mode == "paper":
        record_symbol_cycle_decision(
            config,
            config.data.symbol,
            analysis["analysis_timestamp"],
            payload.get("final_decision", payload["decision"]["action"]),
            rejection_reason=payload.get("trade_eligibility", {}).get("rejection_reason"),
            rejection_stage=payload.get("trade_eligibility", {}).get("rejection_stage"),
        )
    emit_trace(
        config,
        (
            f"signal cycle done mode={config.runtime.mode} symbol={config.data.symbol} "
            f"decision={payload['decision']['action']} final={payload.get('final_decision')}"
        ),
    )
    return payload


def run_multi_symbol_signal_cycles(config, symbols: list[str]):
    emit_trace(config, f"multi signal cycle start mode={config.runtime.mode} symbols={','.join(symbols)}")
    results = []
    approved_symbols: list[str] = []
    actionable_symbols: list[str] = []

    for symbol in symbols:
        symbol_config = deepcopy(config)
        symbol_config.data.symbol = symbol
        emit_trace(symbol_config, f"symbol cycle start mode={config.runtime.mode} symbol={symbol}")
        try:
            payload = run_signal_cycle(symbol_config)
            if payload.get("eligibility", {}).get("qualified"):
                approved_symbols.append(symbol)
            if payload.get("plan"):
                actionable_symbols.append(symbol)
            payload["status"] = "ok"
        except Exception as exc:
            payload = {
                "symbol": symbol,
                "status": "error",
                "error": str(exc),
            }
        results.append(payload)
        emit_trace(symbol_config, f"symbol cycle done mode={config.runtime.mode} symbol={symbol} status={payload.get('status')}")

    return {
        "mode": f"multi_{config.runtime.mode}",
        "data_source": config.data.source,
        "approved_symbols": approved_symbols,
        "actionable_symbols": actionable_symbols,
        "results": results,
    }


def run_paper_session(config, symbols: list[str], cycles: int | None = None, sleep_seconds: float | None = None):
    if config.runtime.mode != "paper":
        raise ValueError("paper session loop is only available in paper mode")

    state = _load_paper_state(config, symbols)
    sleep_seconds = config.runtime.paper_sleep_seconds if sleep_seconds is None else sleep_seconds
    completed_cycles: list[dict] = []
    cycle_index = 0

    while cycles is None or cycle_index < cycles:
        cycle_index += 1
        emit_trace(config, f"paper session cycle start index={cycle_index} symbols={','.join(symbols)}")
        cycle_events: list[dict] = []

        for symbol in symbols:
            symbol_config = deepcopy(config)
            symbol_config.data.symbol = symbol
            apply_symbol_overrides(symbol_config, symbol)
            emit_trace(symbol_config, f"paper session symbol start cycle={cycle_index} symbol={symbol}")

            dataset = build_feature_dataset(symbol_config)
            signal_history = prepare_signal_history(symbol_config, dataset)
            event = _process_paper_symbol_bar(
                config=config,
                state=state,
                symbol=symbol,
                dataset=dataset,
                signal_history=signal_history,
                bar_index=len(signal_history) - 1,
                cycle_index=cycle_index,
                enforce_last_processed_guard=True,
            )
            cycle_events.append(event)

        state["metrics"]["cycles_completed"] += 1
        _save_paper_state(config, state)
        completed_cycles.append(
            {
                "cycle": cycle_index,
                "balance": state["balance"],
                "peak_balance": state["peak_balance"],
                "metrics": _round_metrics(state["metrics"]),
                "events": cycle_events,
            }
        )
        emit_trace(config, f"paper session cycle done index={cycle_index} balance={state['balance']}")

        if cycles is None or cycle_index < cycles:
            time.sleep(max(0.0, float(sleep_seconds)))

    report = generate_paper_report(config.runtime.paper_state_path, config.runtime.paper_journal_path)
    report_path = save_paper_report(config.runtime.paper_report_path, report)
    return {
        "mode": "paper_session",
        "cycles_completed": cycle_index,
        "state_path": str(Path(config.runtime.paper_state_path).resolve()),
        "journal_path": str(Path(config.runtime.paper_journal_path).resolve()),
        "report_path": report_path,
        "balance": state["balance"],
        "peak_balance": state["peak_balance"],
        "metrics": _round_metrics(state["metrics"]),
        "recent_alerts": state.get("recent_alerts", []),
        "symbol_metrics": {
            symbol: _round_metrics(symbol_state["metrics"])
            for symbol, symbol_state in state["symbols"].items()
        },
        "open_symbols": [
            symbol for symbol, symbol_state in state["symbols"].items() if symbol_state.get("position") is not None
        ],
        "report_summary": {
            "performance": report["performance"],
            "activity": report["activity"],
        },
        "cycles": completed_cycles,
    }


def run_paper_diagnostic_replay(config, symbols: list[str], replay_bars: int, reset_state: bool = True):
    if config.runtime.mode != "paper":
        raise ValueError("diagnostic replay is only available in paper mode")
    if replay_bars <= 0:
        raise ValueError("diagnostic replay requires replay_bars > 0")

    reset_paths = reset_paper_runtime_files(config) if reset_state else []
    state = _load_paper_state(config, symbols)
    prepared_symbols: dict[str, dict] = {}
    replay_window: dict[str, dict] = {}

    for symbol in symbols:
        symbol_config = deepcopy(config)
        symbol_config.data.symbol = symbol
        apply_symbol_overrides(symbol_config, symbol)
        dataset = build_feature_dataset(symbol_config)
        signal_history = prepare_signal_history(symbol_config, dataset)
        if signal_history.empty:
            raise ValueError(f"No closed bars available for diagnostic replay on {symbol}")
        start_index = max(0, len(signal_history) - replay_bars)
        indices = list(range(start_index, len(signal_history)))
        prepared_symbols[symbol] = {
            "config": symbol_config,
            "dataset": dataset,
            "signal_history": signal_history,
            "indices": indices,
        }
        replay_window[symbol] = {
            "bars_requested": replay_bars,
            "bars_available": len(signal_history),
            "bars_replayed": len(indices),
            "start_bar_time": pd.Timestamp(signal_history.iloc[indices[0]]["datetime"]).isoformat() if indices else None,
            "end_bar_time": pd.Timestamp(signal_history.iloc[indices[-1]]["datetime"]).isoformat() if indices else None,
        }

    completed_cycles: list[dict] = []
    total_cycles = max((len(item["indices"]) for item in prepared_symbols.values()), default=0)

    for cycle_offset in range(total_cycles):
        cycle_index = cycle_offset + 1
        emit_trace(config, f"paper diagnostic replay cycle start index={cycle_index} symbols={','.join(symbols)}")
        cycle_events: list[dict] = []
        for symbol, prepared in prepared_symbols.items():
            if cycle_offset >= len(prepared["indices"]):
                continue
            symbol_config = prepared["config"]
            emit_trace(symbol_config, f"paper diagnostic replay symbol start cycle={cycle_index} symbol={symbol}")
            event = _process_paper_symbol_bar(
                config=config,
                state=state,
                symbol=symbol,
                dataset=prepared["dataset"],
                signal_history=prepared["signal_history"],
                bar_index=prepared["indices"][cycle_offset],
                cycle_index=cycle_index,
                enforce_last_processed_guard=False,
                use_next_bar_open_execution=True,
            )
            cycle_events.append(event)

        state["metrics"]["cycles_completed"] += 1
        _save_paper_state(config, state)
        completed_cycles.append(
            {
                "cycle": cycle_index,
                "balance": state["balance"],
                "peak_balance": state["peak_balance"],
                "metrics": _round_metrics(state["metrics"]),
                "events": cycle_events,
            }
        )
        emit_trace(config, f"paper diagnostic replay cycle done index={cycle_index} balance={state['balance']}")

    report = generate_paper_report(config.runtime.paper_state_path, config.runtime.paper_journal_path)
    report_path = save_paper_report(config.runtime.paper_report_path, report)
    return {
        "mode": "paper_diagnostic_replay",
        "replay_bars_requested": replay_bars,
        "cycles_completed": total_cycles,
        "state_path": str(Path(config.runtime.paper_state_path).resolve()),
        "journal_path": str(Path(config.runtime.paper_journal_path).resolve()),
        "report_path": report_path,
        "reset_paths": reset_paths,
        "balance": state["balance"],
        "peak_balance": state["peak_balance"],
        "metrics": _round_metrics(state["metrics"]),
        "recent_alerts": state.get("recent_alerts", []),
        "symbol_metrics": {
            symbol: _round_metrics(symbol_state["metrics"])
            for symbol, symbol_state in state["symbols"].items()
        },
        "open_symbols": [
            symbol for symbol, symbol_state in state["symbols"].items() if symbol_state.get("position") is not None
        ],
        "replay_window": replay_window,
        "report_summary": {
            "performance": report["performance"],
            "activity": report["activity"],
        },
        "cycles": completed_cycles,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="AI-assisted forex trading bot")
    parser.add_argument("--config", default="bot_config.yaml", help="Path to YAML config file")
    parser.add_argument(
        "--mode",
        choices=["backtest", "paper", "live"],
        help="Override runtime mode from the config file",
    )
    parser.add_argument(
        "--symbols",
        help="Comma-separated symbols for broader backtest research, e.g. EURUSD,GBPUSD,USDJPY",
    )
    parser.add_argument(
        "--data-source",
        choices=["csv", "mt5"],
        help="Override the configured data source for this run",
    )
    parser.add_argument(
        "--history-bars",
        type=int,
        help="Override history bars for this run",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Train and save a versioned model artifact, then exit",
    )
    parser.add_argument(
        "--model-version",
        help="Specific stored model version to load for paper/live inference; defaults to latest",
    )
    parser.add_argument(
        "--paper-loop",
        action="store_true",
        help="Run paper mode as a persistent session with saved state and journal",
    )
    parser.add_argument(
        "--paper-cycles",
        type=int,
        help="Number of paper session cycles to run before stopping",
    )
    parser.add_argument(
        "--paper-sleep-seconds",
        type=float,
        help="Sleep between paper session cycles",
    )
    parser.add_argument(
        "--fast-test",
        action="store_true",
        help="Run paper mode in a fast diagnostic profile (single-cycle by default, zero sleep for finite runs)",
    )
    parser.add_argument(
        "--fast-test-bars",
        type=int,
        help="Runtime-only history bars cap for fast paper diagnostics; does not affect training",
    )
    parser.add_argument(
        "--diagnostic-replay",
        type=int,
        help="Replay the last N closed paper bars sequentially for fast diagnostics without waiting for the market",
    )
    parser.add_argument(
        "--reset-paper-state",
        action="store_true",
        help="Clear paper state, journal, and report before starting a new paper diagnostic or session",
    )
    parser.add_argument(
        "--paper-report",
        action="store_true",
        help="Generate and print a paper trading report from saved state and journal",
    )
    parser.add_argument(
        "--live-readiness-report",
        action="store_true",
        help="Run a live readiness gate report without sending orders",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.mode:
        config.runtime.mode = args.mode
    if args.data_source:
        config.data.source = args.data_source
    if args.history_bars:
        config.data.history_bars = args.history_bars
    if args.model_version:
        config.model.inference_version = args.model_version
    fast_test_requested = bool(args.fast_test or args.fast_test_bars)
    if fast_test_requested and not args.train_model:
        config.runtime.fast_test_enabled = True
        if args.fast_test_bars:
            config.runtime.fast_test_history_bars = args.fast_test_bars
    elif fast_test_requested and args.train_model:
        emit_trace(config, "fast test options ignored during --train-model because training always uses full configured history")

    symbols = resolve_symbols(config, args.symbols)
    apply_runtime_path_scope(config, symbols)
    reset_paths: list[str] = []

    try:
        if args.train_model:
            if len(symbols) > 1:
                result = run_multi_symbol_model_training(config, symbols)
            else:
                config.data.symbol = symbols[0]
                result = train_and_store_model(config)
        elif config.runtime.mode == "paper" and args.paper_report and not args.paper_loop and not args.paper_cycles:
            report = generate_paper_report(config.runtime.paper_state_path, config.runtime.paper_journal_path)
            report_path = save_paper_report(config.runtime.paper_report_path, report)
            result = {
                "mode": "paper_report",
                "report_path": report_path,
                "report": report,
            }
        else:
            if config.runtime.mode == "paper" and args.reset_paper_state and not args.diagnostic_replay:
                reset_paths = reset_paper_runtime_files(config)
            use_paper_session, paper_cycles, paper_sleep_seconds = _resolve_paper_session_runtime(args, config)
            if config.runtime.mode == "paper" and args.diagnostic_replay:
                result = run_paper_diagnostic_replay(
                    config,
                    symbols,
                    replay_bars=args.diagnostic_replay,
                    reset_state=True,
                )
            elif config.runtime.mode == "paper" and use_paper_session:
                result = run_paper_session(
                    config,
                    symbols,
                    cycles=paper_cycles,
                    sleep_seconds=paper_sleep_seconds,
                )
            elif config.runtime.mode == "live" and args.live_readiness_report:
                config.data.symbol = symbols[0]
                result = run_live_readiness_report(config)
            elif config.runtime.mode == "backtest" and len(symbols) > 1:
                result = run_multi_symbol_backtest(config, symbols)
            elif config.runtime.mode in {"paper", "live"} and len(symbols) > 1:
                while True:
                    result = run_multi_symbol_signal_cycles(config, symbols)
                    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
                    print("⏳ Waiting for next cycle...\n")
                    time.sleep(300)  # 5 دقائق
            elif config.runtime.mode == "backtest":
                config.data.symbol = symbols[0]
                result = run_backtest(config)
            else:
                config.data.symbol = symbols[0]
                result = run_signal_cycle(config)
    except Exception as exc:
        error_text = str(exc)
        if "trained model artifact" in error_text or "stored model artifact" in error_text:
            hint = "Train a fixed model first with --train-model before running paper/live or specify --model-version."
        else:
            hint = (
                "Use a larger CSV history or switch data.source to mt5 in bot_config.yaml "
                "after configuring the terminal and demo account."
            )
        result = {
            "error": error_text,
            "hint": hint,
        }

    if reset_paths and isinstance(result, dict):
        result.setdefault("reset_paths", reset_paths)

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
