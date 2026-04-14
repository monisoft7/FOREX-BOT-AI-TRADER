from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import BotConfig
from progress import emit_trace
from risk_manager import infer_pip_size
from schemas import MarketSnapshot


@dataclass
class ExecutionAnalyticsRecord:
    timestamp: str
    symbol: str
    action: str
    side: str | None = None
    order_type: str | None = None
    position_ticket: int | None = None
    result_order: int | None = None
    result_deal: int | None = None
    requested_volume: float | None = None
    filled_volume: float | None = None
    requested_price: float | None = None
    filled_price: float | None = None
    requested_stop_loss: float | None = None
    requested_take_profit: float | None = None
    spread_at_send_pips: float | None = None
    slippage_pips: float | None = None
    send_latency_ms: float | None = None
    fill_latency_ms: float | None = None
    success: bool = False
    retcode: int | None = None
    failure_reason: str | None = None
    modify_success: bool | None = None
    summary: str = ""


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


def _format_timestamp(value: Any) -> str:
    if value is None:
        return datetime.now().isoformat(sep=" ")
    try:
        return pd.Timestamp(value).isoformat()
    except Exception:
        return datetime.now().isoformat(sep=" ")


def _normalize_payload(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, MarketSnapshot):
        return asdict(value)
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "_asdict") and callable(getattr(value, "_asdict")):
        try:
            return dict(value._asdict())
        except Exception:
            return {}
    return {}


def _coerce_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except Exception:
        return None


def _coerce_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except Exception:
        return None


def _first_float(mapping: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in mapping:
            value = _coerce_float(mapping.get(key))
            if value is not None:
                return value
    return None


def _first_int(mapping: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        if key in mapping:
            value = _coerce_int(mapping.get(key))
            if value is not None:
                return value
    return None


def _parse_retcode_from_failure_reason(text: str | None) -> int | None:
    if not text:
        return None
    match = re.search(r"retcode=(\d+)", text)
    if not match:
        return None
    return _coerce_int(match.group(1))


def _resolve_slippage_pips(
    *,
    symbol: str,
    side: str | None,
    requested_price: float | None,
    filled_price: float | None,
    market_payload: dict[str, Any],
) -> float | None:
    if requested_price is None or filled_price is None or not side:
        return None

    point = _first_float(market_payload, "point")
    digits = _first_int(market_payload, "digits")
    pip_size = infer_pip_size(symbol, point=point, digits=digits)
    if pip_size <= 0:
        return None

    normalized_side = str(side).upper()
    if normalized_side == "BUY":
        price_delta = filled_price - requested_price
    elif normalized_side == "SELL":
        price_delta = requested_price - filled_price
    else:
        return None
    return price_delta / pip_size


def _build_summary(
    *,
    symbol: str,
    action: str,
    side: str | None,
    success: bool,
    retcode: int | None,
    requested_price: float | None,
    filled_price: float | None,
    slippage_pips: float | None,
    send_latency_ms: float | None,
    failure_reason: str | None,
) -> str:
    parts = [symbol, action]
    if side:
        parts.append(side)
    parts.append("ok" if success else "failed")
    if retcode is not None:
        parts.append(f"retcode={retcode}")
    if requested_price is not None:
        parts.append(f"req={requested_price:.5f}")
    if filled_price is not None:
        parts.append(f"fill={filled_price:.5f}")
    if slippage_pips is not None:
        parts.append(f"slip={slippage_pips:.2f}p")
    if send_latency_ms is not None:
        parts.append(f"latency={send_latency_ms:.1f}ms")
    if failure_reason:
        parts.append(f"reason={failure_reason}")
    return " | ".join(parts)


def build_execution_analytics_record(
    *,
    action: str,
    symbol: str,
    timestamp: Any = None,
    attempt: dict[str, Any] | None = None,
    request: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    market: MarketSnapshot | dict[str, Any] | None = None,
    side: str | None = None,
    order_type: str | None = None,
    send_latency_ms: float | None = None,
    fill_latency_ms: float | None = None,
    success: bool = True,
    failure_reason: str | None = None,
) -> ExecutionAnalyticsRecord:
    attempt_payload = _normalize_payload(attempt)
    request_payload = _normalize_payload(attempt_payload.get("request"))
    request_payload.update(_normalize_payload(request))
    result_payload = _normalize_payload(attempt_payload.get("result"))
    result_payload.update(_normalize_payload(result))
    market_payload = _normalize_payload(attempt_payload.get("market"))
    market_payload.update(_normalize_payload(market))

    requested_price = _first_float(request_payload, "price")
    filled_price = _first_float(result_payload, "price", "price_current")
    requested_stop_loss = _first_float(request_payload, "sl")
    requested_take_profit = _first_float(request_payload, "tp")
    requested_volume = _first_float(request_payload, "volume")
    filled_volume = _first_float(result_payload, "volume")
    spread_at_send_pips = _first_float(market_payload, "spread_pips")
    position_ticket = _first_int(request_payload, "position")
    result_order = _first_int(result_payload, "order")
    result_deal = _first_int(result_payload, "deal")
    retcode = _first_int(result_payload, "retcode")
    if retcode is None:
        retcode = _parse_retcode_from_failure_reason(failure_reason)

    result_comment = result_payload.get("comment")
    if not success and failure_reason is None and result_comment:
        failure_reason = str(result_comment)

    slippage_pips = _resolve_slippage_pips(
        symbol=symbol,
        side=side,
        requested_price=requested_price,
        filled_price=filled_price,
        market_payload=market_payload,
    )

    record = ExecutionAnalyticsRecord(
        timestamp=_format_timestamp(timestamp),
        symbol=str(symbol),
        action=str(action),
        side=str(side).upper() if side else None,
        order_type=str(order_type).upper() if order_type else None,
        position_ticket=position_ticket,
        result_order=result_order,
        result_deal=result_deal,
        requested_volume=requested_volume,
        filled_volume=filled_volume,
        requested_price=requested_price,
        filled_price=filled_price,
        requested_stop_loss=requested_stop_loss,
        requested_take_profit=requested_take_profit,
        spread_at_send_pips=spread_at_send_pips,
        slippage_pips=slippage_pips,
        send_latency_ms=float(send_latency_ms) if send_latency_ms is not None else None,
        fill_latency_ms=float(fill_latency_ms) if fill_latency_ms is not None else None,
        success=bool(success),
        retcode=retcode,
        failure_reason=str(failure_reason) if failure_reason else None,
        modify_success=bool(success) if str(action) == "protection_update" else None,
    )
    record.summary = _build_summary(
        symbol=record.symbol,
        action=record.action,
        side=record.side,
        success=record.success,
        retcode=record.retcode,
        requested_price=record.requested_price,
        filled_price=record.filled_price,
        slippage_pips=record.slippage_pips,
        send_latency_ms=record.send_latency_ms,
        failure_reason=record.failure_reason,
    )
    return record


def append_execution_analytics_record(config: BotConfig, record: ExecutionAnalyticsRecord) -> str | None:
    path = Path(config.runtime.execution_analytics_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_safe_value(asdict(record)), ensure_ascii=False, default=str)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        return str(path)
    except Exception as exc:
        emit_trace(config, f"execution analytics write failed symbol={record.symbol} action={record.action} error={exc}")
        return None


def record_execution_analytics(
    config: BotConfig,
    *,
    action: str,
    symbol: str,
    timestamp: Any = None,
    attempt: dict[str, Any] | None = None,
    request: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    market: MarketSnapshot | dict[str, Any] | None = None,
    side: str | None = None,
    order_type: str | None = None,
    send_latency_ms: float | None = None,
    fill_latency_ms: float | None = None,
    success: bool = True,
    failure_reason: str | None = None,
) -> dict[str, Any] | None:
    record = build_execution_analytics_record(
        action=action,
        symbol=symbol,
        timestamp=timestamp,
        attempt=attempt,
        request=request,
        result=result,
        market=market,
        side=side,
        order_type=order_type,
        send_latency_ms=send_latency_ms,
        fill_latency_ms=fill_latency_ms,
        success=success,
        failure_reason=failure_reason,
    )
    append_execution_analytics_record(config, record)
    return _safe_value(asdict(record))
