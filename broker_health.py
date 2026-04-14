from __future__ import annotations

from typing import Any

import pandas as pd


def _normalize_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    try:
        timestamp = pd.Timestamp(value)
    except Exception:
        return None
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp


def summarize_trade_health(
    deals: list[dict[str, Any]],
    now: pd.Timestamp | None = None,
) -> dict[str, Any]:
    current_time = _normalize_timestamp(now) if now is not None else pd.Timestamp.utcnow().tz_localize(None)
    if current_time is None:
        current_time = pd.Timestamp.utcnow().tz_localize(None)
    day_start = current_time.normalize()

    normalized_deals: list[dict[str, Any]] = []
    for deal in deals:
        closed_at = _normalize_timestamp(deal.get("time"))
        if closed_at is None:
            continue
        normalized_deals.append(
            {
                **deal,
                "time": closed_at,
                "pnl": round(float(deal.get("pnl", 0.0) or 0.0), 2),
            }
        )

    normalized_deals.sort(key=lambda item: item["time"])
    daily_deals = [deal for deal in normalized_deals if deal["time"] >= day_start]
    daily_realized_pnl = round(sum(float(deal["pnl"]) for deal in daily_deals), 2)

    consecutive_losses = 0
    for deal in reversed(normalized_deals):
        if float(deal["pnl"]) < 0:
            consecutive_losses += 1
            continue
        break

    last_close = normalized_deals[-1] if normalized_deals else None
    return {
        "available": True,
        "close_deals": len(normalized_deals),
        "daily_close_deals": len(daily_deals),
        "daily_realized_pnl": daily_realized_pnl,
        "consecutive_losses": consecutive_losses,
        "last_close_pnl": float(last_close["pnl"]) if last_close else None,
        "last_close_at": last_close["time"].isoformat() if last_close else None,
        "day_start": day_start.isoformat(),
        "recent_close_deals": [
            {
                **deal,
                "time": deal["time"].isoformat(),
            }
            for deal in normalized_deals[-5:]
        ],
    }
