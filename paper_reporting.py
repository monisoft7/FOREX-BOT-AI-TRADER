from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    return json.loads(file_path.read_text(encoding="utf-8"))


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return events


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)


def summarize_paper_activity(state: dict[str, Any], journal_events: list[dict[str, Any]]) -> dict[str, Any]:
    state_metrics = state.get("metrics", {})
    symbols_state = state.get("symbols", {})

    close_events = [event for event in journal_events if event.get("event") == "close"]
    cycle_events = [event for event in journal_events if event.get("event") == "cycle_result"]
    skip_events = [event for event in journal_events if event.get("event") == "skip"]

    decision_counts = Counter(event.get("decision_action", "UNKNOWN") for event in cycle_events)
    hold_reason_counts = Counter()
    symbol_decisions: dict[str, Counter] = defaultdict(Counter)
    symbol_hold_reasons: dict[str, Counter] = defaultdict(Counter)

    for event in cycle_events:
        symbol = event.get("symbol", "UNKNOWN")
        action = event.get("decision_action", "UNKNOWN")
        symbol_decisions[symbol][action] += 1
        if action == "HOLD":
            for reason in event.get("decision_reasons", []):
                hold_reason_counts[reason] += 1
                symbol_hold_reasons[symbol][reason] += 1

    trade_pnls = [float(event.get("trade", {}).get("pnl", 0.0)) for event in close_events]
    gross_profit = sum(max(pnl, 0.0) for pnl in trade_pnls)
    gross_loss = abs(sum(min(pnl, 0.0) for pnl in trade_pnls))
    closed_trades = len(trade_pnls)
    wins = sum(1 for pnl in trade_pnls if pnl > 0)
    losses = sum(1 for pnl in trade_pnls if pnl < 0)
    breakeven = sum(1 for pnl in trade_pnls if pnl == 0)

    best_trade = None
    worst_trade = None
    if close_events:
        best_trade = max(close_events, key=lambda event: float(event.get("trade", {}).get("pnl", 0.0)))
        worst_trade = min(close_events, key=lambda event: float(event.get("trade", {}).get("pnl", 0.0)))

    per_symbol_trades: dict[str, list[float]] = defaultdict(list)
    for event in close_events:
        per_symbol_trades[event.get("symbol", "UNKNOWN")].append(float(event.get("trade", {}).get("pnl", 0.0)))

    symbol_reports = {}
    for symbol, symbol_state in symbols_state.items():
        pnls = per_symbol_trades.get(symbol, [])
        symbol_gross_profit = sum(max(pnl, 0.0) for pnl in pnls)
        symbol_gross_loss = abs(sum(min(pnl, 0.0) for pnl in pnls))
        closed = len(pnls)
        symbol_reports[symbol] = {
            "has_open_position": symbol_state.get("position") is not None,
            "last_processed_bar": symbol_state.get("last_processed_bar"),
            "last_signal": symbol_state.get("last_signal"),
            "metrics": symbol_state.get("metrics", {}),
            "closed_trades": closed,
            "net_realized_pnl": _round(sum(pnls)) if pnls else 0.0,
            "profit_factor": round(symbol_gross_profit / symbol_gross_loss, 4) if symbol_gross_loss else None,
            "win_rate": round(sum(1 for pnl in pnls if pnl > 0) / closed, 4) if closed else None,
            "decision_breakdown": dict(symbol_decisions.get(symbol, Counter())),
            "top_hold_reasons": symbol_hold_reasons.get(symbol, Counter()).most_common(5),
        }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "account": {
            "balance": _round(state.get("balance", 0.0)),
            "peak_balance": _round(state.get("peak_balance", 0.0)),
            "open_symbols": [
                symbol for symbol, symbol_state in symbols_state.items() if symbol_state.get("position") is not None
            ],
        },
        "performance": {
            "closed_trades": closed_trades,
            "winning_trades": wins,
            "losing_trades": losses,
            "breakeven_trades": breakeven,
            "net_realized_pnl": _round(sum(trade_pnls)),
            "gross_profit": _round(gross_profit),
            "gross_loss": _round(gross_loss),
            "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else None,
            "win_rate": round(wins / closed_trades, 4) if closed_trades else None,
            "average_trade_pnl": _round(sum(trade_pnls) / closed_trades) if closed_trades else None,
            "best_trade": best_trade.get("trade") if best_trade else None,
            "worst_trade": worst_trade.get("trade") if worst_trade else None,
        },
        "activity": {
            "cycles_completed": int(state_metrics.get("cycles_completed", 0)),
            "processed_bars": int(state_metrics.get("processed_bars", 0)),
            "skipped_bars": int(state_metrics.get("skipped_bars", len(skip_events))),
            "decision_breakdown": dict(decision_counts),
            "top_hold_reasons": hold_reason_counts.most_common(8),
            "journal_events": len(journal_events),
        },
        "symbols": symbol_reports,
        "recent_alerts": state.get("recent_alerts", []),
        "recent_events": journal_events[-10:],
    }


def generate_paper_report(state_path: str | Path, journal_path: str | Path) -> dict[str, Any]:
    state = _read_json(state_path)
    journal_events = _read_jsonl(journal_path)
    report = summarize_paper_activity(state, journal_events)
    report["state_path"] = str(Path(state_path).resolve())
    report["journal_path"] = str(Path(journal_path).resolve())
    return report


def save_paper_report(report_path: str | Path, report: dict[str, Any]) -> str:
    file_path = Path(report_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return str(file_path.resolve())
